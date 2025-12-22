from __future__ import annotations

import argparse
import base64
import json
import shlex
import subprocess
from pathlib import Path


def _read_env_file(path: Path) -> dict[str, str]:
    """
    Minimal .env parser:
    - supports KEY=VALUE
    - ignores blank lines and lines starting with '#'
    - strips surrounding single/double quotes
    - does NOT do variable expansion
    """
    out: dict[str, str] = {}
    if not path.exists():
        return out

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def _shell_join(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _require(env: dict[str, str], key: str) -> str:
    v = (env.get(key) or "").strip()
    if not v:
        raise SystemExit(f"Missing required .env key: {key}")
    return v


def _optional(env: dict[str, str], key: str, default: str = "") -> str:
    v = env.get(key)
    if v is None:
        return default
    return v


def _load_payload_json(env: dict[str, str], *, repo_root: Path) -> str:
    """
    Returns a single-line JSON string for --var vs_payload_json=...
    """
    raw = _optional(env, "VS_PAYLOAD_JSON", "").strip()
    if raw:
        # Validate + minify (avoids whitespace/newlines that can break CLI parsing).
        obj = json.loads(raw)
        return json.dumps(obj, separators=(",", ":"))

    path = _optional(env, "VS_PAYLOAD_JSON_FILE", "").strip()
    if path:
        p = Path(path)
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        obj = json.loads(p.read_text(encoding="utf-8"))
        return json.dumps(obj, separators=(",", ":"))

    # Safe default (avoids nil in bundle params); Locust runner will fall back to input file/env if needed.
    return "{}"


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("utf-8")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="run_benchmarks.py",
        description="Read .env and generate (or execute) Databricks bundle deploy/run commands.",
    )
    ap.add_argument(
        "--env-file",
        default=".env",
        help="Path to .env file (default: ./.env).",
    )
    ap.add_argument(
        "--target",
        default=None,
        help="Bundle target (overrides DATABRICKS_BUNDLE_TARGET in .env).",
    )
    ap.add_argument(
        "--execute",
        action="store_true",
        help="Actually run the commands (default: print only).",
    )
    ap.add_argument(
        "--deploy-only",
        action="store_true",
        help="Only run bundle deploy (implies --execute).",
    )
    ap.add_argument(
        "--run-only",
        action="store_true",
        help="Only run bundle run (implies --execute).",
    )
    ap.add_argument(
        "--benchmark",
        choices=["locust-vs", "spark-vs"],
        default=None,
        help=(
            "Which benchmark job to run. If omitted, uses --job-name (or its default). "
            "Jobs are single-task to avoid interference."
        ),
    )
    ap.add_argument(
        "--job-name",
        default=None,
        help="Bundle job name to run (overrides --benchmark).",
    )
    ap.add_argument(
        "--var",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable bundle variable override. Passed through to `databricks bundle deploy --var ...`.",
    )

    # Convenience flags for common benchmark knobs (translated into bundle vars).
    ap.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Spark VS: top_k (sets var spark_top_k).",
    )
    ap.add_argument(
        "--n-partitions",
        type=int,
        default=None,
        help="Spark VS: partitions (sets var spark_n_partitions). Use 0 for Spark default.",
    )
    ap.add_argument(
        "--spark-limit-queries",
        type=int,
        default=None,
        help="Spark VS: limit queries (sets var spark_limit_queries). Use 0 for all.",
    )
    ap.add_argument(
        "--locust-users",
        type=int,
        default=None,
        help="Locust: users (sets var locust_users).",
    )
    ap.add_argument(
        "--locust-spawn-rate",
        type=float,
        default=None,
        help="Locust: spawn rate (sets var locust_spawn_rate).",
    )
    ap.add_argument(
        "--locust-run-time",
        default=None,
        help="Locust: run time (sets var locust_run_time), e.g. 30s, 2m, 5m.",
    )
    ap.add_argument(
        "--locust-processes",
        default=None,
        help="Locust: processes (sets var locust_processes). Use empty for single-process, -1 for auto.",
    )
    ap.add_argument(
        "--locust-columns",
        default=None,
        help=(
            "Locust: comma-separated columns to request from Vector Search responses "
            "(sets var locust_columns). Omit to infer from the queries table schema."
        ),
    )
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    env_file = Path(args.env_file)
    if not env_file.is_absolute():
        env_file = (repo_root / env_file).resolve()

    env = _read_env_file(env_file)

    # Required bundle vars
    vs_endpoint_name = _require(env, "VS_ENDPOINT_NAME")
    vs_index_name = _require(env, "VS_INDEX_NAME")
    queries_table = _optional(env, "QUERIES_TABLE", "")
    secret_scope = _require(env, "DATABRICKS_SECRET_SCOPE")
    sp_client_id_key = (
        _optional(env, "DATABRICKS_SP_CLIENT_ID_KEY", "sp_client_id").strip()
        or "sp_client_id"
    )
    sp_client_secret_key = (
        _optional(env, "DATABRICKS_SP_CLIENT_SECRET_KEY", "sp_client_secret").strip()
        or "sp_client_secret"
    )

    # Optional bundle vars
    dataset_name = _optional(env, "DATASET_NAME", "vector_search")
    labels_table = _optional(env, "LABELS_TABLE", "")
    mlflow_experiment = _optional(
        env, "MLFLOW_EXPERIMENT_NAME", "/Shared/entity-matching/benchmarks"
    )
    vs_payload_json = _load_payload_json(env, repo_root=repo_root)
    vs_payload_b64 = _b64(vs_payload_json)

    target = (
        (args.target or "").strip()
        or _optional(env, "DATABRICKS_BUNDLE_TARGET", "dev").strip()
        or "dev"
    )

    # Choose a single-task benchmark job (avoids interference).
    job_name = (args.job_name or "").strip()
    if not job_name:
        if args.benchmark == "locust-vs":
            job_name = "entity-matching-bench-locust-vs"
        elif args.benchmark == "spark-vs":
            job_name = "entity-matching-bench-spark-vs"
        else:
            # Back-compat-ish default: run Spark VS (safe single-task).
            job_name = "entity-matching-bench-spark-vs"

    # Collect bundle vars (env defaults + CLI overrides).
    bundle_vars: dict[str, str] = {
        "vs_endpoint_name": vs_endpoint_name,
        "vs_index_name": vs_index_name,
        "dataset_name": dataset_name,
        "secret_scope": secret_scope,
        "sp_client_id_key": sp_client_id_key,
        "sp_client_secret_key": sp_client_secret_key,
        "mlflow_experiment_name": mlflow_experiment,
        "vs_payload_b64": vs_payload_b64,
    }
    # Avoid passing empty-string vars (the TF provider has been observed to crash when job
    # parameters contain empty strings). Let databricks.yml defaults handle "unset".
    if str(queries_table or "").strip():
        bundle_vars["queries_table"] = str(queries_table).strip()
    if str(labels_table or "").strip():
        bundle_vars["labels_table"] = str(labels_table).strip()

    # Convenience flags -> vars
    if args.top_k is not None:
        bundle_vars["spark_top_k"] = str(int(args.top_k))
    if args.n_partitions is not None:
        bundle_vars["spark_n_partitions"] = str(int(args.n_partitions))
    if args.spark_limit_queries is not None:
        bundle_vars["spark_limit_queries"] = str(int(args.spark_limit_queries))
    if args.locust_users is not None:
        bundle_vars["locust_users"] = str(int(args.locust_users))
    if args.locust_spawn_rate is not None:
        bundle_vars["locust_spawn_rate"] = str(float(args.locust_spawn_rate))
    if args.locust_run_time is not None:
        bundle_vars["locust_run_time"] = str(args.locust_run_time)
    if args.locust_processes is not None:
        bundle_vars["locust_processes"] = str(args.locust_processes)
    if args.locust_columns is not None:
        bundle_vars["locust_columns"] = str(args.locust_columns)

    # Arbitrary `--var KEY=VALUE` overrides (last wins)
    for raw in list(args.var or []):
        s = str(raw).strip()
        if not s:
            continue
        if "=" not in s:
            raise SystemExit(f"--var must be KEY=VALUE (got: {raw!r})")
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            raise SystemExit(f"--var must be KEY=VALUE (got: {raw!r})")
        bundle_vars[k] = v

    deploy_cmd: list[str] = [
        "databricks",
        "bundle",
        "deploy",
        "--target",
        target,
    ]
    for k, v in bundle_vars.items():
        deploy_cmd.extend(["--var", f"{k}={v}"])

    run_cmd: list[str] = [
        "databricks",
        "bundle",
        "run",
        "--target",
        target,
        job_name,
    ]

    print("# Deploy command:\n" + _shell_join(deploy_cmd) + "\n")
    print("# Run command:\n" + _shell_join(run_cmd) + "\n")

    should_execute = args.execute or args.deploy_only or args.run_only
    if not should_execute:
        return

    if not args.run_only:
        subprocess.check_call(deploy_cmd, cwd=str(repo_root))
    if not args.deploy_only:
        subprocess.check_call(run_cmd, cwd=str(repo_root))


if __name__ == "__main__":
    main()
