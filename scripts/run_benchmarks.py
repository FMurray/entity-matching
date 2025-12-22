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
        "--job-name",
        default="entity-matching-benchmarks",
        help="Job name to run (default: entity-matching-benchmarks).",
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
    queries_table = _require(env, "QUERIES_TABLE")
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

    deploy_cmd: list[str] = [
        "databricks",
        "bundle",
        "deploy",
        "--target",
        target,
        "--var",
        f"vs_endpoint_name={vs_endpoint_name}",
        "--var",
        f"vs_index_name={vs_index_name}",
        "--var",
        f"queries_table={queries_table}",
        "--var",
        f"labels_table={labels_table}",
        "--var",
        f"dataset_name={dataset_name}",
        "--var",
        f"secret_scope={secret_scope}",
        "--var",
        f"sp_client_id_key={sp_client_id_key}",
        "--var",
        f"sp_client_secret_key={sp_client_secret_key}",
        "--var",
        f"mlflow_experiment_name={mlflow_experiment}",
        "--var",
        f"vs_payload_b64={vs_payload_b64}",
    ]

    run_cmd: list[str] = [
        "databricks",
        "bundle",
        "run",
        "--target",
        target,
        args.job_name,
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
