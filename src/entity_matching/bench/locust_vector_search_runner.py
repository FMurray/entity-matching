from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pyspark.sql import SparkSession

from entity_matching.bench.databricks_secrets import get_secret
from entity_matching.bench.mlflow_utils import log_run, parse_kv_tags


def _locustfile_path() -> Path:
    # Locust expects a file path; use the module's file path.
    try:
        from entity_matching.bench import locust_vector_search_locustfile
    except ImportError as e:
        raise SystemExit(
            "Locust is not installed (or optional bench deps are missing).\n"
            "Install optional deps with:\n"
            "  pip install -e '.[bench]'\n"
            "Or:\n"
            "  pip install locust\n"
        ) from e

    p = Path(locust_vector_search_locustfile.__file__).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Locustfile not found at {p}")
    return p


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="entity-matching-locust-vs",
        description=(
            "Run a pure-Python Locust benchmark against Databricks Vector Search (no Spark). "
            "Configure auth + payload via env vars; this CLI mainly orchestrates Locust flags."
        ),
    )

    ap.add_argument(
        "--host",
        default=os.environ.get("DATABRICKS_WORKSPACE_URL"),
        help="Databricks workspace URL, e.g. https://dbc-xxxx.cloud.databricks.com. "
        "Defaults to env DATABRICKS_WORKSPACE_URL.",
    )
    ap.add_argument(
        "--workspace-url",
        default=None,
        help="If provided, sets env DATABRICKS_WORKSPACE_URL (used by OAuth flow in locustfile).",
    )
    ap.add_argument(
        "--sp-client-id",
        default=None,
        help="If provided, sets env DATABRICKS_SP_CLIENT_ID (OAuth).",
    )
    ap.add_argument(
        "--sp-client-secret",
        default=None,
        help="If provided, sets env DATABRICKS_SP_CLIENT_SECRET (OAuth).",
    )
    ap.add_argument(
        "--secret-scope",
        default=os.environ.get("DATABRICKS_SECRET_SCOPE"),
        help="Databricks secret scope to read SP creds from (optional).",
    )
    ap.add_argument(
        "--sp-client-id-key",
        default=os.environ.get("DATABRICKS_SP_CLIENT_ID_KEY"),
        help="Secret key name for SP client id (used with --secret-scope).",
    )
    ap.add_argument(
        "--sp-client-secret-key",
        default=os.environ.get("DATABRICKS_SP_CLIENT_SECRET_KEY"),
        help="Secret key name for SP client secret (used with --secret-scope).",
    )
    ap.add_argument(
        "--databricks-token",
        default=None,
        help="If provided, sets env DATABRICKS_TOKEN (skips OAuth).",
    )
    ap.add_argument(
        "--endpoint-name",
        default=None,
        help="If provided, sets env VECTOR_SEARCH_ENDPOINT_NAME.",
    )
    ap.add_argument(
        "--index-name",
        default=None,
        help="If provided, sets env VECTOR_SEARCH_INDEX_NAME.",
    )
    ap.add_argument("--users", type=int, default=50, help="Number of concurrent users.")
    ap.add_argument(
        "--spawn-rate",
        type=float,
        default=10.0,
        help="User spawn rate (users/sec).",
    )
    ap.add_argument(
        "--run-time",
        default="5m",
        help="How long to run the test (Locust duration syntax), e.g. 30s, 5m, 10m.",
    )
    ap.add_argument(
        "--processes",
        default="-1",
        help="Locust worker processes (e.g. -1 to auto-detect cores).",
    )
    ap.add_argument(
        "--csv-prefix",
        default=None,
        help="If set, write Locust CSVs with this prefix (directory will be created).",
    )
    ap.add_argument(
        "--loglevel",
        default="INFO",
        help="Locust log level (DEBUG, INFO, WARNING, ERROR).",
    )
    ap.add_argument(
        "--extra",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra args passed through to locust (after '--extra').",
    )

    ap.add_argument(
        "--payload-json",
        default=None,
        help="If provided, sets env VECTOR_SEARCH_PAYLOAD_JSON (overrides input file).",
    )
    ap.add_argument(
        "--payload-b64",
        default=None,
        help="Base64-encoded JSON payload; decoded into env VECTOR_SEARCH_PAYLOAD_JSON.",
    )
    ap.add_argument(
        "--input-json",
        default=None,
        help="If provided, sets env VECTOR_SEARCH_INPUT_JSON (path to JSON payload file).",
    )

    ap.add_argument(
        "--mlflow-experiment", default=os.environ.get("MLFLOW_EXPERIMENT_NAME")
    )
    ap.add_argument("--mlflow-run-name", default=None)
    ap.add_argument(
        "--mlflow-tag", action="append", default=[], help="Repeatable KEY=VALUE."
    )
    ap.add_argument("--compute-type", default=os.environ.get("BENCH_COMPUTE_TYPE"))

    return ap.parse_args(argv)


def _parse_locust_aggregates(stats_csv_path: Path) -> dict[str, float]:
    """
    Parse Locust `*_stats.csv` and extract the Aggregated row metrics.
    """
    import csv

    if not stats_csv_path.exists():
        return {}

    with stats_csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    agg = None
    for r in rows:
        if (r.get("Name") or "").strip() == "Aggregated":
            agg = r
            break
    if agg is None:
        return {}

    def _f(key: str) -> float | None:
        v = (agg.get(key) or "").strip()
        if v == "":
            return None
        try:
            return float(v)
        except ValueError:
            return None

    # Column names differ slightly across Locust versions; try common ones.
    m: dict[str, float] = {}
    for key, out_key in (
        ("# requests", "requests"),
        ("# failures", "failures"),
        ("Requests/s", "requests_per_s"),
        ("Failures/s", "failures_per_s"),
        ("Median response time", "rt_ms_p50"),
        ("Average response time", "rt_ms_mean"),
        ("Min response time", "rt_ms_min"),
        ("Max response time", "rt_ms_max"),
        ("95%", "rt_ms_p95"),
        ("99%", "rt_ms_p99"),
    ):
        val = _f(key)
        if val is not None:
            m[out_key] = float(val)
    return m


def _run_locust_subprocess(*, cmd: list[str]) -> int:
    try:
        return int(subprocess.call(cmd))
    except FileNotFoundError as e:
        msg = (
            "Locust is not installed or not on PATH.\n"
            "Install optional deps with:\n"
            "  pip install -e '.[bench]'\n"
            "Or:\n"
            "  pip install locust\n"
        )
        raise SystemExit(msg) from e


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    # Prefer explicit args for env config (useful for Databricks Jobs where task env vars
    # are not available in the bundle schema).
    if args.workspace_url:
        os.environ["DATABRICKS_WORKSPACE_URL"] = str(args.workspace_url)
    if args.sp_client_id:
        os.environ["DATABRICKS_SP_CLIENT_ID"] = str(args.sp_client_id)
    if args.sp_client_secret:
        os.environ["DATABRICKS_SP_CLIENT_SECRET"] = str(args.sp_client_secret)
    # If secrets weren't passed directly, optionally fetch from secret store.
    if (
        args.secret_scope
        and (args.sp_client_id_key or args.sp_client_secret_key)
        and (
            not os.environ.get("DATABRICKS_SP_CLIENT_ID")
            or not os.environ.get("DATABRICKS_SP_CLIENT_SECRET")
        )
    ):
        spark = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()
        scope = str(args.secret_scope)
        if (not os.environ.get("DATABRICKS_SP_CLIENT_ID")) and args.sp_client_id_key:
            os.environ["DATABRICKS_SP_CLIENT_ID"] = get_secret(
                scope=scope, key=str(args.sp_client_id_key), spark=spark
            )
        if (
            not os.environ.get("DATABRICKS_SP_CLIENT_SECRET")
        ) and args.sp_client_secret_key:
            os.environ["DATABRICKS_SP_CLIENT_SECRET"] = get_secret(
                scope=scope, key=str(args.sp_client_secret_key), spark=spark
            )
    if args.databricks_token:
        os.environ["DATABRICKS_TOKEN"] = str(args.databricks_token)
    if args.endpoint_name:
        os.environ["VECTOR_SEARCH_ENDPOINT_NAME"] = str(args.endpoint_name)
    if args.index_name:
        os.environ["VECTOR_SEARCH_INDEX_NAME"] = str(args.index_name)

    if args.payload_b64:
        try:
            raw = base64.b64decode(str(args.payload_b64).encode("utf-8")).decode(
                "utf-8"
            )
        except Exception as e:
            raise SystemExit("--payload-b64 was not valid base64") from e
        os.environ["VECTOR_SEARCH_PAYLOAD_JSON"] = raw
    elif args.payload_json:
        os.environ["VECTOR_SEARCH_PAYLOAD_JSON"] = str(args.payload_json)
    if args.input_json:
        os.environ["VECTOR_SEARCH_INPUT_JSON"] = str(args.input_json)

    # Ensure required VS env vars are provided (we keep logic in locustfile too).
    missing = []
    for k in ("VECTOR_SEARCH_ENDPOINT_NAME", "VECTOR_SEARCH_INDEX_NAME"):
        if not os.environ.get(k):
            missing.append(k)
    if missing:
        raise SystemExit(
            "Missing required env vars: "
            + ", ".join(missing)
            + "\nSet them before running, for example:\n"
            + "  export VECTOR_SEARCH_ENDPOINT_NAME=...\n"
            + "  export VECTOR_SEARCH_INDEX_NAME=...\n"
        )

    if not args.host:
        raise SystemExit(
            "Missing --host (or env DATABRICKS_WORKSPACE_URL). "
            "Provide the Databricks workspace URL."
        )

    mlflow_enabled = bool(args.mlflow_experiment)

    cmd: list[str] = [
        "locust",
        "-f",
        str(_locustfile_path()),
        "--host",
        str(args.host),
        "--headless",
        "--only-summary",
        "--users",
        str(int(args.users)),
        "--spawn-rate",
        str(float(args.spawn_rate)),
        "--run-time",
        str(args.run_time),
        "--processes",
        str(args.processes),
        "--loglevel",
        str(args.loglevel),
    ]

    csv_prefix = args.csv_prefix
    if mlflow_enabled and not csv_prefix:
        # Write Locust CSVs so we can parse + log them.
        csv_prefix = str(
            Path(tempfile.mkdtemp(prefix="entity_matching_locust_")) / "locust"
        )

    if csv_prefix:
        p = Path(csv_prefix).expanduser()
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--csv", str(p)])

    if args.extra:
        cmd.extend(list(args.extra))

    exit_code = _run_locust_subprocess(cmd=cmd)

    # Best-effort MLflow logging.
    tags = parse_kv_tags(list(args.mlflow_tag or []))
    if args.compute_type:
        tags.setdefault("compute_type", str(args.compute_type))
    tags.setdefault("benchmark", "locust_vector_search")

    artifacts: dict[str, Any] = {}
    metrics: dict[str, float] = {"exit_code": float(exit_code)}
    artifact_files: list[str] = []

    if csv_prefix:
        stats_csv = Path(str(csv_prefix) + "_stats.csv")
        metrics.update(_parse_locust_aggregates(stats_csv))
        # Log all generated CSVs.
        for suffix in (
            "_stats.csv",
            "_stats_history.csv",
            "_failures.csv",
            "_exceptions.csv",
        ):
            p = Path(str(csv_prefix) + suffix)
            if p.exists():
                artifact_files.append(str(p))

        artifacts["locust_csv_prefix"] = str(csv_prefix)

    params = {
        "runner": "locust_vector_search",
        "host": str(args.host),
        "users": int(args.users),
        "spawn_rate": float(args.spawn_rate),
        "run_time": str(args.run_time),
        "processes": str(args.processes),
        "loglevel": str(args.loglevel),
        "csv_prefix": str(csv_prefix) if csv_prefix else None,
        # Note: do not log auth-related env vars.
        "endpoint_name": os.environ.get("VECTOR_SEARCH_ENDPOINT_NAME"),
        "index_name": os.environ.get("VECTOR_SEARCH_INDEX_NAME"),
        "query_path": os.environ.get("VECTOR_SEARCH_QUERY_PATH"),
    }

    log_run(
        experiment_name=args.mlflow_experiment,
        run_name=args.mlflow_run_name,
        tags=tags,
        params=params,
        metrics=metrics,
        artifacts=artifacts,
        artifact_files=artifact_files,
    )

    raise SystemExit(exit_code)


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
