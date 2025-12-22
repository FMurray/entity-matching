from __future__ import annotations

import argparse
import base64
import logging
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import importlib.util
import json
from pathlib import Path
from typing import Any

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from entity_matching.bench.databricks_secrets import get_secret
from entity_matching.bench.mlflow_utils import log_run, parse_kv_tags


def _shell_join(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _configure_logging(*, loglevel: str) -> None:
    level = getattr(logging, str(loglevel).upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def _locustfile_path() -> Path:
    """
    Locust expects a file path.

    IMPORTANT: Do NOT import the locustfile module here. Importing Locust triggers gevent
    monkey-patching, and in Databricks environments that can happen "too late" and lead to
    confusing stalls/warnings before the subprocess even starts.
    """
    # Fast path: locustfile lives next to this runner module in the same package.
    p = Path(__file__).with_name("locust_vector_search_locustfile.py").resolve()
    if p.exists():
        return p

    # Fallback: resolve via importlib without executing the module.
    spec = importlib.util.find_spec(
        "entity_matching.bench.locust_vector_search_locustfile"
    )
    if spec is None or not spec.origin:
        raise SystemExit(
            "Could not locate locustfile module 'entity_matching.bench.locust_vector_search_locustfile'.\n"
            "Ensure the entity_matching package is installed in the environment."
        )
    p2 = Path(spec.origin).resolve()
    if not p2.exists():
        raise FileNotFoundError(f"Locustfile not found at {p2}")
    return p2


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
        default=None,
        help=(
            "Optional: run Locust in multi-process mode with this many worker processes "
            "(e.g. 4, or -1 to auto-detect cores). If omitted, Locust runs single-process."
        ),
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

    # Optional: build Locust payload inputs from a UC queries table (recommended for correctness).
    ap.add_argument(
        "--queries-table",
        default=None,
        help=(
            "UC table/view containing query embeddings (array<float/double>), used to generate "
            "Locust input JSON files. If set, this overrides --payload-* and --input-json."
        ),
    )
    ap.add_argument(
        "--queries-vector-col",
        default="embedding",
        help="Column name in --queries-table that contains the embedding vector (default: embedding).",
    )
    ap.add_argument(
        "--limit-queries",
        type=int,
        default=5000,
        help="Max number of query vectors to pull from --queries-table (default: 5000).",
    )
    ap.add_argument(
        "--inputs-per-file",
        type=int,
        default=200,
        help="How many query payloads to write per JSON file when generating inputs (default: 200).",
    )
    ap.add_argument(
        "--num-results",
        type=int,
        default=10,
        help="num_results to include in generated payloads (default: 10).",
    )
    ap.add_argument(
        "--columns",
        default=None,
        help="Optional comma-separated list of columns to request in Vector Search responses.",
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
    logger = logging.getLogger("entity_matching.bench.locust_runner")
    try:
        logger.info("Starting Locust subprocess")
        logger.info("Locust cmd: %s", _shell_join(cmd))

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,  # line-buffered
        )
        logger.info("Locust pid=%s", proc.pid)

        stop_event = threading.Event()

        def _heartbeat() -> None:
            start = time.time()
            while not stop_event.is_set() and proc.poll() is None:
                elapsed_s = int(time.time() - start)
                logger.info(
                    "Locust still running (elapsed=%ss, pid=%s)", elapsed_s, proc.pid
                )
                # Keep this relatively infrequent to avoid log spam in Jobs UI.
                stop_event.wait(30.0)

        hb_thread = threading.Thread(
            target=_heartbeat, name="locust-heartbeat", daemon=True
        )
        hb_thread.start()

        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                if line:
                    logger.info("locust: %s", line)
        rc = proc.wait()
        stop_event.set()
        logger.info("Locust exited rc=%s", rc)
        return int(rc)
    except FileNotFoundError as e:
        msg = (
            "Locust is not installed or not on PATH.\n"
            "Install optional deps with:\n"
            "  pip install -e '.[bench]'\n"
            "Or:\n"
            "  pip install locust\n"
        )
        raise SystemExit(msg) from e


def _coerce_vector(v: Any) -> list[float]:
    """
    Coerce Spark vector-ish values to a plain list[float] suitable for JSON.
    """
    if v is None:
        return []
    # numpy / pandas / spark vector types often expose .tolist()
    if hasattr(v, "tolist"):
        return [float(x) for x in v.tolist()]
    # pyspark.ml.linalg.DenseVector exposes .toArray()
    if hasattr(v, "toArray"):
        return [float(x) for x in v.toArray().tolist()]
    return [float(x) for x in v]


def _infer_columns_from_table(
    *, spark: SparkSession, table: str, exclude_cols: list[str] | None = None
) -> list[str]:
    """
    Infer a concrete, explicit `columns` list for Vector Search queries from a Spark table schema.

    Vector Search query APIs can require `columns` to be explicitly provided; using ["*"] is not
    always supported. We therefore prefer an explicit list of column names.
    """
    exclude = {c for c in (exclude_cols or []) if c}
    try:
        df = spark.table(table)
    except Exception:
        return []
    cols = [c for c in list(df.columns) if c and c not in exclude]
    return cols


def _build_locust_inputs_from_queries_table(
    *,
    spark: SparkSession,
    queries_table: str,
    vector_col: str,
    limit_queries: int,
    inputs_per_file: int,
    num_results: int,
    columns: list[str] | None,
    logger: logging.Logger,
) -> tuple[Path, list[Path], int]:
    """
    Create input JSON files for Locust from a UC queries table.

    Returns: (default_input_file, batch_files, total_queries_written)
    """
    inputs_per_file = max(1, int(inputs_per_file))
    limit_queries = max(1, int(limit_queries))

    input_folder = Path(
        tempfile.mkdtemp(prefix="entity_matching_vs_inputs_", dir="/tmp")
    ).resolve()
    input_folder.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Generating Locust input JSONs from queries_table=%s into %s",
        queries_table,
        input_folder,
    )

    # Vector Search query APIs require `columns` and may not accept ["*"]. If the caller didn't
    # pass `--columns`, infer an explicit list from the table schema (excluding the vector col).
    if columns is None:
        inferred = _infer_columns_from_table(
            spark=spark, table=queries_table, exclude_cols=[vector_col]
        )
        if inferred:
            columns = inferred
            logger.info(
                "Inferred Vector Search response columns from %s: %s",
                queries_table,
                ",".join(columns),
            )
        else:
            # Last-resort fallback: request a common id column rather than ["*"].
            columns = ["id"]
            logger.warning(
                "Could not infer columns from %s; falling back to columns=%s. "
                "Consider passing --columns explicitly.",
                queries_table,
                ",".join(columns),
            )

    df = (
        spark.table(queries_table)
        .select(F.col(vector_col).alias("vec"))
        .limit(int(limit_queries))
    )

    batch_files: list[Path] = []
    total = 0
    file_count = 0
    default_queries: list[dict[str, Any]] = []

    batch: list[dict[str, Any]] = []
    for row in df.toLocalIterator():
        vec = _coerce_vector(row["vec"])
        q: dict[str, Any] = {"query_vector": vec, "num_results": int(num_results)}
        # Always include columns (Vector Search requires this in some workspaces).
        q["columns"] = list(columns) if columns is not None else ["id"]
        batch.append(q)
        if len(default_queries) < inputs_per_file:
            default_queries.append(q)
        total += 1

        if len(batch) >= inputs_per_file:
            p = input_folder / f"vector_search_input_batch_{file_count}.json"
            p.write_text(json.dumps(batch), encoding="utf-8")
            batch_files.append(p)
            logger.info("Created %s with %s queries", p, len(batch))
            batch = []
            file_count += 1

    if batch:
        p = input_folder / f"vector_search_input_batch_{file_count}.json"
        p.write_text(json.dumps(batch), encoding="utf-8")
        batch_files.append(p)
        logger.info("Created %s with %s queries", p, len(batch))
        file_count += 1

    default_file = input_folder / "vector_search_input.json"
    default_file.write_text(json.dumps(default_queries), encoding="utf-8")
    logger.info(
        "Created %s with %s queries (default)", default_file, len(default_queries)
    )
    logger.info("Total: created %s batch files with %s queries", file_count, total)

    return default_file, batch_files, total


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    # Databricks bundle/job YAML cannot conditionally omit CLI flags; it often passes empty
    # strings for "optional" values. Normalize these to "unset" to preserve defaults.
    if args.processes is not None and str(args.processes).strip() == "":
        args.processes = None
    if args.processes is not None and str(args.processes).strip() in ("0", "__unset__"):
        args.processes = None
    if args.queries_table is not None and str(args.queries_table).strip() == "":
        args.queries_table = None
    if (
        args.queries_table is not None
        and str(args.queries_table).strip() == "__unset__"
    ):
        args.queries_table = None
    if args.columns is not None and str(args.columns).strip() == "":
        args.columns = None
    if args.columns is not None and str(args.columns).strip() == "__unset__":
        args.columns = None

    _configure_logging(loglevel=str(args.loglevel))
    logger = logging.getLogger("entity_matching.bench.locust_runner")
    logger.info("Starting entity-matching-locust-vs")
    logger.info(
        "Args: host=%s users=%s spawn_rate=%s run_time=%s processes=%s csv_prefix=%s loglevel=%s",
        args.host,
        args.users,
        args.spawn_rate,
        args.run_time,
        args.processes,
        args.csv_prefix,
        args.loglevel,
    )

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

    if args.queries_table:
        # Build a valid payload set from embeddings in the UC queries table.
        spark = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()
        cols = None
        if args.columns:
            cols = [c.strip() for c in str(args.columns).split(",") if c.strip()]
            if not cols:
                cols = None
            if cols is not None and any(c == "*" for c in cols):
                raise SystemExit(
                    "--columns cannot include '*' for this runner. "
                    "Omit --columns to infer from the Spark table schema, "
                    "or pass an explicit comma-separated list."
                )
        default_file, _, total = _build_locust_inputs_from_queries_table(
            spark=spark,
            queries_table=str(args.queries_table),
            vector_col=str(args.queries_vector_col),
            limit_queries=int(args.limit_queries),
            inputs_per_file=int(args.inputs_per_file),
            num_results=int(args.num_results),
            columns=cols,
            logger=logger,
        )
        # Override any payload env vars; the locustfile will read the generated file.
        os.environ.pop("VECTOR_SEARCH_PAYLOAD_JSON", None)
        os.environ["VECTOR_SEARCH_INPUT_JSON"] = str(default_file)
        logger.info(
            "Using generated VECTOR_SEARCH_INPUT_JSON=%s (from %s queries)",
            default_file,
            total,
        )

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

    # Helpful high-level context in job logs (avoid secrets).
    logger.info(
        "Env: endpoint=%s index=%s query_path_override=%s timeout_s=%s auth=%s",
        os.environ.get("VECTOR_SEARCH_ENDPOINT_NAME"),
        os.environ.get("VECTOR_SEARCH_INDEX_NAME"),
        os.environ.get("VECTOR_SEARCH_QUERY_PATH"),
        os.environ.get("VECTOR_SEARCH_TIMEOUT_S"),
        "token" if os.environ.get("DATABRICKS_TOKEN") else "oauth",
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
        "--loglevel",
        str(args.loglevel),
    ]
    if args.processes is not None:
        cmd.extend(["--processes", str(args.processes)])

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

    logger.info("Launching locust...")
    exit_code = _run_locust_subprocess(cmd=cmd)
    logger.info(
        "Locust finished with exit_code=%s; beginning MLflow + artifact parsing",
        exit_code,
    )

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
        "processes": str(args.processes) if args.processes is not None else None,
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
