from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from pyspark.sql import SparkSession

from entity_matching.bench.databricks_secrets import get_secret
from entity_matching.bench.mlflow_utils import log_run, parse_kv_tags
from entity_matching.bench.spark_vector_search_runner import (
    SparkVectorSearchBenchmarkConfig,
    run_spark_vector_search_benchmark,
)


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v


def _parse_json_arg(s: str | None) -> dict[str, Any] | None:
    if not s:
        return None
    obj = json.loads(s)
    if obj is None:
        return None
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object for --vector-search-kwargs")
    return obj


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="entity-matching-spark-vs",
        description="Run Spark-parallel benchmark against Databricks Vector Search and log to MLflow.",
    )

    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--endpoint-name", required=True)
    ap.add_argument("--index-name", required=True)

    ap.add_argument(
        "--workspace-url",
        default=_env("DATABRICKS_WORKSPACE_URL"),
        help="Workspace URL. Defaults to env DATABRICKS_WORKSPACE_URL.",
    )
    ap.add_argument(
        "--sp-client-id",
        default=_env("DATABRICKS_SP_CLIENT_ID"),
        help="Service principal client id. Defaults to env DATABRICKS_SP_CLIENT_ID.",
    )
    ap.add_argument(
        "--sp-client-secret",
        default=_env("DATABRICKS_SP_CLIENT_SECRET"),
        help="Service principal client secret. Defaults to env DATABRICKS_SP_CLIENT_SECRET.",
    )
    ap.add_argument(
        "--secret-scope",
        default=_env("DATABRICKS_SECRET_SCOPE"),
        help="Databricks secret scope to read SP creds from (optional).",
    )
    ap.add_argument(
        "--sp-client-id-key",
        default=_env("DATABRICKS_SP_CLIENT_ID_KEY"),
        help="Secret key name for SP client id (used with --secret-scope).",
    )
    ap.add_argument(
        "--sp-client-secret-key",
        default=_env("DATABRICKS_SP_CLIENT_SECRET_KEY"),
        help="Secret key name for SP client secret (used with --secret-scope).",
    )

    # Query inputs
    ap.add_argument(
        "--queries-table",
        default=None,
        help="UC table/view with query embeddings. If not set, use --queries-source-table.",
    )
    ap.add_argument(
        "--labels-table",
        default=None,
        help="Optional UC labels table; enables recall@k.",
    )
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--n-partitions", type=int, default=None)
    ap.add_argument("--limit-queries", type=int, default=None)

    # Optional embedding generation from source table
    ap.add_argument("--queries-source-table", default=None)
    ap.add_argument("--source-id-col", default="id")
    ap.add_argument("--source-text-col", default=None)
    ap.add_argument("--source-embedding-col", default=None)
    ap.add_argument("--embedding-model-name", default=None)
    ap.add_argument("--materialized-queries-table", default=None)
    ap.add_argument("--materialize-if-missing", action="store_true", default=False)
    ap.add_argument("--materialize-mode", default="overwrite")
    ap.add_argument("--sample-random", action="store_true", default=False)
    ap.add_argument("--sample-seed", type=int, default=42)

    ap.add_argument(
        "--vector-search-kwargs",
        default=None,
        help="JSON object passed through to Vector Search calls (e.g., filters).",
    )

    # MLflow
    ap.add_argument("--mlflow-experiment", default=_env("MLFLOW_EXPERIMENT_NAME"))
    ap.add_argument("--mlflow-run-name", default=None)
    ap.add_argument(
        "--mlflow-tag", action="append", default=[], help="Repeatable KEY=VALUE."
    )
    ap.add_argument("--compute-type", default=_env("BENCH_COMPUTE_TYPE"))

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    # Bundle/job YAML can't conditionally omit flags, so we allow "0" as a sentinel for
    # optional numeric args.
    if args.n_partitions is not None and int(args.n_partitions) <= 0:
        args.n_partitions = None
    if args.limit_queries is not None and int(args.limit_queries) <= 0:
        args.limit_queries = None
    # Optional string args: allow a sentinel for "unset".
    if args.labels_table is not None and str(args.labels_table).strip() in (
        "",
        "__unset__",
    ):
        args.labels_table = None
    if args.queries_table is not None and str(args.queries_table).strip() in (
        "",
        "__unset__",
    ):
        args.queries_table = None
    if (
        args.vector_search_kwargs is not None
        and str(args.vector_search_kwargs).strip() == "__unset__"
    ):
        args.vector_search_kwargs = None

    # Spark is provided on clusters; locally this is useful with databricks-connect.
    spark = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()

    sp_client_id = str(args.sp_client_id or "")
    sp_client_secret = str(args.sp_client_secret or "")
    if args.secret_scope and (args.sp_client_id_key or args.sp_client_secret_key):
        scope = str(args.secret_scope)
        if not sp_client_id and args.sp_client_id_key:
            sp_client_id = get_secret(
                scope=scope, key=str(args.sp_client_id_key), spark=spark
            )
        if not sp_client_secret and args.sp_client_secret_key:
            sp_client_secret = get_secret(
                scope=scope, key=str(args.sp_client_secret_key), spark=spark
            )

    # Normalize: some callers (notably bundle ${workspace.host}) may include a trailing slash.
    # Some OAuth clients are sensitive to this (e.g., creating `//oidc/v1/token` and triggering
    # redirects that can drop auth headers).
    workspace_url = str(args.workspace_url or "").rstrip("/")

    print(f"sp_client_id: {sp_client_id}")
    print(f"sp_client_secret: {sp_client_secret}")
    print(f"workspace_url: {workspace_url}")

    cfg = SparkVectorSearchBenchmarkConfig(
        workspace_url=workspace_url,
        service_principal_client_id=sp_client_id,
        service_principal_client_secret=sp_client_secret,
        dataset_name=str(args.dataset_name),
        endpoint_name=str(args.endpoint_name),
        index_name=str(args.index_name),
        queries_table=(args.queries_table or None),
        labels_table=(args.labels_table or None),
        top_k=int(args.top_k),
        n_partitions=args.n_partitions,
        queries_source_table=(args.queries_source_table or None),
        source_id_col=str(args.source_id_col),
        source_text_col=(args.source_text_col or None),
        source_embedding_col=(args.source_embedding_col or None),
        embedding_model_name=(args.embedding_model_name or None),
        materialized_queries_table=(args.materialized_queries_table or None),
        materialize_if_missing=bool(args.materialize_if_missing),
        materialize_mode=str(args.materialize_mode),
        sample_random=bool(args.sample_random),
        sample_seed=int(args.sample_seed),
    )

    vs_kwargs = _parse_json_arg(args.vector_search_kwargs)

    result = run_spark_vector_search_benchmark(
        spark=spark,
        cfg=cfg,
        vector_search_kwargs=vs_kwargs,
        limit_queries=args.limit_queries,
    )

    tags = parse_kv_tags(list(args.mlflow_tag or []))
    if args.compute_type:
        tags.setdefault("compute_type", str(args.compute_type))
    tags.setdefault("benchmark", "spark_vector_search")

    log_run(
        experiment_name=args.mlflow_experiment,
        run_name=args.mlflow_run_name,
        tags=tags,
        params=result.params,
        metrics=result.metrics,
        artifacts=result.artifacts,
    )

    # Print a compact JSON summary for Jobs UI.
    out = {
        "dataset_name": result.dataset_name,
        "index_name": result.index_name,
        "top_k": result.top_k,
        "metrics": result.metrics,
    }
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
