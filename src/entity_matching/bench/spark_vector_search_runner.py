from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType, StringType, StructField, StructType

from entity_matching.eval.retrieval import (
    build_ground_truth_map,
    latency_summary_ms,
    recall_at_k,
)
from entity_matching.retrieval.databricks_vector_search import (
    query_vector_search_partition_with_latency,
)
from entity_matching.types import VectorBenchmarkResult


@dataclass(frozen=True)
class SparkVectorSearchBenchmarkConfig:
    """
    Spark-parallel benchmark for Databricks Vector Search.

    You typically point this at Unity Catalog tables:
    - queries_table: rows with (query_id, embedding)
    - labels_table: rows with (query_id, corpus_id, [label])
    """

    workspace_url: str
    service_principal_client_id: str
    service_principal_client_secret: str

    dataset_name: str
    endpoint_name: str
    index_name: str

    # If you already have a table/view with embeddings, set `queries_table` and the runner
    # will use it directly.
    queries_table: str | None = None
    # Optional: if provided, we'll also compute recall@k.
    # If omitted/None, we benchmark QPS/latency only.
    labels_table: str | None = None

    top_k: int = 10
    # Columns in the input tables
    query_id_col: str = "id"
    query_vector_col: str = "embedding"
    corpus_id_col: str = "monid"
    label_col: str | None = "label"
    positive_label: int = 1

    # Optional: override Spark's default partitioning if you want to tune concurrency.
    # On Serverless, you can usually leave this as None to start.
    n_partitions: int | None = None

    # Index response parsing / ID selection
    index_id_col: str = "monid"
    index_columns: list[str] | None = None

    # ---- Optional: generate embeddings from a source table ----
    # Use this when `queries_table` is None, or when the source table doesn't already
    # contain embeddings. The runner will generate embeddings (ai_query) and either:
    # - materialize them to `materialized_queries_table` (recommended), or
    # - create a temp view if `materialized_queries_table` is None.
    queries_source_table: str | None = None
    source_id_col: str = "id"
    source_text_col: str | None = None
    source_embedding_col: str | None = None
    embedding_model_name: str | None = None

    # If set, embeddings will be written to this UC table and reused on future runs.
    materialized_queries_table: str | None = None
    materialize_if_missing: bool = True
    materialize_mode: str = "overwrite"  # overwrite | append | errorifexists

    # Sampling controls when building from `queries_source_table`
    sample_random: bool = True
    sample_seed: int = 42


def _iter_vectors_from_pandas(pdf: pd.DataFrame, *, col: str) -> Iterable[list[float]]:
    # Spark array<float/double> comes through as list/ndarray-ish; normalize to list[float].
    for v in pdf[col].tolist():
        if v is None:
            yield []
        elif hasattr(v, "tolist"):
            yield [float(x) for x in v.tolist()]
        else:
            yield [float(x) for x in v]


def _prepare_queries_table(
    *,
    spark: SparkSession,
    cfg: SparkVectorSearchBenchmarkConfig,
    limit_queries: int | None,
) -> tuple[str, float]:
    """
    Returns (queries_table_name, prep_seconds).

    Prep work is intentionally excluded from QPS timing. We return prep_seconds separately.
    """
    if cfg.queries_table is not None:
        return cfg.queries_table, 0.0

    if cfg.queries_source_table is None:
        raise ValueError(
            "Provide either `queries_table` (precomputed embeddings) or `queries_source_table` "
            "(to generate embeddings)."
        )

    # If materialized table exists and we want to reuse it, do so.
    if cfg.materialized_queries_table is not None and cfg.materialize_if_missing:
        if spark.catalog.tableExists(cfg.materialized_queries_table):
            return cfg.materialized_queries_table, 0.0

    t0 = time.perf_counter()

    base = spark.table(cfg.queries_source_table)
    if cfg.sample_random:
        base = base.orderBy(F.rand(int(cfg.sample_seed)))

    if limit_queries is not None:
        base = base.limit(int(limit_queries))

    # Determine embedding expression.
    if cfg.source_embedding_col is not None:
        emb_col = F.col(cfg.source_embedding_col)
    else:
        if cfg.source_text_col is None or cfg.embedding_model_name is None:
            raise ValueError(
                "To generate embeddings, set `source_text_col` and `embedding_model_name` "
                "(or set `source_embedding_col` if embeddings already exist in the source table)."
            )
        emb_col = F.expr(
            f"ai_query('{cfg.embedding_model_name}', {cfg.source_text_col})"
        )

    queries_df = base.select(
        F.col(cfg.source_id_col).cast("string").alias(cfg.query_id_col),
        emb_col.alias(cfg.query_vector_col),
    )

    if cfg.materialized_queries_table is not None:
        (
            queries_df.write.mode(cfg.materialize_mode)
            .format("delta")
            .option("overwriteSchema", "true")
            .saveAsTable(cfg.materialized_queries_table)
        )
        tbl = cfg.materialized_queries_table
    else:
        n = int(limit_queries) if limit_queries is not None else "all"
        tbl = f"tmp_vs_queries_{n}"
        queries_df.createOrReplaceTempView(tbl)

    prep_s = time.perf_counter() - t0
    return tbl, float(prep_s)


def run_spark_vector_search_benchmark(
    *,
    spark: SparkSession,
    cfg: SparkVectorSearchBenchmarkConfig,
    # Optional: pass-through kwargs to similarity_search (e.g., filters)
    vector_search_kwargs: dict[str, Any] | None = None,
    # Optional: limit #queries for debugging
    limit_queries: int | None = None,
) -> VectorBenchmarkResult:
    """
    Run a distributed load test against Databricks Vector Search using Spark partitions.

    Metrics:
    - qps: total_queries / driver_wall_time_seconds
    - recall_at_k: (optional) 1-hit recall@k using provided labels table
    - latency percentiles: per-query latency measured inside executors
    """

    vector_search_kwargs = vector_search_kwargs or {}

    if (
        not cfg.workspace_url
        or not cfg.service_principal_client_id
        or not cfg.service_principal_client_secret
    ):
        raise ValueError(
            "SparkVectorSearchBenchmarkConfig requires service principal auth parameters: "
            "workspace_url, service_principal_client_id, service_principal_client_secret"
        )

    if cfg.top_k <= 0:
        raise ValueError("top_k must be > 0")

    queries_table, prep_s = _prepare_queries_table(
        spark=spark,
        cfg=cfg,
        limit_queries=limit_queries,
    )

    queries: DataFrame = spark.table(queries_table).select(
        F.col(cfg.query_id_col).cast("string").alias("qid"),
        F.col(cfg.query_vector_col).alias("qvec"),
    )
    # Note: if we materialized from source we may have already limited; applying
    # limit again is harmless and can be useful if `queries_table` is large.
    if limit_queries is not None:
        queries = queries.limit(int(limit_queries))

    if cfg.n_partitions is not None:
        queries = queries.repartition(int(cfg.n_partitions))

    # mapInPandas: execute vector search calls inside executors, one client per partition.
    out_schema = StructType(
        [
            StructField("qid", StringType(), nullable=False),
            StructField("latency_ms", DoubleType(), nullable=False),
            StructField(
                "retrieved_ids",
                ArrayType(StringType(), containsNull=False),
                nullable=False,
            ),
            StructField("error", StringType(), nullable=True),
        ]
    )

    def _query_partition(it: Iterable[pd.DataFrame]) -> Iterable[pd.DataFrame]:
        # Important: mapInPandas may feed multiple Arrow batches per Spark partition.
        # Initializing the Vector Search client per *batch* is expensive, so we create it once
        # per partition and reuse it across batches.
        #
        # This is also why `mapInPandas` is a good fit here vs a scalar pandas UDF: we want
        # partition-scoped setup + multi-column output per input row.
        try:
            from databricks.vector_search.client import VectorSearchClient  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "Databricks Vector Search client not available in this environment. "
                "Run this on a Databricks cluster with Vector Search, or install `databricks-vectorsearch`."
            ) from e

        workspace_url = (cfg.workspace_url or "").rstrip("/")
        sp_id = (cfg.service_principal_client_id or "").strip()
        sp_secret = (cfg.service_principal_client_secret or "").strip()
        vsc = VectorSearchClient(
            workspace_url=workspace_url,
            service_principal_client_id=sp_id,
            service_principal_client_secret=sp_secret,
        )
        index = vsc.get_index(
            endpoint_name=cfg.endpoint_name, index_name=cfg.index_name
        )

        for pdf in it:
            qids = pdf["qid"].astype(str).tolist()
            vecs = list(_iter_vectors_from_pandas(pdf, col="qvec"))

            lat_ms, got_raw, errs = query_vector_search_partition_with_latency(
                workspace_url=cfg.workspace_url,
                service_principal_client_id=cfg.service_principal_client_id,
                service_principal_client_secret=cfg.service_principal_client_secret,
                endpoint_name=cfg.endpoint_name,
                index_name=cfg.index_name,
                id_col=cfg.index_id_col,
                query_vectors=vecs,
                top_k=int(cfg.top_k),
                columns=cfg.index_columns,
                extra_kwargs=vector_search_kwargs,
                index=index,
            )
            got = [[str(x) for x in ids] for ids in got_raw]

            yield pd.DataFrame(
                {
                    "qid": qids,
                    "latency_ms": lat_ms,
                    "retrieved_ids": got,
                    "error": errs,
                }
            )

    # Time the end-to-end action from the driver for QPS.
    t_total0 = time.perf_counter()
    results_df = queries.mapInPandas(_query_partition, schema=out_schema)

    # On Serverless, DataFrame.persist/cache can route through unsupported SQL paths
    # (e.g., "PERSIST TABLE"). To avoid double-executing the Vector Search calls, we
    # intentionally drive the benchmark with a *single* Spark action: collect once.
    pdf = results_df.select("qid", "latency_ms", "retrieved_ids", "error").toPandas()
    total_s = time.perf_counter() - t_total0
    n = int(len(pdf))

    retrieved: dict[Any, list[Any]] = {
        qid: ids
        for qid, ids in zip(
            pdf["qid"].tolist(), pdf["retrieved_ids"].tolist(), strict=False
        )
    }

    latencies_ms = [float(x) for x in pdf["latency_ms"].tolist()]
    qps = float(n / total_s) if total_s > 0 else 0.0

    metrics: dict[str, float] = {}
    metrics["qps"] = qps
    metrics["n_queries"] = float(n)
    metrics["top_k"] = float(cfg.top_k)
    metrics.update(latency_summary_ms(latencies_ms))
    metrics["query_prep_s"] = float(prep_s)

    # Error rate can be useful when benchmarking.
    n_err = int((pdf["error"].notna() & (pdf["error"] != "")).sum())
    metrics["error_rate"] = float(n_err / n) if n else 0.0

    if cfg.labels_table is not None:
        # Labels -> ground truth mapping (filtered down to evaluated qids).
        labels = (
            spark.table(cfg.labels_table)
            .select(
                F.col(cfg.query_id_col).cast("string").alias("qid"),
                F.col(cfg.corpus_id_col).cast("string").alias("cid"),
                *(
                    [F.col(cfg.label_col).alias("label")]
                    if cfg.label_col is not None
                    else []
                ),
            )
            # IMPORTANT: do NOT join against `results_df` here; that would trigger
            # a second evaluation of the Vector Search stage. Joining against the input
            # query ids is enough to restrict labels to the evaluated set.
            .join(queries.select("qid").distinct(), on="qid", how="inner")
        ).toPandas()

        labels_pd = labels.rename(
            columns={"qid": cfg.query_id_col, "cid": cfg.corpus_id_col}
        )

        gt = build_ground_truth_map(
            labels_pd,
            query_id_col=cfg.query_id_col,
            corpus_id_col=cfg.corpus_id_col,
            label_col=cfg.label_col,
            positive_label=cfg.positive_label,
        )

        metrics["recall_at_k"] = recall_at_k(retrieved=retrieved, ground_truth=gt)

    def _redact(p: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in p.items():
            kl = str(k).lower()
            if any(s in kl for s in ("secret", "token", "password", "pat")):
                out[k] = "***REDACTED***"
            else:
                out[k] = v
        return out

    return VectorBenchmarkResult(
        dataset_name=cfg.dataset_name,
        index_name=f"{cfg.endpoint_name}/{cfg.index_name}",
        top_k=int(cfg.top_k),
        params={
            "runner": "spark_vector_search",
            "queries_table": queries_table,
            "labels_table": cfg.labels_table,
            "n_partitions": cfg.n_partitions,
            "query_id_col": cfg.query_id_col,
            "query_vector_col": cfg.query_vector_col,
            "corpus_id_col": cfg.corpus_id_col,
            "label_col": cfg.label_col,
            "positive_label": int(cfg.positive_label),
            "index_id_col": cfg.index_id_col,
            "index_columns": cfg.index_columns,
            "workspace_url": cfg.workspace_url,
            "service_principal_client_id": cfg.service_principal_client_id,
            "queries_source_table": cfg.queries_source_table,
            "source_id_col": cfg.source_id_col,
            "source_text_col": cfg.source_text_col,
            "source_embedding_col": cfg.source_embedding_col,
            "embedding_model_name": cfg.embedding_model_name,
            "materialized_queries_table": cfg.materialized_queries_table,
            "materialize_if_missing": bool(cfg.materialize_if_missing),
            "materialize_mode": cfg.materialize_mode,
            "sample_random": bool(cfg.sample_random),
            "sample_seed": int(cfg.sample_seed),
            **_redact(vector_search_kwargs or {}),
        },
        metrics=metrics,
        latencies_ms=latencies_ms,
        artifacts={
            "errors_sample": pdf.loc[
                pdf["error"].notna() & (pdf["error"] != ""), ["qid", "error"]
            ]
            .head(50)
            .to_dict(orient="records")
        },
    )
