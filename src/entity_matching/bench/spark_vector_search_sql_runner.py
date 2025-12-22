from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from entity_matching.eval.retrieval import latency_summary_ms
from entity_matching.types import VectorBenchmarkResult


@dataclass(frozen=True)
class SparkVectorSearchSqlBenchmarkConfig:
    """
    Benchmark Mosaic AI Vector Search using the SQL `vector_search(...)` function.

    This path executes fully in Spark SQL (no python UDFs / no executor-side imports),
    which makes it easy to run from Databricks notebooks or via Spark Connect.

    Docs: https://docs.databricks.com/aws/en/sql/language-manual/functions/vector_search
    """

    dataset_name: str

    # Fully qualified index name, e.g. "main.db.my_index"
    index: str
    num_results: int = 10

    # Query columns (table that provides query vectors)
    query_id_col: str = "id"
    query_vector_col: str = "embedding"

    # If you already have a table/view with embeddings:
    queries_table: str | None = None

    # Optional: generate query embeddings from a source table (ai_query), optionally materializing.
    queries_source_table: str | None = None
    source_id_col: str = "id"
    source_text_col: str | None = None
    source_embedding_col: str | None = None
    embedding_model_name: str | None = None

    materialized_queries_table: str | None = None
    materialize_if_missing: bool = True
    materialize_mode: str = "overwrite"  # overwrite | append | errorifexists

    sample_random: bool = True
    sample_seed: int = 42


def _prepare_queries_view(
    *,
    spark: SparkSession,
    cfg: SparkVectorSearchSqlBenchmarkConfig,
    limit_queries: int | None,
) -> tuple[str, float]:
    """
    Returns (temp_view_name, prep_seconds).
    """
    if cfg.queries_table is not None:
        return cfg.queries_table, 0.0

    if cfg.queries_source_table is None:
        raise ValueError(
            "Provide either `queries_table` (precomputed embeddings) or `queries_source_table` "
            "(to generate embeddings)."
        )

    # Reuse existing materialized embeddings if present.
    if cfg.materialized_queries_table is not None and cfg.materialize_if_missing:
        if spark.catalog.tableExists(cfg.materialized_queries_table):
            return cfg.materialized_queries_table, 0.0

    t0 = time.perf_counter()

    base = spark.table(cfg.queries_source_table)
    if cfg.sample_random:
        base = base.orderBy(F.rand(int(cfg.sample_seed)))
    if limit_queries is not None:
        base = base.limit(int(limit_queries))

    if cfg.source_embedding_col is not None:
        emb_col = F.col(cfg.source_embedding_col)
    else:
        if cfg.source_text_col is None or cfg.embedding_model_name is None:
            raise ValueError(
                "To generate embeddings, set `source_text_col` and `embedding_model_name` "
                "(or set `source_embedding_col` if embeddings already exist in the source table)."
            )
        # `ai_query(model, text)` returns the embedding vector (array<float/double>) for common embedding models.
        emb_col = F.expr(f"ai_query('{cfg.embedding_model_name}', {cfg.source_text_col})")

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
        tbl = f"tmp_vs_sql_queries_{n}"
        queries_df.createOrReplaceTempView(tbl)

    prep_s = time.perf_counter() - t0
    return tbl, float(prep_s)


def run_spark_vector_search_sql_benchmark(
    *,
    spark: SparkSession,
    cfg: SparkVectorSearchSqlBenchmarkConfig,
    limit_queries: int | None = None,
) -> VectorBenchmarkResult:
    """
    Benchmark QPS + latency for the SQL `vector_search(...)` function.

    Latency reporting:
    - We record total wall time for the Spark job and derive per-query latency as total/n_queries.
      (The SQL table function does not expose per-query latencies.)
    """
    if cfg.num_results <= 0:
        raise ValueError("num_results must be > 0")

    queries_table, prep_s = _prepare_queries_view(
        spark=spark,
        cfg=cfg,
        limit_queries=limit_queries,
    )

    # Determine how many queries we're benchmarking (cheap compared to vector search itself).
    qdf = spark.table(queries_table).select(F.col(cfg.query_id_col).cast("string").alias("qid"))
    if limit_queries is not None:
        qdf = qdf.limit(int(limit_queries))
    n_queries = int(qdf.count())

    # Execute vector_search using a single Spark SQL statement (LATERAL call per query row).
    # Note: `index` must be a STRING constant per docs.
    sql = f"""
    SELECT
      q.qid as qid,
      s.*
    FROM (
      SELECT
        CAST({cfg.query_id_col} AS STRING) AS qid,
        {cfg.query_vector_col} AS qvec
      FROM {queries_table}
      {f"LIMIT {int(limit_queries)}" if limit_queries is not None else ""}
    ) q,
    LATERAL (
      SELECT * FROM vector_search(
        index => '{cfg.index}',
        query_vector => q.qvec,
        num_results => {int(cfg.num_results)}
      )
    ) s
    """

    t_total0 = time.perf_counter()
    res_df: DataFrame = spark.sql(sql)
    n_rows = int(res_df.count())
    total_s = time.perf_counter() - t_total0

    qps = float(n_queries / total_s) if total_s > 0 else 0.0

    # Approx per-query latency (ms) derived from total time.
    per_q_ms = (total_s / max(1, n_queries)) * 1000.0
    latencies_ms = [float(per_q_ms)] * n_queries

    metrics: dict[str, float] = {}
    metrics["qps"] = float(qps)
    metrics["n_queries"] = float(n_queries)
    metrics["num_results"] = float(cfg.num_results)
    metrics["rows_returned"] = float(n_rows)
    metrics["avg_rows_per_query"] = float(n_rows / max(1, n_queries))
    metrics["query_prep_s"] = float(prep_s)
    metrics.update(latency_summary_ms(latencies_ms))

    return VectorBenchmarkResult(
        dataset_name=cfg.dataset_name,
        index_name=cfg.index,
        top_k=int(cfg.num_results),
        params={
            "runner": "spark_sql_vector_search",
            "index": cfg.index,
            "queries_table": queries_table,
            "queries_source_table": cfg.queries_source_table,
            "materialized_queries_table": cfg.materialized_queries_table,
            "materialize_if_missing": bool(cfg.materialize_if_missing),
            "materialize_mode": cfg.materialize_mode,
            "query_id_col": cfg.query_id_col,
            "query_vector_col": cfg.query_vector_col,
            "source_id_col": cfg.source_id_col,
            "source_text_col": cfg.source_text_col,
            "source_embedding_col": cfg.source_embedding_col,
            "embedding_model_name": cfg.embedding_model_name,
            "sample_random": bool(cfg.sample_random),
            "sample_seed": int(cfg.sample_seed),
        },
        metrics=metrics,
        latencies_ms=latencies_ms,
        artifacts=None,
    )


