from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from entity_matching.eval.retrieval import (
    build_ground_truth_map,
    latency_summary_ms,
    recall_at_k,
)
from entity_matching.retrieval.base import VectorRetriever
from entity_matching.types import VectorBenchmarkResult


def _as_2d_float32(x: Any) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


@dataclass(frozen=True)
class VectorBenchmarkConfig:
    dataset_name: str
    index_name: str
    top_k: int = 10
    batch_size: int = 64
    # columns in the input tables
    query_id_col: str = "id"
    query_vector_col: str = "embedding"
    corpus_id_col: str = "id"
    label_col: str | None = "label"
    positive_label: int = 1


def run_vector_benchmark(
    *,
    cfg: VectorBenchmarkConfig,
    retriever: VectorRetriever,
    queries: pd.DataFrame,
    labels: pd.DataFrame,
    # optional: pass-through kwargs to retriever.query(...)
    retriever_kwargs: dict[str, Any] | None = None,
) -> VectorBenchmarkResult:
    """
    Benchmark a vector index on latency + recall@k.

    Inputs:
    - queries: must include cfg.query_id_col and cfg.query_vector_col (vector per row)
    - labels: must include cfg.query_id_col and cfg.corpus_id_col, and optionally cfg.label_col

    Output:
    - VectorBenchmarkResult.metrics includes recall@k, QPS, and latency percentiles.
    """

    retriever_kwargs = retriever_kwargs or {}

    if cfg.query_id_col not in queries.columns:
        raise ValueError(f"queries missing query_id_col={cfg.query_id_col}")
    if cfg.query_vector_col not in queries.columns:
        raise ValueError(f"queries missing query_vector_col={cfg.query_vector_col}")
    if cfg.query_id_col not in labels.columns or cfg.corpus_id_col not in labels.columns:
        raise ValueError(
            f"labels must include {cfg.query_id_col} and {cfg.corpus_id_col} "
            f"(got columns={list(labels.columns)})"
        )

    gt = build_ground_truth_map(
        labels,
        query_id_col=cfg.query_id_col,
        corpus_id_col=cfg.corpus_id_col,
        label_col=cfg.label_col,
        positive_label=cfg.positive_label,
    )

    qids = queries[cfg.query_id_col].tolist()
    qvecs = _as_2d_float32(np.stack(queries[cfg.query_vector_col].to_list()))

    if len(qids) != len(qvecs):
        raise ValueError("queries ids and vectors length mismatch")

    batch_size = int(cfg.batch_size)
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    latencies_ms: list[float] = []
    retrieved: dict[Any, list[Any]] = {}

    t_total0 = time.perf_counter()
    for start in range(0, len(qids), batch_size):
        end = min(start + batch_size, len(qids))
        batch_ids = qids[start:end]
        batch_vecs = qvecs[start:end]

        t0 = time.perf_counter()
        results = retriever.query(
            query_vectors=batch_vecs,
            top_k=int(cfg.top_k),
            **retriever_kwargs,
        )
        dt = time.perf_counter() - t0

        # Approximate per-query latency: batch_time / batch_size
        per_q_ms = (dt / max(1, len(batch_ids))) * 1000.0
        latencies_ms.extend([per_q_ms] * len(batch_ids))

        if len(results) != len(batch_ids):
            raise ValueError(
                f"retriever returned {len(results)} results for {len(batch_ids)} queries"
            )

        for qid, neigh in zip(batch_ids, results, strict=False):
            retrieved[qid] = [nid for (nid, _score) in neigh]

    total_s = time.perf_counter() - t_total0
    qps = float(len(qids) / total_s) if total_s > 0 else 0.0

    metrics: dict[str, float] = {}
    metrics["recall_at_k"] = recall_at_k(retrieved=retrieved, ground_truth=gt)
    metrics["qps"] = qps
    metrics["n_queries"] = float(len(qids))
    metrics["top_k"] = float(cfg.top_k)
    metrics.update(latency_summary_ms(latencies_ms))

    return VectorBenchmarkResult(
        dataset_name=cfg.dataset_name,
        index_name=cfg.index_name,
        top_k=int(cfg.top_k),
        params={
            "retriever": retriever.name,
            "batch_size": int(cfg.batch_size),
            "query_id_col": cfg.query_id_col,
            "query_vector_col": cfg.query_vector_col,
            "corpus_id_col": cfg.corpus_id_col,
            "label_col": cfg.label_col,
            "positive_label": int(cfg.positive_label),
            **retriever_kwargs,
        },
        metrics=metrics,
        latencies_ms=latencies_ms,
        artifacts={
            # keep this small: ids only, not vectors
            "retrieved_ids": retrieved,
        },
    )


