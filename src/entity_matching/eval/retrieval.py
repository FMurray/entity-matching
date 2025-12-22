from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


def build_ground_truth_map(
    labels: pd.DataFrame,
    *,
    query_id_col: str,
    corpus_id_col: str,
    label_col: str | None = "label",
    positive_label: int = 1,
) -> dict[Any, set[Any]]:
    """
    Build mapping: query_id -> {relevant_corpus_ids}

    Supports:
    - binary label tables (with `label_col`) where positive_label marks relevance
    - mapping tables without label column (assumed all relevant)
    """

    if label_col is not None and label_col in labels.columns:
        df = labels[labels[label_col].astype(int) == int(positive_label)]
    else:
        df = labels

    gt: dict[Any, set[Any]] = defaultdict(set)
    for q, c in zip(df[query_id_col].tolist(), df[corpus_id_col].tolist(), strict=False):
        gt[q].add(c)
    return dict(gt)


def recall_at_k(
    *,
    retrieved: dict[Any, list[Any]],
    ground_truth: dict[Any, set[Any]],
) -> float:
    """
    Compute recall@k for 1+ relevant items per query:
      hits / eligible_queries
    where a hit means at least one relevant item appears in the retrieved list.
    """

    eligible = 0
    hits = 0
    for qid, rel in ground_truth.items():
        if not rel:
            continue
        eligible += 1
        got = retrieved.get(qid, [])
        if any(x in rel for x in got):
            hits += 1
    return float(hits / eligible) if eligible else 0.0


def latency_summary_ms(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {}
    x = np.asarray(latencies_ms, dtype=float)
    return {
        "latency_ms_mean": float(np.mean(x)),
        "latency_ms_p50": float(np.percentile(x, 50)),
        "latency_ms_p90": float(np.percentile(x, 90)),
        "latency_ms_p95": float(np.percentile(x, 95)),
        "latency_ms_p99": float(np.percentile(x, 99)),
    }


