from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

DatasetSplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class DatasetSplit:
    """
    A minimal representation for matching benchmarks.

    - `left`/`right`: tables of entities (must include key columns)
    - `labels`: optional ground truth pairs with `label` in {0,1}
    """

    left: pd.DataFrame
    right: pd.DataFrame
    labels: pd.DataFrame | None = None


@dataclass(frozen=True)
class PairScores:
    """
    Canonical pairwise score output.

    Must include:
    - left_id, right_id: identifiers (strings/ints)
    - score: float in [0,1] (recommended, not enforced)
    """

    pairs: pd.DataFrame


@dataclass(frozen=True)
class BenchmarkResult:
    dataset_name: str
    method_name: str
    split: DatasetSplitName
    params: dict[str, Any]
    timings_s: dict[str, float]
    metrics: dict[str, float]
    n_candidates: int
    artifacts: dict[str, Any] | None = None


@dataclass(frozen=True)
class VectorBenchmarkResult:
    """
    Result for vector retrieval benchmarks (latency + recall).

    Notes:
    - `latencies_ms` is per-query latency (approximate if queries are executed in batches).
    - `metrics` typically includes recall@k and latency percentiles.
    """

    dataset_name: str
    index_name: str
    top_k: int
    params: dict[str, Any]
    metrics: dict[str, float]
    latencies_ms: list[float] | None = None
    artifacts: dict[str, Any] | None = None


