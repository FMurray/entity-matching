from __future__ import annotations

import time
from dataclasses import asdict, is_dataclass
from typing import Any, Callable

import pandas as pd

from entity_matching.eval.metrics import classification_metrics_at_threshold
from entity_matching.types import BenchmarkResult


def run_benchmark(
    *,
    dataset_name: str,
    method_name: str,
    left: pd.DataFrame,
    right: pd.DataFrame,
    labels: pd.DataFrame | None,
    left_id_col: str,
    right_id_col: str,
    blocker: Callable[..., pd.DataFrame],
    scorer: Any,
    left_text_col: str,
    right_text_col: str | None = None,
    threshold: float = 0.5,
    params: dict[str, Any] | None = None,
    split: str = "test",
) -> BenchmarkResult:
    """
    Minimal end-to-end runner: block -> score -> evaluate (if labels exist).
    """

    params = params or {}
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    candidates = blocker(left, right, left_id_col=left_id_col, right_id_col=right_id_col)
    timings["blocking"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    scored = scorer.score_candidates(
        left,
        right,
        candidates,
        left_id_col=left_id_col,
        right_id_col=right_id_col,
        left_text_col=left_text_col,
        right_text_col=right_text_col,
    )
    timings["scoring"] = time.perf_counter() - t1

    metrics: dict[str, float] = {}
    if labels is not None:
        m = classification_metrics_at_threshold(
            scored,
            labels,
            left_id_col=left_id_col,
            right_id_col=right_id_col,
            threshold=threshold,
        )
        metrics = {k: float(v) for k, v in m.items() if isinstance(v, (int, float))}

    def _serialize_params(p: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in p.items():
            if is_dataclass(v):
                out[k] = asdict(v)
            else:
                out[k] = v
        return out

    return BenchmarkResult(
        dataset_name=dataset_name,
        method_name=method_name,
        split=split if split in ("train", "val", "test") else "test",
        params=_serialize_params(params),
        timings_s=timings,
        metrics=metrics,
        n_candidates=int(len(candidates)),
        artifacts={"scored_pairs": scored},
    )


