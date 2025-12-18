from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from entity_matching.eval.metrics import classification_metrics_at_threshold


def sweep_thresholds(
    scored_pairs: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    left_id_col: str,
    right_id_col: str,
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """
    Compute precision/recall/F1 across a list of thresholds.
    """

    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 21)

    rows: list[dict[str, float]] = []
    for t in thresholds:
        m = classification_metrics_at_threshold(
            scored_pairs,
            labels,
            left_id_col=left_id_col,
            right_id_col=right_id_col,
            threshold=float(t),
        )
        rows.append({k: float(v) for k, v in m.items() if isinstance(v, (int, float))})

    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


