from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def classification_metrics_at_threshold(
    scored_pairs: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    left_id_col: str,
    right_id_col: str,
    label_col: str = "label",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Join `scored_pairs` with `labels` and compute precision/recall/F1 at a threshold.

    Expected columns:
    - scored_pairs: left_id_col, right_id_col, score
    - labels: left_id_col, right_id_col, label (0/1)
    """

    merged = labels.merge(scored_pairs, on=[left_id_col, right_id_col], how="left")
    n_scored = int(merged["score"].notna().sum()) if "score" in merged.columns else 0
    # pairs not produced by the method are treated as score=0
    merged["score"] = merged["score"].fillna(0.0)

    y_true = merged[label_col].astype(int).to_numpy()
    y_pred = (merged["score"].to_numpy() >= threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_labels": int(len(merged)),
        "n_scored_in_labels": n_scored,
        "score_coverage_in_labels": float(n_scored / len(merged)) if len(merged) else 0.0,
        "positive_rate": float(np.mean(y_true)) if len(y_true) else 0.0,
    }


