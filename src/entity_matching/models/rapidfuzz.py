from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

from entity_matching.models.base import PairScorer
from entity_matching.preprocess.normalize import normalize_text


@dataclass(frozen=True)
class RapidFuzzRatioScorer(PairScorer):
    """
    Simple string similarity baseline using RapidFuzz's ratio.
    """

    name: str = "rapidfuzz_ratio"

    def score_candidates(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        candidates: pd.DataFrame,
        *,
        left_id_col: str,
        right_id_col: str,
        left_text_col: str,
        right_text_col: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if right_text_col is None:
            right_text_col = left_text_col

        l = left[[left_id_col, left_text_col]].copy()
        r = right[[right_id_col, right_text_col]].copy()
        l = l.rename(columns={left_text_col: "_l_text"})
        r = r.rename(columns={right_text_col: "_r_text"})

        joined = candidates.merge(l, on=left_id_col, how="left").merge(r, on=right_id_col, how="left")

        def _score_row(row: pd.Series) -> float:
            a = normalize_text(row["_l_text"])
            b = normalize_text(row["_r_text"])
            if not a and not b:
                return 1.0
            if not a or not b:
                return 0.0
            return float(fuzz.ratio(a, b)) / 100.0

        out = joined[[left_id_col, right_id_col]].copy()
        out["score"] = joined.apply(_score_row, axis=1)
        return out


