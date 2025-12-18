from __future__ import annotations

from typing import Any, Protocol

import pandas as pd


class PairScorer(Protocol):
    """
    Scores candidate pairs.

    Contract:
    - Input `candidates` must include `left_id_col` and `right_id_col`
    - Output must include those columns plus `score` (float)
    """

    name: str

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
        raise NotImplementedError


