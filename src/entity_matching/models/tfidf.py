from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from entity_matching.models.base import PairScorer
from entity_matching.preprocess.normalize import normalize_texts


@dataclass(frozen=True)
class TfidfCosineScorer(PairScorer):
    """
    TF-IDF cosine similarity baseline.

    For simplicity, this fits a vectorizer on the union of left+right texts each call.
    (Good enough for benchmarking baselines; optimize later if needed.)
    """

    name: str = "tfidf_cosine"
    max_features: int | None = 50_000
    ngram_range: tuple[int, int] = (3, 5)
    analyzer: str = "char_wb"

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

        l_texts = normalize_texts(l[left_text_col].astype("string").fillna("").tolist())
        r_texts = normalize_texts(r[right_text_col].astype("string").fillna("").tolist())

        vectorizer = TfidfVectorizer(
            analyzer=self.analyzer,
            ngram_range=self.ngram_range,
            max_features=self.max_features,
        )
        X = vectorizer.fit_transform(l_texts + r_texts)
        X_l = X[: len(l)]
        X_r = X[len(l) :]

        l_index = pd.Series(np.arange(len(l)), index=l[left_id_col]).to_dict()
        r_index = pd.Series(np.arange(len(r)), index=r[right_id_col]).to_dict()

        li = candidates[left_id_col].map(l_index).to_numpy()
        ri = candidates[right_id_col].map(r_index).to_numpy()

        # cosine for TF-IDF normalized vectors: dot product
        scores = (X_l[li] @ X_r[ri].T).diagonal()
        out = candidates[[left_id_col, right_id_col]].copy()
        out["score"] = np.asarray(scores).astype(float)
        return out


