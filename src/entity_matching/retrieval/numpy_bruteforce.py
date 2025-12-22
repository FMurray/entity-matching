from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from entity_matching.retrieval.base import VectorRetriever


def _as_2d_float32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={x.shape}")
    if x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    return x


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, eps, None)


@dataclass(frozen=True)
class NumpyBruteForceCosineRetriever(VectorRetriever):
    """
    Simple local retriever for testing / validation.
    Not suitable for large corpora (100M) — O(N*D) per query.
    """

    corpus_ids: np.ndarray
    corpus_vectors: np.ndarray
    name: str = "numpy_bruteforce_cosine"
    normalize: bool = True

    def __post_init__(self) -> None:
        cv = _as_2d_float32(self.corpus_vectors)
        if self.normalize:
            cv = _l2_normalize_rows(cv)
        object.__setattr__(self, "corpus_vectors", cv)

        ids = np.asarray(self.corpus_ids)
        if ids.ndim != 1 or len(ids) != len(cv):
            raise ValueError(
                f"corpus_ids must be 1D and same length as corpus_vectors "
                f"(ids={ids.shape}, vectors={cv.shape})"
            )
        object.__setattr__(self, "corpus_ids", ids)

    def query(
        self,
        *,
        query_vectors: np.ndarray,
        top_k: int,
        **kwargs: Any,
    ) -> list[list[tuple[Any, float]]]:
        if top_k <= 0:
            raise ValueError("top_k must be > 0")

        q = _as_2d_float32(query_vectors)
        if self.normalize:
            q = _l2_normalize_rows(q)

        # cosine similarity == dot product for L2-normalized vectors
        sims = q @ self.corpus_vectors.T  # (nq, nc)

        k = min(int(top_k), sims.shape[1])
        # partial top-k
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        # sort within top-k
        row_scores = np.take_along_axis(sims, idx, axis=1)
        order = np.argsort(-row_scores, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        row_scores = np.take_along_axis(row_scores, order, axis=1)

        out: list[list[tuple[Any, float]]] = []
        for i in range(q.shape[0]):
            neigh_ids = self.corpus_ids[idx[i]]
            neigh_scores = row_scores[i]
            out.append([(neigh_ids[j].item() if hasattr(neigh_ids[j], "item") else neigh_ids[j], float(neigh_scores[j])) for j in range(k)])
        return out


