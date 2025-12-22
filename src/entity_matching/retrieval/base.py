from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class VectorRetriever(Protocol):
    """
    Minimal interface for vector retrieval backends (ANN index, vector DB, etc).

    Implementations should return, for each query, a ranked list of neighbor IDs
    (and optionally scores).
    """

    name: str

    def query(
        self,
        *,
        query_vectors: np.ndarray,
        top_k: int,
        **kwargs: Any,
    ) -> list[list[tuple[Any, float]]]:
        """
        Query `top_k` nearest neighbors for each row in query_vectors.

        Returns:
          - outer list length == len(query_vectors)
          - inner list: [(neighbor_id, score), ...] ordered best->worst
        """

        raise NotImplementedError


