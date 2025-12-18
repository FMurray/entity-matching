from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from entity_matching.types import DatasetSplit


@dataclass(frozen=True)
class DatasetSpec:
    """
    Portable dataset spec used by configs.

    For local files: `source` is a path.
    For Unity Catalog: `source` is a table name (catalog.schema.table).
    """

    name: str
    backend: str  # "local_files" | "databricks_uc" | others later
    source: str
    left_id_col: str
    right_id_col: str


class Dataset(Protocol):
    name: str

    def load(self, *, split: str = "test") -> DatasetSplit:
        """Return the split used for evaluation/benchmarking."""
        raise NotImplementedError


