from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from entity_matching.types import DatasetSplit


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix in (".json",):
        return pd.read_json(path, lines=False)
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file type: {suffix} ({path})")


@dataclass(frozen=True)
class LocalFilesDataset:
    """
    A simple dataset layout for local experiments.

    Expects a directory containing:
    - left.(csv|parquet|json|jsonl)
    - right.(csv|parquet|json|jsonl)
    - labels.(csv|parquet|json|jsonl) [optional]
    """

    name: str
    dataset_dir: Path

    left_filename: str = "left.csv"
    right_filename: str = "right.csv"
    labels_filename: str | None = "labels.csv"

    def load(self, *, split: str = "test") -> DatasetSplit:
        # `split` kept for API symmetry; local files are typically single-split.
        base = self.dataset_dir.expanduser().resolve()
        left_path = base / self.left_filename
        right_path = base / self.right_filename

        if not left_path.exists() or not right_path.exists():
            raise FileNotFoundError(
                f"LocalFilesDataset could not find expected files.\n"
                f"- dataset_dir: {base}\n"
                f"- left_path: {left_path} (exists={left_path.exists()})\n"
                f"- right_path: {right_path} (exists={right_path.exists()})\n"
                f"Tip: If you're running from `notebooks/`, ensure your dataset `source` is repo-root relative "
                f"(e.g. `data/local_example`) and is resolved via config loading."
            )

        left = _read_table(left_path)
        right = _read_table(right_path)

        labels = None
        if self.labels_filename is not None:
            labels_path = base / self.labels_filename
            if labels_path.exists():
                labels = _read_table(labels_path)

        return DatasetSplit(left=left, right=right, labels=labels)
