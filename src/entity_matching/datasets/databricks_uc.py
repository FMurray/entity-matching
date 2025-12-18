from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from entity_matching.datasets.cache import stable_fingerprint, write_parquet
from entity_matching.types import DatasetSplit


@dataclass(frozen=True)
class UnityCatalogDataset:
    """
    Unity Catalog dataset adapter.

    This is intentionally lightweight and assumes:
    - You run it in a Databricks notebook or environment where `spark` is available, OR
    - You pass a SparkSession explicitly.

    Typical workflow:
    1) read UC tables via Spark
    2) optionally sample deterministically
    3) optionally cache to local parquet for fast iteration
    4) convert to pandas for local methods
    """

    name: str
    left_table: str
    right_table: str
    labels_table: str | None = None
    cache_dir: Path | None = None
    sample_n: int | None = None
    sample_fraction: float | None = None
    seed: int = 0

    left_select: list[str] | None = None
    right_select: list[str] | None = None
    labels_select: list[str] | None = None

    def _get_spark(self, spark: Any | None) -> Any:
        if spark is not None:
            return spark
        try:
            # In Databricks notebooks this is usually present.
            return globals()["spark"]
        except KeyError as e:
            raise RuntimeError(
                "SparkSession not provided and `spark` not found in globals()."
            ) from e

    def _cache_path(self, *, kind: str, fingerprint: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / self.name / fingerprint / f"{kind}.parquet"

    def _fingerprint(self) -> str:
        return stable_fingerprint(
            {
                "name": self.name,
                "left_table": self.left_table,
                "right_table": self.right_table,
                "labels_table": self.labels_table,
                "sample_n": self.sample_n,
                "sample_fraction": self.sample_fraction,
                "seed": self.seed,
                "left_select": self.left_select,
                "right_select": self.right_select,
                "labels_select": self.labels_select,
            }
        )

    def load(self, *, split: str = "test", spark: Any | None = None) -> DatasetSplit:
        sp = self._get_spark(spark)
        fp = self._fingerprint()

        def _read_table(table: str, cols: list[str] | None) -> Any:
            df = sp.table(table)
            if cols:
                df = df.select(*cols)
            if self.sample_fraction is not None:
                df = df.sample(
                    withReplacement=False,
                    fraction=float(self.sample_fraction),
                    seed=int(self.seed),
                )
            if self.sample_n is not None:
                df = df.limit(int(self.sample_n))
            return df

        left_sdf = _read_table(self.left_table, self.left_select)
        right_sdf = _read_table(self.right_table, self.right_select)

        labels_sdf = None
        if self.labels_table is not None:
            labels_sdf = _read_table(self.labels_table, self.labels_select)

        left = left_sdf.toPandas()
        right = right_sdf.toPandas()
        labels = labels_sdf.toPandas() if labels_sdf is not None else None

        # Optional caching for repeatability / speed
        lp = self._cache_path(kind="left", fingerprint=fp)
        rp = self._cache_path(kind="right", fingerprint=fp)
        gp = self._cache_path(kind="labels", fingerprint=fp)
        if lp is not None and rp is not None:
            write_parquet(left, lp)
            write_parquet(right, rp)
            if labels is not None and gp is not None:
                write_parquet(labels, gp)

        return DatasetSplit(left=left, right=right, labels=labels)
