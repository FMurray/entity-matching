from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from entity_matching.datasets.databricks_uc import UnityCatalogDataset
from entity_matching.datasets.local_files import LocalFilesDataset
from entity_matching.models.rapidfuzz import RapidFuzzRatioScorer
from entity_matching.models.tfidf import TfidfCosineScorer


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    backend: str
    source: str
    left_id_col: str
    right_id_col: str
    left_text_col: str
    right_text_col: str | None = None


@dataclass(frozen=True)
class MethodConfig:
    name: str
    type: str
    params: dict[str, Any]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict YAML at {path}, got {type(data)}")
    return data


def _find_repo_root(start: Path) -> Path:
    """
    Find the repository root by walking up until we see `pyproject.toml`.
    """

    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    # Fallback: assume the config is in <root>/configs/... and use its great-grandparent
    return start.parents[2] if len(start.parents) >= 3 else start.parent


def load_dataset_config(config_path: str | Path) -> DatasetConfig:
    p = Path(config_path).expanduser().resolve()
    d = _read_yaml(p)
    repo_root = _find_repo_root(p.parent)

    backend = str(d["backend"])
    source = str(d["source"])
    # `source` semantics depend on backend:
    # - local_files: a filesystem path (resolve relative to repo root for notebooks)
    # - databricks_uc: either a filesystem path to a UC descriptor YAML OR a UC table name.
    if backend == "local_files":
        source_path = Path(source)
        if not source_path.is_absolute():
            source_path = (repo_root / source_path).resolve()
        source = str(source_path)
    elif backend == "databricks_uc":
        # Only resolve as a path if it looks like a YAML path that exists locally.
        # Otherwise keep it as-is (e.g. "catalog.schema.table").
        maybe_path = Path(source)
        if not maybe_path.is_absolute():
            maybe_path = (repo_root / maybe_path).resolve()
        if maybe_path.exists() and maybe_path.suffix.lower() in (".yaml", ".yml"):
            source = str(maybe_path)

    return DatasetConfig(
        name=str(d["name"]),
        backend=backend,
        source=source,
        left_id_col=str(d["left_id_col"]),
        right_id_col=str(d["right_id_col"]),
        left_text_col=str(d.get("left_text_col", "name")),
        right_text_col=d.get("right_text_col"),
    )


def load_method_config(config_path: str | Path) -> MethodConfig:
    p = Path(config_path).expanduser().resolve()
    d = _read_yaml(p)
    name = str(d["name"])
    method_type = str(d["type"])
    params = {k: v for k, v in d.items() if k not in ("name", "type")}
    return MethodConfig(name=name, type=method_type, params=params)


def build_dataset(cfg: DatasetConfig) -> Any:
    if cfg.backend == "local_files":
        return LocalFilesDataset(name=cfg.name, dataset_dir=Path(cfg.source))
    if cfg.backend == "databricks_uc":
        # For UC we expect `source` to be a directory containing dataset yaml that describes tables,
        # OR directly a YAML file path. This keeps the simple DatasetConfig for local files.
        p = Path(cfg.source)
        if p.is_dir():
            p = p / "uc.yaml"
        d = _read_yaml(p)
        return UnityCatalogDataset(
            name=cfg.name,
            left_table=str(d["left_table"]),
            right_table=str(d["right_table"]),
            labels_table=d.get("labels_table"),
            cache_dir=Path(d["cache_dir"]) if d.get("cache_dir") else None,
            sample_n=d.get("sample_n"),
            sample_fraction=d.get("sample_fraction"),
            seed=int(d.get("seed", 0)),
            left_select=d.get("left_select"),
            right_select=d.get("right_select"),
            labels_select=d.get("labels_select"),
        )
    raise ValueError(f"Unknown dataset backend: {cfg.backend}")


def build_method(cfg: MethodConfig) -> Any:
    if cfg.type == "rapidfuzz_ratio":
        return RapidFuzzRatioScorer()
    if cfg.type == "tfidf_cosine":
        return TfidfCosineScorer(
            max_features=cfg.params.get("max_features"),
            ngram_range=tuple(cfg.params.get("ngram_range", (3, 5))),
            analyzer=str(cfg.params.get("analyzer", "char_wb")),
        )
    raise ValueError(f"Unknown method type: {cfg.type}")
