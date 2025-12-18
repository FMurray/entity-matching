"""
Core library for entity matching experiments.

This package intentionally separates:
- data access (local files vs Unity Catalog) in `entity_matching.datasets`
- core matching logic in `entity_matching.models`, `entity_matching.blocking`, etc.
"""

from .types import (
    BenchmarkResult,
    DatasetSplit,
    PairScores,
)

__all__ = [
    "BenchmarkResult",
    "DatasetSplit",
    "PairScores",
]


