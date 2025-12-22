from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from typing import Any


def _safe_import_mlflow():
    try:
        import mlflow  # type: ignore

        return mlflow
    except Exception:
        return None


def _coerce_jsonable(v: Any) -> Any:
    if is_dataclass(v):
        return asdict(v)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _coerce_jsonable(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_coerce_jsonable(x) for x in v]
    return str(v)


def parse_kv_tags(kvs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in kvs:
        if "=" not in raw:
            raise ValueError(f"Invalid tag '{raw}'. Expected KEY=VALUE.")
        k, v = raw.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            raise ValueError(f"Invalid tag '{raw}'. Key is empty.")
        out[k] = v
    return out


def log_run(
    *,
    experiment_name: str | None,
    run_name: str | None,
    tags: dict[str, str] | None,
    params: dict[str, Any] | None,
    metrics: dict[str, float] | None,
    artifacts: dict[str, Any] | None = None,
    artifact_files: list[str] | None = None,
) -> None:
    """
    Best-effort MLflow logging.

    On Databricks, MLflow is available by default. Locally, it may be optional.
    If MLflow isn't importable, this becomes a no-op.
    """

    mlflow = _safe_import_mlflow()
    if mlflow is None:
        return

    # Provide helpful default tags when running inside Databricks Jobs.
    auto_tags: dict[str, str] = {}
    for k in (
        "DATABRICKS_JOB_ID",
        "DATABRICKS_RUN_ID",
        "DATABRICKS_TASK_KEY",
        "DATABRICKS_CLUSTER_ID",
    ):
        v = os.environ.get(k)
        if v:
            auto_tags[k.lower()] = str(v)

    tags = {**auto_tags, **(tags or {})}

    if experiment_name:
        mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        if tags:
            mlflow.set_tags(tags)
        if params:
            # MLflow params must be stringable + reasonably sized; coerce.
            mlflow.log_params(
                {str(k): str(_coerce_jsonable(v)) for k, v in params.items()}
            )
        if metrics:
            mlflow.log_metrics({str(k): float(v) for k, v in metrics.items()})

        if artifacts:
            # Log structured artifacts as JSON files.
            for name, obj in artifacts.items():
                payload = _coerce_jsonable(obj)
                txt = json.dumps(payload, indent=2, sort_keys=True)
                mlflow.log_text(txt, f"{name}.json")

        if artifact_files:
            for p in artifact_files:
                try:
                    mlflow.log_artifact(p)
                except Exception:
                    # Don't fail the benchmark due to artifact logging.
                    pass
