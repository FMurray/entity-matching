from __future__ import annotations

from typing import Any


def _get_dbutils(spark: Any | None = None) -> Any:
    """
    Return a dbutils-like object, if available.

    Resolution order:
    1) A global `dbutils` injected by Databricks runtime
    2) Construct DBUtils from a SparkSession (classic compute)
    """
    try:
        import builtins

        if hasattr(builtins, "dbutils"):
            return getattr(builtins, "dbutils")
    except Exception:
        pass

    if spark is None:
        raise RuntimeError(
            "dbutils is not available and no SparkSession was provided. "
            "On Databricks, pass a SparkSession or run on a cluster with dbutils."
        )

    try:
        from pyspark.dbutils import DBUtils  # type: ignore

        return DBUtils(spark)
    except Exception as e:
        raise RuntimeError(
            "Unable to construct DBUtils from SparkSession. "
            "Are you running on Databricks?"
        ) from e


def get_secret(*, scope: str, key: str, spark: Any | None = None) -> str:
    dbutils = _get_dbutils(spark)
    try:
        return str(dbutils.secrets.get(scope, key))
    except Exception as e:
        raise RuntimeError(
            f"Failed to read secret with dbutils.secrets.get(scope={scope!r}, key={key!r})."
        ) from e


