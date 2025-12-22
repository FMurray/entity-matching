from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from entity_matching.retrieval.base import VectorRetriever


def _as_2d_float32(x: Any) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


def _parse_vs_ids(resp: Any, *, id_col: str) -> list[Any]:
    """
    Best-effort parsing of Databricks Vector Search Python client responses.

    Observed response shapes vary across client/runtime versions; we handle:
    - dict with "result": {"data_array": [[...], ...], "manifest": {...}}
    - dict with "data_array" at top level
    - list-of-rows
    """
    if resp is None:
        return []

    # Normalize dict wrappers
    obj = resp
    if isinstance(obj, dict) and "result" in obj and isinstance(obj["result"], dict):
        obj = obj["result"]

    data_array = None
    manifest = None
    if isinstance(obj, dict):
        data_array = obj.get("data_array") or obj.get("data") or obj.get("rows")
        manifest = obj.get("manifest") or obj.get("schema")
    elif isinstance(obj, list):
        data_array = obj

    if not data_array:
        return []

    # Determine which column contains the primary key / id
    id_idx: int | None = None
    if isinstance(manifest, dict):
        cols = (
            manifest.get("columns")
            or manifest.get("fields")
            or manifest.get("column_names")
            or manifest.get("schema")
        )
        if isinstance(cols, list):
            # columns can be list[str] or list[dict{name:...}]
            names: list[str] = []
            for c in cols:
                if isinstance(c, str):
                    names.append(c)
                elif isinstance(c, dict) and "name" in c:
                    names.append(str(c["name"]))
            if names:
                try:
                    id_idx = names.index(id_col)
                except ValueError:
                    id_idx = None

    # Fall back: assume first column is id if manifest not available
    if id_idx is None:
        id_idx = 0

    out: list[Any] = []
    for row in data_array:
        # row can be list/tuple, dict, or scalar
        if isinstance(row, dict):
            if id_col in row:
                out.append(row[id_col])
            elif "id" in row:
                out.append(row["id"])
        elif isinstance(row, (list, tuple)):
            if 0 <= id_idx < len(row):
                out.append(row[id_idx])
        else:
            out.append(row)
    return out


@dataclass(frozen=True)
class DatabricksVectorSearchRetriever(VectorRetriever):
    """
    Thin wrapper around Databricks Vector Search Python client.

    Notes:
    - This implementation is intentionally conservative and issues one request per query.
      For high-throughput benchmarking, use the Spark runner which parallelizes across
      partitions/executors.
    """

    workspace_url: str
    service_principal_client_id: str
    service_principal_client_secret: str
    endpoint_name: str
    index_name: str
    id_col: str = "id"
    name: str = "databricks_vector_search"
    columns: Sequence[str] | None = None

    def _get_index(self) -> Any:
        try:
            from databricks.vector_search.client import VectorSearchClient  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "Databricks Vector Search client not available. "
                "On Databricks runtimes this is typically preinstalled; "
                "otherwise install `databricks-vectorsearch`."
            ) from e

        vsc = VectorSearchClient(
            workspace_url=self.workspace_url,
            service_principal_client_id=self.service_principal_client_id,
            service_principal_client_secret=self.service_principal_client_secret,
        )
        return vsc.get_index(
            endpoint_name=self.endpoint_name, index_name=self.index_name
        )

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
        index = self._get_index()

        cols = list(self.columns) if self.columns is not None else [self.id_col]
        out: list[list[tuple[Any, float]]] = []

        for i in range(q.shape[0]):
            v = q[i].tolist()
            # We try a couple of call signatures for compatibility.
            try:
                resp = index.similarity_search(  # type: ignore[attr-defined]
                    query_vector=v,
                    columns=cols,
                    num_results=int(top_k),
                    **kwargs,
                )
            except TypeError:
                resp = index.similarity_search(  # type: ignore[attr-defined]
                    query_vector=v,
                    num_results=int(top_k),
                    **kwargs,
                )

            ids = _parse_vs_ids(resp, id_col=self.id_col)
            out.append([(nid, 0.0) for nid in ids[: int(top_k)]])

        return out


def query_vector_search_partition(
    *,
    workspace_url: str,
    service_principal_client_id: str,
    service_principal_client_secret: str,
    endpoint_name: str,
    index_name: str,
    id_col: str,
    query_vectors: Iterable[Sequence[float]],
    top_k: int,
    columns: Sequence[str] | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> list[list[Any]]:
    """
    Helper for Spark partition execution: init client once, then issue per-row queries.
    Returns IDs only (no scores).
    """
    try:
        from databricks.vector_search.client import VectorSearchClient  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "Databricks Vector Search client not available in this environment. "
            "Run this on a Databricks cluster with Vector Search, or install `databricks-vectorsearch`."
        ) from e

    if (
        not workspace_url
        or not service_principal_client_id
        or not service_principal_client_secret
    ):
        raise ValueError(
            "Databricks Vector Search requires service principal auth parameters: "
            "workspace_url, service_principal_client_id, service_principal_client_secret"
        )

    vsc = VectorSearchClient(
        workspace_url=workspace_url,
        service_principal_client_id=service_principal_client_id,
        service_principal_client_secret=service_principal_client_secret,
    )
    index = vsc.get_index(endpoint_name=endpoint_name, index_name=index_name)

    cols = list(columns) if columns is not None else [id_col]
    extra_kwargs = extra_kwargs or {}

    retrieved: list[list[Any]] = []
    for vec in query_vectors:
        v = list(vec)
        try:
            resp = index.similarity_search(  # type: ignore[attr-defined]
                query_vector=v,
                columns=cols,
                num_results=int(top_k),
                **extra_kwargs,
            )
        except TypeError:
            resp = index.similarity_search(  # type: ignore[attr-defined]
                query_vector=v,
                num_results=int(top_k),
                **extra_kwargs,
            )
        retrieved.append(_parse_vs_ids(resp, id_col=id_col)[: int(top_k)])

    return retrieved


def query_vector_search_partition_with_latency(
    *,
    workspace_url: str,
    service_principal_client_id: str,
    service_principal_client_secret: str,
    endpoint_name: str,
    index_name: str,
    id_col: str,
    query_vectors: Iterable[Sequence[float]],
    top_k: int,
    columns: Sequence[str] | None = None,
    extra_kwargs: dict[str, Any] | None = None,
    # Optional: reuse an already-initialized index (e.g., one per Spark partition).
    # This avoids re-creating the VectorSearchClient for each Arrow batch in mapInPandas.
    index: Any | None = None,
) -> tuple[list[float], list[list[Any]], list[str | None]]:
    """
    Like `query_vector_search_partition`, but also returns per-query latency (ms) and per-query errors.

    This is intended for Spark executors: initialize the client once per partition, then loop.
    """
    if top_k <= 0:
        raise ValueError("top_k must be > 0")

    if index is None:
        try:
            from databricks.vector_search.client import VectorSearchClient  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "Databricks Vector Search client not available in this environment. "
                "Run this on a Databricks cluster with Vector Search, or install `databricks-vectorsearch`."
            ) from e

        # Normalize: callers may provide a trailing slash (e.g., bundle ${workspace.host}).
        # Some OAuth clients can produce `//oidc/v1/token`, triggering redirects that may drop
        # client credentials and surface as 401 `invalid_client`.
        workspace_url = (workspace_url or "").rstrip("/")
        service_principal_client_id = (service_principal_client_id or "").strip()
        service_principal_client_secret = (
            service_principal_client_secret or ""
        ).strip()

        if (
            not workspace_url
            or not service_principal_client_id
            or not service_principal_client_secret
        ):
            raise ValueError(
                "Databricks Vector Search requires service principal auth parameters: "
                "workspace_url, service_principal_client_id, service_principal_client_secret"
            )

        vsc = VectorSearchClient(
            workspace_url=workspace_url,
            service_principal_client_id=service_principal_client_id,
            service_principal_client_secret=service_principal_client_secret,
        )
        index = vsc.get_index(endpoint_name=endpoint_name, index_name=index_name)

    cols = list(columns) if columns is not None else [id_col]
    extra_kwargs = extra_kwargs or {}

    lat_ms: list[float] = []
    retrieved: list[list[Any]] = []
    errors: list[str | None] = []

    for vec in query_vectors:
        v = list(vec) if vec is not None else []
        if not v:
            lat_ms.append(0.0)
            retrieved.append([])
            errors.append("empty_vector")
            continue

        t0 = time.perf_counter()
        try:
            try:
                resp = index.similarity_search(  # type: ignore[attr-defined]
                    query_vector=v,
                    columns=cols,
                    num_results=int(top_k),
                    **extra_kwargs,
                )
            except TypeError:
                resp = index.similarity_search(  # type: ignore[attr-defined]
                    query_vector=v,
                    num_results=int(top_k),
                    **extra_kwargs,
                )
            ids = _parse_vs_ids(resp, id_col=id_col)[: int(top_k)]
            err = None
        except Exception as e:  # pragma: no cover
            ids = []
            err = f"{type(e).__name__}: {e}"
        dt = (time.perf_counter() - t0) * 1000.0

        lat_ms.append(float(dt))
        retrieved.append(ids)
        errors.append(err)

    return lat_ms, retrieved, errors
