from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from locust import FastHttpUser, between, events, task  # type: ignore[import-not-found]

logger = logging.getLogger("entity_matching.bench.locustfile")


@events.test_start.add_listener  # type: ignore[misc]
def _on_test_start(environment, **kwargs) -> None:  # noqa: ANN001
    logger.info(
        "Locust test_start: runner=%s users=%s",
        type(environment.runner).__name__,
        getattr(environment.runner, "user_count", None),
    )


@events.test_stop.add_listener  # type: ignore[misc]
def _on_test_stop(environment, **kwargs) -> None:  # noqa: ANN001
    logger.info(
        "Locust test_stop: runner=%s users=%s",
        type(environment.runner).__name__,
        getattr(environment.runner, "user_count", None),
    )


@events.quitting.add_listener  # type: ignore[misc]
def _on_quitting(environment, **kwargs) -> None:  # noqa: ANN001
    logger.info(
        "Locust quitting: runner=%s users=%s",
        type(environment.runner).__name__,
        getattr(environment.runner, "user_count", None),
    )


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v


def _bool_env(name: str, default: bool = False) -> bool:
    v = _env(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "t", "yes", "y", "on")


def _float_env(name: str, default: float) -> float:
    v = _env(name)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _post_form(url: str, data: dict[str, str], timeout_s: float) -> dict[str, Any]:
    """
    Use a direct HTTP client for token retrieval (outside Locust's per-request metrics).
    Locust runs with gevent, so `requests` is typically monkey-patched.
    """
    import requests  # imported lazily to keep module import cheap

    resp = requests.post(url, data=data, timeout=timeout_s)
    resp.raise_for_status()
    out = resp.json()
    if not isinstance(out, dict):
        raise ValueError(f"Expected dict JSON from token endpoint, got {type(out)}")
    return out


@dataclass
class _OAuthToken:
    access_token: str
    expires_at_epoch_s: float

    def is_expiring_soon(self, *, skew_s: float = 30.0) -> bool:
        return time.time() >= (self.expires_at_epoch_s - float(skew_s))


def _get_oauth_token(
    *,
    workspace_url: str,
    client_id: str,
    client_secret: str,
    scope: str = "all-apis",
    token_path: str = "/oidc/v1/token",
    timeout_s: float = 10.0,
) -> _OAuthToken:
    url = workspace_url.rstrip("/") + token_path
    payload = {
        "grant_type": "client_credentials",
        "scope": scope,
        "client_id": client_id,
        "client_secret": client_secret,
    }
    obj = _post_form(url, payload, timeout_s=timeout_s)
    token = str(obj.get("access_token") or "")
    if not token:
        raise ValueError("Token endpoint response missing access_token")
    expires_in = obj.get("expires_in", 3600)
    try:
        expires_in_s = float(expires_in)
    except Exception:
        expires_in_s = 3600.0
    return _OAuthToken(
        access_token=token, expires_at_epoch_s=time.time() + expires_in_s
    )


@lru_cache(maxsize=1)
def _load_payload_spec() -> Any:
    """
    Load the request payload spec for Vector Search queries.

    Supported `VECTOR_SEARCH_INPUT_JSON` shapes:
    - dict: used as-is for every request
    - list[dict]: a random element is chosen for each request
    - dict with "payloads": list[dict] (random element chosen per request)
    """
    payload_json = _env("VECTOR_SEARCH_PAYLOAD_JSON")
    if payload_json:
        return json.loads(payload_json)

    path = _env("VECTOR_SEARCH_INPUT_JSON", "input.json")
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _pick_payload(payload_spec: Any) -> dict[str, Any]:
    if isinstance(payload_spec, dict) and isinstance(
        payload_spec.get("payloads"), list
    ):
        items = payload_spec["payloads"]
        if not items:
            raise ValueError("Payload spec has empty 'payloads' list")
        chosen = random.choice(items)
        if not isinstance(chosen, dict):
            raise ValueError("Payload spec 'payloads' must contain dict items")
        return chosen
    if isinstance(payload_spec, list):
        if not payload_spec:
            raise ValueError("Payload spec list is empty")
        chosen = random.choice(payload_spec)
        if not isinstance(chosen, dict):
            raise ValueError("Payload spec list must contain dict items")
        return chosen
    if isinstance(payload_spec, dict):
        return payload_spec
    raise ValueError(f"Unsupported payload spec type: {type(payload_spec)}")


def _default_query_path(endpoint_name: str, index_name: str) -> str:
    # NOTE: Databricks has multiple Vector Search query routes across versions.
    # Keep this configurable via VECTOR_SEARCH_QUERY_PATH.
    return (
        f"/api/2.0/vector-search/endpoints/{endpoint_name}/indexes/{index_name}/query"
    )


def _probe_query_path(
    *,
    workspace_url: str,
    bearer_token: str,
    candidate_paths: list[str],
    payload: dict[str, Any],
    timeout_s: float,
) -> str:
    """
    Best-effort: choose the first candidate path that does NOT return 404.
    (Other errors like 400/401/403 still confirm the route exists.)
    """
    import requests  # imported lazily

    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "Content-Type": "application/json",
    }
    base = workspace_url.rstrip("/")
    for path in candidate_paths:
        try:
            resp = requests.post(
                base + path, json=payload, headers=headers, timeout=timeout_s
            )
            if resp.status_code != 404:
                return path
        except Exception:
            # If probing fails due to network issues, don't try to be clever.
            break
    return candidate_paths[0]


class DatabricksVectorSearchUser(FastHttpUser):
    """
    Locust user that queries Databricks Vector Search over HTTP (no Spark involvement).

    Required env vars (unless using DATABRICKS_TOKEN):
    - DATABRICKS_WORKSPACE_URL (or pass --host to locust)
    - DATABRICKS_SP_CLIENT_ID
    - DATABRICKS_SP_CLIENT_SECRET
    - VECTOR_SEARCH_ENDPOINT_NAME
    - VECTOR_SEARCH_INDEX_NAME

    Payload:
    - VECTOR_SEARCH_INPUT_JSON: path to input.json (default: ./input.json), OR
    - VECTOR_SEARCH_PAYLOAD_JSON: JSON string (overrides file)

    Optional:
    - DATABRICKS_TOKEN: static bearer token (skips OAuth)
    - VECTOR_SEARCH_QUERY_PATH: override REST path
    - DATABRICKS_OAUTH_TOKEN_PATH: default /oidc/v1/token
    - DATABRICKS_OAUTH_SCOPE: default all-apis
    - VECTOR_SEARCH_TIMEOUT_S: default 10
    """

    wait_time = between(0.0, 0.0)

    def on_start(self) -> None:
        self._timeout_s = _float_env("VECTOR_SEARCH_TIMEOUT_S", 10.0)
        logger.info("User on_start: timeout_s=%s", self._timeout_s)

        endpoint_name = _env("VECTOR_SEARCH_ENDPOINT_NAME")
        index_name = _env("VECTOR_SEARCH_INDEX_NAME")
        if not endpoint_name or not index_name:
            raise ValueError(
                "Set VECTOR_SEARCH_ENDPOINT_NAME and VECTOR_SEARCH_INDEX_NAME env vars."
            )

        query_path_override = _env("VECTOR_SEARCH_QUERY_PATH")

        # Authentication: either static token or OAuth via service principal.
        token = _env("DATABRICKS_TOKEN")
        if token:
            self._oauth = None
            self._token = _OAuthToken(
                access_token=token, expires_at_epoch_s=time.time() + 10**9
            )
            logger.info("Auth mode: DATABRICKS_TOKEN (static bearer token)")
        else:
            workspace_url = _env("DATABRICKS_WORKSPACE_URL") or (self.host or "")
            sp_client_id = _env("DATABRICKS_SP_CLIENT_ID")
            sp_client_secret = _env("DATABRICKS_SP_CLIENT_SECRET")
            if not workspace_url or not sp_client_id or not sp_client_secret:
                raise ValueError(
                    "Provide auth via DATABRICKS_TOKEN, or set "
                    "DATABRICKS_WORKSPACE_URL, DATABRICKS_SP_CLIENT_ID, DATABRICKS_SP_CLIENT_SECRET."
                )
            scope = _env("DATABRICKS_OAUTH_SCOPE", "all-apis") or "all-apis"
            token_path = (
                _env("DATABRICKS_OAUTH_TOKEN_PATH", "/oidc/v1/token")
                or "/oidc/v1/token"
            )
            self._oauth = {
                "workspace_url": workspace_url,
                "client_id": sp_client_id,
                "client_secret": sp_client_secret,
                "scope": scope,
                "token_path": token_path,
            }
            logger.info(
                "Auth mode: OAuth (workspace_url=%s token_path=%s scope=%s timeout_s=%s)",
                workspace_url,
                token_path,
                scope,
                self._timeout_s,
            )
            self._token = _get_oauth_token(
                workspace_url=workspace_url,
                client_id=sp_client_id,
                client_secret=sp_client_secret,
                scope=scope,
                token_path=token_path,
                timeout_s=self._timeout_s,
            )

        # Load payload spec once per worker process (used for optional route probe + tasks).
        self._payload_spec = _load_payload_spec()

        if query_path_override:
            self._query_path = query_path_override
            logger.info("Using VECTOR_SEARCH_QUERY_PATH override: %s", self._query_path)
        else:
            # Reduce "mysterious 404" failures across workspaces by probing a couple known routes.
            workspace_url_for_probe = _env("DATABRICKS_WORKSPACE_URL") or (
                self.host or ""
            )
            default_path = _default_query_path(endpoint_name, index_name)
            candidates = [
                default_path,
                f"/api/2.0/vector-search/indexes/{index_name}/query",
            ]
            self._query_path = _probe_query_path(
                workspace_url=workspace_url_for_probe,
                bearer_token=self._token.access_token,
                candidate_paths=candidates,
                payload=_pick_payload(self._payload_spec),
                timeout_s=self._timeout_s,
            )
            logger.info("Selected query path: %s", self._query_path)

        # FastHttpUser's FastHttpSession does not expose a mutable `headers` attr in all
        # Locust versions. Keep our own default headers and pass them per-request.
        self._headers = {
            "Authorization": f"Bearer {self._token.access_token}",
            "Content-Type": "application/json",
        }

        # Optional TLS verify control (FastHttpUser uses geventhttpclient; keep simple).
        if _bool_env("VECTOR_SEARCH_INSECURE_SKIP_VERIFY", False):
            # FastHttpUser doesn't expose verify in the same way as requests;
            # Locust recommends configuring via environment/proxies. We keep this flag
            # as a documented knob even if it isn't applied here.
            pass

    def _maybe_refresh_token(self) -> None:
        if self._oauth is None:
            return
        if not self._token.is_expiring_soon(skew_s=30.0):
            return
        logger.info("Refreshing OAuth token (expiring soon)")
        self._token = _get_oauth_token(
            workspace_url=str(self._oauth["workspace_url"]),
            client_id=str(self._oauth["client_id"]),
            client_secret=str(self._oauth["client_secret"]),
            scope=str(self._oauth["scope"]),
            token_path=str(self._oauth["token_path"]),
            timeout_s=self._timeout_s,
        )
        self._headers["Authorization"] = f"Bearer {self._token.access_token}"

    def on_stop(self) -> None:
        logger.info("User on_stop")

    @task
    def query_vector_search(self) -> None:
        self._maybe_refresh_token()
        payload = _pick_payload(self._payload_spec)
        # `name=` groups all requests under a stable label in Locust stats.
        with self.client.get(
            self._query_path,
            json=payload,
            catch_response=True,
            headers=self._headers,
            timeout=self._timeout_s,
            name="vector_search.query",
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code in [429, 499]:
                # if hearder Retry-After is set, wait for that amount of time
                retry_after = (
                    response.headers.get("Retry-After")
                    or response.headers.get("retry-after")
                    or "3"
                )
                time.sleep(int(retry_after))
                response.failure(
                    f"Query failed: {response.status_code} {response.headers} {response.text}"
                )
            else:
                response.failure(
                    f"Query failed: {response.status_code} {response.headers} {response.text}"
                )
