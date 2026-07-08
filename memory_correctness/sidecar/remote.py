"""Remote sidecar — managed correctness metadata via the Enqueue AI API.

When a user provides an API key to MemoryCorrectnessCompiler, this
sidecar is automatically initialized. It stores correctness metadata
on Enqueue AI's managed infrastructure, enabling cross-device,
multi-agent, and team-wide memory correctness without any local state.

Usage::

    # Auto-initialized when key is provided:
    compiler = MemoryCorrectnessCompiler(
        store=Mem0Store(client=mem0),
        key="sk-abcdef...",
    )

    # Or explicitly:
    from memory_correctness.sidecar.remote import RemoteSidecar
    sidecar = RemoteSidecar(key="sk-abcdef...")
    compiler = MemoryCorrectnessCompiler(store=store, sidecar=sidecar)
"""
from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from memory_correctness.sidecar.base import SidecarStore

_DEFAULT_BASE_URL = "https://api.enqueueai.com"
_API_VERSION = "v1"
_TIMEOUT = 10  # seconds


class RemoteSidecar(SidecarStore):
    """HTTP-based sidecar backed by Enqueue AI's managed service.

    All correctness metadata is stored remotely, enabling:
    - Cross-device persistence (no local files)
    - Multi-agent shared correctness state
    - Team-wide memory governance
    - Automatic backups and high availability

    Args:
        key: Enqueue AI API key (starts with ``sk-``).
        base_url: API base URL. Defaults to ``https://api.enqueueai.com``
                  or the ``ENQUEUE_API_URL`` environment variable.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        key: str,
        base_url: str | None = None,
        timeout: int = _TIMEOUT,
    ) -> None:
        if not key:
            raise ValueError(
                "API key is required for RemoteSidecar. "
                "Get your key at https://enqueueai.com"
            )
        self._key = key
        self._base_url = (
            base_url
            or os.environ.get("ENQUEUE_API_URL")
            or _DEFAULT_BASE_URL
        ).rstrip("/")
        self._timeout = timeout

    # ── HTTP helpers ──────────────────────────────────────────

    def _url(self, path: str) -> str:
        return f"{self._base_url}/{_API_VERSION}/memory-correctness{path}"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "User-Agent": "memory-correctness-python/0.1.0",
        }

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Make an HTTP request to the Enqueue AI API."""
        url = self._url(path)
        data = json.dumps(body).encode("utf-8") if body else None

        req = Request(
            url,
            data=data,
            headers=self._headers(),
            method=method,
        )

        try:
            with urlopen(req, timeout=self._timeout) as resp:
                resp_body = resp.read().decode("utf-8")
                if resp_body:
                    return json.loads(resp_body)
                return None
        except HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else ""
            if e.code == 404:
                return None
            raise RemoteSidecarError(
                f"API error {e.code}: {error_body}"
            ) from e
        except URLError as e:
            raise RemoteSidecarError(
                f"Connection error: {e.reason}. "
                f"Check your network or API URL ({self._base_url})."
            ) from e

    # ── SidecarStore interface ────────────────────────────────

    def get(
        self, backend: str, backend_memory_id: str
    ) -> dict[str, Any] | None:
        """GET /v1/memory-correctness/meta?backend=...&backend_memory_id=..."""
        query = urlencode({
            "backend": backend,
            "backend_memory_id": backend_memory_id,
        })
        result = self._request(
            "GET",
            f"/meta?{query}",
        )
        return result if result else None

    def get_by_id(self, meta_id: str) -> dict[str, Any] | None:
        """GET /v1/memory-correctness/meta/{meta_id}"""
        return self._request("GET", f"/meta/{quote(meta_id, safe='')}")

    def insert(self, metadata: dict[str, Any]) -> str:
        """POST /v1/memory-correctness/meta"""
        result = self._request("POST", "/meta", body=metadata)
        if result and "id" in result:
            return result["id"]
        return metadata.get("id", "")

    def update(self, meta_id: str, patch: dict[str, Any]) -> None:
        """PATCH /v1/memory-correctness/meta/{meta_id}"""
        self._request("PATCH", f"/meta/{quote(meta_id, safe='')}", body=patch)

    def find_conflicts(
        self,
        user_id: str,
        subject: str | None,
        predicate: str | None,
        scope: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """POST /v1/memory-correctness/conflicts"""
        if not subject or not predicate:
            return []

        result = self._request(
            "POST",
            "/conflicts",
            body={
                "user_id": user_id,
                "subject": subject,
                "predicate": predicate,
                "scope": scope or {},
            },
        )
        if result and isinstance(result, dict):
            return result.get("conflicts", [])
        if isinstance(result, list):
            return result
        return []

    def list_for_user(
        self,
        user_id: str,
        backend: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """GET /v1/memory-correctness/meta/user/{user_id}"""
        params: dict[str, Any] = {"limit": limit}
        if backend:
            params["backend"] = backend
        if status:
            params["status"] = status

        query = urlencode(params)
        result = self._request(
            "GET",
            f"/meta/user/{quote(user_id, safe='')}?{query}",
        )

        if result and isinstance(result, dict):
            return result.get("items", [])
        if isinstance(result, list):
            return result
        return []

    def sweep(
        self,
        *,
        terminal_age_days: int = 30,
    ) -> dict[str, Any]:
        """POST /v1/memory-correctness/sweep"""
        result = self._request(
            "POST",
            "/sweep",
            body={"terminal_age_days": terminal_age_days},
        )
        return result or {"removed": 0}

    def close(self) -> None:
        """No-op for HTTP-based sidecar."""
        pass


class RemoteSidecarError(Exception):
    """Raised when the Enqueue AI API returns an error."""
    pass
