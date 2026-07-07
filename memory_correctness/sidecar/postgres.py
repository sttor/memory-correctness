"""PostgreSQL sidecar metadata store.

Requires psycopg2: pip install psycopg2-binary
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from memory_correctness.scope import scopes_overlap
from memory_correctness.sidecar.base import SidecarStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_correctness_meta (
    id TEXT PRIMARY KEY,
    backend TEXT NOT NULL,
    backend_memory_id TEXT NOT NULL,
    user_id TEXT NOT NULL,

    subject TEXT,
    predicate TEXT,
    object TEXT,

    kind TEXT DEFAULT 'fact',
    store TEXT DEFAULT 'semantic',

    scope JSONB NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active',

    confidence DOUBLE PRECISION DEFAULT 0.7,
    importance DOUBLE PRECISION DEFAULT 0.5,

    source TEXT DEFAULT 'unknown',
    source_weight DOUBLE PRECISION DEFAULT 0.5,

    valid_from TIMESTAMPTZ,
    valid_until TIMESTAMPTZ,

    success_count INTEGER DEFAULT 0,
    failure_count INTEGER DEFAULT 0,

    superseded_by TEXT,
    evidence JSONB DEFAULT '[]',

    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    last_used_at TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_backend_memory
ON memory_correctness_meta(backend, backend_memory_id);

CREATE INDEX IF NOT EXISTS idx_user_subject_predicate
ON memory_correctness_meta(user_id, subject, predicate);

CREATE INDEX IF NOT EXISTS idx_status
ON memory_correctness_meta(status);
"""

_ALLOWED_COLUMNS = frozenset({
    "subject", "predicate", "object", "kind", "store",
    "scope", "status", "confidence", "importance",
    "source", "source_weight", "valid_from", "valid_until",
    "success_count", "failure_count", "superseded_by",
    "evidence", "updated_at", "last_used_at",
})


class PostgresSidecar(SidecarStore):
    """PostgreSQL-backed sidecar metadata store.

    Args:
        dsn: PostgreSQL connection string.
        conn: Existing psycopg2 connection (alternative to dsn).
    """

    def __init__(
        self,
        dsn: str | None = None,
        conn: Any | None = None,
    ) -> None:
        if conn is not None:
            self._conn = conn
        elif dsn:
            try:
                import psycopg2
            except ImportError as exc:
                raise ImportError(
                    "psycopg2 is required for PostgresSidecar. "
                    "Install it with: pip install psycopg2-binary"
                ) from exc
            self._conn = psycopg2.connect(dsn)
        else:
            raise ValueError("Either dsn or conn must be provided")

        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(_SCHEMA)
        self._conn.commit()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def get(self, backend: str, backend_memory_id: str) -> dict[str, Any] | None:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM memory_correctness_meta WHERE backend = %s AND backend_memory_id = %s",
                (backend, backend_memory_id),
            )
            row = cur.fetchone()
            if not row:
                return None
            columns = [desc[0] for desc in cur.description]
            return dict(zip(columns, row))

    def get_by_id(self, meta_id: str) -> dict[str, Any] | None:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM memory_correctness_meta WHERE id = %s",
                (meta_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            columns = [desc[0] for desc in cur.description]
            return dict(zip(columns, row))

    def insert(self, metadata: dict[str, Any]) -> str:
        existing = self.get(
            backend=metadata.get("backend", ""),
            backend_memory_id=metadata.get("backend_memory_id", ""),
        )
        if existing:
            meta_id = existing["id"]
            patch = _patch_from_metadata(metadata)
            if patch:
                self.update(meta_id, patch)
            return meta_id

        meta_id = metadata.get("id") or f"mc_{uuid.uuid4().hex[:12]}"
        now = self._now_iso()

        scope = json.dumps(metadata.get("scope", {}))
        evidence = json.dumps(metadata.get("evidence", []))

        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memory_correctness_meta (
                    id, backend, backend_memory_id, user_id,
                    subject, predicate, object,
                    kind, store,
                    scope, status,
                    confidence, importance,
                    source, source_weight,
                    valid_from, valid_until,
                    success_count, failure_count,
                    superseded_by, evidence,
                    created_at, updated_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s::jsonb, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s::jsonb, %s, %s
                )
                """,
                (
                    meta_id,
                    metadata.get("backend", ""),
                    metadata.get("backend_memory_id", ""),
                    metadata.get("user_id", ""),
                    metadata.get("subject"),
                    metadata.get("predicate"),
                    metadata.get("object"),
                    metadata.get("kind", "fact"),
                    metadata.get("store", "semantic"),
                    scope,
                    metadata.get("status", "active"),
                    metadata.get("confidence", 0.7),
                    metadata.get("importance", 0.5),
                    metadata.get("source", "unknown"),
                    metadata.get("source_weight", 0.5),
                    metadata.get("valid_from"),
                    metadata.get("valid_until"),
                    metadata.get("success_count", 0),
                    metadata.get("failure_count", 0),
                    metadata.get("superseded_by"),
                    evidence,
                    metadata.get("created_at", now),
                    metadata.get("updated_at", now),
                ),
            )
        self._conn.commit()
        return meta_id

    def update(self, meta_id: str, patch: dict[str, Any]) -> None:
        patch["updated_at"] = self._now_iso()

        if "scope" in patch:
            patch["scope"] = json.dumps(patch["scope"])
        if "evidence" in patch:
            patch["evidence"] = json.dumps(patch["evidence"])

        set_clauses = []
        values = []
        for key, value in patch.items():
            if key not in _ALLOWED_COLUMNS:
                raise ValueError(f"Column '{key}' is not allowed in updates")
            set_clauses.append(f"{key} = %s")
            values.append(value)

        values.append(meta_id)

        with self._conn.cursor() as cur:
            cur.execute(
                f"UPDATE memory_correctness_meta SET {', '.join(set_clauses)} WHERE id = %s",
                values,
            )
        self._conn.commit()

    def find_conflicts(
        self,
        user_id: str,
        subject: str | None,
        predicate: str | None,
        scope: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not subject or not predicate:
            return []

        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM memory_correctness_meta
                WHERE user_id = %s AND subject = %s AND predicate = %s
                AND status = 'active'
                """,
                (user_id, subject, predicate),
            )
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description]
            conflicts = [dict(zip(columns, row)) for row in rows]

        if scope is None:
            return conflicts

        return [
            row for row in conflicts
            if scopes_overlap(_decode_json(row.get("scope"), {}), scope)
        ]

    def list_for_user(
        self,
        user_id: str,
        backend: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM memory_correctness_meta WHERE user_id = %s"
        params: list[Any] = [user_id]

        if backend:
            query += " AND backend = %s"
            params.append(backend)
        if status:
            query += " AND status = %s"
            params.append(status)

        query += " ORDER BY updated_at DESC LIMIT %s"
        params.append(limit)

        with self._conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in rows]

    def sweep(
        self,
        *,
        terminal_age_days: int = 30,
    ) -> dict[str, Any]:
        """Remove terminal-state rows older than *terminal_age_days*."""
        with self._conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM memory_correctness_meta
                WHERE status IN ('superseded', 'silent', 'deleted', 'expired')
                  AND updated_at < NOW() - INTERVAL '%s days'
                """,
                (terminal_age_days,),
            )
            removed = cur.rowcount
        self._conn.commit()
        return {"removed": removed}

    def close(self) -> None:
        self._conn.close()


def _decode_json(value: Any, default: Any) -> Any:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return value if value is not None else default

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default


def _patch_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    patch: dict[str, Any] = {}

    for field in [
        "subject",
        "predicate",
        "object",
        "kind",
        "store",
        "confidence",
        "importance",
        "source",
        "source_weight",
        "valid_from",
        "valid_until",
        "superseded_by",
        "last_used_at",
        "scope",
        "evidence",
    ]:
        if field in metadata and metadata[field] is not None:
            patch[field] = metadata[field]

    for field in ["success_count", "failure_count"]:
        if field in metadata:
            patch[field] = metadata[field]

    return patch
