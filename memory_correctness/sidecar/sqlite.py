"""SQLite sidecar metadata store.

The default sidecar for local and OSS usage.  No external database
required - just a local file.
"""
from __future__ import annotations

import json
import sqlite3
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

    scope_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active',

    confidence REAL DEFAULT 0.7,
    importance REAL DEFAULT 0.5,

    source TEXT DEFAULT 'unknown',
    source_weight REAL DEFAULT 0.5,

    valid_from TEXT,
    valid_until TEXT,

    success_count INTEGER DEFAULT 0,
    failure_count INTEGER DEFAULT 0,

    superseded_by TEXT,
    evidence_json TEXT DEFAULT '[]',

    created_at TEXT,
    updated_at TEXT,
    last_used_at TEXT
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
    "scope_json", "status", "confidence", "importance",
    "source", "source_weight", "valid_from", "valid_until",
    "success_count", "failure_count", "superseded_by",
    "evidence_json", "updated_at", "last_used_at", "scope", "evidence",
})


class SQLiteSidecar(SidecarStore):
    """SQLite-backed sidecar metadata store.

    Args:
        db_path: Path to the SQLite database file.
                 Use ":memory:" for in-memory testing.
    """

    def __init__(self, db_path: str = "memory_correctness.db") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    # ---- CRUD ----

    def get(self, backend: str, backend_memory_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM memory_correctness_meta WHERE backend = ? AND backend_memory_id = ?",
            (backend, backend_memory_id),
        ).fetchone()
        return dict(row) if row else None

    def get_by_id(self, meta_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM memory_correctness_meta WHERE id = ?",
            (meta_id,),
        ).fetchone()
        return dict(row) if row else None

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

        scope_json = json.dumps(metadata.get("scope", {}))
        evidence_json = json.dumps(metadata.get("evidence", []))

        self._conn.execute(
            """
            INSERT INTO memory_correctness_meta (
                id, backend, backend_memory_id, user_id,
                subject, predicate, object,
                kind, store,
                scope_json, status,
                confidence, importance,
                source, source_weight,
                valid_from, valid_until,
                success_count, failure_count,
                superseded_by, evidence_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                scope_json,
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
                evidence_json,
                metadata.get("created_at", now),
                metadata.get("updated_at", now),
            ),
        )
        self._conn.commit()
        return meta_id

    def update(self, meta_id: str, patch: dict[str, Any]) -> None:
        patch["updated_at"] = self._now_iso()

        # Handle JSON fields
        if "scope" in patch:
            patch["scope_json"] = json.dumps(patch.pop("scope"))
        if "evidence" in patch:
            patch["evidence_json"] = json.dumps(patch.pop("evidence"))

        set_clauses = []
        values = []
        for key, value in patch.items():
            if key not in _ALLOWED_COLUMNS:
                raise ValueError(f"Column '{key}' is not allowed in updates")
            set_clauses.append(f"{key} = ?")
            values.append(value)

        values.append(meta_id)

        self._conn.execute(
            f"UPDATE memory_correctness_meta SET {', '.join(set_clauses)} WHERE id = ?",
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

        rows = self._conn.execute(
            """
            SELECT * FROM memory_correctness_meta
            WHERE user_id = ? AND subject = ? AND predicate = ?
            AND status = 'active'
            """,
            (user_id, subject, predicate),
        ).fetchall()

        conflicts = [dict(row) for row in rows]
        if scope is None:
            return conflicts

        return [
            row for row in conflicts
            if scopes_overlap(_decode_json(row.get("scope_json"), {}), scope)
        ]

    def list_for_user(
        self,
        user_id: str,
        backend: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM memory_correctness_meta WHERE user_id = ?"
        params: list[Any] = [user_id]

        if backend:
            query += " AND backend = ?"
            params.append(backend)
        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def sweep(
        self,
        *,
        terminal_age_days: int = 30,
    ) -> dict[str, Any]:
        """Remove terminal-state rows older than *terminal_age_days*."""
        cutoff = f"-{terminal_age_days} days"
        cursor = self._conn.execute(
            """
            DELETE FROM memory_correctness_meta
            WHERE status IN ('superseded', 'silent', 'deleted', 'expired')
              AND updated_at < datetime('now', ?)
            """,
            (cutoff,),
        )
        self._conn.commit()
        return {"removed": cursor.rowcount}

    def close(self) -> None:
        self._conn.close()


def _decode_json(value: Any, default: Any) -> Any:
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
