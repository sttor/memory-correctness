"""Normalize raw provider results into Memory objects."""
from __future__ import annotations

import uuid
import json
from datetime import datetime, timezone
from typing import Any

from memory_correctness.models import Memory
from memory_correctness.taxonomy import (
    normalize_correctness_metadata,
    normalize_scope,
    source_weight_for,
)


def normalize_provider_memory(
    raw: dict[str, Any],
    backend: str,
    user_id: str,
) -> Memory:
    """Convert a raw provider result dict into a normalized Memory.

    Handles provider-specific field names:
    - Mem0: 'memory' field for text
    - Zep: 'fact' field for text
    - Supermemory: 'content' field for text
    - MemPalace: 'verbatim' field for text
    - Default: 'text' field
    """
    backend_id = str(raw.get("id", ""))

    text = (
        raw.get("text")
        or raw.get("memory")
        or raw.get("fact")
        or raw.get("content")
        or raw.get("verbatim")
        or ""
    )

    metadata = normalize_correctness_metadata(
        _coerce_metadata(raw.get("metadata", {})),
        user_id=user_id,
        force_user_id=False,
    )

    # Parse timestamps
    created_at = _parse_ts(
        raw.get("created_at") or metadata.get("created_at")
    )
    updated_at = _parse_ts(
        raw.get("updated_at") or metadata.get("updated_at")
    )
    valid_from = _parse_ts(
        raw.get("valid_from")
        or metadata.get("valid_from")
        or metadata.get("valid_at")
    )
    valid_until = _parse_ts(
        raw.get("valid_until")
        or metadata.get("valid_until")
        or metadata.get("expired_at")
    )

    return Memory(
        id=(
            f"{backend}:{backend_id}"
            if backend_id
            else f"{backend}:{uuid.uuid4().hex[:12]}"
        ),
        text=text,
        backend=backend,
        backend_memory_id=backend_id,
        store=metadata.get("store", "semantic"),
        kind=metadata.get("kind", "fact"),
        subject=metadata.get("subject"),
        predicate=metadata.get("predicate"),
        object=metadata.get("object"),
        scope=normalize_scope(metadata.get("scope"), user_id=user_id),
        status=metadata.get("status", "active"),
        confidence=float(metadata.get("confidence", 0.7)),
        importance=float(metadata.get("importance", 0.5)),
        source=metadata.get("source", "unknown"),
        source_weight=_source_weight(metadata.get("source", "unknown")),
        valid_from=valid_from,
        valid_until=valid_until,
        created_at=created_at,
        updated_at=updated_at or created_at,
        last_used_at=_parse_ts(metadata.get("last_used_at")),
        success_count=int(metadata.get("success_count", 0)),
        failure_count=int(metadata.get("failure_count", 0)),
        superseded_by=metadata.get("superseded_by"),
        semantic_score=float(raw.get("score", 0.0)),
        evidence=metadata.get("evidence", []),
        **_extra_metadata_fields(metadata),
    )


def merge_memory_with_meta(
    memory: Memory, meta: dict[str, Any]
) -> Memory:
    """Merge sidecar metadata into a normalized memory.

    Sidecar fields override provider fields where present.
    """
    meta = normalize_correctness_metadata(meta)
    updates: dict[str, Any] = {}
    for field in [
        "subject",
        "predicate",
        "object",
        "status",
        "confidence",
        "importance",
        "source",
        "source_weight",
        "success_count",
        "failure_count",
        "superseded_by",
        "kind",
        "store",
    ]:
        if field in meta and meta[field] is not None:
            updates[field] = meta[field]

    if "scope" in meta or "scope_json" in meta:
        scope_raw = meta.get("scope") or meta.get("scope_json", "{}")
        if isinstance(scope_raw, str):
            try:
                scope_raw = json.loads(scope_raw)
            except (json.JSONDecodeError, TypeError):
                scope_raw = {}
        updates["scope"] = {**memory.scope, **scope_raw}

    if "evidence" in meta or "evidence_json" in meta:
        ev_raw = meta.get("evidence") or meta.get("evidence_json", "[]")
        if isinstance(ev_raw, str):
            try:
                ev_raw = json.loads(ev_raw)
            except (json.JSONDecodeError, TypeError):
                ev_raw = []
        updates["evidence"] = ev_raw

    for ts_field in [
        "valid_from",
        "valid_until",
        "created_at",
        "updated_at",
        "last_used_at",
    ]:
        if ts_field in meta and meta[ts_field] is not None:
            updates[ts_field] = _parse_ts(meta[ts_field]) or getattr(
                memory, ts_field
            )

    if updates:
        return memory.model_copy(update=updates)
    return memory


def has_minimum_correctness_metadata(memory: Memory) -> bool:
    """Check if a memory has enough correctness metadata to skip extraction."""
    return bool(
        memory.subject
        and memory.predicate
        and memory.scope
        and memory.source != "unknown"
        and memory.status
    )


def fallback_metadata(
    memory: Memory, user_id: str
) -> dict[str, Any]:
    """Generate conservative fallback metadata for memories without extraction."""
    return {
        "subject": None,
        "predicate": None,
        "object": None,
        "scope": {"user_id": user_id},
        "status": "active",
        "confidence": 0.5,
        "importance": 0.5,
        "source": "unknown",
        "source_weight": 0.3,
    }


def _source_weight(source: str) -> float:
    """Deterministic source weight based on provenance."""
    return source_weight_for(source)


def _coerce_metadata(metadata: Any) -> dict[str, Any]:
    """Decode provider metadata into a mapping when possible."""
    if metadata is None:
        return {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (json.JSONDecodeError, TypeError):
            return {}
    if not isinstance(metadata, dict):
        return {}

    coerced = dict(metadata)
    for key in ("scope", "evidence"):
        if key in coerced and isinstance(coerced[key], str):
            try:
                coerced[key] = json.loads(coerced[key])
            except (json.JSONDecodeError, TypeError):
                coerced[key] = {} if key == "scope" else []

    return coerced


def _coerce_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _extra_metadata_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    known = {
        "store",
        "kind",
        "subject",
        "predicate",
        "object",
        "scope",
        "status",
        "confidence",
        "importance",
        "source",
        "source_weight",
        "created_at",
        "updated_at",
        "valid_from",
        "valid_until",
        "valid_at",
        "expired_at",
        "last_used_at",
        "success_count",
        "failure_count",
        "superseded_by",
        "evidence",
    }
    return {
        key: value
        for key, value in metadata.items()
        if isinstance(key, str) and key not in known
    }


def _parse_ts(value: Any) -> datetime | None:
    """Parse a timestamp from various formats."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        for fmt in (
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
        ):
            try:
                dt = datetime.strptime(value, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except ValueError:
                continue
    return None
