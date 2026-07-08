"""Feedback loop for memory correctness.

Handles:
- mark_success: increment Bayesian alpha
- mark_failure: increment Bayesian beta, auto-silence after threshold
- observe_correction: supersede conflicting memories, create new memory
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from memory_correctness.extraction import (
    LLMExtractor,
    MetadataRepairAdapter,
    extract_correctness_metadata,
)
from memory_correctness.sidecar.base import SidecarStore
from memory_correctness.stores.base import MemoryStore


def mark_success(
    memory_ids: list[str],
    sidecar: SidecarStore,
) -> None:
    """Record successful use of memories."""
    now = datetime.now(timezone.utc).isoformat()

    for memory_id in memory_ids:
        resolved_id, meta = _resolve_sidecar_meta(memory_id, sidecar)
        if not meta:
            continue

        sidecar.update(resolved_id, {
            "success_count": meta.get("success_count", 0) + 1,
            "last_used_at": now,
        })


def mark_failure(
    memory_ids: list[str],
    sidecar: SidecarStore,
    auto_silence_threshold: int = 3,
) -> None:
    """Record failed use of memories."""
    now = datetime.now(timezone.utc).isoformat()

    for memory_id in memory_ids:
        resolved_id, meta = _resolve_sidecar_meta(memory_id, sidecar)
        if not meta:
            continue

        failure_count = meta.get("failure_count", 0) + 1

        patch: dict[str, Any] = {
            "failure_count": failure_count,
            "last_used_at": now,
        }

        if failure_count >= auto_silence_threshold and meta.get("success_count", 0) == 0:
            patch["status"] = "silent"

        sidecar.update(resolved_id, patch)


def observe_correction(
    user_id: str,
    feedback_text: str,
    used_memory_ids: list[str],
    sidecar: SidecarStore,
    backend: MemoryStore,
    extractor: LLMExtractor | None = None,
    repair_adapter: MetadataRepairAdapter | None = None,
) -> dict[str, Any]:
    """Process a user correction."""
    mark_failure(used_memory_ids, sidecar)

    new_meta = extract_correctness_metadata(
        feedback_text,
        user_id,
        extractor,
        repair_adapter=repair_adapter,
    )
    new_meta["source"] = "explicit_user_correction"
    new_meta["source_weight"] = 1.0
    new_meta["confidence"] = max(float(new_meta.get("confidence", 0.9)), 0.9)

    conflicts = sidecar.find_conflicts(
        user_id=user_id,
        subject=new_meta.get("subject"),
        predicate=new_meta.get("predicate"),
        scope=new_meta.get("scope"),
    )

    backend_result = backend.add(user_id=user_id, text=feedback_text, metadata=new_meta)

    new_meta["backend"] = backend.name
    new_meta["backend_memory_id"] = backend_result.get("id", "")
    new_meta["user_id"] = user_id
    new_meta["text"] = feedback_text
    new_id = sidecar.insert(new_meta)

    superseded_ids = []
    for old in conflicts:
        old_obj = old.get("object", "")
        new_obj = new_meta.get("object", "")
        if old_obj and new_obj and old_obj != new_obj:
            sidecar.update(old["id"], {"status": "superseded", "superseded_by": new_id})
            superseded_ids.append(old["id"])

    return {
        "new_memory_id": new_id,
        "superseded_ids": superseded_ids,
        "conflicts_found": len(conflicts),
    }


def _resolve_sidecar_meta(
    memory_id: str,
    sidecar: SidecarStore,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve either a sidecar ID or a normalized backend memory ID."""
    meta = sidecar.get_by_id(memory_id)
    if meta:
        return meta.get("id", memory_id), meta

    if ":" not in memory_id:
        return memory_id, None

    backend, backend_memory_id = memory_id.split(":", 1)
    meta = sidecar.get(backend=backend, backend_memory_id=backend_memory_id)
    if meta:
        return meta.get("id", memory_id), meta

    return memory_id, None
