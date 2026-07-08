"""Hard gates for memory admission.

Gates are the first stage after normalization. They perform fast,
deterministic checks that block, protect, demote, or pass memories.

Improved over naive if/else by returning structured GateResult objects
with a 'demote' action for borderline cases.
"""
from __future__ import annotations

from memory_correctness.models import GateResult, Memory, TaskFrame


def hard_gate(
    memory: Memory, task: TaskFrame, *, config: dict | None = None
) -> GateResult:
    """Evaluate a single memory against hard gate rules.

    Returns a GateResult with one of four actions:
        block   - memory is dropped (dead, wrong scope, etc.)
        protect - memory bypasses scoring (critical memories)
        pass    - memory continues to scoring
        demote  - memory continues but gets a score penalty
    """
    cfg = config or {}
    low_conf_threshold = cfg.get("low_confidence_threshold", 0.2)
    low_conf_penalty = cfg.get("low_confidence_penalty", 0.25)
    inferred_penalty = cfg.get("inferred_normal_risk_penalty", 0.15)
    missing_metadata_penalty = cfg.get("missing_metadata_penalty", 0.35)
    low_quality_penalty = cfg.get("low_metadata_quality_penalty", 0.30)
    medium_quality_penalty = cfg.get("medium_metadata_quality_penalty", 0.10)
    require_structured_metadata = cfg.get("require_structured_metadata", True)
    block_unstructured_high_risk = cfg.get("block_unstructured_high_risk", True)
    block_low_quality_high_risk = cfg.get("block_low_quality_high_risk", True)
    block_silent_memories = cfg.get("block_silent_memories", True)

    # --- Hard blocks ---

    if memory.status == "deleted":
        return GateResult(action="block", reason="status_deleted")

    if memory.status == "superseded":
        return GateResult(
            action="block",
            reason=f"superseded_by:{memory.superseded_by or 'unknown'}",
        )

    if memory.status == "expired":
        return GateResult(action="block", reason="status_expired")

    # Temporal expiry
    if memory.valid_until is not None and memory.valid_until < task.now:
        return GateResult(action="block", reason="expired_valid_until")

    if memory.valid_from is not None and memory.valid_from > task.now:
        return GateResult(action="block", reason="not_yet_valid")

    # --- Scope checks ---

    mem_user = memory.scope.get("user_id")
    if mem_user and mem_user != task.user_id:
        return GateResult(action="block", reason="wrong_user")

    mem_project = memory.scope.get("project_id")
    task_project = task.scope.get("project_id")
    if mem_project and task_project and mem_project != task_project:
        return GateResult(action="block", reason="wrong_project")

    mem_domain = memory.scope.get("domain")
    task_domain = task.scope.get("domain")
    if mem_domain and task_domain and mem_domain != task_domain:
        return GateResult(action="block", reason="wrong_domain")

    mem_session = memory.scope.get("session_id")
    task_session = task.scope.get("session_id")
    if mem_session and task_session and mem_session != task_session:
        return GateResult(action="block", reason="wrong_session")

    # --- Protect critical memories ---

    if memory.kind == "critical" or memory.store == "critical":
        return GateResult(action="protect", reason="critical_memory")

    if memory.status == "silent":
        if block_silent_memories:
            return GateResult(action="block", reason="status_silent")
        return GateResult(
            action="demote",
            reason="status_silent",
            penalty=0.3,
        )

    # --- Metadata quality gates ---

    if require_structured_metadata and not _has_structured_metadata(memory):
        if task.risk == "high" and block_unstructured_high_risk:
            return GateResult(
                action="block",
                reason="missing_correctness_metadata",
            )
        return GateResult(
            action="demote",
            reason="missing_correctness_metadata",
            penalty=missing_metadata_penalty,
        )

    quality = getattr(memory, "metadata_quality", None)
    if quality in {"abstain", "low"}:
        reason = f"metadata_quality_{quality}"
        if task.risk == "high" and block_low_quality_high_risk:
            return GateResult(action="block", reason=reason)
        return GateResult(
            action="demote",
            reason=reason,
            penalty=low_quality_penalty,
        )

    if quality == "medium" and task.risk == "high":
        return GateResult(
            action="demote",
            reason="metadata_quality_medium",
            penalty=medium_quality_penalty,
        )

    # --- Source-based gates ---

    if memory.source == "inferred":
        if task.risk == "high":
            return GateResult(
                action="block",
                reason="inferred_blocked_high_risk",
            )
        if task.risk == "normal":
            return GateResult(
                action="demote",
                reason="inferred_demoted_normal_risk",
                penalty=inferred_penalty,
            )

    # --- Confidence check ---

    if memory.confidence < low_conf_threshold:
        return GateResult(
            action="demote",
            reason="low_confidence",
            penalty=low_conf_penalty,
        )

    return GateResult(action="pass", reason="passed_all_gates")


def _has_structured_metadata(memory: Memory) -> bool:
    """Return True when a memory has enough metadata for correctness checks."""
    return bool(
        memory.subject
        and memory.predicate
        and memory.object
        and memory.source
        and memory.source != "unknown"
    )
