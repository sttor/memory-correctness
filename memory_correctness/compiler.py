"""Main compiler: the central orchestrator for memory-correctness.

The MemoryCorrectnessCompiler chains together all pipeline stages:
    retrieve → normalize → hydrate → gate → conflict → score → pack → debug

Usage::

    from memory_correctness import MemoryCorrectnessCompiler
    from memory_correctness.stores.mem0 import Mem0Store

    compiler = MemoryCorrectnessCompiler(store=Mem0Store(client=mem0_client))

    result = compiler.compile(
        user_id="u1",
        message="Explain the architecture.",
        context={"project_id": "proj1", "domain": "tech"},
    )

By default, correctness metadata is persisted in ``memory-correctness.db``
(SQLite). To use Postgres or Redis, pass an explicit sidecar::

    from memory_correctness.sidecar.postgres import PostgresSidecar
    compiler = MemoryCorrectnessCompiler(
        store=store,
        sidecar=PostgresSidecar(dsn="postgresql://..."),
    )
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from memory_correctness.conflicts import resolve_conflicts
from memory_correctness.extraction import (
    LLMExtractor,
    MetadataRepairAdapter,
    extract_correctness_metadata,
)
from memory_correctness.feedback import (
    mark_failure,
    mark_success,
    observe_correction,
)
from memory_correctness.gates import hard_gate
from memory_correctness.models import (
    CompileResult,
    CompilerConfig,
    Memory,
    TaskFrame,
)
from memory_correctness.normalizer import (
    fallback_metadata,
    has_minimum_correctness_metadata,
    merge_memory_with_meta,
    normalize_provider_memory,
)
from memory_correctness.packer import pack_context, render_context
from memory_correctness.scoring import correctness_score
from memory_correctness.sidecar.base import SidecarStore
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.base import MemoryStore


class MemoryCorrectnessCompiler:
    """Post-retrieval correctness compiler for AI agent memory.

    Sits between the memory backend and the LLM context window.
    Validates, suppresses, scores, and packs memories so only
    correct memories enter the LLM context.
    """

    def __init__(
        self,
        store: MemoryStore,
        key: str | None = None,
        sidecar: SidecarStore | None = None,
        config: CompilerConfig | None = None,
        extractor: LLMExtractor | None = None,
        extraction_repair_adapter: MetadataRepairAdapter | None = None,
    ) -> None:
        self.store = store
        self.config = config or CompilerConfig()
        self.extractor = extractor
        self.extraction_repair_adapter = extraction_repair_adapter

        # Sidecar resolution order:
        # 1. Explicit sidecar parameter (user knows what they want)
        # 2. API key → RemoteSidecar (managed service)
        # 3. ENQUEUE_API_KEY env var → RemoteSidecar
        # 4. Default → SQLiteSidecar("memory-correctness.db")
        if sidecar is not None:
            self.sidecar = sidecar
        else:
            import os
            resolved_key = key or os.environ.get("ENQUEUE_API_KEY")
            if resolved_key:
                from memory_correctness.sidecar.remote import RemoteSidecar
                self.sidecar = RemoteSidecar(key=resolved_key)
            else:
                self.sidecar = SQLiteSidecar("memory-correctness.db")

    # -----------------------------------------------------------------
    # compile: the main pipeline
    # -----------------------------------------------------------------

    def compile(
        self,
        user_id: str,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> CompileResult:
        """Run the full correctness pipeline.

        Args:
            user_id: The user whose memories to compile.
            message: The current user message / query.
            context: Additional context (project_id, domain, risk,
                     token_budget, etc.).

        Returns:
            CompileResult with memory_context, selected, suppressed,
            and debug information.
        """
        ctx = context or {}
        task = self._build_task_frame(user_id, message, ctx)

        # --- Stage 1: Retrieve ---
        raw_memories = self.store.search(
            user_id=user_id,
            query=message,
            limit=task.limit,
            filters=task.filters,
        )

        # --- Stage 2: Normalize + Hydrate ---
        memories = []
        for raw in raw_memories:
            memory = normalize_provider_memory(raw, self.store.name, user_id)
            memory = self._hydrate(memory, user_id)
            memories.append(memory)

        # --- Stage 3: Hard Gates ---
        gate_config = {
            "low_confidence_threshold": self.config.low_confidence_threshold,
            "low_confidence_penalty": self.config.low_confidence_penalty,
            "inferred_normal_risk_penalty": self.config.inferred_normal_risk_penalty,
            "missing_metadata_penalty": self.config.missing_metadata_penalty,
            "low_metadata_quality_penalty": self.config.low_metadata_quality_penalty,
            "medium_metadata_quality_penalty": self.config.medium_metadata_quality_penalty,
            "require_structured_metadata": self.config.require_structured_metadata,
            "block_unstructured_high_risk": self.config.block_unstructured_high_risk,
            "block_low_quality_high_risk": self.config.block_low_quality_high_risk,
            "block_silent_memories": self.config.block_silent_memories,
        }

        protected: list[Memory] = []
        candidates: list[tuple[Memory, float]] = []  # (memory, gate_penalty)
        gate_reasons: dict[str, str] = {}
        suppressed: list[dict[str, Any]] = []

        for memory in memories:
            gate = hard_gate(memory, task, config=gate_config)

            if gate.action == "protect":
                protected.append(memory)
                gate_reasons[memory.id] = gate.reason
            elif gate.action == "pass":
                candidates.append((memory, 0.0))
                gate_reasons[memory.id] = gate.reason
            elif gate.action == "demote":
                candidates.append((memory, gate.penalty))
                gate_reasons[memory.id] = gate.reason
            else:
                # blocked
                suppressed.append({
                    "memory_id": memory.id,
                    "text": memory.text[:100],
                    "reason": gate.reason,
                })

        # --- Stage 4: Conflict Resolution ---
        candidate_memories = [m for m, _ in candidates]
        gate_penalties = {m.id: p for m, p in candidates}

        winners, conflict_suppressed = resolve_conflicts(
            candidate_memories,
            task,
            weights=self.config.weights,
            enable_semantic=self.config.enable_semantic_conflicts,
            predicate_modes=self.config.predicate_modes,
        )

        for cs in conflict_suppressed:
            mem = cs["memory"]
            suppressed.append({
                "memory_id": mem.id,
                "text": mem.text[:100],
                "reason": cs["reason"],
                "winner": cs.get("winner"),
                "similarity": cs.get("similarity"),
            })

        # --- Stage 5: Correctness Scoring ---
        scored: list[tuple[Memory, float]] = []
        scores_by_id: dict[str, float] = {}

        score_threshold = ctx.get("score_threshold", self.config.score_threshold)

        for memory in winners:
            gp = gate_penalties.get(memory.id, 0.0)
            score = correctness_score(
                memory,
                task,
                weights=self.config.weights,
                gate_penalty=gp,
            )

            if score >= score_threshold:
                scored.append((memory, score))
                scores_by_id[memory.id] = score
            else:
                suppressed.append({
                    "memory_id": memory.id,
                    "text": memory.text[:100],
                    "reason": "low_correctness_score",
                    "score": round(score, 4),
                    "threshold": score_threshold,
                })

        # --- Stage 6: Context Packing ---
        token_budget = ctx.get("token_budget", self.config.default_token_budget)

        selected = pack_context(
            protected=protected,
            scored=scored,
            token_budget=token_budget,
            mmr_lambda=self.config.mmr_lambda,
            enable_mmr=self.config.enable_mmr_packing,
        )

        # --- Build result ---
        memory_context = render_context(selected)
        selected_debug = [
            self._selected_trace(
                memory=m,
                scores_by_id=scores_by_id,
                gate_reasons=gate_reasons,
            )
            for m in selected
        ]

        return CompileResult(
            memory_context=memory_context,
            selected_memory_ids=[m.id for m in selected],
            selected=selected,
            suppressed=suppressed,
            debug={
                "selected": selected_debug,
                "suppressed": suppressed,
                "decision_trace": {
                    "selected": selected_debug,
                    "suppressed": suppressed,
                },
                "stats": {
                    "raw_count": len(raw_memories),
                    "after_gates": len(candidates),
                    "after_conflicts": len(winners),
                    "after_scoring": len(scored),
                    "selected_count": len(selected),
                    "suppressed_count": len(suppressed),
                    "token_budget": token_budget,
                },
            },
        )

    # -----------------------------------------------------------------
    # add_memory: add with optional metadata extraction
    # -----------------------------------------------------------------

    def add_memory(
        self,
        user_id: str,
        text: str,
        context: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a new memory with correctness metadata.

        If metadata is not provided and an LLM extractor is configured,
        metadata will be extracted from the text.
        """
        ctx = context or {}
        meta = metadata or {}

        # Extract metadata if not provided
        if not meta.get("subject") and self.extractor:
            extracted = extract_correctness_metadata(
                text,
                user_id,
                self.extractor,
                repair_adapter=self.extraction_repair_adapter,
            )
            meta = {**extracted, **meta}  # caller overrides take precedence

        scope = self._merged_scope(user_id, ctx, meta.get("scope"))
        meta = {**meta, "scope": scope}

        # Add to backend
        backend_result = self.store.add(
            user_id=user_id,
            text=text,
            metadata=meta,
        )

        # Add to sidecar
        sidecar_meta = {
            "backend": self.store.name,
            "backend_memory_id": backend_result.get("id", ""),
            "user_id": user_id,
            **meta,
        }
        meta_id = self.sidecar.insert(sidecar_meta)

        return {
            "memory_id": meta_id,
            "backend_memory_id": backend_result.get("id"),
            "metadata": sidecar_meta,
        }

    # -----------------------------------------------------------------
    # observe_feedback: handle user corrections
    # -----------------------------------------------------------------

    def observe_feedback(
        self,
        user_id: str,
        feedback: str,
        used_memory_ids: list[str],
    ) -> dict[str, Any]:
        """Process user feedback / correction.

        Marks used memories as failed and creates a new memory
        from the correction with highest authority.
        """
        return observe_correction(
            user_id=user_id,
            feedback_text=feedback,
            used_memory_ids=used_memory_ids,
            sidecar=self.sidecar,
            backend=self.store,
            extractor=self.extractor,
            repair_adapter=self.extraction_repair_adapter,
        )

    # -----------------------------------------------------------------
    # mark_success / mark_failure
    # -----------------------------------------------------------------

    def mark_success(self, memory_ids: list[str]) -> None:
        """Record successful use of memories."""
        mark_success(memory_ids, self.sidecar)

    def mark_failure(self, memory_ids: list[str]) -> None:
        """Record failed use of memories."""
        mark_failure(
            memory_ids,
            self.sidecar,
            auto_silence_threshold=self.config.auto_silence_failures,
        )

    # -----------------------------------------------------------------
    # backfill: batch metadata hydration
    # -----------------------------------------------------------------

    def backfill(
        self,
        user_id: str,
        limit: int = 1000,
    ) -> dict[str, Any]:
        """Batch-hydrate metadata for existing memories.

        Searches for memories and ensures each has sidecar metadata.
        Uses the configured extractor if available.
        """
        raw_memories = self.store.search(
            user_id=user_id,
            query="",
            limit=limit,
        )

        hydrated = 0
        skipped = 0

        for raw in raw_memories:
            memory = normalize_provider_memory(raw, self.store.name, user_id)

            existing = self.sidecar.get(
                backend=self.store.name,
                backend_memory_id=memory.backend_memory_id,
            )

            if existing:
                skipped += 1
                continue

            memory = self._hydrate(memory, user_id)
            hydrated += 1

        return {
            "total": len(raw_memories),
            "hydrated": hydrated,
            "skipped": skipped,
        }

    # -----------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------

    def _build_task_frame(
        self,
        user_id: str,
        message: str,
        context: dict[str, Any],
    ) -> TaskFrame:
        """Build a TaskFrame from the compile context."""
        return TaskFrame(
            user_id=user_id,
            message=message,
            now=datetime.now(timezone.utc),
            scope={
                k: v
                for k, v in context.items()
                if k
                not in (
                    "token_budget",
                    "limit",
                    "filters",
                    "score_threshold",
                    "risk",
                    "mmr_lambda",
                )
            },
            risk=context.get("risk", "normal"),
            score_threshold=context.get(
                "score_threshold", self.config.score_threshold
            ),
            token_budget=context.get(
                "token_budget", self.config.default_token_budget
            ),
            limit=context.get("limit", self.config.default_limit),
            filters=context.get("filters"),
            mmr_lambda=context.get("mmr_lambda", self.config.mmr_lambda),
        )

    def _hydrate(self, memory: Memory, user_id: str) -> Memory:
        """Hydrate a memory with sidecar metadata."""
        meta = self.sidecar.get(
            backend=memory.backend,
            backend_memory_id=memory.backend_memory_id,
        )

        if meta:
            return merge_memory_with_meta(memory, meta)

        # No sidecar entry — check if we need to create one
        if has_minimum_correctness_metadata(memory):
            self.sidecar.insert(self._sidecar_meta_from_memory(memory, user_id))
            return memory

        # Try lazy extraction if enabled
        if self.config.enable_lazy_extraction and self.extractor:
            extracted = extract_correctness_metadata(
                memory.text,
                user_id,
                self.extractor,
                repair_adapter=self.extraction_repair_adapter,
            )
        else:
            extracted = fallback_metadata(memory, user_id)

        # Preserve the memory's original scope — fallback should not override it
        if memory.scope:
            extracted["scope"] = memory.scope

        # Preserve other fields the normalizer already set from provider data
        if memory.status != "active":
            extracted["status"] = memory.status
        if memory.source != "unknown":
            extracted["source"] = memory.source
            extracted["source_weight"] = memory.source_weight
        if memory.confidence != 0.7:
            extracted["confidence"] = memory.confidence

        # Store in sidecar for future use
        sidecar_meta = self._sidecar_meta_from_memory(
            merge_memory_with_meta(memory, extracted),
            user_id,
        )
        self.sidecar.insert(sidecar_meta)

        return merge_memory_with_meta(memory, extracted)

    def _sidecar_meta_from_memory(
        self,
        memory: Memory,
        user_id: str,
    ) -> dict[str, Any]:
        """Build persisted correctness metadata for a normalized memory."""
        return {
            "backend": memory.backend,
            "backend_memory_id": memory.backend_memory_id,
            "user_id": user_id,
            "subject": memory.subject,
            "predicate": memory.predicate,
            "object": memory.object,
            "kind": memory.kind,
            "store": memory.store,
            "scope": memory.scope,
            "status": memory.status,
            "confidence": memory.confidence,
            "importance": memory.importance,
            "source": memory.source,
            "source_weight": memory.source_weight,
            "metadata_quality": getattr(memory, "metadata_quality", None),
            "valid_from": memory.valid_from.isoformat() if memory.valid_from else None,
            "valid_until": memory.valid_until.isoformat() if memory.valid_until else None,
            "success_count": memory.success_count,
            "failure_count": memory.failure_count,
            "superseded_by": memory.superseded_by,
            "evidence": memory.evidence,
            "created_at": memory.created_at.isoformat() if memory.created_at else None,
            "updated_at": memory.updated_at.isoformat() if memory.updated_at else None,
            "last_used_at": memory.last_used_at.isoformat() if memory.last_used_at else None,
        }

    def _merged_scope(
        self,
        user_id: str,
        context: dict[str, Any],
        extracted_scope: Any,
    ) -> dict[str, Any]:
        """Merge caller context with extractor/caller metadata scope."""
        scope = {"user_id": user_id}

        if isinstance(extracted_scope, dict):
            for key, value in extracted_scope.items():
                if value is not None:
                    scope[key] = value

        for key, value in context.items():
            if value is not None:
                scope[key] = value

        scope["user_id"] = user_id
        return scope

    def _selected_trace(
        self,
        *,
        memory: Memory,
        scores_by_id: dict[str, float],
        gate_reasons: dict[str, str],
    ) -> dict[str, Any]:
        score = scores_by_id.get(memory.id)
        protected = score is None and (
            memory.kind == "critical" or memory.store == "critical"
        )
        return {
            "memory_id": memory.id,
            "text": memory.text[:100],
            "kind": memory.kind,
            "source": memory.source,
            "confidence": memory.confidence,
            "metadata_quality": getattr(memory, "metadata_quality", None),
            "correctness_score": round(score, 4) if score is not None else None,
            "gate_reason": gate_reasons.get(memory.id),
            "selection_reason": (
                "protected_critical_memory"
                if protected
                else "score_above_threshold"
            ),
        }
