"""Core data models for memory-correctness.

All internal representations, configuration objects, and result types.
Uses Pydantic v2 for validation and serialization.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Memory: the normalized internal representation of a memory candidate
# ---------------------------------------------------------------------------


class Memory(BaseModel):
    """Normalized memory object produced by the normalizer.

    Every provider result is converted into this internal model before
    entering the correctness pipeline.
    """

    # --- identity ---
    id: str = ""
    text: str = ""

    # --- provenance ---
    backend: str = ""
    backend_memory_id: str = ""

    # --- classification ---
    store: str = "semantic"  # episodic | semantic | critical
    kind: str = "fact"  # preference | fact | rule | correction | temporary | critical

    # --- triple ---
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None

    # --- scope ---
    scope: dict[str, Any] = Field(default_factory=dict)

    # --- lifecycle ---
    status: str = "active"  # active | silent | superseded | deleted | expired

    # --- confidence & importance ---
    confidence: float = 0.7
    importance: float = 0.5

    # --- source ---
    source: str = "unknown"
    # explicit_user_correction | explicit_user_statement | observed | inferred | unknown
    source_weight: float = 0.5

    # --- temporal ---
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_used_at: datetime | None = None

    # --- feedback ---
    success_count: int = 0
    failure_count: int = 0

    # --- conflict ---
    superseded_by: str | None = None

    # --- retrieval ---
    semantic_score: float = 0.0

    # --- evidence ---
    evidence: list[dict[str, Any]] = Field(default_factory=list)

    model_config = {"extra": "allow"}


# ---------------------------------------------------------------------------
# GateResult: structured output from the hard-gate stage
# ---------------------------------------------------------------------------


class GateResult(BaseModel):
    """Result of a hard-gate evaluation.

    Possible actions:
        block   – memory is removed from the pipeline
        protect – memory bypasses scoring, always selected (budget permitting)
        pass    – memory continues to scoring
        demote  – memory continues but receives a score penalty
    """

    action: str = "pass"  # block | protect | pass | demote
    reason: str = ""
    penalty: float = 0.0  # >0 only for 'demote'


# ---------------------------------------------------------------------------
# TaskFrame: internal representation of the current compile context
# ---------------------------------------------------------------------------


class TaskFrame(BaseModel):
    """Captures everything the correctness pipeline needs to know about
    the current invocation context."""

    user_id: str
    message: str = ""
    now: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Caller-supplied scope
    scope: dict[str, Any] = Field(default_factory=dict)

    # Risk level affects gate behaviour
    risk: str = "normal"  # low | normal | high

    # Scoring & packing
    score_threshold: float = 0.15
    token_budget: int = 700
    limit: int = 80
    filters: dict[str, Any] | None = None

    # MMR diversity parameter (1.0 = pure relevance, 0.0 = pure diversity)
    mmr_lambda: float = 0.7


# ---------------------------------------------------------------------------
# ScoringWeights: configurable weights for the correctness scorer
# ---------------------------------------------------------------------------


class ScoringWeights(BaseModel):
    """Weights for the two-phase correctness scoring model.

    Phase 1 weights must sum to 1.0 (base quality score).
    Phase 2 multipliers control penalty severity.
    """

    # --- Phase 1: base quality (must sum to 1.0) ---
    w_scope: float = 0.25
    w_authority: float = 0.25
    w_freshness: float = 0.12
    w_semantic: float = 0.13
    w_usage: float = 0.10
    w_evidence: float = 0.10
    w_importance: float = 0.05

    # --- Phase 2: penalty multipliers ---
    alpha_staleness: float = 0.6  # severity of staleness penalty
    beta_failure: float = 0.5  # severity of failure penalty

    # --- Authority model weights (log-linear) ---
    auth_source_weight: float = 1.5
    auth_confidence: float = 1.0
    auth_freshness: float = 0.8
    auth_scope_specificity: float = 0.7
    auth_correction_bonus: float = 1.0  # log-space bonus (~2.7x multiplier)
    auth_statement_bonus: float = 0.5  # log-space bonus (~1.6x multiplier)
    auth_failure_penalty: float = 0.3  # per failure in log-space
    auth_failure_cap: float = 1.5  # max total failure penalty

    # --- Half-lives for exponential staleness decay (days) ---
    halflife_temporary: float = 7.0
    halflife_preference: float = 90.0
    halflife_fact: float = 180.0
    halflife_rule: float = 365.0
    halflife_correction: float = 60.0
    halflife_critical: float = 1e6  # effectively infinite

    # --- Freshness reference (hours) ---
    freshness_reference_hours: float = 720.0  # 30 days

    # --- Conflict detection ---
    semantic_conflict_threshold: float = 0.85

    # --- Hybrid relevance calibration ---
    relevance_provider_weight: float = 0.65
    relevance_lexical_weight: float = 0.35
    provider_score_lexical_floor: float = 0.25

    def halflife_for_kind(self, kind: str) -> float:
        """Return the staleness half-life in days for a memory kind."""
        return {
            "temporary": self.halflife_temporary,
            "preference": self.halflife_preference,
            "fact": self.halflife_fact,
            "rule": self.halflife_rule,
            "correction": self.halflife_correction,
            "critical": self.halflife_critical,
        }.get(kind, self.halflife_fact)


# ---------------------------------------------------------------------------
# CompilerConfig: top-level configuration for the compiler
# ---------------------------------------------------------------------------


class CompilerConfig(BaseModel):
    """Full configuration for the MemoryCorrectnessCompiler."""

    # Scoring weights
    weights: ScoringWeights = Field(default_factory=ScoringWeights)

    # Gate thresholds
    low_confidence_threshold: float = 0.2
    low_confidence_penalty: float = 0.25
    inferred_normal_risk_penalty: float = 0.15
    missing_metadata_penalty: float = 0.35
    low_metadata_quality_penalty: float = 0.30
    medium_metadata_quality_penalty: float = 0.10
    require_structured_metadata: bool = True
    block_unstructured_high_risk: bool = True
    block_low_quality_high_risk: bool = True
    block_silent_memories: bool = True

    # Scoring threshold – memories below this are suppressed
    score_threshold: float = 0.15

    # Context packing
    default_token_budget: int = 700
    default_limit: int = 80
    mmr_lambda: float = 0.7

    # Feature flags
    enable_semantic_conflicts: bool = True
    enable_mmr_packing: bool = True
    enable_lazy_extraction: bool = False  # requires LLM extractor

    # Auto-silence threshold
    auto_silence_failures: int = 3

    # Predicate conflict behaviour. Values: "exclusive" | "additive".
    predicate_modes: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# CompileResult: output of compiler.compile()
# ---------------------------------------------------------------------------


class CompileResult(BaseModel):
    """Result returned by MemoryCorrectnessCompiler.compile()."""

    memory_context: str = ""
    selected_memory_ids: list[str] = Field(default_factory=list)
    selected: list[Memory] = Field(default_factory=list)
    suppressed: list[dict[str, Any]] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Utility: clamp
# ---------------------------------------------------------------------------


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp a value to [lo, hi]."""
    if math.isnan(value):
        return lo
    return max(lo, min(hi, value))
