"""Correctness scoring functions.

Implements a research-grade scoring pipeline with:
- Two-phase correctness scoring (quality base x penalty multiplier)
- Log-linear authority model with sigmoid calibration
- Beta-Binomial Bayesian usage scoring
- Exponential decay staleness with kind-specific half-lives
- Hyperbolic freshness discounting
- Evidence chain scoring
- Hierarchical scope scoring
"""
from __future__ import annotations

import math
from datetime import datetime

from memory_correctness.models import (
    Memory,
    ScoringWeights,
    TaskFrame,
    clamp,
)
from memory_correctness.relevance import hybrid_relevance_score
from memory_correctness.scope import task_scope_specificity


# ---------------------------------------------------------------------------
# Top-level: correctness score
# ---------------------------------------------------------------------------


def correctness_score(
    memory: Memory,
    task: TaskFrame,
    weights: ScoringWeights | None = None,
    gate_penalty: float = 0.0,
) -> float:
    """Compute the final correctness score for a memory candidate.

    Two-phase model:
        Phase 1: base quality = weighted sum of component scores (Sigma_w = 1.0)
        Phase 2: penalty = multiplicative decay from staleness & failures

        final = base_quality x penalty_multiplier - gate_penalty

    This ensures the score stays in [0, 1] without clamping artifacts.
    Grounded in BM25F-style field normalization with multiplicative
    document-level penalties.
    """
    w = weights or ScoringWeights()

    # --- Phase 1: base quality score ---
    s_scope = scope_score(memory, task)
    s_authority = authority_score(memory, task, w)
    s_freshness = freshness_score(memory, task, w)
    s_semantic = hybrid_relevance_score(memory, task, w)
    s_usage = usage_score(memory)
    s_evidence = evidence_score(memory, task.now)
    s_importance = memory.importance

    base_quality = (
        w.w_scope * s_scope
        + w.w_authority * s_authority
        + w.w_freshness * s_freshness
        + w.w_semantic * s_semantic
        + w.w_usage * s_usage
        + w.w_evidence * s_evidence
        + w.w_importance * s_importance
    )

    # --- Phase 2: penalty multiplier ---
    p_staleness = staleness_penalty(memory, task, w)
    p_failure = failure_penalty(memory)

    penalty_multiplier = (1.0 - w.alpha_staleness * p_staleness) * (
        1.0 - w.beta_failure * p_failure
    )
    penalty_multiplier = max(penalty_multiplier, 0.0)

    final = base_quality * penalty_multiplier - gate_penalty
    return clamp(final)


# ---------------------------------------------------------------------------
# Authority score: log-linear model with sigmoid output
# ---------------------------------------------------------------------------


def authority_score(
    memory: Memory,
    task: TaskFrame,
    weights: ScoringWeights | None = None,
) -> float:
    """Compute authority score using a log-linear (maximum entropy) model.

    Instead of a simple weighted sum, features are combined in log-space
    and passed through a sigmoid for calibrated [0, 1] output.

    This captures multiplicative interactions: a trusted source with
    high confidence gets a *multiplicative* (not just additive) boost.
    """
    w = weights or ScoringWeights()

    features = {
        "source_weight": (
            memory.source_weight,
            w.auth_source_weight,
        ),
        "confidence": (memory.confidence, w.auth_confidence),
        "freshness": (
            freshness_score(memory, task, w),
            w.auth_freshness,
        ),
        "scope_specificity": (
            task_scope_specificity(memory.scope, task.scope),
            w.auth_scope_specificity,
        ),
    }

    log_score = sum(
        weight * math.log(max(value, 1e-6))
        for value, weight in features.values()
    )

    # Additive bonuses in log-space = multiplicative in probability space
    if memory.source == "explicit_user_correction":
        log_score += w.auth_correction_bonus
    elif memory.source == "explicit_user_statement":
        log_score += w.auth_statement_bonus

    # Failure penalty
    log_score -= min(
        memory.failure_count * w.auth_failure_penalty,
        w.auth_failure_cap,
    )

    # Sigmoid calibration
    return _sigmoid(log_score)


# ---------------------------------------------------------------------------
# Scope score: hierarchical matching
# ---------------------------------------------------------------------------


def scope_score(memory: Memory, task: TaskFrame) -> float:
    """Score how well a memory's scope matches the task context.

    Hierarchical: user > project > domain.  A base score of 0.2 is
    given for existing in the system at all.
    """
    score = 0.2

    if memory.scope.get("user_id") == task.user_id:
        score += 0.3

    mem_project = memory.scope.get("project_id")
    task_project = task.scope.get("project_id")
    if mem_project and task_project and mem_project == task_project:
        score += 0.3

    mem_domain = memory.scope.get("domain")
    task_domain = task.scope.get("domain")
    if mem_domain and task_domain and mem_domain == task_domain:
        score += 0.2

    return clamp(score)


def scope_specificity_score(memory: Memory) -> float:
    """Score how specific a memory's scope is.

    More specific scopes (user + project + domain + session) get higher
    authority because they represent more targeted knowledge.
    """
    scope = memory.scope or {}
    specificity = 0.0

    if scope.get("user_id"):
        specificity += 0.3
    if scope.get("project_id"):
        specificity += 0.3
    if scope.get("domain"):
        specificity += 0.2
    if scope.get("session_id"):
        specificity += 0.2

    return clamp(specificity)


# ---------------------------------------------------------------------------
# Freshness score: hyperbolic time discount
# ---------------------------------------------------------------------------


def freshness_score(
    memory: Memory,
    task: TaskFrame,
    weights: ScoringWeights | None = None,
) -> float:
    """Compute freshness using hyperbolic time discounting.

    f(age) = 1 / (1 + age_hours / reference_hours)

    Properties:
        - age=0       -> 1.0
        - age=30 days -> 0.5  (with default reference=720h)
        - age=90 days -> 0.25
        - Smooth, monotonically decreasing
        - Never reaches zero (old memories retain some freshness)
    """
    w = weights or ScoringWeights()

    if not memory.updated_at:
        return 0.3  # unknown age = conservative

    delta = task.now - memory.updated_at
    age_hours = max(delta.total_seconds() / 3600.0, 0.0)

    return 1.0 / (1.0 + age_hours / w.freshness_reference_hours)


# ---------------------------------------------------------------------------
# Staleness penalty: exponential decay with kind-specific half-lives
# ---------------------------------------------------------------------------


def staleness_penalty(
    memory: Memory,
    task: TaskFrame,
    weights: ScoringWeights | None = None,
) -> float:
    """Compute staleness using exponential decay.

    staleness(t) = 1 - exp(-t / half_life)

    Inspired by Ebbinghaus forgetting curves.  Different memory kinds
    have different half-lives reflecting their natural rate of change.

    Hard overrides:
        - Memories with status silent/expired/superseded/deleted -> 1.0
        - Memories past valid_until -> 1.0
    """
    # Hard overrides
    if memory.status in (
        "silent",
        "expired",
        "superseded",
        "deleted",
    ):
        return 1.0

    if memory.valid_until and memory.valid_until < task.now:
        return 1.0

    if not memory.updated_at:
        return 0.3  # unknown age = moderate staleness

    w = weights or ScoringWeights()
    half_life = w.halflife_for_kind(memory.kind)

    delta = task.now - memory.updated_at
    age_days = max(delta.total_seconds() / 86400.0, 0.0)

    return 1.0 - math.exp(-age_days / half_life)


# ---------------------------------------------------------------------------
# Usage score: Beta-Binomial Bayesian model
# ---------------------------------------------------------------------------


def usage_score(memory: Memory) -> float:
    """Compute reliability using a Beta-Binomial Bayesian model.

    Models each memory's reliability as Beta(alpha, beta) where:
        alpha = 1 + success_count   (prior = 1)
        beta  = 1 + failure_count   (prior = 1)

    Returns the posterior mean E[reliability] = alpha / (alpha + beta).

    For a new memory (0/0): E = 0.5 (uncertain)
    After 10 successes:     E ~ 0.917 (reliable)
    After 3 successes, 3 failures: E = 0.5 (uncertain but informed)

    This is the standard Bayesian approach for binary outcomes.
    """
    alpha = 1 + memory.success_count
    beta = 1 + memory.failure_count
    return alpha / (alpha + beta)


# ---------------------------------------------------------------------------
# Evidence score
# ---------------------------------------------------------------------------


def evidence_score(memory: Memory, now: datetime) -> float:
    """Score based on the strength and recency of supporting evidence.

    Each evidence item has a type and optional timestamp.  The score
    is the maximum of (type_weight x recency) across all evidence items.
    """
    evidence = memory.evidence or []
    if not evidence:
        return 0.3  # no evidence = low but non-zero

    type_weights = {
        "user_statement": 0.9,
        "observed_behavior": 0.7,
        "llm_inference": 0.4,
        "system_default": 0.2,
    }

    best = 0.0
    for item in evidence:
        tw = type_weights.get(
            item.get("type", "system_default"), 0.3
        )

        ts = item.get("timestamp")
        if ts and isinstance(ts, datetime):
            age_hours = max(
                (now - ts).total_seconds() / 3600.0,
                0.0,
            )
            recency = 1.0 / (1.0 + age_hours / 720.0)
        else:
            recency = 0.5  # unknown timestamp

        best = max(best, tw * recency)

    return clamp(best)


# ---------------------------------------------------------------------------
# Failure penalty: Bayesian failure rate
# ---------------------------------------------------------------------------


def failure_penalty(memory: Memory) -> float:
    """Compute failure penalty from the Beta-Binomial posterior.

    penalty = failure_rate = beta / (alpha + beta)
             where alpha = 1 + success, beta = 1 + failure

    This is simply 1 - usage_score, but made explicit for clarity.
    """
    alpha = 1 + memory.success_count
    beta = 1 + memory.failure_count
    return beta / (alpha + beta)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)
