"""Unit tests for scoring functions."""

from datetime import datetime, timezone, timedelta

from memory_correctness.models import Memory, TaskFrame
from memory_correctness.relevance import (
    hybrid_relevance_score,
    lexical_relevance_score,
)
from memory_correctness.scoring import (
    authority_score,
    correctness_score,
    evidence_score,
    failure_penalty,
    freshness_score,
    scope_score,
    scope_specificity_score,
    staleness_penalty,
    usage_score,
)


def _now():
    return datetime(2026, 7, 1, tzinfo=timezone.utc)


def _task(**kwargs):
    defaults = {"user_id": "u1", "now": _now(), "scope": {"project_id": "p1", "domain": "tech"}}
    defaults.update(kwargs)
    return TaskFrame(**defaults)


def _mem(**kwargs):
    defaults = {
        "id": "m1",
        "text": "test",
        "scope": {"user_id": "u1"},
        "status": "active",
        "confidence": 0.8,
        "importance": 0.5,
        "source": "explicit_user_statement",
        "source_weight": 0.9,
        "updated_at": _now(),
    }
    defaults.update(kwargs)
    return Memory(**defaults)


# --- Usage score (Beta-Binomial) ---


def test_usage_score_new_memory():
    m = _mem(success_count=0, failure_count=0)
    assert usage_score(m) == 0.5


def test_usage_score_reliable():
    m = _mem(success_count=10, failure_count=0)
    score = usage_score(m)
    assert score > 0.9
    assert abs(score - 11 / 12) < 0.01


def test_usage_score_mixed():
    m = _mem(success_count=3, failure_count=3)
    assert usage_score(m) == 0.5


# --- Failure penalty ---


def test_failure_penalty_none():
    m = _mem(success_count=5, failure_count=0)
    assert failure_penalty(m) < 0.2


def test_failure_penalty_high():
    m = _mem(success_count=0, failure_count=5)
    assert failure_penalty(m) > 0.8


# --- Freshness score ---


def test_freshness_now():
    m = _mem(updated_at=_now())
    score = freshness_score(m, _task())
    assert score == 1.0


def test_freshness_30_days():
    m = _mem(updated_at=_now() - timedelta(days=30))
    score = freshness_score(m, _task())
    assert abs(score - 0.5) < 0.05


def test_freshness_unknown():
    m = _mem(updated_at=None)
    assert freshness_score(m, _task()) == 0.3


# --- Staleness penalty ---


def test_staleness_zero_for_fresh():
    m = _mem(updated_at=_now(), kind="fact")
    penalty = staleness_penalty(m, _task())
    assert penalty < 0.01


def test_staleness_temporary_high_after_30_days():
    m = _mem(updated_at=_now() - timedelta(days=30), kind="temporary")
    penalty = staleness_penalty(m, _task())
    # half_life=7 days, age=30 days → 1 - exp(-30/7) ≈ 0.987
    assert penalty > 0.9


def test_staleness_fact_low_after_30_days():
    m = _mem(updated_at=_now() - timedelta(days=30), kind="fact")
    penalty = staleness_penalty(m, _task())
    # half_life=180 days, age=30 days → 1 - exp(-30/180) ≈ 0.154
    assert penalty < 0.25


def test_staleness_override_for_expired_status():
    m = _mem(status="expired")
    assert staleness_penalty(m, _task()) == 1.0


def test_staleness_override_for_past_valid_until():
    m = _mem(valid_until=_now() - timedelta(days=1))
    assert staleness_penalty(m, _task()) == 1.0


# --- Scope score ---


def test_scope_score_full_match():
    m = _mem(scope={"user_id": "u1", "project_id": "p1", "domain": "tech"})
    score = scope_score(m, _task())
    assert score == 1.0


def test_scope_score_user_only():
    m = _mem(scope={"user_id": "u1"})
    score = scope_score(m, _task())
    assert score == 0.5  # 0.2 base + 0.3 user


def test_scope_score_base_only():
    m = _mem(scope={"user_id": "u_other"})
    # wrong user doesn't match, but base score still given
    score = scope_score(m, _task())
    assert score == 0.2


# --- Scope specificity ---


def test_scope_specificity_full():
    m = _mem(scope={"user_id": "u1", "project_id": "p1", "domain": "d1", "session_id": "s1"})
    assert scope_specificity_score(m) == 1.0


def test_scope_specificity_minimal():
    m = _mem(scope={})
    assert scope_specificity_score(m) == 0.0


# --- Evidence score ---


def test_evidence_score_no_evidence():
    m = _mem(evidence=[])
    assert evidence_score(m, _now()) == 0.3


def test_evidence_score_user_statement():
    m = _mem(evidence=[{"type": "user_statement", "timestamp": _now()}])
    score = evidence_score(m, _now())
    assert score > 0.7


# --- Hybrid relevance ---


def test_lexical_relevance_matches_query_terms():
    task = _task(message="What editor do I prefer?")
    m = _mem(text="User prefers VS Code as their editor.")

    assert lexical_relevance_score(m, task) > 0.5


def test_lexical_relevance_ignores_stopword_only_query():
    task = _task(message="what should I do")
    m = _mem(text="User prefers VS Code as their editor.")

    assert lexical_relevance_score(m, task) == 0.0


def test_hybrid_relevance_damps_provider_score_without_lexical_match():
    task = _task(message="What editor do I prefer?")
    relevant = _mem(
        text="User prefers VS Code as their editor.",
        semantic_score=0.35,
    )
    provider_spike = _mem(
        text="Production deployment target is Kubernetes.",
        subject="deployment.target",
        predicate="is",
        object="kubernetes",
        semantic_score=1.0,
    )

    assert hybrid_relevance_score(relevant, task) > hybrid_relevance_score(
        provider_spike,
        task,
    )


def test_correctness_score_prefers_relevant_memory_over_provider_spike():
    task = _task(message="What editor do I prefer?")
    relevant = _mem(
        text="User prefers VS Code as their editor.",
        semantic_score=0.35,
    )
    provider_spike = _mem(
        text="Production deployment target is Kubernetes.",
        subject="deployment.target",
        predicate="is",
        object="kubernetes",
        semantic_score=1.0,
    )

    assert correctness_score(relevant, task) > correctness_score(
        provider_spike,
        task,
    )


# --- Authority score ---


def test_authority_score_correction_higher():
    correction = _mem(
        source="explicit_user_correction", source_weight=1.0, confidence=0.95,
    )
    statement = _mem(
        source="explicit_user_statement", source_weight=0.9, confidence=0.8,
    )
    task = _task()
    assert authority_score(correction, task) > authority_score(statement, task)


def test_authority_score_bounded():
    m = _mem()
    score = authority_score(m, _task())
    assert 0 <= score <= 1


# --- Correctness score ---


def test_correctness_score_bounded():
    m = _mem(semantic_score=0.9)
    score = correctness_score(m, _task())
    assert 0 <= score <= 1


def test_correctness_score_gate_penalty_reduces():
    m = _mem(semantic_score=0.9)
    task = _task()
    score_no_penalty = correctness_score(m, task, gate_penalty=0.0)
    score_with_penalty = correctness_score(m, task, gate_penalty=0.2)
    assert score_with_penalty < score_no_penalty


def test_correctness_score_high_failures_reduce():
    good = _mem(success_count=10, failure_count=0, semantic_score=0.8)
    bad = _mem(success_count=0, failure_count=10, semantic_score=0.8)
    task = _task()
    assert correctness_score(good, task) > correctness_score(bad, task)
