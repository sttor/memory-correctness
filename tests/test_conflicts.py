"""Unit tests for conflict resolution."""
from datetime import datetime, timezone

from memory_correctness.conflicts import (
    conflict_key,
    resolve_conflicts,
    text_similarity,
    _is_additive_predicate,
)
from memory_correctness.models import Memory, TaskFrame


def _now():
    return datetime(2026, 7, 1, tzinfo=timezone.utc)


def _task(**kwargs):
    defaults = {"user_id": "u1", "now": _now()}
    defaults.update(kwargs)
    return TaskFrame(**defaults)


def _mem(id, **kwargs):
    defaults = {
        "id": id,
        "text": f"Memory {id}",
        "scope": {"user_id": "u1"},
        "status": "active",
        "updated_at": _now(),
    }
    defaults.update(kwargs)
    return Memory(**defaults)


# --- Conflict key ---


def test_conflict_key_with_subject_predicate():
    m = _mem("m1", subject="user.style", predicate="prefers",
             scope={"user_id": "u1", "project_id": "p1", "domain": "tech"})
    key = conflict_key(m)
    assert key == ("u1", "p1", "tech", "user.style", "prefers")


def test_conflict_key_unique_when_missing():
    m = _mem("m1", subject=None, predicate=None)
    key = conflict_key(m)
    assert key[0] == "__unique__"
    assert key[1] == "m1"


# --- Structural conflicts ---


def test_resolve_structural_conflict():
    old = _mem(
        "old", subject="user.style", predicate="prefers", object="detailed",
        source="explicit_user_statement", source_weight=0.9, confidence=0.8,
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    new = _mem(
        "new", subject="user.style", predicate="prefers", object="concise",
        source="explicit_user_correction", source_weight=1.0, confidence=0.95,
        updated_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
    )

    winners, suppressed = resolve_conflicts([old, new], _task())

    winner_ids = {m.id for m in winners}
    suppressed_ids = {s["memory"].id for s in suppressed}

    assert "new" in winner_ids
    assert "old" in suppressed_ids


def test_no_conflict_different_subjects():
    m1 = _mem("m1", subject="user.color", predicate="prefers", object="blue")
    m2 = _mem("m2", subject="user.font", predicate="prefers", object="inter")

    winners, suppressed = resolve_conflicts([m1, m2], _task())
    assert len(winners) == 2
    assert len(suppressed) == 0


def test_project_specific_preference_suppresses_global_for_matching_task():
    global_pref = _mem(
        "global",
        subject="user.output_format",
        predicate="prefers",
        object="verbose",
        source="explicit_user_statement",
        source_weight=0.9,
        confidence=0.8,
        scope={"user_id": "u1"},
    )
    project_pref = _mem(
        "project",
        subject="user.output_format",
        predicate="prefers",
        object="json",
        source="explicit_user_statement",
        source_weight=0.9,
        confidence=0.85,
        scope={"user_id": "u1", "project_id": "webapp", "domain": "frontend"},
    )

    winners, suppressed = resolve_conflicts(
        [global_pref, project_pref],
        _task(scope={"project_id": "webapp", "domain": "frontend"}),
    )

    assert {m.id for m in winners} == {"project"}
    assert {s["memory"].id for s in suppressed} == {"global"}


def test_project_specific_preference_does_not_suppress_global_without_task_scope():
    global_pref = _mem(
        "global",
        subject="user.output_format",
        predicate="prefers",
        object="verbose",
        source="explicit_user_statement",
        source_weight=0.9,
        confidence=0.8,
        scope={"user_id": "u1"},
    )
    project_pref = _mem(
        "project",
        subject="user.output_format",
        predicate="prefers",
        object="json",
        source="explicit_user_statement",
        source_weight=0.9,
        confidence=0.85,
        scope={"user_id": "u1", "project_id": "webapp"},
    )

    winners, suppressed = resolve_conflicts(
        [global_pref, project_pref],
        _task(scope={}),
    )

    assert {m.id for m in winners} == {"global", "project"}
    assert suppressed == []


# --- Additive predicates ---


def test_additive_predicate_detection():
    assert _is_additive_predicate("likes")
    assert _is_additive_predicate("like")
    assert _is_additive_predicate("knows")
    assert _is_additive_predicate("used before")
    assert not _is_additive_predicate("prefers")
    assert not _is_additive_predicate("uses")


def test_additive_predicate_no_conflict():
    m1 = _mem("m1", subject="user.food", predicate="likes", object="coffee")
    m2 = _mem("m2", subject="user.food", predicate="likes", object="tea")

    winners, suppressed = resolve_conflicts([m1, m2], _task())
    assert len(winners) == 2
    assert len(suppressed) == 0


def test_predicate_aliases_conflict_under_canonical_key():
    old = _mem(
        "old",
        subject="User Style",
        predicate="prefer",
        object="detailed",
        source="explicit_user_statement",
        source_weight=0.9,
        confidence=0.8,
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    new = _mem(
        "new",
        subject="user.style",
        predicate="prefers",
        object="short",
        source="explicit_user_correction",
        source_weight=1.0,
        confidence=0.95,
        updated_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
    )

    winners, suppressed = resolve_conflicts([old, new], _task())

    assert {m.id for m in winners} == {"new"}
    assert {s["memory"].id for s in suppressed} == {"old"}


# --- Text similarity ---


def test_text_similarity_identical():
    sim = text_similarity("the quick brown fox", "the quick brown fox")
    assert sim == 1.0


def test_text_similarity_different():
    sim = text_similarity(
        "user prefers dark mode", "the weather is sunny today"
    )
    assert sim < 0.3


def test_text_similarity_short_fallback():
    sim = text_similarity("hello", "hello")
    assert sim == 1.0


# --- Single memory passes through ---


def test_single_memory_no_conflict():
    m = _mem("m1", subject="user.lang", predicate="prefers", object="python")
    winners, suppressed = resolve_conflicts([m], _task())
    assert len(winners) == 1
    assert len(suppressed) == 0
