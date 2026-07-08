"""Unit tests for hard gates."""
from datetime import datetime, timezone, timedelta

from memory_correctness.gates import hard_gate
from memory_correctness.models import Memory, TaskFrame


def _now():
    return datetime(2026, 7, 1, tzinfo=timezone.utc)


def _task(**kwargs):
    defaults = {"user_id": "u1", "now": _now(), "risk": "normal"}
    defaults.update(kwargs)
    return TaskFrame(**defaults)


def _mem(**kwargs):
    defaults = {
        "id": "m1",
        "text": "test",
        "scope": {"user_id": "u1"},
        "status": "active",
        "subject": "user.test",
        "predicate": "is",
        "object": "value",
        "source": "explicit_user_statement",
    }
    defaults.update(kwargs)
    return Memory(**defaults)


# --- Block tests ---


def test_gate_blocks_deleted():
    result = hard_gate(_mem(status="deleted"), _task())
    assert result.action == "block"
    assert "deleted" in result.reason


def test_gate_blocks_superseded():
    result = hard_gate(
        _mem(status="superseded", superseded_by="m2"), _task()
    )
    assert result.action == "block"
    assert "superseded" in result.reason


def test_gate_blocks_expired_status():
    result = hard_gate(_mem(status="expired"), _task())
    assert result.action == "block"


def test_gate_blocks_expired_valid_until():
    result = hard_gate(
        _mem(valid_until=_now() - timedelta(days=1)), _task()
    )
    assert result.action == "block"
    assert "expired" in result.reason


def test_gate_blocks_future_valid_from():
    result = hard_gate(
        _mem(valid_from=_now() + timedelta(days=1)), _task()
    )
    assert result.action == "block"
    assert "not_yet_valid" in result.reason


def test_gate_blocks_wrong_user():
    result = hard_gate(
        _mem(scope={"user_id": "u2"}), _task()
    )
    assert result.action == "block"
    assert "wrong_user" in result.reason


def test_gate_blocks_wrong_project():
    result = hard_gate(
        _mem(scope={"user_id": "u1", "project_id": "proj_a"}),
        _task(scope={"project_id": "proj_b"}),
    )
    assert result.action == "block"
    assert "wrong_project" in result.reason


def test_gate_blocks_wrong_domain():
    result = hard_gate(
        _mem(scope={"user_id": "u1", "domain": "frontend"}),
        _task(scope={"domain": "backend"}),
    )
    assert result.action == "block"
    assert "wrong_domain" in result.reason


def test_gate_blocks_wrong_session():
    result = hard_gate(
        _mem(scope={"user_id": "u1", "session_id": "s1"}),
        _task(scope={"session_id": "s2"}),
    )
    assert result.action == "block"
    assert "wrong_session" in result.reason


def test_gate_blocks_inferred_high_risk():
    result = hard_gate(
        _mem(source="inferred"), _task(risk="high")
    )
    assert result.action == "block"
    assert "inferred" in result.reason


# --- Protect tests ---


def test_gate_protects_critical_kind():
    result = hard_gate(_mem(kind="critical"), _task())
    assert result.action == "protect"


def test_gate_protects_critical_store():
    result = hard_gate(_mem(store="critical"), _task())
    assert result.action == "protect"


# --- Demote tests ---


def test_gate_demotes_inferred_normal_risk():
    result = hard_gate(
        _mem(source="inferred"), _task(risk="normal")
    )
    assert result.action == "demote"
    assert result.penalty > 0


def test_gate_demotes_low_confidence():
    result = hard_gate(_mem(confidence=0.1), _task())
    assert result.action == "demote"
    assert result.penalty > 0


def test_gate_blocks_silent():
    result = hard_gate(_mem(status="silent"), _task())
    assert result.action == "block"


def test_gate_demotes_silent_when_configured():
    result = hard_gate(
        _mem(status="silent"),
        _task(),
        config={"block_silent_memories": False},
    )
    assert result.action == "demote"


def test_gate_demotes_missing_metadata_normal_risk():
    result = hard_gate(
        _mem(subject=None, predicate=None, object=None, source="unknown"),
        _task(risk="normal"),
    )
    assert result.action == "demote"
    assert "missing_correctness_metadata" in result.reason


def test_gate_blocks_missing_metadata_high_risk():
    result = hard_gate(
        _mem(subject=None, predicate=None, object=None, source="unknown"),
        _task(risk="high"),
    )
    assert result.action == "block"
    assert "missing_correctness_metadata" in result.reason


def test_gate_blocks_low_quality_metadata_high_risk():
    result = hard_gate(
        _mem(metadata_quality="low"),
        _task(risk="high"),
    )
    assert result.action == "block"
    assert result.reason == "metadata_quality_low"


def test_gate_demotes_low_quality_metadata_normal_risk():
    result = hard_gate(
        _mem(metadata_quality="low"),
        _task(risk="normal"),
    )
    assert result.action == "demote"
    assert result.reason == "metadata_quality_low"
    assert result.penalty > 0


def test_gate_demotes_medium_quality_metadata_high_risk():
    result = hard_gate(
        _mem(metadata_quality="medium"),
        _task(risk="high"),
    )
    assert result.action == "demote"
    assert result.reason == "metadata_quality_medium"
    assert result.penalty > 0


# --- Pass tests ---


def test_gate_passes_normal_memory():
    result = hard_gate(_mem(), _task())
    assert result.action == "pass"


def test_gate_passes_when_no_project_scope():
    """No project in task scope means project check is skipped."""
    result = hard_gate(
        _mem(scope={"user_id": "u1", "project_id": "proj_a"}),
        _task(),
    )
    assert result.action == "pass"


def test_gate_passes_future_valid_until():
    result = hard_gate(
        _mem(valid_until=_now() + timedelta(days=30)), _task()
    )
    assert result.action == "pass"
