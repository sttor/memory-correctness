"""Unit tests for feedback loop."""
from memory_correctness.feedback import mark_failure, mark_success
from memory_correctness.sidecar.sqlite import SQLiteSidecar


def _make_sidecar_with_memory():
    sc = SQLiteSidecar(":memory:")
    mid = sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "success_count": 0,
        "failure_count": 0,
        "status": "active",
    })
    return sc, mid


def test_mark_success_increments():
    sc, mid = _make_sidecar_with_memory()

    mark_success([mid], sc)

    meta = sc.get_by_id(mid)
    assert meta["success_count"] == 1


def test_mark_success_accepts_normalized_backend_id():
    sc, mid = _make_sidecar_with_memory()

    mark_success(["dict:m1"], sc)

    meta = sc.get_by_id(mid)
    assert meta["success_count"] == 1


def test_mark_success_multiple():
    sc, mid = _make_sidecar_with_memory()

    mark_success([mid], sc)
    mark_success([mid], sc)
    mark_success([mid], sc)

    meta = sc.get_by_id(mid)
    assert meta["success_count"] == 3


def test_mark_failure_increments():
    sc, mid = _make_sidecar_with_memory()

    mark_failure([mid], sc)

    meta = sc.get_by_id(mid)
    assert meta["failure_count"] == 1
    assert meta["status"] == "active"


def test_mark_failure_accepts_normalized_backend_id():
    sc, mid = _make_sidecar_with_memory()

    mark_failure(["dict:m1"], sc)

    meta = sc.get_by_id(mid)
    assert meta["failure_count"] == 1


def test_mark_failure_auto_silence():
    sc, mid = _make_sidecar_with_memory()

    # 3 failures with 0 successes should auto-silence
    mark_failure([mid], sc)
    mark_failure([mid], sc)
    mark_failure([mid], sc)

    meta = sc.get_by_id(mid)
    assert meta["failure_count"] == 3
    assert meta["status"] == "silent"


def test_mark_failure_no_silence_with_successes():
    sc, mid = _make_sidecar_with_memory()

    # Add a success first
    mark_success([mid], sc)

    # Then 3 failures
    mark_failure([mid], sc)
    mark_failure([mid], sc)
    mark_failure([mid], sc)

    meta = sc.get_by_id(mid)
    assert meta["failure_count"] == 3
    assert meta["status"] == "active"  # not silenced due to 1 success


def test_mark_nonexistent_id():
    sc = SQLiteSidecar(":memory:")
    # Should not raise
    mark_success(["nonexistent"], sc)
    mark_failure(["nonexistent"], sc)
