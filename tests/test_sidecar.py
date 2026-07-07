"""Unit tests for SQLite sidecar."""
from memory_correctness.sidecar.sqlite import SQLiteSidecar


def _make_sidecar():
    return SQLiteSidecar(":memory:")


def test_insert_and_get():
    sc = _make_sidecar()
    mid = sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "subject": "user.lang",
        "predicate": "prefers",
        "object": "python",
        "source": "explicit_user_statement",
    })

    result = sc.get("dict", "m1")
    assert result is not None
    assert result["subject"] == "user.lang"
    assert result["id"] == mid


def test_get_by_id():
    sc = _make_sidecar()
    mid = sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
    })

    result = sc.get_by_id(mid)
    assert result is not None
    assert result["user_id"] == "u1"


def test_get_nonexistent():
    sc = _make_sidecar()
    assert sc.get("dict", "nonexistent") is None
    assert sc.get_by_id("nonexistent") is None


def test_update():
    sc = _make_sidecar()
    mid = sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "success_count": 0,
    })

    sc.update(mid, {"success_count": 5, "status": "active"})

    result = sc.get_by_id(mid)
    assert result["success_count"] == 5


def test_insert_existing_backend_preserves_feedback_counts():
    sc = _make_sidecar()
    mid = sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "success_count": 2,
        "failure_count": 1,
    })

    same_mid = sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "subject": "user.lang",
        "predicate": "prefers",
        "object": "python",
    })

    result = sc.get_by_id(mid)
    assert same_mid == mid
    assert result["subject"] == "user.lang"
    assert result["success_count"] == 2
    assert result["failure_count"] == 1


def test_insert_existing_backend_does_not_reactivate_silent_memory():
    sc = _make_sidecar()
    mid = sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "status": "silent",
    })

    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "status": "active",
        "subject": "user.lang",
    })

    result = sc.get_by_id(mid)
    assert result["status"] == "silent"


def test_find_conflicts():
    sc = _make_sidecar()
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "subject": "user.style",
        "predicate": "prefers",
        "object": "detailed",
        "status": "active",
    })
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m2",
        "user_id": "u1",
        "subject": "user.style",
        "predicate": "prefers",
        "object": "concise",
        "status": "active",
    })

    conflicts = sc.find_conflicts("u1", "user.style", "prefers")
    assert len(conflicts) == 2


def test_find_conflicts_filters_non_overlapping_scope():
    sc = _make_sidecar()
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "subject": "project.database",
        "predicate": "uses",
        "object": "postgresql",
        "status": "active",
        "scope": {"user_id": "u1", "project_id": "webapp"},
    })
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m2",
        "user_id": "u1",
        "subject": "project.database",
        "predicate": "uses",
        "object": "mongodb",
        "status": "active",
        "scope": {"user_id": "u1", "project_id": "ml"},
    })

    conflicts = sc.find_conflicts(
        "u1",
        "project.database",
        "uses",
        scope={"user_id": "u1", "project_id": "webapp"},
    )
    assert len(conflicts) == 1
    assert conflicts[0]["backend_memory_id"] == "m1"


def test_find_conflicts_no_match():
    sc = _make_sidecar()
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "subject": "user.lang",
        "predicate": "prefers",
    })

    conflicts = sc.find_conflicts("u1", "user.color", "prefers")
    assert len(conflicts) == 0


def test_list_for_user():
    sc = _make_sidecar()
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
    })
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m2",
        "user_id": "u1",
    })
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m3",
        "user_id": "u2",
    })

    results = sc.list_for_user("u1")
    assert len(results) == 2


def test_list_for_user_with_filters():
    sc = _make_sidecar()
    sc.insert({
        "backend": "dict",
        "backend_memory_id": "m1",
        "user_id": "u1",
        "status": "active",
    })
    sc.insert({
        "id": "mc_silenced",
        "backend": "dict",
        "backend_memory_id": "m2",
        "user_id": "u1",
        "status": "silent",
    })

    results = sc.list_for_user("u1", status="active")
    assert len(results) == 1
