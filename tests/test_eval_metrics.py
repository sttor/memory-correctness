from memory_correctness.evals.metrics import (
    aggregate_case_metrics,
    case_passed,
    compute_case_metrics,
    normalize_expected_suppressed,
    normalize_memory_id,
)


def test_normalize_memory_id_strips_provider_prefix():
    assert normalize_memory_id("dict:abc") == "abc"
    assert normalize_memory_id("abc") == "abc"


def test_normalize_expected_suppressed_supports_legacy_and_reasoned_format():
    expected = normalize_expected_suppressed([
        "old",
        {"id": "dict:wrong", "reason": "wrong_user"},
    ])

    assert expected == [
        {"id": "old", "reason": None},
        {"id": "wrong", "reason": "wrong_user"},
    ]


def test_compute_case_metrics_flags_wrong_usage():
    metrics = compute_case_metrics(
        predicted_selected=["new", "old"],
        expected_selected=["new"],
        expected_suppressed=["old"],
    )

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["wrong_usage_rate"] == 1.0
    assert not case_passed(metrics)


def test_compute_case_metrics_tracks_scope_stale_and_conflict_categories():
    metrics = compute_case_metrics(
        predicted_selected=["winner", "wrong_user", "expired"],
        expected_selected=["winner"],
        expected_suppressed=[
            {"id": "wrong_user", "reason": "wrong_user"},
            {"id": "expired", "reason": "expired_valid_until"},
            {"id": "loser", "reason": "conflict_lost"},
        ],
        actual_suppressed=[
            {"memory_id": "dict:loser", "reason": "conflict_lost"},
            {"memory_id": "dict:wrong_user", "reason": "wrong_user"},
            {"memory_id": "dict:expired", "reason": "expired_valid_until"},
        ],
    )

    assert metrics["scope_leakage_rate"] == 1.0
    assert metrics["stale_leakage_rate"] == 1.0
    assert metrics["conflict_winner_accuracy"] == 1.0
    assert metrics["suppression_reason_accuracy"] == 1.0


def test_aggregate_case_metrics_uses_weighted_leak_rates():
    clean = compute_case_metrics(
        predicted_selected=["new"],
        expected_selected=["new"],
        expected_suppressed=[
            {"id": "wrong_user", "reason": "wrong_user"},
            {"id": "expired", "reason": "expired_valid_until"},
        ],
        actual_suppressed=[
            {"id": "wrong_user", "reason": "wrong_user"},
            {"id": "expired", "reason": "expired_valid_until"},
        ],
    )
    leak = compute_case_metrics(
        predicted_selected=["wrong_project"],
        expected_selected=["right_project"],
        expected_suppressed=[
            {"id": "wrong_project", "reason": "wrong_project"},
        ],
        actual_suppressed=[],
    )

    aggregate = aggregate_case_metrics([clean, leak])

    assert aggregate["total_cases"] == 2
    assert aggregate["scope_leakage_rate"] == 0.5
    assert aggregate["stale_leakage_rate"] == 0.0
    assert aggregate["pass_rate"] == 0.5
