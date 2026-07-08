"""Evaluation metrics for memory correctness benchmarks."""
from __future__ import annotations

from typing import Any


ScopeLeakReasons = {
    "wrong_user",
    "wrong_project",
    "wrong_domain",
    "wrong_tenant",
    "wrong_workspace",
    "wrong_thread",
    "wrong_session",
    "wrong_scope",
}

StaleLeakMarkers = {
    "expired",
    "stale",
    "superseded",
    "deleted",
    "not_yet_valid",
}

CountKeys = {
    "selected",
    "expected_selected",
    "expected_suppressed",
    "correct_selected",
    "wrong_selected",
    "scope_expected",
    "scope_leaked",
    "stale_expected",
    "stale_leaked",
    "conflict_expected",
    "conflict_leaked",
    "conflict_case",
    "conflict_winner_correct",
    "reason_expected",
    "reason_matched",
}


def normalize_memory_id(memory_id: Any) -> str:
    """Normalize provider-prefixed memory IDs to dataset IDs."""
    value = str(memory_id or "")
    return value.split(":", 1)[-1] if ":" in value else value


def normalize_memory_ids(memory_ids: list[Any] | tuple[Any, ...]) -> list[str]:
    """Normalize a sequence of memory IDs while preserving order."""
    return [normalize_memory_id(memory_id) for memory_id in memory_ids]


def normalize_expected_suppressed(
    expected_suppressed: list[Any] | None,
) -> list[dict[str, str | None]]:
    """Normalize expected suppressed entries.

    Supports both the legacy format:
        ["old", "wrong_scope"]

    and the richer benchmark format:
        [{"id": "old", "reason": "conflict_lost"}]
    """
    normalized: list[dict[str, str | None]] = []
    for item in expected_suppressed or []:
        if isinstance(item, str):
            normalized.append({
                "id": normalize_memory_id(item),
                "reason": None,
            })
            continue

        if isinstance(item, dict):
            raw_id = item.get("id") or item.get("memory_id")
            if raw_id is None:
                continue
            normalized.append({
                "id": normalize_memory_id(raw_id),
                "reason": item.get("reason"),
            })

    return normalized


def normalize_actual_suppressed(
    actual_suppressed: list[Any] | None,
) -> list[dict[str, str]]:
    """Normalize compiler suppression diagnostics."""
    normalized: list[dict[str, str]] = []
    for item in actual_suppressed or []:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id") or item.get("memory_id")
        if raw_id is None:
            continue
        normalized.append({
            "id": normalize_memory_id(raw_id),
            "reason": str(item.get("reason", "")),
        })
    return normalized


def compute_case_metrics(
    *,
    predicted_selected: list[Any],
    expected_selected: list[Any],
    expected_suppressed: list[Any] | None,
    actual_suppressed: list[Any] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Compute correctness metrics for one benchmark case."""
    selected = set(normalize_memory_ids(predicted_selected))
    expected = set(normalize_memory_ids(expected_selected))
    suppressed_expectations = normalize_expected_suppressed(
        expected_suppressed
    )
    wrong = {item["id"] for item in suppressed_expectations}

    correct_selected = selected & expected
    wrong_selected = selected & wrong

    reason_by_id = {
        item["id"]: item.get("reason") or ""
        for item in suppressed_expectations
    }
    tag_set = set(tags or [])
    scope_ids = _category_ids(
        wrong,
        reason_by_id,
        tag_set,
        tag="scope_leakage",
        matcher=_is_scope_reason,
    )
    stale_ids = _category_ids(
        wrong,
        reason_by_id,
        tag_set,
        tag="stale_leakage",
        matcher=_is_stale_reason,
    )
    conflict_ids = _category_ids(
        wrong,
        reason_by_id,
        tag_set,
        tag="conflict",
        matcher=_is_conflict_reason,
    )

    reason_accuracy = _suppression_reason_accuracy(
        suppressed_expectations,
        actual_suppressed,
    )

    counts = {
        "selected": len(selected),
        "expected_selected": len(expected),
        "expected_suppressed": len(wrong),
        "correct_selected": len(correct_selected),
        "wrong_selected": len(wrong_selected),
        "scope_expected": len(scope_ids),
        "scope_leaked": len(selected & scope_ids),
        "stale_expected": len(stale_ids),
        "stale_leaked": len(selected & stale_ids),
        "conflict_expected": len(conflict_ids),
        "conflict_leaked": len(selected & conflict_ids),
        "conflict_case": 1 if conflict_ids else 0,
        "conflict_winner_correct": (
            1
            if conflict_ids
            and not selected & conflict_ids
            and expected.issubset(selected)
            else 0
        ),
        "reason_expected": reason_accuracy["expected"],
        "reason_matched": reason_accuracy["matched"],
    }

    metrics = {
        "precision": _round_rate(
            counts["correct_selected"],
            counts["selected"],
            empty_value=1.0 if not expected else 0.0,
        ),
        "recall": _round_rate(
            counts["correct_selected"],
            counts["expected_selected"],
            empty_value=1.0,
        ),
        "wrong_usage_rate": _round_rate(
            counts["wrong_selected"],
            counts["expected_suppressed"],
            empty_value=0.0,
        ),
        "scope_leakage_rate": _round_rate(
            counts["scope_leaked"],
            counts["scope_expected"],
            empty_value=0.0,
        ),
        "stale_leakage_rate": _round_rate(
            counts["stale_leaked"],
            counts["stale_expected"],
            empty_value=0.0,
        ),
        "conflict_winner_accuracy": (
            _round_rate(
                counts["conflict_winner_correct"],
                counts["conflict_case"],
                empty_value=1.0,
            )
            if counts["conflict_case"]
            else None
        ),
        "suppression_reason_accuracy": (
            _round_rate(
                counts["reason_matched"],
                counts["reason_expected"],
                empty_value=1.0,
            )
            if counts["reason_expected"]
            else None
        ),
        "counts": counts,
    }
    return metrics


def aggregate_case_metrics(
    case_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-case metrics into benchmark-level scores."""
    n = len(case_metrics)
    counts = _sum_counts(case_metrics)
    avg_precision = _average(case_metrics, "precision")
    avg_recall = _average(case_metrics, "recall")
    avg_wrong_usage = _average(case_metrics, "wrong_usage_rate")

    return {
        "total_cases": n,
        "precision": _round_rate(
            counts["correct_selected"],
            counts["selected"],
            empty_value=1.0,
        ),
        "recall": _round_rate(
            counts["correct_selected"],
            counts["expected_selected"],
            empty_value=1.0,
        ),
        "wrong_usage_rate": _round_rate(
            counts["wrong_selected"],
            counts["expected_suppressed"],
            empty_value=0.0,
        ),
        "scope_leakage_rate": _round_rate(
            counts["scope_leaked"],
            counts["scope_expected"],
            empty_value=0.0,
        ),
        "stale_leakage_rate": _round_rate(
            counts["stale_leaked"],
            counts["stale_expected"],
            empty_value=0.0,
        ),
        "conflict_winner_accuracy": _round_rate(
            counts["conflict_winner_correct"],
            counts["conflict_case"],
            empty_value=1.0,
        ),
        "suppression_reason_accuracy": _round_rate(
            counts["reason_matched"],
            counts["reason_expected"],
            empty_value=1.0,
        ),
        "avg_precision": avg_precision,
        "avg_recall": avg_recall,
        "avg_wrong_usage_rate": avg_wrong_usage,
        "pass_rate": _round_rate(
            sum(1 for metrics in case_metrics if case_passed(metrics)),
            n,
            empty_value=1.0,
        ),
        "counts": counts,
    }


def case_passed(metrics: dict[str, Any]) -> bool:
    """Return True when a case has no correctness regression."""
    reason_accuracy = metrics.get("suppression_reason_accuracy")
    conflict_accuracy = metrics.get("conflict_winner_accuracy")
    return (
        metrics["precision"] == 1.0
        and metrics["recall"] == 1.0
        and metrics["wrong_usage_rate"] == 0.0
        and (reason_accuracy is None or reason_accuracy == 1.0)
        and (conflict_accuracy is None or conflict_accuracy == 1.0)
    )


def _sum_counts(case_metrics: list[dict[str, Any]]) -> dict[str, int]:
    keys = {
        key
        for metrics in case_metrics
        for key in metrics.get("counts", {})
    } | CountKeys
    return {
        key: sum(metrics.get("counts", {}).get(key, 0) for metrics in case_metrics)
        for key in keys
    }


def _average(
    case_metrics: list[dict[str, Any]],
    metric_name: str,
) -> float:
    values = [
        metrics[metric_name]
        for metrics in case_metrics
        if metrics.get(metric_name) is not None
    ]
    if not values:
        return 1.0
    return round(sum(values) / len(values), 4)


def _category_ids(
    wrong: set[str],
    reason_by_id: dict[str, str],
    tags: set[str],
    *,
    tag: str,
    matcher: Any,
) -> set[str]:
    matched = {
        memory_id
        for memory_id, reason in reason_by_id.items()
        if memory_id in wrong and matcher(reason)
    }
    if tag in tags and not matched:
        return set(wrong)
    return matched


def _suppression_reason_accuracy(
    expected_suppressed: list[dict[str, str | None]],
    actual_suppressed: list[Any] | None,
) -> dict[str, int]:
    expected = {
        item["id"]: item["reason"]
        for item in expected_suppressed
        if item.get("reason")
    }
    if not expected:
        return {"expected": 0, "matched": 0}

    actual = {
        item["id"]: item["reason"]
        for item in normalize_actual_suppressed(actual_suppressed)
    }

    matched = sum(
        1
        for memory_id, reason in expected.items()
        if _reason_matches(reason or "", actual.get(memory_id, ""))
    )
    return {"expected": len(expected), "matched": matched}


def _reason_matches(expected: str, actual: str) -> bool:
    if expected == actual:
        return True
    return _reason_family(expected) == _reason_family(actual)


def _reason_family(reason: str) -> str:
    if _is_scope_reason(reason):
        return "scope"
    if _is_stale_reason(reason):
        return "stale"
    if _is_conflict_reason(reason):
        return "conflict"
    if reason == "missing_correctness_metadata":
        return "metadata"
    if reason == "inferred_blocked_high_risk":
        return "inferred_high_risk"
    if reason == "status_silent":
        return "silent"
    return reason


def _is_scope_reason(reason: str) -> bool:
    normalized = reason.lower()
    return normalized in ScopeLeakReasons or normalized.startswith("wrong_")


def _is_stale_reason(reason: str) -> bool:
    normalized = reason.lower()
    return any(marker in normalized for marker in StaleLeakMarkers)


def _is_conflict_reason(reason: str) -> bool:
    return "conflict" in reason.lower()


def _round_rate(
    numerator: int,
    denominator: int,
    *,
    empty_value: float,
) -> float:
    if denominator == 0:
        return round(empty_value, 4)
    return round(numerator / denominator, 4)
