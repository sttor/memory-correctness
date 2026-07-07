"""Scope utilities for memory applicability and conflict resolution."""
from __future__ import annotations

from typing import Any


SCOPE_KEYS = ("user_id", "project_id", "domain", "session_id")
TASK_SCOPE_KEYS = ("project_id", "domain", "session_id")


def normalized_scope(scope: dict[str, Any] | None) -> dict[str, Any]:
    """Return only supported, truthy scope dimensions."""
    raw = scope or {}
    return {key: raw[key] for key in SCOPE_KEYS if raw.get(key)}


def scopes_overlap(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> bool:
    """Return True when two scopes can describe the same invocation.

    Missing dimensions are treated as broader scopes. Conflicting explicit
    dimensions mean the scopes do not overlap.
    """
    l_scope = normalized_scope(left)
    r_scope = normalized_scope(right)

    for key in SCOPE_KEYS:
        left_value = l_scope.get(key)
        right_value = r_scope.get(key)
        if left_value and right_value and left_value != right_value:
            return False

    return True


def scope_contains(
    broader: dict[str, Any] | None,
    narrower: dict[str, Any] | None,
) -> bool:
    """Return True when ``broader`` is equal to or wider than ``narrower``."""
    broad_scope = normalized_scope(broader)
    narrow_scope = normalized_scope(narrower)

    for key, value in broad_scope.items():
        if narrow_scope.get(key) != value:
            return False

    return True


def scopes_equal(left: dict[str, Any] | None, right: dict[str, Any] | None) -> bool:
    """Return True when two scopes have the same explicit dimensions."""
    return normalized_scope(left) == normalized_scope(right)


def scoped_dimensions_match_task(
    scope: dict[str, Any] | None,
    task_scope: dict[str, Any] | None,
) -> bool:
    """Return True when every non-user dimension in scope matches the task."""
    mem_scope = normalized_scope(scope)
    current = task_scope or {}

    for key in TASK_SCOPE_KEYS:
        value = mem_scope.get(key)
        if value and current.get(key) != value:
            return False

    return True


def task_scope_specificity(
    scope: dict[str, Any] | None,
    task_scope: dict[str, Any] | None,
) -> float:
    """Score scope specificity only for dimensions that match the task."""
    mem_scope = normalized_scope(scope)
    current = task_scope or {}
    score = 0.0

    if mem_scope.get("user_id"):
        score += 0.3
    if mem_scope.get("project_id") and current.get("project_id") == mem_scope["project_id"]:
        score += 0.3
    if mem_scope.get("domain") and current.get("domain") == mem_scope["domain"]:
        score += 0.2
    if mem_scope.get("session_id") and current.get("session_id") == mem_scope["session_id"]:
        score += 0.2

    return min(score, 1.0)
