"""Deterministic metadata taxonomy and normalization helpers.

The extractor can be probabilistic, but the contract after extraction must be
stable. This module canonicalizes predicates, source labels, kinds, and scope
shape before metadata enters gates, conflict resolution, or sidecar storage.
"""
from __future__ import annotations

import json
import re
from typing import Any


PREDICATE_MODE_EXCLUSIVE = "exclusive"
PREDICATE_MODE_ADDITIVE = "additive"

EXCLUSIVE_PREDICATES: set[str] = {
    "prefers",
    "uses",
    "lives_in",
    "works_at",
    "default_is",
    "is",
    "has",
    "wants",
    "needs",
    "current",
    "preferred",
    "chosen",
    "selected",
    "primary",
}

ADDITIVE_PREDICATES: set[str] = {
    "likes",
    "knows",
    "has_used",
    "interested_in",
    "speaks",
    "enjoys",
    "follows",
    "subscribes",
    "member_of",
    "can",
    "learned",
    "visited",
}

PREDICATE_MODES: dict[str, str] = {
    **{predicate: PREDICATE_MODE_EXCLUSIVE for predicate in EXCLUSIVE_PREDICATES},
    **{predicate: PREDICATE_MODE_ADDITIVE for predicate in ADDITIVE_PREDICATES},
}

PREDICATE_ALIASES: dict[str, str] = {
    "prefer": "prefers",
    "preference": "prefers",
    "pref": "prefers",
    "preferred": "prefers",
    "use": "uses",
    "used": "uses",
    "using": "uses",
    "use_for": "uses",
    "default": "default_is",
    "default_to": "default_is",
    "defaults_to": "default_is",
    "is_default": "default_is",
    "current_is": "current",
    "currently": "current",
    "choose": "chosen",
    "chooses": "chosen",
    "chose": "chosen",
    "select": "selected",
    "selects": "selected",
    "selected_as": "selected",
    "primary_is": "primary",
    "live_in": "lives_in",
    "lived_in": "lives_in",
    "work_at": "works_at",
    "worked_at": "works_at",
    "like": "likes",
    "liked": "likes",
    "know": "knows",
    "has_knowledge_of": "knows",
    "has_used_before": "has_used",
    "used_before": "has_used",
    "interested": "interested_in",
    "interested_in": "interested_in",
    "speak": "speaks",
    "enjoy": "enjoys",
    "enjoyed": "enjoys",
    "follow": "follows",
    "subscribe_to": "subscribes",
    "subscribed_to": "subscribes",
    "is_member_of": "member_of",
    "member": "member_of",
    "able_to": "can",
    "can_do": "can",
    "learnt": "learned",
    "visit": "visited",
}

ALLOWED_KINDS: set[str] = {
    "preference",
    "fact",
    "rule",
    "correction",
    "temporary",
    "critical",
}

KIND_ALIASES: dict[str, str] = {
    "pref": "preference",
    "user_preference": "preference",
    "statement": "fact",
    "memory": "fact",
    "instruction": "rule",
    "policy": "rule",
    "fix": "correction",
    "override": "correction",
    "temporary_fact": "temporary",
    "temp": "temporary",
    "safety": "critical",
    "critical_rule": "critical",
}

ALLOWED_SOURCES: set[str] = {
    "explicit_user_correction",
    "explicit_user_statement",
    "observed",
    "inferred",
    "unknown",
}

SOURCE_ALIASES: dict[str, str] = {
    "explicit": "explicit_user_statement",
    "user": "explicit_user_statement",
    "user_statement": "explicit_user_statement",
    "explicit_statement": "explicit_user_statement",
    "explicit_user": "explicit_user_statement",
    "correction": "explicit_user_correction",
    "user_correction": "explicit_user_correction",
    "explicit_correction": "explicit_user_correction",
    "observed_behavior": "observed",
    "observation": "observed",
    "implicit": "observed",
    "model_inferred": "inferred",
    "llm_inferred": "inferred",
    "guessed": "inferred",
}

SOURCE_WEIGHTS: dict[str, float] = {
    "explicit_user_correction": 1.0,
    "explicit_user_statement": 0.9,
    "observed": 0.65,
    "inferred": 0.35,
    "unknown": 0.3,
}

STATUS_ALIASES: dict[str, str] = {
    "active": "active",
    "enabled": "active",
    "live": "active",
    "silent": "silent",
    "muted": "silent",
    "superseded": "superseded",
    "replaced": "superseded",
    "deleted": "deleted",
    "forgotten": "deleted",
    "removed": "deleted",
    "expired": "expired",
}


def canonical_subject(subject: Any) -> str | None:
    """Canonicalize subject names into lower-case dotted identifiers."""
    return _normalize_identifier(subject, separator=".")


def canonical_predicate(predicate: Any) -> str | None:
    """Canonicalize predicate names into lower-case snake-case identifiers."""
    normalized = _normalize_identifier(predicate, separator="_")
    if normalized is None:
        return None
    return PREDICATE_ALIASES.get(normalized, normalized)


def predicate_mode(
    predicate: Any,
    predicate_modes: dict[str, str] | None = None,
) -> str:
    """Return the conflict mode for a predicate.

    Unknown predicates default to exclusive. This is correctness-first: a new
    repeated unknown predicate should not silently behave as additive.
    """
    canonical = canonical_predicate(predicate)
    if canonical is None:
        return PREDICATE_MODE_EXCLUSIVE

    if predicate_modes:
        override = predicate_modes.get(canonical)
        if override in {PREDICATE_MODE_EXCLUSIVE, PREDICATE_MODE_ADDITIVE}:
            return override

    return PREDICATE_MODES.get(canonical, PREDICATE_MODE_EXCLUSIVE)


def is_additive_predicate(
    predicate: Any,
    predicate_modes: dict[str, str] | None = None,
) -> bool:
    """Return True when a predicate allows multiple values."""
    return predicate_mode(predicate, predicate_modes) == PREDICATE_MODE_ADDITIVE


def normalize_kind(kind: Any) -> str:
    """Normalize memory kind labels."""
    normalized = _normalize_identifier(kind, separator="_")
    if normalized is None:
        return "fact"
    normalized = KIND_ALIASES.get(normalized, normalized)
    return normalized if normalized in ALLOWED_KINDS else "fact"


def normalize_source(source: Any) -> str:
    """Normalize source/provenance labels."""
    normalized = _normalize_identifier(source, separator="_")
    if normalized is None:
        return "unknown"
    normalized = SOURCE_ALIASES.get(normalized, normalized)
    return normalized if normalized in ALLOWED_SOURCES else "unknown"


def source_weight_for(source: Any) -> float:
    """Return deterministic source authority weight."""
    return SOURCE_WEIGHTS.get(normalize_source(source), SOURCE_WEIGHTS["unknown"])


def normalize_status(status: Any) -> str:
    """Normalize memory lifecycle status labels."""
    normalized = _normalize_identifier(status, separator="_")
    if normalized is None:
        return "active"
    return STATUS_ALIASES.get(normalized, normalized)


def normalize_object(value: Any) -> str | None:
    """Normalize object value into a deterministic scalar string."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value).strip() or None


def normalize_correctness_metadata(
    metadata: Any,
    *,
    user_id: str | None = None,
    force_user_id: bool = False,
    cap_confidence_by_source: bool = False,
) -> dict[str, Any]:
    """Normalize metadata to the deterministic correctness contract."""
    if not isinstance(metadata, dict):
        return {}

    normalized = dict(metadata)

    if "subject" in normalized:
        normalized["subject"] = canonical_subject(normalized.get("subject"))
    if "predicate" in normalized:
        normalized["predicate"] = canonical_predicate(
            normalized.get("predicate")
        )
    if "object" in normalized:
        normalized["object"] = normalize_object(normalized.get("object"))
    if "kind" in normalized:
        normalized["kind"] = normalize_kind(normalized.get("kind"))
    if "status" in normalized:
        normalized["status"] = normalize_status(normalized.get("status"))
    if "source" in normalized:
        normalized["source"] = normalize_source(normalized.get("source"))
        normalized["source_weight"] = source_weight_for(
            normalized.get("source")
        )

    if "confidence" in normalized:
        confidence = _coerce_float(normalized.get("confidence"), 0.5)
        if cap_confidence_by_source:
            confidence = min(
                confidence,
                source_weight_for(normalized.get("source")),
            )
        normalized["confidence"] = confidence

    if "importance" in normalized:
        normalized["importance"] = _coerce_float(
            normalized.get("importance"),
            0.5,
        )

    if "scope" in normalized or user_id is not None:
        normalized["scope"] = normalize_scope(
            normalized.get("scope"),
            user_id=user_id,
            force_user_id=force_user_id,
        )

    return normalized


def normalize_scope(
    scope: Any,
    *,
    user_id: str | None = None,
    force_user_id: bool = False,
) -> dict[str, Any]:
    """Normalize scope shape while preserving stored owner unless forced."""
    if isinstance(scope, str):
        try:
            scope = json.loads(scope)
        except (json.JSONDecodeError, TypeError):
            scope = {}

    normalized = dict(scope) if isinstance(scope, dict) else {}
    normalized = {
        str(key): value
        for key, value in normalized.items()
        if value is not None
    }

    if user_id is not None and (
        force_user_id or not normalized.get("user_id")
    ):
        normalized["user_id"] = user_id

    return normalized


def _normalize_identifier(value: Any, *, separator: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in {"none", "null"}:
        return None

    allowed_chars = re.escape(separator)
    if separator == ".":
        allowed_chars += "_"
    allowed_pattern = rf"[^a-z0-9{allowed_chars}]+"
    text = re.sub(allowed_pattern, separator, text)
    text = re.sub(rf"{re.escape(separator)}+", separator, text)
    text = text.strip(separator)
    return text or None


def _coerce_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))
