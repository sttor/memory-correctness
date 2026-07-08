"""Hybrid relevance calibration for retrieved memories.

Providers return semantic/vector scores on different scales. This module adds
deterministic lexical agreement and fuses it with the provider score before the
correctness scorer uses it.
"""
from __future__ import annotations

import re
from typing import Any

from memory_correctness.models import Memory, ScoringWeights, TaskFrame, clamp


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "should",
    "that",
    "the",
    "this",
    "to",
    "use",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
}


def lexical_relevance_score(memory: Memory, task: TaskFrame) -> float:
    """Score deterministic query/memory lexical agreement."""
    query_tokens = _tokens(task.message)
    if not query_tokens:
        return 0.0

    memory_tokens = _tokens(_memory_relevance_text(memory))
    if not memory_tokens:
        return 0.0

    query_set = set(query_tokens)
    memory_set = set(memory_tokens)
    overlap = query_set & memory_set
    if not overlap:
        return 0.0

    recall = len(overlap) / len(query_set)
    dice = (2 * len(overlap)) / (len(query_set) + len(memory_set))
    phrase_boost = _phrase_boost(task.message, memory.text)

    return clamp((0.75 * recall) + (0.25 * dice) + phrase_boost)


def hybrid_relevance_score(
    memory: Memory,
    task: TaskFrame,
    weights: ScoringWeights | None = None,
) -> float:
    """Fuse provider semantic score with deterministic lexical relevance.

    Provider scores are damped when lexical agreement is absent. This prevents a
    backend-specific score spike from dominating ranking while still allowing a
    strong vector match to help when lexical wording is sparse.
    """
    w = weights or ScoringWeights()
    provider_score = clamp(memory.semantic_score)

    if not task.message.strip():
        return provider_score

    lexical_score = lexical_relevance_score(memory, task)
    provider_floor = clamp(w.provider_score_lexical_floor)
    damped_provider = provider_score * (
        provider_floor + ((1.0 - provider_floor) * lexical_score)
    )

    provider_weight = max(w.relevance_provider_weight, 0.0)
    lexical_weight = max(w.relevance_lexical_weight, 0.0)
    total_weight = provider_weight + lexical_weight
    if total_weight == 0:
        return 0.0

    return clamp(
        (
            provider_weight * damped_provider
            + lexical_weight * lexical_score
        )
        / total_weight
    )


def relevance_debug(memory: Memory, task: TaskFrame) -> dict[str, Any]:
    """Return relevance components for debugging and benchmarks."""
    return {
        "provider_score": round(clamp(memory.semantic_score), 4),
        "lexical_score": round(lexical_relevance_score(memory, task), 4),
        "hybrid_score": round(hybrid_relevance_score(memory, task), 4),
    }


def _memory_relevance_text(memory: Memory) -> str:
    parts = [
        memory.text,
        memory.subject or "",
        memory.predicate or "",
        memory.object or "",
        memory.kind or "",
        memory.store or "",
        str(memory.scope.get("project_id", "")),
        str(memory.scope.get("domain", "")),
    ]
    return " ".join(part for part in parts if part)


def _tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized = [
        _stem(token)
        for token in tokens
        if token not in _STOPWORDS and len(token) > 1
    ]
    return [token for token in normalized if token and token not in _STOPWORDS]


def _stem(token: str) -> str:
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def _phrase_boost(query: str, text: str) -> float:
    normalized_query = " ".join(_tokens(query))
    normalized_text = " ".join(_tokens(text))
    if len(normalized_query) < 6 or not normalized_text:
        return 0.0
    return 0.1 if normalized_query in normalized_text else 0.0
