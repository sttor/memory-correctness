"""Conflict resolution for memory candidates.

Implements a two-tier conflict detection system:
    Tier 1: Structural conflicts via exact (user, project, domain, subject, predicate) key
    Tier 2: Semantic conflicts via n-gram Jaccard similarity on triples

Also handles additive vs. exclusive predicates to avoid incorrectly
suppressing valid multi-valued facts.
"""
from __future__ import annotations

from typing import Any

from memory_correctness.models import Memory, ScoringWeights, TaskFrame
from memory_correctness.scoring import authority_score
from memory_correctness.scope import (
    scope_contains,
    scoped_dimensions_match_task,
    scopes_equal,
    scopes_overlap,
    task_scope_specificity,
)


# ---------------------------------------------------------------------------
# Predicate taxonomy
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Conflict key
# ---------------------------------------------------------------------------


def conflict_key(memory: Memory) -> tuple:
    """Build a structural conflict key for a memory.

    Memories with the same key are potential conflicts.
    If subject or predicate is None, the memory gets a unique key
    (no structural conflict possible).
    """
    if not memory.subject or not memory.predicate:
        return ("__unique__", memory.id)

    return (
        memory.scope.get("user_id"),
        memory.scope.get("project_id"),
        memory.scope.get("domain"),
        memory.subject.lower().strip(),
        memory.predicate.lower().strip(),
    )


# ---------------------------------------------------------------------------
# Main resolver
# ---------------------------------------------------------------------------


def resolve_conflicts(
    memories: list[Memory],
    task: TaskFrame,
    weights: ScoringWeights | None = None,
    enable_semantic: bool = True,
    predicate_modes: dict[str, str] | None = None,
) -> tuple[list[Memory], list[dict[str, Any]]]:
    """Resolve conflicts among memory candidates.

    Returns:
        (winners, suppressed) where suppressed is a list of dicts
        with 'memory', 'reason', and 'winner' keys.
    """
    w = weights or ScoringWeights()

    # --- Tier 1: Structural conflict detection ---
    groups: dict[tuple, list[Memory]] = {}
    for memory in memories:
        key = _structural_group_key(memory)
        groups.setdefault(key, []).append(memory)

    winners: list[Memory] = []
    suppressed: list[dict[str, Any]] = []

    singletons: list[Memory] = []

    for key, group in groups.items():
        if len(group) == 1:
            singletons.append(group[0])
            continue

        # Check if the predicate is additive
        predicate = key[2] if len(key) > 2 and key[0] != "__unique__" else None
        if predicate and _is_additive_predicate(predicate, predicate_modes):
            for m in group:
                singletons.append(m)
            continue

        # Exclusive predicate: authority-based resolution
        group_winners, group_suppressed = _resolve_group(
            group, task, w
        )
        winners.extend(group_winners)
        suppressed.extend(group_suppressed)

    # --- Tier 2: Semantic conflict detection ---
    if enable_semantic and len(singletons) > 1:
        sem_winners, sem_suppressed = _resolve_semantic_conflicts(
            singletons, task, w, predicate_modes
        )
        winners.extend(sem_winners)
        suppressed.extend(sem_suppressed)
    else:
        winners.extend(singletons)

    return winners, suppressed


# ---------------------------------------------------------------------------
# Authority-based group resolution
# ---------------------------------------------------------------------------


def _resolve_group(
    group: list[Memory],
    task: TaskFrame,
    weights: ScoringWeights,
) -> tuple[list[Memory], list[dict[str, Any]]]:
    """Resolve a structural conflict group by scope-aware authority score."""
    ranked = sorted(
        group,
        key=lambda m: _resolution_score(m, task, weights),
        reverse=True,
    )

    winners: list[Memory] = []
    suppressed = []
    suppressed_ids: set[str] = set()

    for winner in ranked:
        if winner.id in suppressed_ids:
            continue

        winners.append(winner)

        for loser in ranked:
            if loser.id == winner.id or loser.id in suppressed_ids:
                continue

            if not _scopes_can_conflict(winner, loser, task):
                continue

            suppressed_ids.add(loser.id)
            suppressed.append(
                {
                    "memory": loser,
                    "reason": "conflict_lost",
                    "winner": winner.id,
                }
            )

    return winners, suppressed


# ---------------------------------------------------------------------------
# Semantic conflict detection (Tier 2)
# ---------------------------------------------------------------------------


def _resolve_semantic_conflicts(
    memories: list[Memory],
    task: TaskFrame,
    weights: ScoringWeights,
    predicate_modes: dict[str, str] | None = None,
) -> tuple[list[Memory], list[dict[str, Any]]]:
    """Detect and resolve semantic conflicts among structurally-unique memories.

    Uses n-gram Jaccard similarity on (subject, predicate, object) triples.
    If similarity > threshold AND objects differ, flag as soft conflict.
    """
    threshold = weights.semantic_conflict_threshold
    n = len(memories)

    suppressed_ids: set[str] = set()
    suppressed: list[dict[str, Any]] = []

    for i in range(n):
        if memories[i].id in suppressed_ids:
            continue
        for j in range(i + 1, n):
            if memories[j].id in suppressed_ids:
                continue

            if not (
                memories[i].subject and memories[j].subject
            ):
                continue

            if not _scopes_can_conflict(memories[i], memories[j], task):
                continue

            sim = _triple_similarity(memories[i], memories[j])

            if sim >= threshold and _objects_differ(
                memories[i], memories[j]
            ):
                pred_i = (
                    memories[i].predicate or ""
                ).lower()
                pred_j = (
                    memories[j].predicate or ""
                ).lower()
                if _is_additive_predicate(
                    pred_i, predicate_modes
                ) or _is_additive_predicate(pred_j, predicate_modes):
                    continue

                score_i = authority_score(
                    memories[i], task, weights
                )
                score_j = authority_score(
                    memories[j], task, weights
                )

                if score_i >= score_j:
                    winner, loser = memories[i], memories[j]
                else:
                    winner, loser = memories[j], memories[i]

                suppressed_ids.add(loser.id)
                suppressed.append(
                    {
                        "memory": loser,
                        "reason": "semantic_conflict_lost",
                        "winner": winner.id,
                        "similarity": round(sim, 3),
                    }
                )

    winners = [
        m for m in memories if m.id not in suppressed_ids
    ]
    return winners, suppressed


# ---------------------------------------------------------------------------
# Text similarity for conflict detection
# ---------------------------------------------------------------------------


def _triple_similarity(a: Memory, b: Memory) -> float:
    """Compute similarity between two memory triples using word n-gram Jaccard."""
    text_a = _triple_text(a)
    text_b = _triple_text(b)
    return _ngram_jaccard(text_a, text_b, n=2)


def _triple_text(memory: Memory) -> str:
    """Build a text representation of a memory's triple."""
    parts = []
    if memory.subject:
        parts.append(memory.subject.lower())
    if memory.predicate:
        parts.append(memory.predicate.lower())
    if memory.object:
        parts.append(memory.object.lower())
    return " ".join(parts)


def text_similarity(a: str, b: str, n: int = 3) -> float:
    """Compute n-gram Jaccard similarity between two texts.

    Used by the context packer for MMR diversity computation.
    """
    return _ngram_jaccard(a, b, n)


def _ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    """Jaccard similarity on word n-grams."""
    words_a = a.lower().split()
    words_b = b.lower().split()

    if len(words_a) < n or len(words_b) < n:
        set_a = set(words_a)
        set_b = set(words_b)
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    ngrams_a = set(
        tuple(words_a[i : i + n])
        for i in range(len(words_a) - n + 1)
    )
    ngrams_b = set(
        tuple(words_b[i : i + n])
        for i in range(len(words_b) - n + 1)
    )

    if not ngrams_a or not ngrams_b:
        return 0.0

    return len(ngrams_a & ngrams_b) / len(ngrams_a | ngrams_b)


def _objects_differ(a: Memory, b: Memory) -> bool:
    """Check if two memories have different objects."""
    obj_a = (a.object or "").lower().strip()
    obj_b = (b.object or "").lower().strip()
    if not obj_a or not obj_b:
        return False
    return obj_a != obj_b


def _structural_group_key(memory: Memory) -> tuple:
    """Build a broad grouping key before scope-aware resolution."""
    if not memory.subject or not memory.predicate:
        return ("__unique__", memory.id)

    return (
        memory.scope.get("user_id"),
        memory.subject.lower().strip(),
        memory.predicate.lower().strip(),
    )


def _resolution_score(
    memory: Memory,
    task: TaskFrame,
    weights: ScoringWeights,
) -> float:
    """Rank memories by authority plus current-task scope specificity."""
    return authority_score(memory, task, weights) + (
        0.3 * task_scope_specificity(memory.scope, task.scope)
    )


def _scopes_can_conflict(a: Memory, b: Memory, task: TaskFrame) -> bool:
    """Return True when two scoped memories can contradict in this task."""
    if not scopes_overlap(a.scope, b.scope):
        return False

    return scoped_dimensions_match_task(a.scope, task.scope) and \
           scoped_dimensions_match_task(b.scope, task.scope)


def _is_additive_predicate(
    predicate: str,
    predicate_modes: dict[str, str] | None = None,
) -> bool:
    """Check if a predicate allows multiple values."""
    p = predicate.lower().strip()
    if predicate_modes and p in predicate_modes:
        return predicate_modes[p] == "additive"
    return p in ADDITIVE_PREDICATES
