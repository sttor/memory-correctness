"""Context packing with Maximal Marginal Relevance (MMR).

Instead of greedily selecting by score, MMR balances relevance and
diversity (Carbonell & Goldstein, 1998):

    MMR(m_i) = lambda * score(m_i) - (1-lambda) * max_{m_j in S} sim(m_i, m_j)

This prevents the packer from selecting multiple memories that say
roughly the same thing, maximizing information gain per token.
"""
from __future__ import annotations

from memory_correctness.models import Memory
from memory_correctness.conflicts import text_similarity


def estimate_tokens(text: str) -> int:
    """Estimate token count for a text string.

    Uses the heuristic: tokens ~ words x 1.3.
    For more accuracy, install tiktoken and use estimate_tokens_tiktoken.
    """
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


def pack_context(
    protected: list[Memory],
    scored: list[tuple[Memory, float]],
    token_budget: int = 700,
    mmr_lambda: float = 0.7,
    enable_mmr: bool = True,
) -> list[Memory]:
    """Select memories for the LLM context window.

    1. Protected memories are packed first (budget permitting).
    2. Remaining budget is filled using MMR-based selection.
    3. Deduplication prevents exact text matches.

    Args:
        protected: Memories that bypass scoring (critical memories).
        scored: List of (memory, correctness_score) tuples.
        token_budget: Maximum tokens for memory context.
        mmr_lambda: MMR relevance-diversity tradeoff (1.0 = pure relevance).
        enable_mmr: If False, falls back to greedy selection by score.

    Returns:
        Ordered list of selected memories.
    """
    selected: list[Memory] = []
    used_tokens = 0
    seen_texts: set[str] = set()

    # --- Phase 1: Pack protected memories ---
    for memory in protected:
        text_key = memory.text.strip().lower()
        if text_key in seen_texts:
            continue

        tokens = estimate_tokens(memory.text)
        if used_tokens + tokens <= token_budget:
            selected.append(memory)
            used_tokens += tokens
            seen_texts.add(text_key)

    remaining_budget = token_budget - used_tokens

    if not scored or remaining_budget <= 0:
        return selected

    # --- Phase 2: MMR or greedy selection ---
    if enable_mmr:
        mmr_selected = _mmr_select(
            scored,
            selected,
            remaining_budget,
            mmr_lambda,
            seen_texts,
        )
    else:
        mmr_selected = _greedy_select(
            scored, remaining_budget, seen_texts
        )

    selected.extend(mmr_selected)
    return selected


def _mmr_select(
    scored: list[tuple[Memory, float]],
    already_selected: list[Memory],
    budget: int,
    mmr_lambda: float,
    seen_texts: set[str],
) -> list[Memory]:
    """Iterative MMR selection."""
    selected: list[Memory] = []
    all_selected: list[Memory] = list(already_selected)
    used_tokens = 0

    remaining = [
        (m, s)
        for m, s in scored
        if m.text.strip().lower() not in seen_texts
    ]

    while remaining and used_tokens < budget:
        best_mmr = -float("inf")
        best_idx = -1

        for idx, (memory, score) in enumerate(remaining):
            relevance = score

            if all_selected:
                max_sim = max(
                    text_similarity(memory.text, sel.text, n=3)
                    for sel in all_selected
                )
            else:
                max_sim = 0.0

            mmr = (
                mmr_lambda * relevance
                - (1.0 - mmr_lambda) * max_sim
            )

            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx

        if best_idx < 0:
            break

        memory, score = remaining[best_idx]
        text_key = memory.text.strip().lower()

        # Exact text dedup
        if text_key in seen_texts:
            remaining.pop(best_idx)
            continue

        tokens = estimate_tokens(memory.text)

        if used_tokens + tokens > budget:
            remaining.pop(best_idx)
            continue

        selected.append(memory)
        all_selected.append(memory)
        used_tokens += tokens
        seen_texts.add(text_key)
        remaining.pop(best_idx)

    return selected


def _greedy_select(
    scored: list[tuple[Memory, float]],
    budget: int,
    seen_texts: set[str],
) -> list[Memory]:
    """Fallback greedy selection by score."""
    selected: list[Memory] = []
    used_tokens = 0

    ranked = sorted(
        scored, key=lambda item: item[1], reverse=True
    )

    for memory, score in ranked:
        text_key = memory.text.strip().lower()
        if text_key in seen_texts:
            continue

        tokens = estimate_tokens(memory.text)
        if used_tokens + tokens > budget:
            continue

        selected.append(memory)
        used_tokens += tokens
        seen_texts.add(text_key)

    return selected


def render_context(memories: list[Memory]) -> str:
    """Render selected memories into a text block for the LLM context."""
    if not memories:
        return ""

    lines = ["Relevant memory:"]
    for memory in memories:
        lines.append(f"- {memory.text}")

    return "\n".join(lines)
