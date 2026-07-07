"""Unit tests for context packer."""
from memory_correctness.models import Memory
from memory_correctness.packer import (
    estimate_tokens,
    pack_context,
    render_context,
)


def _mem(id, text, **kwargs):
    return Memory(id=id, text=text, **kwargs)


# --- Token estimation ---


def test_estimate_tokens_empty():
    assert estimate_tokens("") == 0


def test_estimate_tokens_normal():
    tokens = estimate_tokens("This is a test sentence with seven words")
    assert tokens > 0
    assert tokens == int(8 * 1.3)  # 8 words * 1.3


# --- Pack context ---


def test_pack_protected_first():
    protected = [_mem("p1", "Critical rule: never expose secrets.")]
    scored = [(_mem("s1", "User prefers dark mode."), 0.9)]

    selected = pack_context(protected, scored, token_budget=1000)
    assert selected[0].id == "p1"


def test_pack_respects_budget():
    long_text = "word " * 1000  # ~1000 words → ~1300 tokens
    scored = [(_mem("s1", long_text), 0.9)]

    selected = pack_context([], scored, token_budget=100)
    assert len(selected) == 0


def test_pack_deduplicates():
    scored = [
        (_mem("s1", "User prefers dark mode."), 0.9),
        (_mem("s2", "User prefers dark mode."), 0.85),
    ]

    selected = pack_context([], scored, token_budget=1000)
    assert len(selected) == 1


def test_pack_mmr_selects_diverse():
    scored = [
        (_mem("s1", "User prefers dark mode in the editor."), 0.9),
        (_mem("s2", "User prefers dark mode in the editor settings."), 0.88),
        (_mem("s3", "Deploy to production using Docker containers."), 0.85),
    ]

    # With MMR enabled, s3 should be preferred over s2 due to diversity
    selected = pack_context([], scored, token_budget=1000, mmr_lambda=0.5)
    selected_ids = [m.id for m in selected]
    assert "s1" in selected_ids
    assert "s3" in selected_ids


def test_pack_greedy_fallback():
    scored = [
        (_mem("s1", "memory one"), 0.9),
        (_mem("s2", "memory two"), 0.8),
        (_mem("s3", "memory three"), 0.7),
    ]

    selected = pack_context(
        [], scored, token_budget=1000, enable_mmr=False
    )
    # Greedy: should be ordered by score
    assert selected[0].id == "s1"


# --- Render context ---


def test_render_empty():
    assert render_context([]) == ""


def test_render_format():
    memories = [
        _mem("m1", "User prefers Python."),
        _mem("m2", "Deploy via Docker."),
    ]
    rendered = render_context(memories)
    assert "Relevant memory:" in rendered
    assert "- User prefers Python." in rendered
    assert "- Deploy via Docker." in rendered
