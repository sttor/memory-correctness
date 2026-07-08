"""Tests for the normalizer module — edge cases and provider field mapping."""
from datetime import datetime, timezone
import json

from memory_correctness.normalizer import (
    normalize_provider_memory,
    has_minimum_correctness_metadata,
    fallback_metadata,
    merge_memory_with_meta,
    _parse_ts,
    _source_weight,
)


# ── Provider field mapping ────────────────────────────────────

def test_normalize_mem0_memory_field():
    """Mem0 uses 'memory' field for text."""
    raw = {"id": "m1", "memory": "User prefers dark mode.", "score": 0.9}
    mem = normalize_provider_memory(raw, "mem0", "u1")
    assert mem.text == "User prefers dark mode."
    assert mem.backend == "mem0"


def test_normalize_zep_fact_field():
    """Zep uses 'fact' field for text."""
    raw = {"id": "z1", "fact": "User speaks French.", "score": 0.8}
    mem = normalize_provider_memory(raw, "zep", "u1")
    assert mem.text == "User speaks French."


def test_normalize_supermemory_content_field():
    """Supermemory uses 'content' field for text."""
    raw = {"id": "s1", "content": "User likes hiking.", "score": 0.7}
    mem = normalize_provider_memory(raw, "supermemory", "u1")
    assert mem.text == "User likes hiking."


def test_normalize_standard_text_field():
    """Standard 'text' field should work."""
    raw = {"id": "x1", "text": "Some fact.", "score": 0.5}
    mem = normalize_provider_memory(raw, "custom", "u1")
    assert mem.text == "Some fact."


def test_normalize_empty_text_fallback():
    """Missing text fields should produce empty string."""
    raw = {"id": "x2", "score": 0.5}
    mem = normalize_provider_memory(raw, "custom", "u1")
    assert mem.text == ""


def test_normalize_id_format():
    """ID should be backend:backend_id format."""
    raw = {"id": "abc123", "text": "test"}
    mem = normalize_provider_memory(raw, "mem0", "u1")
    assert mem.id == "mem0:abc123"
    assert mem.backend_memory_id == "abc123"


def test_normalize_json_encoded_scope_metadata():
    raw = {
        "id": "m1",
        "text": "User prefers short answers.",
        "metadata": {
            "subject": "user.answer_style",
            "predicate": "prefers",
            "object": "short",
            "scope": json.dumps({"user_id": "u1", "project_id": "p1"}),
            "source": "explicit_user_statement",
        },
    }

    mem = normalize_provider_memory(raw, "pinecone", "u1")

    assert mem.scope == {"user_id": "u1", "project_id": "p1"}
    assert mem.subject == "user.answer_style"


def test_normalize_json_encoded_metadata_blob():
    raw = {
        "id": "m1",
        "text": "User prefers Python.",
        "metadata": json.dumps({
            "subject": "user.language",
            "predicate": "prefers",
            "object": "python",
            "scope": {"user_id": "u1"},
            "source": "explicit_user_statement",
        }),
    }

    mem = normalize_provider_memory(raw, "custom", "u1")

    assert mem.subject == "user.language"
    assert mem.scope == {"user_id": "u1"}


def test_normalize_metadata_contract_preserves_stored_scope_user():
    raw = {
        "id": "m1",
        "text": "User u2 prefers Neovim.",
        "metadata": {
            "subject": "User Editor",
            "predicate": "prefer",
            "object": "Neovim",
            "scope": {"user_id": "u2"},
            "source": "explicit",
            "kind": "pref",
        },
    }

    mem = normalize_provider_memory(raw, "custom", "u1")

    assert mem.scope == {"user_id": "u2"}
    assert mem.subject == "user.editor"
    assert mem.predicate == "prefers"
    assert mem.source == "explicit_user_statement"
    assert mem.kind == "preference"


def test_normalize_provider_memory_preserves_extra_metadata_fields():
    raw = {
        "id": "m1",
        "text": "User prefers Python.",
        "metadata": {
            "subject": "user.language",
            "predicate": "prefers",
            "object": "python",
            "scope": {"user_id": "u1"},
            "source": "explicit_user_statement",
            "eval_id": "gold_1",
        },
    }

    mem = normalize_provider_memory(raw, "custom", "u1")

    assert mem.eval_id == "gold_1"


def test_normalize_generated_id():
    """Missing ID should generate one."""
    raw = {"text": "test"}
    mem = normalize_provider_memory(raw, "mem0", "u1")
    assert mem.id.startswith("mem0:")


# ── Timestamp parsing ─────────────────────────────────────────

def test_parse_ts_none():
    assert _parse_ts(None) is None


def test_parse_ts_empty_string():
    assert _parse_ts("") is None


def test_parse_ts_iso_format():
    dt = _parse_ts("2026-07-01T10:00:00+00:00")
    assert dt is not None
    assert dt.year == 2026
    assert dt.month == 7


def test_parse_ts_unix_timestamp():
    dt = _parse_ts(1719820800)  # some unix ts
    assert dt is not None
    assert isinstance(dt, datetime)


def test_parse_ts_datetime_passthrough():
    now = datetime.now(timezone.utc)
    assert _parse_ts(now) is now


def test_parse_ts_naive_datetime_gets_utc():
    naive = datetime(2026, 1, 1, 0, 0, 0)
    result = _parse_ts(naive)
    assert result.tzinfo == timezone.utc


# ── Source weights ─────────────────────────────────────────────

def test_source_weight_correction():
    assert _source_weight("explicit_user_correction") == 1.0


def test_source_weight_explicit():
    assert _source_weight("explicit_user_statement") == 0.9


def test_source_weight_observed():
    assert _source_weight("observed") == 0.65


def test_source_weight_inferred():
    assert _source_weight("inferred") == 0.35


def test_source_weight_unknown_default():
    assert _source_weight("something_random") == 0.3


# ── has_minimum_correctness_metadata ───────────────────────────

def test_has_metadata_true():
    raw = {
        "id": "m1", "text": "test", "score": 0.9,
        "metadata": {
            "subject": "user.lang", "predicate": "prefers",
            "scope": {"user_id": "u1"}, "source": "observed",
            "status": "active",
        },
    }
    mem = normalize_provider_memory(raw, "test", "u1")
    assert has_minimum_correctness_metadata(mem) is True


def test_has_metadata_false_no_subject():
    raw = {"id": "m1", "text": "test", "score": 0.9, "metadata": {}}
    mem = normalize_provider_memory(raw, "test", "u1")
    assert has_minimum_correctness_metadata(mem) is False


# ── fallback_metadata ─────────────────────────────────────────

def test_fallback_metadata_conservative():
    raw = {"id": "m1", "text": "test", "score": 0.5}
    mem = normalize_provider_memory(raw, "test", "u1")
    fb = fallback_metadata(mem, "u1")
    assert fb["confidence"] == 0.5
    assert fb["source"] == "unknown"
    assert fb["source_weight"] == 0.3
    assert fb["scope"]["user_id"] == "u1"


# ── merge_memory_with_meta ────────────────────────────────────

def test_merge_preserves_original_when_no_meta():
    raw = {"id": "m1", "text": "test", "score": 0.9, "metadata": {"confidence": 0.8}}
    mem = normalize_provider_memory(raw, "test", "u1")
    merged = merge_memory_with_meta(mem, {})
    assert merged.confidence == 0.8  # unchanged


def test_merge_overrides_with_sidecar():
    raw = {"id": "m1", "text": "test", "score": 0.9, "metadata": {"confidence": 0.5}}
    mem = normalize_provider_memory(raw, "test", "u1")
    merged = merge_memory_with_meta(mem, {"confidence": 0.95, "status": "silent"})
    assert merged.confidence == 0.95
    assert merged.status == "silent"
