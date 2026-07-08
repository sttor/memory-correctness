"""Deterministic randomized invariants for MCT.

These tests use a fixed seed to cover more state combinations without adding
Hypothesis as a runtime dependency.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.models import CompilerConfig
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.dict_store import DictStore


_NOW = datetime(2026, 7, 1, tzinfo=timezone.utc)


def _compiler(memories):
    return MemoryCorrectnessCompiler(
        store=DictStore(memories=memories),
        sidecar=SQLiteSidecar(":memory:"),
        config=CompilerConfig(score_threshold=0.15, default_token_budget=2000),
    )


def _memory(memory_id, *, value, source="explicit_user_statement", **metadata):
    updated_at = metadata.pop("updated_at", _NOW.isoformat())
    scope = metadata.pop("scope", {"user_id": "u1"})
    return {
        "id": memory_id,
        "text": f"User output format is {value}.",
        "score": metadata.pop("score", 0.9),
        "metadata": {
            "subject": metadata.pop("subject", "user.output_format"),
            "predicate": metadata.pop("predicate", "prefers"),
            "object": value,
            "source": source,
            "kind": metadata.pop("kind", "preference"),
            "confidence": metadata.pop("confidence", 0.9),
            "scope": scope,
            "updated_at": updated_at,
            **metadata,
        },
    }


def _ids(result):
    return [memory_id.split(":", 1)[-1] for memory_id in result.selected_memory_ids]


def test_randomized_correction_chains_always_select_latest_correction():
    rng = random.Random(1337)
    values = ["verbose", "json", "yaml", "markdown", "plain_text"]

    for case_index in range(50):
        chain_length = rng.randint(2, 6)
        memories = []
        for index in range(chain_length):
            value = values[(case_index + index) % len(values)]
            is_latest = index == chain_length - 1
            memories.append(_memory(
                f"m{index}",
                value=value,
                source=(
                    "explicit_user_correction"
                    if is_latest
                    else "explicit_user_statement"
                ),
                kind="correction" if is_latest else "preference",
                confidence=0.97 if is_latest else 0.75,
                score=0.5 if is_latest else rng.uniform(0.8, 1.0),
                updated_at=(
                    _NOW - timedelta(days=chain_length - index)
                ).isoformat(),
            ))

        result = _compiler(memories).compile("u1", "How should I answer?")

        selected = _ids(result)
        assert selected == [f"m{chain_length - 1}"]
        assert all(
            memory_id not in selected
            for memory_id in [f"m{i}" for i in range(chain_length - 1)]
        )


def test_randomized_scope_mismatches_never_leak():
    rng = random.Random(2026)
    dimensions = ["user_id", "project_id", "domain", "session_id"]

    for index in range(80):
        dimension = dimensions[index % len(dimensions)]
        right_scope = {
            "user_id": "u1",
            "project_id": "agent",
            "domain": "backend",
            "session_id": "s1",
        }
        wrong_scope = dict(right_scope)
        wrong_scope[dimension] = f"wrong-{rng.randint(1, 999)}"

        memories = [
            _memory("right", value="json", scope=right_scope, score=0.5),
            _memory("wrong", value="xml", scope=wrong_scope, score=1.0),
        ]

        result = _compiler(memories).compile(
            "u1",
            "What output format?",
            context={
                "project_id": "agent",
                "domain": "backend",
                "session_id": "s1",
            },
        )

        selected = _ids(result)
        assert selected == ["right"]
        assert "wrong" not in selected


def test_randomized_lifecycle_states_never_select_invalid_memory():
    rng = random.Random(9001)
    statuses = ["deleted", "expired", "silent", "superseded"]

    for index in range(80):
        status = statuses[index % len(statuses)]
        invalid = _memory(
            "invalid",
            value="staging",
            status=status,
            superseded_by="active" if status == "superseded" else None,
            score=1.0,
        )
        if rng.choice([True, False]):
            invalid["metadata"]["valid_until"] = (
                _NOW - timedelta(days=1)
            ).isoformat()

        memories = [
            _memory("active", value="production", score=0.5),
            invalid,
        ]

        result = _compiler(memories).compile("u1", "Which env?")

        selected = _ids(result)
        assert selected == ["active"]
        assert "invalid" not in selected
