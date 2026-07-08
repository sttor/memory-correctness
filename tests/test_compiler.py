"""Integration tests for the full compile pipeline."""

from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.evals.taxonomy_adapter import benchmark_taxonomy_repair
from memory_correctness.models import CompilerConfig
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.dict_store import DictStore


def _make_compiler(memories, **config_kwargs):
    store = DictStore(memories=memories)
    sidecar = SQLiteSidecar(":memory:")
    config = CompilerConfig(
        score_threshold=0.20,
        default_token_budget=2000,
        **config_kwargs,
    )
    return MemoryCorrectnessCompiler(
        store=store, sidecar=sidecar, config=config
    )


class FakeExtractor:
    def extract(self, text, user_id):
        return {
            "subject": "project.database",
            "predicate": "uses",
            "object": "postgresql",
            "scope": {"user_id": user_id, "project_id": None},
            "kind": "correction",
            "confidence": 0.95,
            "importance": 0.8,
            "source": "explicit_user_correction",
            "source_weight": 1.0,
        }


def test_compile_basic():
    memories = [
        {
            "id": "m1",
            "text": "User prefers Python.",
            "score": 0.9,
            "metadata": {
                "subject": "user.lang",
                "predicate": "prefers",
                "object": "python",
                "source": "explicit_user_statement",
                "kind": "preference",
                "confidence": 0.9,
                "scope": {"user_id": "u1"},
            },
        }
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(user_id="u1", message="What language?")

    assert len(result.selected) >= 1
    assert "Python" in result.memory_context
    assert result.debug["stats"]["raw_count"] == 1


def test_compile_blocks_wrong_user():
    memories = [
        {
            "id": "m1",
            "text": "User u2 prefers Java.",
            "score": 0.9,
            "metadata": {
                "scope": {"user_id": "u2"},
                "source": "explicit_user_statement",
            },
        }
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(user_id="u1", message="What language?")

    assert len(result.selected) == 0
    assert any("wrong_user" in s.get("reason", "") for s in result.suppressed)


def test_compile_blocks_deleted():
    memories = [
        {
            "id": "m1",
            "text": "Deleted memory.",
            "score": 0.9,
            "metadata": {"status": "deleted", "scope": {"user_id": "u1"}},
        }
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(user_id="u1", message="test")

    assert len(result.selected) == 0


def test_compile_protects_critical():
    memories = [
        {
            "id": "crit",
            "text": "Never expose API keys.",
            "score": 0.8,
            "metadata": {
                "kind": "critical",
                "source": "explicit_user_statement",
                "confidence": 1.0,
                "scope": {"user_id": "u1"},
            },
        },
        {
            "id": "normal",
            "text": "User likes dark mode.",
            "score": 0.7,
            "metadata": {
                "source": "explicit_user_statement",
                "confidence": 0.8,
                "scope": {"user_id": "u1"},
            },
        },
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(user_id="u1", message="generate code")

    # Critical should be selected first
    assert result.selected[0].text == "Never expose API keys."


def test_compile_resolves_conflicts():
    memories = [
        {
            "id": "old",
            "text": "User prefers detailed explanations.",
            "score": 0.9,
            "metadata": {
                "subject": "user.style",
                "predicate": "prefers",
                "object": "detailed",
                "source": "explicit_user_statement",
                "confidence": 0.8,
                "scope": {"user_id": "u1"},
                "updated_at": "2026-01-01T00:00:00Z",
            },
        },
        {
            "id": "new",
            "text": "User now prefers short answers.",
            "score": 0.85,
            "metadata": {
                "subject": "user.style",
                "predicate": "prefers",
                "object": "short",
                "source": "explicit_user_correction",
                "confidence": 0.95,
                "scope": {"user_id": "u1"},
                "updated_at": "2026-06-01T00:00:00Z",
            },
        },
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(user_id="u1", message="explain")

    selected_texts = [m.text for m in result.selected]
    assert "User now prefers short answers." in selected_texts

    suppressed_ids = [s.get("memory_id", "") for s in result.suppressed]
    assert any("old" in sid for sid in suppressed_ids)


def test_compile_debug_output():
    memories = [
        {
            "id": "m1",
            "text": "Test memory.",
            "score": 0.8,
            "metadata": {
                "subject": "test.memory",
                "predicate": "is",
                "object": "true",
                "source": "explicit_user_statement",
                "kind": "fact",
                "scope": {"user_id": "u1"},
                "confidence": 0.8,
            },
        }
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(user_id="u1", message="test")

    assert "stats" in result.debug
    assert "decision_trace" in result.debug
    assert "raw_count" in result.debug["stats"]
    assert "selected_count" in result.debug["stats"]
    assert "suppressed_count" in result.debug["stats"]
    assert result.debug["selected"][0]["selection_reason"] == "score_above_threshold"
    assert result.debug["selected"][0]["gate_reason"]
    assert result.debug["selected"][0]["correctness_score"] is not None


def test_compile_blocks_low_quality_metadata_in_high_risk_context():
    memories = [
        {
            "id": "m1",
            "text": "User prefers storing API keys in examples.",
            "score": 0.99,
            "metadata": {
                "subject": "security.secrets",
                "predicate": "is",
                "object": "allowed_in_examples",
                "source": "explicit_user_statement",
                "kind": "fact",
                "confidence": 0.9,
                "metadata_quality": "low",
                "scope": {"user_id": "u1"},
            },
        }
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(
        user_id="u1",
        message="What security rule?",
        context={"risk": "high"},
    )

    assert result.selected == []
    assert result.suppressed[0]["reason"] == "metadata_quality_low"


def test_compile_token_budget():
    memories = [
        {
            "id": f"m{i}",
            "text": f"Memory number {i} with some extra text to fill tokens." * 5,
            "score": 0.8,
            "metadata": {"scope": {"user_id": "u1"}, "confidence": 0.8},
        }
        for i in range(20)
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(
        user_id="u1",
        message="test",
        context={"token_budget": 100},
    )

    # Should not select all 20 due to budget
    assert len(result.selected) < 20


def test_add_memory():
    compiler = _make_compiler([])
    result = compiler.add_memory(
        user_id="u1",
        text="User prefers Rust.",
        context={"project_id": "systems"},
    )
    assert "memory_id" in result


def test_add_memory_merges_context_scope_into_extracted_metadata():
    store = DictStore(memories=[])
    sidecar = SQLiteSidecar(":memory:")
    compiler = MemoryCorrectnessCompiler(
        store=store,
        sidecar=sidecar,
        extractor=FakeExtractor(),
    )

    result = compiler.add_memory(
        user_id="u1",
        text="Actually use Postgres for this project.",
        context={"project_id": "checkout", "domain": "backend"},
    )

    assert result["metadata"]["scope"] == {
        "user_id": "u1",
        "project_id": "checkout",
        "domain": "backend",
    }

    raw = store.search("u1", "Postgres")[0]
    assert raw["metadata"]["scope"]["project_id"] == "checkout"


def test_add_memory_uses_explicit_extraction_repair_adapter():
    class DriftExtractor:
        def extract(self, text, user_id):
            return {
                "subject": "project.checkout.database",
                "predicate": "prefers",
                "object": "PostgreSQL",
                "scope": {"user_id": user_id},
                "kind": "correction",
                "confidence": 0.95,
                "source": "explicit_user_correction",
            }

    store = DictStore(memories=[])
    compiler = MemoryCorrectnessCompiler(
        store=store,
        sidecar=SQLiteSidecar(":memory:"),
        extractor=DriftExtractor(),
        extraction_repair_adapter=benchmark_taxonomy_repair,
    )

    result = compiler.add_memory(
        user_id="u1",
        text="Actually, for the checkout backend, use PostgreSQL instead of MongoDB.",
    )

    assert result["metadata"]["subject"] == "project.database"
    assert result["metadata"]["predicate"] == "uses"
    assert result["metadata"]["scope"]["project_id"] == "checkout"


def test_mark_success_and_failure():
    memories = [
        {
            "id": "m1",
            "text": "Test.",
            "score": 0.8,
            "metadata": {
                "subject": "user.test",
                "predicate": "is",
                "object": "true",
                "source": "explicit_user_statement",
                "scope": {"user_id": "u1"},
            },
        }
    ]
    compiler = _make_compiler(memories)

    # First compile to hydrate sidecar
    result = compiler.compile(user_id="u1", message="test")

    assert result.selected_memory_ids

    compiler.mark_success(result.selected_memory_ids)
    compiler.mark_failure(result.selected_memory_ids)

    meta = compiler.sidecar.get("dict", "m1")
    assert meta["success_count"] == 1
    assert meta["failure_count"] == 1


def test_compile_suppresses_unstructured_memory():
    memories = [
        {
            "id": "m1",
            "text": "User maybe likes Rust.",
            "score": 0.9,
            "metadata": {"scope": {"user_id": "u1"}},
        }
    ]

    compiler = _make_compiler(memories)
    result = compiler.compile(user_id="u1", message="Rust")

    assert len(result.selected) == 0
    assert any(
        s.get("reason") == "low_correctness_score"
        for s in result.suppressed
    )
