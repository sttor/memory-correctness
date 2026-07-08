import urllib.error
import urllib.request

from memory_correctness import extraction as extraction_module
from memory_correctness.extraction import (
    LLMExtractor,
    NoOpExtractor,
    OpenAIExtractor,
    _urlopen_json,
    extract_correctness_metadata,
    metadata_quality,
    metadata_schema_valid,
    normalize_extracted_metadata,
    source_weight,
)
from memory_correctness.evals.taxonomy_adapter import benchmark_taxonomy_repair


class FakeHTTPResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return b'{"ok": true}'


class MessyExtractor(LLMExtractor):
    def extract(self, text, user_id):
        return {
            "subject": "User Editor",
            "predicate": "prefer",
            "object": "VS Code",
            "scope": {"user_id": "other", "project_id": "ide"},
            "kind": "pref",
            "confidence": 1.2,
            "importance": 0.8,
            "source": "explicit",
        }


class FlakyExtractor(LLMExtractor):
    def __init__(self):
        self.calls = 0

    def extract(self, text, user_id):
        self.calls += 1
        if self.calls == 1:
            return {"subject": None, "scope": {"user_id": user_id}}
        return {
            "subject": "User Editor",
            "predicate": "prefer",
            "object": "VS Code",
            "scope": {"user_id": user_id},
            "kind": "pref",
            "confidence": 0.9,
            "importance": 0.8,
            "source": "explicit",
        }


def test_source_weight():
    assert source_weight("explicit_user_correction") == 1.0
    assert source_weight("explicit_user_statement") == 0.9
    assert source_weight("observed") == 0.65
    assert source_weight("inferred") == 0.35
    assert source_weight("unknown") == 0.3
    assert source_weight("random_string") == 0.3

def test_noop_extractor():
    ext = NoOpExtractor()
    meta = ext.extract("I love coffee", "user_123")
    assert meta["subject"] is None
    assert meta["predicate"] is None
    assert meta["object"] is None
    assert meta["scope"] == {"user_id": "user_123"}
    assert meta["kind"] == "fact"
    assert meta["source"] == "unknown"


def test_extract_correctness_metadata_default():
    meta = extract_correctness_metadata("I love coffee", "user_123")
    assert meta["subject"] is None
    assert meta["scope"] == {"user_id": "user_123"}
    assert meta["metadata_quality"] == "abstain"


def test_openai_extractor_requires_explicit_model():
    try:
        OpenAIExtractor(client=object(), model="")
        assert False, "Should have raised ValueError"
    except ValueError as exc:
        assert "requires an explicit model" in str(exc)


def test_normalize_extracted_metadata_enforces_contract():
    meta = normalize_extracted_metadata(
        {
            "subject": "Project Framework",
            "predicate": "using",
            "object": "JAX",
            "scope": {"user_id": "other", "domain": "ml"},
            "kind": "statement",
            "source": "observed_behavior",
            "confidence": 0.95,
        },
        "u1",
    )

    assert meta["subject"] == "project.framework"
    assert meta["predicate"] == "uses"
    assert meta["scope"] == {"user_id": "u1", "domain": "ml"}
    assert meta["kind"] == "fact"
    assert meta["source"] == "observed"
    assert meta["source_weight"] == 0.65
    assert meta["confidence"] == 0.65
    assert meta["metadata_quality"] == "medium"

def test_extract_correctness_metadata_normalizes_extractor_output():
    meta = extract_correctness_metadata(
        "User prefers VS Code.",
        "u1",
        MessyExtractor(),
    )

    assert meta["subject"] == "user.editor"
    assert meta["predicate"] == "prefers"
    assert meta["scope"]["user_id"] == "u1"
    assert meta["source"] == "explicit_user_statement"
    assert meta["confidence"] == 0.9
    assert meta["metadata_quality"] == "high"


def test_extract_correctness_metadata_retries_until_schema_is_usable():
    extractor = FlakyExtractor()

    meta = extract_correctness_metadata(
        "User prefers VS Code.",
        "u1",
        extractor,
        max_attempts=2,
    )

    assert extractor.calls == 2
    assert meta["subject"] == "user.editor"
    assert meta["metadata_quality"] == "high"


def test_urlopen_json_retries_transient_failures(monkeypatch):
    calls = {"count": 0}

    def flaky_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] == 1:
            raise urllib.error.URLError("temporary")
        return FakeHTTPResponse()

    monkeypatch.setattr(
        extraction_module.urllib.request,
        "urlopen",
        flaky_urlopen,
    )

    result = _urlopen_json(
        urllib.request.Request("https://example.invalid"),
        timeout=1,
        max_retries=1,
        retry_sleep=0,
    )

    assert result == {"ok": True}
    assert calls["count"] == 2


def test_metadata_quality_classifies_risk_bands():
    high = normalize_extracted_metadata(
        {
            "subject": "user.editor",
            "predicate": "prefers",
            "object": "VS Code",
            "scope": {"user_id": "u1"},
            "kind": "preference",
            "source": "explicit_user_statement",
            "confidence": 0.9,
        },
        "u1",
    )
    inferred = {**high, "source": "inferred", "confidence": 0.35}
    low = {**high, "source": "unknown", "confidence": 0.5}
    abstain = {"scope": {"user_id": "u1"}}

    assert metadata_schema_valid(high)
    assert metadata_quality(high) == "high"
    assert metadata_quality(inferred) == "medium"
    assert metadata_quality(low) == "low"
    assert metadata_quality(abstain) == "abstain"


def test_normalize_extracted_metadata_does_not_repair_text_by_default():
    meta = normalize_extracted_metadata(
        {
            "subject": "project.checkout.database",
            "predicate": "prefers",
            "object": "PostgreSQL",
            "scope": {"user_id": "u1"},
            "kind": "correction",
            "source": "explicit_user_correction",
            "confidence": 0.95,
        },
        "u1",
        text="Actually, for the checkout backend, use PostgreSQL instead of MongoDB.",
    )

    assert meta["subject"] == "project.checkout.database"
    assert meta["predicate"] == "prefers"
    assert meta["scope"] == {"user_id": "u1"}


def test_optional_repair_adapter_fixes_project_backend_taxonomy():
    repaired = normalize_extracted_metadata(
        {
            "subject": "project.checkout.database",
            "predicate": "prefers",
            "object": "PostgreSQL",
            "scope": {"user_id": "u1"},
            "kind": "correction",
            "source": "explicit_user_correction",
            "confidence": 0.95,
        },
        "u1",
        text="Actually, for the checkout backend, use PostgreSQL instead of MongoDB.",
        repair_adapter=benchmark_taxonomy_repair,
    )

    assert repaired["subject"] == "project.database"
    assert repaired["predicate"] == "uses"
    assert repaired["scope"] == {
        "user_id": "u1",
        "project_id": "checkout",
        "domain": "backend",
    }


def test_extract_correctness_metadata_uses_explicit_repair_adapter():
    class DriftExtractor(LLMExtractor):
        def extract(self, text, user_id):
            return {
                "subject": "project.checkout.database",
                "predicate": "prefers",
                "object": "PostgreSQL",
                "scope": {"user_id": user_id},
                "kind": "correction",
                "source": "explicit_user_correction",
                "confidence": 0.95,
            }

    repaired = extract_correctness_metadata(
        "Actually, for the checkout backend, use PostgreSQL instead of MongoDB.",
        "u1",
        DriftExtractor(),
        repair_adapter=benchmark_taxonomy_repair,
    )

    assert repaired["subject"] == "project.database"
    assert repaired["predicate"] == "uses"
    assert repaired["scope"] == {
        "user_id": "u1",
        "project_id": "checkout",
        "domain": "backend",
    }
