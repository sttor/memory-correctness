from memory_correctness.extraction import (
    NoOpExtractor,
    extract_correctness_metadata,
    source_weight,
)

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
