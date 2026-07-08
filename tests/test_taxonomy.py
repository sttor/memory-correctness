from memory_correctness.taxonomy import (
    canonical_predicate,
    canonical_subject,
    is_additive_predicate,
    normalize_correctness_metadata,
    normalize_kind,
    normalize_source,
    predicate_mode,
    source_weight_for,
)


def test_canonical_subject_preserves_existing_dotted_keys():
    assert canonical_subject("user.answer_style") == "user.answer_style"
    assert canonical_subject("User Editor") == "user.editor"


def test_canonical_predicate_aliases_are_stable():
    assert canonical_predicate("prefer") == "prefers"
    assert canonical_predicate("Used Before") == "has_used"
    assert canonical_predicate("is default") == "default_is"


def test_predicate_modes_default_to_correctness_first_exclusive():
    assert predicate_mode("likes") == "additive"
    assert is_additive_predicate("like")
    assert predicate_mode("some_new_relation") == "exclusive"


def test_predicate_mode_override_uses_canonical_predicate():
    assert is_additive_predicate(
        "prefer",
        predicate_modes={"prefers": "additive"},
    )


def test_source_and_kind_aliases():
    assert normalize_source("correction") == "explicit_user_correction"
    assert normalize_source("random") == "unknown"
    assert source_weight_for("explicit") == 0.9
    assert normalize_kind("policy") == "rule"
    assert normalize_kind("unknown_kind") == "fact"


def test_normalize_correctness_metadata_contract_for_extractor_output():
    meta = normalize_correctness_metadata(
        {
            "subject": "User Editor",
            "predicate": "prefer",
            "object": "VS Code",
            "scope": {"user_id": "wrong", "project_id": "webapp"},
            "kind": "pref",
            "source": "explicit",
            "confidence": 1.7,
            "importance": -1,
        },
        user_id="u1",
        force_user_id=True,
        cap_confidence_by_source=True,
    )

    assert meta["subject"] == "user.editor"
    assert meta["predicate"] == "prefers"
    assert meta["object"] == "VS Code"
    assert meta["scope"] == {"user_id": "u1", "project_id": "webapp"}
    assert meta["kind"] == "preference"
    assert meta["source"] == "explicit_user_statement"
    assert meta["source_weight"] == 0.9
    assert meta["confidence"] == 0.9
    assert meta["importance"] == 0.0
