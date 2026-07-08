import json
from pathlib import Path

from memory_correctness.extraction import LLMExtractor
from memory_correctness.evals.extractor_corpus import (
    coverage_summary,
    generate_extractor_golden_cases,
)
from memory_correctness.evals.extractor_eval import (
    compare_metadata,
    load_extractor_cases,
    run_extractor_eval,
)
from memory_correctness.evals.taxonomy_adapter import benchmark_taxonomy_repair


_EXTRACTOR_DATASET = (
    Path(__file__).parents[1]
    / "memory_correctness"
    / "evals"
    / "datasets"
    / "extractor_golden.jsonl"
)


class MappingExtractor(LLMExtractor):
    def __init__(self, cases):
        self.by_text = {
            case["text"]: case["expected"]
            for case in cases
        }

    def extract(self, text, user_id):
        return dict(self.by_text[text])


def test_compare_metadata_normalizes_alias_values():
    expected = {
        "subject": "user.editor",
        "predicate": "prefers",
        "object": "VS Code",
        "scope": {"user_id": "u1"},
        "kind": "preference",
        "source": "explicit_user_statement",
    }
    predicted = {
        "subject": "user.editor",
        "predicate": "prefers",
        "object": "vs code",
        "scope": {"user_id": "u1"},
        "kind": "preference",
        "source": "explicit_user_statement",
    }

    comparison = compare_metadata(predicted, expected)

    assert comparison["exact_match"] is True
    assert comparison["field_accuracy"] == 1.0


def test_extractor_golden_generator_coverage():
    cases = generate_extractor_golden_cases()
    summary = coverage_summary(cases)

    assert summary["total_cases"] >= 500
    assert summary["families"]["preference"] >= 60
    assert summary["families"]["correction"] >= 60
    assert summary["families"]["temporary"] >= 45
    assert summary["families"]["status"] >= 60
    assert summary["families"]["session_scope"] >= 40
    assert summary["sources"]["observed"] >= 30
    assert summary["sources"]["inferred"] >= 50
    assert summary["kinds"]["critical"] >= 45


def test_extractor_golden_dataset_matches_generator_size():
    generated = generate_extractor_golden_cases()
    persisted = load_extractor_cases(_EXTRACTOR_DATASET)

    assert len(persisted) == len(generated)
    assert persisted[0]["case_id"] == generated[0]["case_id"]


def test_mapping_extractor_scores_perfect_on_golden_set():
    cases = load_extractor_cases(_EXTRACTOR_DATASET)
    results = run_extractor_eval(
        _EXTRACTOR_DATASET,
        extractor=MappingExtractor(cases),
    )

    assert results["aggregate"]["field_accuracy"] == 1.0
    assert results["aggregate"]["exact_match_rate"] == 1.0
    assert results["aggregate"]["critical_match_rate"] == 1.0
    assert results["aggregate"]["schema_valid_rate"] == 1.0
    assert results["aggregate"]["abstention_rate"] == 0.0
    assert results["aggregate"]["dangerous_wrong_metadata_rate"] == 0.0


def test_noop_extractor_baseline_is_not_perfect():
    results = run_extractor_eval(_EXTRACTOR_DATASET)

    assert results["aggregate"]["exact_match_rate"] < 1.0
    assert results["aggregate"]["schema_valid_rate"] == 0.0
    assert results["aggregate"]["abstention_rate"] == 1.0
    assert results["aggregate"]["dangerous_wrong_metadata_rate"] == 0.0
    assert 0.0 < results["aggregate"]["per_field_accuracy"]["scope"] < 1.0
    assert results["aggregate"]["per_field_accuracy"]["subject"] == 0.0


def test_predictions_file_can_be_scored(tmp_path):
    case = generate_extractor_golden_cases()[0]
    dataset = tmp_path / "one_case.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    dataset.write_text(json.dumps(case) + "\n")
    predictions.write_text(json.dumps({
        "case_id": case["case_id"],
        "metadata": case["expected"],
    }) + "\n")

    results = run_extractor_eval(dataset, predictions_path=predictions)

    assert results["aggregate"]["exact_match_rate"] == 1.0


def test_predictions_file_can_score_only_present_cases(tmp_path):
    cases = generate_extractor_golden_cases()[:2]
    dataset = tmp_path / "cases.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    dataset.write_text("\n".join(json.dumps(case) for case in cases) + "\n")
    predictions.write_text(json.dumps({
        "case_id": cases[0]["case_id"],
        "metadata": cases[0]["expected"],
    }) + "\n")

    results = run_extractor_eval(
        dataset,
        predictions_path=predictions,
        only_predictions=True,
    )

    assert results["aggregate"]["total_cases"] == 1
    assert results["aggregate"]["exact_match_rate"] == 1.0


def test_structured_wrong_prediction_counts_as_dangerous(tmp_path):
    case = generate_extractor_golden_cases()[0]
    dataset = tmp_path / "one_case.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    wrong = dict(case["expected"])
    wrong["subject"] = "user.wrong_subject"
    dataset.write_text(json.dumps(case) + "\n")
    predictions.write_text(json.dumps({
        "case_id": case["case_id"],
        "metadata": wrong,
    }) + "\n")

    results = run_extractor_eval(dataset, predictions_path=predictions)

    assert results["aggregate"]["schema_valid_rate"] == 1.0
    assert results["aggregate"]["critical_match_rate"] == 0.0
    assert results["aggregate"]["dangerous_wrong_metadata_rate"] == 1.0


def test_predictions_use_repair_adapter_only_when_explicit(tmp_path):
    case = next(
        item for item in generate_extractor_golden_cases()
        if item["family"] == "correction"
    )
    dataset = tmp_path / "one_case.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    drifted = {
        **case["expected"],
        "subject": "project.checkout.database",
        "predicate": "prefers",
        "scope": {"user_id": "u1"},
    }
    dataset.write_text(json.dumps(case) + "\n")
    predictions.write_text(json.dumps({
        "case_id": case["case_id"],
        "metadata": drifted,
    }) + "\n")

    raw = run_extractor_eval(dataset, predictions_path=predictions)
    repaired = run_extractor_eval(
        dataset,
        predictions_path=predictions,
        repair_adapter=benchmark_taxonomy_repair,
    )

    assert raw["aggregate"]["exact_match_rate"] == 0.0
    assert repaired["aggregate"]["exact_match_rate"] == 1.0
