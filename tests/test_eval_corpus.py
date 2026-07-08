from pathlib import Path

from memory_correctness.evals.corpus import (
    coverage_summary,
    generate_comprehensive_cases,
)
from memory_correctness.evals.harness import load_cases, run_harness


_COMPREHENSIVE_DATASET = (
    Path(__file__).parents[1]
    / "memory_correctness"
    / "evals"
    / "datasets"
    / "comprehensive.jsonl"
)


def test_comprehensive_corpus_generator_coverage():
    cases = generate_comprehensive_cases()
    summary = coverage_summary(cases)

    assert summary["total_cases"] >= 1200
    assert summary["families"]["corrupt_metadata"] >= 150
    assert summary["families"]["scope_user"] >= 50
    assert summary["families"]["provider_score_noise"] >= 100
    assert summary["families"]["duplicate_exact"] >= 60
    assert summary["families"]["token_budget_pressure"] >= 60
    assert summary["tags"]["long"] >= 140
    assert summary["tags"]["short"] >= 160


def test_comprehensive_dataset_file_matches_generator_size():
    generated = generate_comprehensive_cases()
    persisted = load_cases(_COMPREHENSIVE_DATASET)

    assert len(persisted) == len(generated)
    assert persisted[0]["case_id"] == generated[0]["case_id"]


def test_comprehensive_dataset_passes_harness():
    results = run_harness(_COMPREHENSIVE_DATASET)

    assert results["aggregate"]["total_cases"] >= 1200
    assert results["aggregate"]["wrong_usage_rate"] == 0.0
    assert results["aggregate"]["scope_leakage_rate"] == 0.0
    assert results["aggregate"]["stale_leakage_rate"] == 0.0
    assert results["aggregate"]["pass_rate"] == 1.0
