from memory_correctness.evals.invariants import (
    coverage_summary,
    generate_invariant_cases,
    run_invariant_suite,
)


def test_invariant_suite_coverage():
    cases = generate_invariant_cases(cases_per_family=40)
    summary = coverage_summary(cases)

    assert summary["total_cases"] >= 300
    assert summary["families"]["lifecycle"] >= 40
    assert summary["families"]["scope"] >= 40
    assert summary["families"]["session_scope"] >= 40
    assert summary["families"]["correction"] >= 40
    assert summary["families"]["risk_metadata"] >= 40
    assert summary["invariants"]["never_select"] >= 200
    assert summary["invariants"]["must_select"] >= 160


def test_invariant_suite_passes_real_compiler_pipeline():
    result = run_invariant_suite(cases_per_family=40)

    assert result["passed"] is True
    assert result["failures"] == []
    assert result["aggregate"]["wrong_usage_rate"] == 0.0
    assert result["aggregate"]["scope_leakage_rate"] == 0.0
    assert result["aggregate"]["stale_leakage_rate"] == 0.0
    assert result["aggregate"]["pass_rate"] == 1.0
