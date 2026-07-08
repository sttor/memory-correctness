"""Evaluation benchmark utilities for memory-correctness."""

__all__ = [
    "aggregate_case_metrics",
    "case_passed",
    "convert_locomo_to_cases",
    "convert_longmemeval_to_cases",
    "convert_memsyco_to_cases",
    "compute_case_metrics",
    "load_cases",
    "load_extractor_cases",
    "load_locomo",
    "load_longmemeval",
    "load_memsyco",
    "run_baseline_comparison",
    "run_case",
    "run_invariant_suite",
    "run_extractor_eval",
    "generate_predictions",
    "run_harness",
    "run_raw_provider_baseline",
    "run_store_mct_case",
    "run_store_retrieval_case",
    "seed_case_memories",
]


def __getattr__(name):
    if name in {"load_cases", "run_case", "run_harness"}:
        from memory_correctness.evals import harness
        return getattr(harness, name)
    if name in {"load_extractor_cases", "run_extractor_eval"}:
        from memory_correctness.evals import extractor_eval
        return getattr(extractor_eval, name)
    if name == "generate_predictions":
        from memory_correctness.evals import extractor_predictions
        return getattr(extractor_predictions, name)
    if name in {
        "run_baseline_comparison",
        "run_raw_provider_baseline",
        "run_store_mct_case",
        "run_store_retrieval_case",
        "seed_case_memories",
    }:
        from memory_correctness.evals import baselines
        return getattr(baselines, name)
    if name in {"convert_longmemeval_to_cases", "load_longmemeval"}:
        from memory_correctness.evals import longmemeval
        return getattr(longmemeval, name)
    if name in {"convert_locomo_to_cases", "load_locomo"}:
        from memory_correctness.evals import locomo
        return getattr(locomo, name)
    if name in {"convert_memsyco_to_cases", "load_memsyco"}:
        from memory_correctness.evals import memsyco
        return getattr(memsyco, name)
    if name == "run_invariant_suite":
        from memory_correctness.evals import invariants
        return getattr(invariants, name)
    if name in {
        "aggregate_case_metrics",
        "case_passed",
        "compute_case_metrics",
    }:
        from memory_correctness.evals import metrics
        return getattr(metrics, name)
    raise AttributeError(name)
