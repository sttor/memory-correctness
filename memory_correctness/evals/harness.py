"""Benchmark harness for memory-correctness evaluation datasets."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.evals.metrics import (
    aggregate_case_metrics,
    case_passed,
    compute_case_metrics,
    normalize_actual_suppressed,
    normalize_expected_suppressed,
    normalize_memory_ids,
)
from memory_correctness.models import CompilerConfig
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.dict_store import DictStore


_DATASETS_DIR = pathlib.Path(__file__).parent / "datasets"
_DEFAULT_DATASET = _DATASETS_DIR / "adversarial.jsonl"

_METADATA_FIELDS = (
    "subject",
    "predicate",
    "object",
    "source",
    "kind",
    "confidence",
    "importance",
    "status",
    "scope",
    "created_at",
    "updated_at",
    "valid_from",
    "valid_until",
    "last_used_at",
    "store",
    "success_count",
    "failure_count",
    "superseded_by",
    "evidence",
)


def load_cases(dataset_path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Load JSONL benchmark cases."""
    path = pathlib.Path(dataset_path)
    cases: list[dict[str, Any]] = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            case = json.loads(stripped)
            case.setdefault("case_id", f"{path.stem}_{line_number}")
            cases.append(case)
    return cases


def run_case(
    case: dict[str, Any],
    *,
    config: CompilerConfig | None = None,
) -> dict[str, Any]:
    """Run one benchmark case through the real compiler pipeline."""
    context = dict(case.get("context", {}))
    user_id = context.pop("user_id", "u1")
    query = case.get("query", "")

    compiler = MemoryCorrectnessCompiler(
        store=DictStore(memories=_build_raw_memories(case, user_id)),
        sidecar=SQLiteSidecar(":memory:"),
        config=config or _default_config(),
    )

    result = compiler.compile(
        user_id=user_id,
        message=query,
        context=context,
    )

    predicted_selected = normalize_memory_ids(result.selected_memory_ids)
    actual_suppressed = normalize_actual_suppressed(result.suppressed)
    metrics = compute_case_metrics(
        predicted_selected=predicted_selected,
        expected_selected=case.get("expected_selected", []),
        expected_suppressed=case.get("expected_suppressed", []),
        actual_suppressed=actual_suppressed,
        tags=case.get("tags", []),
    )

    return {
        "case_id": case.get("case_id"),
        "tags": case.get("tags", []),
        "predicted_selected": predicted_selected,
        "expected_selected": normalize_memory_ids(
            case.get("expected_selected", [])
        ),
        "expected_suppressed": normalize_expected_suppressed(
            case.get("expected_suppressed", [])
        ),
        "suppressed_reasons": actual_suppressed,
        "metrics": metrics,
        "passed": case_passed(metrics),
    }


def run_harness(
    dataset_path: str | pathlib.Path | None = None,
    *,
    config: CompilerConfig | None = None,
) -> dict[str, Any]:
    """Run all cases in a dataset and return per-case and aggregate results."""
    path = pathlib.Path(dataset_path or _DEFAULT_DATASET)
    cases = [
        run_case(case, config=config)
        for case in load_cases(path)
    ]
    aggregate = aggregate_case_metrics(
        [case["metrics"] for case in cases]
    )
    return {
        "dataset": str(path),
        "aggregate": aggregate,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run memory-correctness evaluation harness."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default=str(_DEFAULT_DATASET),
        help="Path to a JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full machine-readable results.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero when any benchmark case fails.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print only aggregate metrics.",
    )
    args = parser.parse_args(argv)

    results = run_harness(args.dataset)
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    elif args.summary_only:
        _print_summary(results)
    else:
        _print_report(results)

    if args.fail_on_regression and results["aggregate"]["pass_rate"] < 1.0:
        return 1
    return 0


def _build_raw_memories(
    case: dict[str, Any],
    user_id: str,
) -> list[dict[str, Any]]:
    raw_memories: list[dict[str, Any]] = []
    for memory in case.get("memories", []):
        metadata_raw = memory.get("metadata") or {}
        metadata = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}
        for field in _METADATA_FIELDS:
            if field in memory and field not in metadata:
                metadata[field] = memory[field]
        metadata.setdefault("scope", {"user_id": user_id})
        raw_memories.append({
            "id": memory["id"],
            "text": memory["text"],
            "score": memory.get("score", 0.8),
            "metadata": metadata,
        })
    return raw_memories


def _default_config() -> CompilerConfig:
    return CompilerConfig(
        score_threshold=0.15,
        default_token_budget=2000,
    )


def _print_report(results: dict[str, Any]) -> None:
    aggregate = results["aggregate"]
    print("memory-correctness evaluation")
    print(f"dataset: {results['dataset']}")
    print()
    for case in results["cases"]:
        metrics = case["metrics"]
        status = "PASS" if case["passed"] else "FAIL"
        print(
            f"[{status}] {case['case_id']} "
            f"precision={metrics['precision']:.2f} "
            f"recall={metrics['recall']:.2f} "
            f"wrong_usage={metrics['wrong_usage_rate']:.2f}"
        )
        if not case["passed"]:
            print(f"  selected: {case['predicted_selected']}")
            print(f"  expected: {case['expected_selected']}")
            print(f"  suppressed: {case['suppressed_reasons']}")

    print()
    print("aggregate")
    print(f"  precision:                   {aggregate['precision']:.4f}")
    print(f"  recall:                      {aggregate['recall']:.4f}")
    print(f"  wrong_usage_rate:            {aggregate['wrong_usage_rate']:.4f}")
    print(f"  scope_leakage_rate:          {aggregate['scope_leakage_rate']:.4f}")
    print(f"  stale_leakage_rate:          {aggregate['stale_leakage_rate']:.4f}")
    print(
        "  conflict_winner_accuracy:   "
        f"{aggregate['conflict_winner_accuracy']:.4f}"
    )
    print(
        "  suppression_reason_accuracy:"
        f" {aggregate['suppression_reason_accuracy']:.4f}"
    )
    print(f"  pass_rate:                   {aggregate['pass_rate']:.4f}")
    print(f"  total_cases:                 {aggregate['total_cases']}")


def _print_summary(results: dict[str, Any]) -> None:
    aggregate = results["aggregate"]
    print("memory-correctness evaluation")
    print(f"dataset: {results['dataset']}")
    print("aggregate")
    print(f"  precision:                   {aggregate['precision']:.4f}")
    print(f"  recall:                      {aggregate['recall']:.4f}")
    print(f"  wrong_usage_rate:            {aggregate['wrong_usage_rate']:.4f}")
    print(f"  scope_leakage_rate:          {aggregate['scope_leakage_rate']:.4f}")
    print(f"  stale_leakage_rate:          {aggregate['stale_leakage_rate']:.4f}")
    print(
        "  conflict_winner_accuracy:   "
        f"{aggregate['conflict_winner_accuracy']:.4f}"
    )
    print(
        "  suppression_reason_accuracy:"
        f" {aggregate['suppression_reason_accuracy']:.4f}"
    )
    print(f"  pass_rate:                   {aggregate['pass_rate']:.4f}")
    print(f"  total_cases:                 {aggregate['total_cases']}")


if __name__ == "__main__":
    raise SystemExit(main())
