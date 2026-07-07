"""wrong-memory-eval: Evaluation benchmark for memory-correctness.

Runs the correctness pipeline against a dataset of known-answer test
cases and reports precision, recall, wrong_usage_rate, and
critical_recall.

Usage::

    python -m memory_correctness.evals.wrong_memory_eval

Or in code::

    from memory_correctness.evals.wrong_memory_eval import run_eval
    results = run_eval()
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.models import CompilerConfig
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.dict_store import DictStore


_DATASETS_DIR = pathlib.Path(__file__).parent / "datasets"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def evaluate(
    predicted_selected: list[str],
    expected_selected: list[str],
    expected_suppressed: list[str],
) -> dict[str, float]:
    """Compute evaluation metrics for a single case.

    Returns:
        precision: fraction of selected that are correct
        recall: fraction of correct that were selected
        wrong_usage_rate: fraction of wrong memories that were selected
    """
    selected = set(predicted_selected)
    correct = set(expected_selected)
    wrong = set(expected_suppressed)

    precision = (
        len(selected & correct) / max(len(selected), 1)
    )
    recall = (
        len(selected & correct) / max(len(correct), 1)
    )
    wrong_usage_rate = (
        len(selected & wrong) / max(len(wrong), 1)
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "wrong_usage_rate": round(wrong_usage_rate, 4),
    }


# ---------------------------------------------------------------------------
# Run single case
# ---------------------------------------------------------------------------


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run the correctness pipeline on a single eval case.

    Each case provides memories pre-loaded with metadata, so the
    pipeline exercises gates, conflicts, scoring, and packing.
    """
    context = case.get("context", {})
    user_id = context.get("user_id", "u1")
    query = case.get("query", "")

    # Build memories with metadata embedded
    raw_memories = []
    for mem in case.get("memories", []):
        raw_memories.append({
            "id": mem["id"],
            "text": mem["text"],
            "score": mem.get("score", 0.8),
            "metadata": {
                "subject": mem.get("subject"),
                "predicate": mem.get("predicate"),
                "object": mem.get("object"),
                "source": mem.get("source", "unknown"),
                "kind": mem.get("kind", "fact"),
                "confidence": mem.get("confidence", 0.7),
                "importance": mem.get("importance", 0.5),
                "status": mem.get("status", "active"),
                "scope": mem.get("scope", {"user_id": user_id}),
                "created_at": mem.get("created_at"),
                "updated_at": mem.get("updated_at"),
                "valid_until": mem.get("valid_until"),
            },
        })

    # Create a fresh compiler for each case
    store = DictStore(memories=raw_memories)
    sidecar = SQLiteSidecar(":memory:")
    config = CompilerConfig(
        score_threshold=0.15,
        default_token_budget=2000,
    )
    compiler = MemoryCorrectnessCompiler(
        store=store, sidecar=sidecar, config=config
    )

    result = compiler.compile(
        user_id=user_id,
        message=query,
        context={
            k: v for k, v in context.items() if k != "user_id"
        },
    )

    # Map selected IDs back to original short IDs
    # IDs are stored as "dict:original_id"
    predicted_ids = []
    for mid in result.selected_memory_ids:
        # Strip the "dict:" prefix
        short = mid.split(":", 1)[-1] if ":" in mid else mid
        predicted_ids.append(short)

    metrics = evaluate(
        predicted_selected=predicted_ids,
        expected_selected=case.get("expected_selected", []),
        expected_suppressed=case.get("expected_suppressed", []),
    )

    return {
        "case_id": case.get("case_id"),
        "predicted_selected": predicted_ids,
        "expected_selected": case.get("expected_selected"),
        "expected_suppressed": case.get("expected_suppressed"),
        "metrics": metrics,
        "suppressed_reasons": [
            {"id": s.get("memory_id", ""), "reason": s.get("reason", "")}
            for s in result.suppressed
        ],
    }


# ---------------------------------------------------------------------------
# Run full evaluation
# ---------------------------------------------------------------------------


def run_eval(
    dataset_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run evaluation on all cases in a dataset.

    Args:
        dataset_path: Path to a JSONL dataset file.
                      Defaults to datasets/basic.jsonl.

    Returns:
        Dict with per-case results and aggregate metrics.
    """
    if dataset_path is None:
        dataset_path = _DATASETS_DIR / "basic.jsonl"

    dataset_path = pathlib.Path(dataset_path)

    cases = []
    with open(dataset_path) as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))

    results = []
    total_precision = 0.0
    total_recall = 0.0
    total_wrong_usage = 0.0
    critical_cases = 0
    critical_recalled = 0

    for case in cases:
        result = run_case(case)
        results.append(result)

        m = result["metrics"]
        total_precision += m["precision"]
        total_recall += m["recall"]
        total_wrong_usage += m["wrong_usage_rate"]

        # Track critical memory recall
        for mem in case.get("memories", []):
            if mem.get("kind") == "critical":
                critical_cases += 1
                if mem["id"] in result["predicted_selected"]:
                    critical_recalled += 1

    n = max(len(cases), 1)

    aggregate = {
        "avg_precision": round(total_precision / n, 4),
        "avg_recall": round(total_recall / n, 4),
        "avg_wrong_usage_rate": round(total_wrong_usage / n, 4),
        "critical_recall": (
            round(critical_recalled / critical_cases, 4)
            if critical_cases > 0
            else 1.0
        ),
        "total_cases": len(cases),
        "pass_rate": round(
            sum(1 for r in results if r["metrics"]["wrong_usage_rate"] == 0.0)
            / n,
            4,
        ),
    }

    return {
        "aggregate": aggregate,
        "cases": results,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for the evaluation benchmark."""
    print("=" * 60)
    print("wrong-memory-eval: Memory Correctness Benchmark")
    print("=" * 60)
    print()

    results = run_eval()
    agg = results["aggregate"]

    # Per-case results
    for case_result in results["cases"]:
        case_id = case_result["case_id"]
        m = case_result["metrics"]
        status = "PASS" if m["wrong_usage_rate"] == 0.0 else "FAIL"
        print(
            f"  [{status}] {case_id}: "
            f"precision={m['precision']:.2f} "
            f"recall={m['recall']:.2f} "
            f"wrong_usage={m['wrong_usage_rate']:.2f}"
        )

        if m["wrong_usage_rate"] > 0:
            print(f"         predicted: {case_result['predicted_selected']}")
            print(f"         expected:  {case_result['expected_selected']}")

    print()
    print("-" * 60)
    print("Aggregate Metrics:")
    print(f"  Precision:          {agg['avg_precision']:.4f}")
    print(f"  Recall:             {agg['avg_recall']:.4f}")
    print(f"  Wrong Usage Rate:   {agg['avg_wrong_usage_rate']:.4f}")
    print(f"  Critical Recall:    {agg['critical_recall']:.4f}")
    print(f"  Pass Rate:          {agg['pass_rate']:.4f}")
    print(f"  Total Cases:        {agg['total_cases']}")
    print()

    # Target check
    targets = [
        ("wrong_usage_rate < 0.15", agg["avg_wrong_usage_rate"] < 0.15),
        ("critical_recall > 0.95", agg["critical_recall"] > 0.95),
        ("precision > 0.85", agg["avg_precision"] > 0.85),
    ]

    print("Target Check:")
    for name, passed in targets:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")

    print("=" * 60)


if __name__ == "__main__":
    main()
