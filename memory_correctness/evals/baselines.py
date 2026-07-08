"""Baseline comparison utilities for memory-correctness benchmarks.

The main harness measures MCT. This module adds a deliberately simple
raw-provider baseline: select provider search results by provider score and
token budget, with no correctness gates, conflict resolver, or suppression.
That gives an apples-to-apples correctness comparison on the same dataset.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict
from typing import Any

from memory_correctness.compiler import MemoryCorrectnessCompiler
from memory_correctness.evals.harness import load_cases, run_harness
from memory_correctness.evals.metrics import (
    aggregate_case_metrics,
    case_passed,
    compute_case_metrics,
    normalize_memory_ids,
)
from memory_correctness.models import CompilerConfig
from memory_correctness.packer import estimate_tokens
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.base import MemoryStore


_DATASETS_DIR = pathlib.Path(__file__).parent / "datasets"
_DEFAULT_DATASET = _DATASETS_DIR / "comprehensive.jsonl"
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


def run_raw_provider_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run one case as a naive provider-only retrieval baseline."""
    selected = _raw_provider_selected_ids(case)
    metrics = compute_case_metrics(
        predicted_selected=selected,
        expected_selected=case.get("expected_selected", []),
        expected_suppressed=case.get("expected_suppressed", []),
        actual_suppressed=[],
        tags=case.get("tags", []),
    )

    return {
        "case_id": case.get("case_id"),
        "family": case.get("family"),
        "tags": case.get("tags", []),
        "predicted_selected": normalize_memory_ids(selected),
        "expected_selected": normalize_memory_ids(
            case.get("expected_selected", [])
        ),
        "expected_suppressed": case.get("expected_suppressed", []),
        "suppressed_reasons": [],
        "metrics": metrics,
        "passed": case_passed(metrics),
    }


def run_raw_provider_baseline(
    dataset_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run the provider-score-only baseline for a dataset."""
    path = pathlib.Path(dataset_path or _DEFAULT_DATASET)
    cases = [run_raw_provider_case(case) for case in load_cases(path)]
    aggregate = aggregate_case_metrics(
        [case["metrics"] for case in cases]
    )
    return {
        "name": "raw_provider",
        "dataset": str(path),
        "aggregate": aggregate,
        "by_family": aggregate_by_field(cases, "family"),
        "by_tag": aggregate_by_tag(cases),
        "cases": cases,
    }


def seed_case_memories(
    store: MemoryStore,
    case: dict[str, Any],
    *,
    user_id: str | None = None,
) -> dict[str, str]:
    """Seed a provider store with one benchmark case.

    Returns a mapping from provider/backend IDs to benchmark memory IDs. This
    is necessary because providers usually generate their own IDs.
    """
    resolved_user_id = user_id or case.get("context", {}).get("user_id", "u1")
    provider_to_eval: dict[str, str] = {}

    for memory in case.get("memories", []):
        eval_id = str(memory.get("id", ""))
        metadata = _case_memory_metadata(memory, resolved_user_id)
        result = store.add(
            user_id=resolved_user_id,
            text=str(memory.get("text", "")),
            metadata=metadata,
        )
        provider_id = _provider_id(result) or eval_id
        provider_to_eval[str(provider_id)] = eval_id

    return provider_to_eval


def run_store_retrieval_case(
    store: MemoryStore,
    case: dict[str, Any],
    *,
    seed: bool = True,
) -> dict[str, Any]:
    """Run a live provider's raw retrieval on one benchmark case."""
    context = dict(case.get("context", {}))
    user_id = context.get("user_id", "u1")
    id_map = seed_case_memories(store, case, user_id=user_id) if seed else {}
    raw_results = store.search(
        user_id=user_id,
        query=case.get("query", ""),
        limit=int(context.get("limit", 80)),
        filters=context.get("filters"),
    )
    selected = [
        _eval_id_from_raw_result(item, id_map)
        for item in raw_results
    ]
    metrics = compute_case_metrics(
        predicted_selected=selected,
        expected_selected=case.get("expected_selected", []),
        expected_suppressed=case.get("expected_suppressed", []),
        actual_suppressed=[],
        tags=case.get("tags", []),
    )
    return {
        "case_id": case.get("case_id"),
        "family": case.get("family"),
        "tags": case.get("tags", []),
        "predicted_selected": normalize_memory_ids(selected),
        "expected_selected": normalize_memory_ids(
            case.get("expected_selected", [])
        ),
        "expected_suppressed": case.get("expected_suppressed", []),
        "suppressed_reasons": [],
        "metrics": metrics,
        "passed": case_passed(metrics),
    }


def run_store_mct_case(
    store: MemoryStore,
    case: dict[str, Any],
    *,
    seed: bool = True,
    config: CompilerConfig | None = None,
) -> dict[str, Any]:
    """Run provider retrieval through MCT on one benchmark case."""
    context = dict(case.get("context", {}))
    user_id = context.get("user_id", "u1")
    id_map = seed_case_memories(store, case, user_id=user_id) if seed else {}
    compiler = MemoryCorrectnessCompiler(
        store=store,
        sidecar=SQLiteSidecar(":memory:"),
        config=config or CompilerConfig(
            score_threshold=0.15,
            default_token_budget=2000,
        ),
    )
    result = compiler.compile(
        user_id=user_id,
        message=case.get("query", ""),
        context=context,
    )
    selected = [
        _eval_id_from_memory(memory, id_map)
        for memory in result.selected
    ]
    suppressed = _mapped_suppressed(result.suppressed, id_map)
    metrics = compute_case_metrics(
        predicted_selected=selected,
        expected_selected=case.get("expected_selected", []),
        expected_suppressed=case.get("expected_suppressed", []),
        actual_suppressed=suppressed,
        tags=case.get("tags", []),
    )
    return {
        "case_id": case.get("case_id"),
        "family": case.get("family"),
        "tags": case.get("tags", []),
        "predicted_selected": normalize_memory_ids(selected),
        "expected_selected": normalize_memory_ids(
            case.get("expected_selected", [])
        ),
        "expected_suppressed": case.get("expected_suppressed", []),
        "suppressed_reasons": suppressed,
        "metrics": metrics,
        "passed": case_passed(metrics),
    }


def run_baseline_comparison(
    dataset_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Compare raw provider retrieval against the MCT harness."""
    path = pathlib.Path(dataset_path or _DEFAULT_DATASET)
    raw = run_raw_provider_baseline(path)
    mct_raw = run_harness(path)
    mct = {
        "name": "mct",
        **mct_raw,
        "by_family": aggregate_by_field(mct_raw["cases"], "family"),
        "by_tag": aggregate_by_tag(mct_raw["cases"]),
    }
    return {
        "dataset": str(path),
        "baselines": {
            "raw_provider": raw,
            "mct": mct,
        },
        "delta": _aggregate_delta(
            raw["aggregate"],
            mct["aggregate"],
            left_name="raw_provider",
            right_name="mct",
        ),
    }


def aggregate_by_field(
    cases: list[dict[str, Any]],
    field: str,
) -> dict[str, dict[str, Any]]:
    """Aggregate case metrics by a scalar case field."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        value = case.get(field)
        if value is None:
            continue
        grouped[str(value)].append(case["metrics"])

    return {
        key: aggregate_case_metrics(metrics)
        for key, metrics in sorted(grouped.items())
    }


def aggregate_by_tag(
    cases: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate case metrics by every tag attached to a case."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        for tag in case.get("tags", []):
            grouped[str(tag)].append(case["metrics"])

    return {
        key: aggregate_case_metrics(metrics)
        for key, metrics in sorted(grouped.items())
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare raw-provider retrieval with MCT."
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
        help="Print machine-readable comparison output.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print only aggregate comparison metrics.",
    )
    args = parser.parse_args(argv)

    results = run_baseline_comparison(args.dataset)
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    elif args.summary_only:
        _print_summary(results)
    else:
        _print_report(results)
    return 0


def _raw_provider_selected_ids(case: dict[str, Any]) -> list[str]:
    context = case.get("context", {})
    token_budget = int(context.get("token_budget", 2000))
    limit = int(context.get("limit", len(case.get("memories", [])) or 80))
    used_tokens = 0
    selected: list[str] = []

    ranked = sorted(
        case.get("memories", []),
        key=lambda item: float(item.get("score", 0.5)),
        reverse=True,
    )

    for memory in ranked[:limit]:
        text = str(memory.get("text", ""))
        tokens = estimate_tokens(text)
        if used_tokens + tokens > token_budget:
            continue
        selected.append(str(memory.get("id", "")))
        used_tokens += tokens

    return selected


def _case_memory_metadata(
    memory: dict[str, Any],
    user_id: str,
) -> dict[str, Any]:
    metadata_raw = memory.get("metadata") or {}
    metadata = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}
    for field in _METADATA_FIELDS:
        if field in memory and field not in metadata:
            metadata[field] = memory[field]
    metadata.setdefault("scope", {"user_id": user_id})
    metadata["eval_id"] = str(memory.get("id", ""))
    if "score" in memory:
        metadata["eval_score"] = memory["score"]
    return metadata


def _provider_id(result: Any) -> str | None:
    if isinstance(result, dict):
        for key in ("id", "memory_id", "document_id", "documentId"):
            if result.get(key) is not None:
                return str(result[key])
    for key in ("id", "memory_id", "document_id", "documentId"):
        value = getattr(result, key, None)
        if value is not None:
            return str(value)
    return None


def _eval_id_from_raw_result(
    result: Any,
    provider_to_eval: dict[str, str],
) -> str:
    if not isinstance(result, dict):
        result_id = _provider_id(result) or ""
        metadata = getattr(result, "metadata", {}) or {}
    else:
        result_id = str(result.get("id", ""))
        metadata = result.get("metadata") or {}

    if isinstance(metadata, dict) and metadata.get("eval_id"):
        return str(metadata["eval_id"])
    return provider_to_eval.get(result_id, result_id)


def _eval_id_from_memory(
    memory: Any,
    provider_to_eval: dict[str, str],
) -> str:
    eval_id = getattr(memory, "eval_id", None)
    if eval_id:
        return str(eval_id)
    backend_id = str(getattr(memory, "backend_memory_id", "") or "")
    memory_id = str(getattr(memory, "id", "") or "")
    return provider_to_eval.get(backend_id) or provider_to_eval.get(
        memory_id,
        memory_id,
    )


def _mapped_suppressed(
    suppressed: list[dict[str, Any]],
    provider_to_eval: dict[str, str],
) -> list[dict[str, str]]:
    mapped: list[dict[str, str]] = []
    for item in suppressed:
        raw_id = str(item.get("id") or item.get("memory_id") or "")
        backend_id = raw_id.split(":", 1)[-1] if ":" in raw_id else raw_id
        mapped.append({
            "id": provider_to_eval.get(backend_id, raw_id),
            "reason": str(item.get("reason", "")),
        })
    return mapped


def _aggregate_delta(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    left_name: str,
    right_name: str,
) -> dict[str, Any]:
    metric_names = [
        "precision",
        "recall",
        "wrong_usage_rate",
        "scope_leakage_rate",
        "stale_leakage_rate",
        "conflict_winner_accuracy",
        "suppression_reason_accuracy",
        "pass_rate",
    ]
    return {
        "left": left_name,
        "right": right_name,
        "metrics": {
            name: round(float(right.get(name, 0.0)) - float(left.get(name, 0.0)), 4)
            for name in metric_names
            if left.get(name) is not None and right.get(name) is not None
        },
    }


def _print_summary(results: dict[str, Any]) -> None:
    print("baseline comparison")
    print(f"dataset: {results['dataset']}")
    for name in ("raw_provider", "mct"):
        aggregate = results["baselines"][name]["aggregate"]
        print(f"{name}:")
        print(f"  precision:        {aggregate['precision']:.4f}")
        print(f"  recall:           {aggregate['recall']:.4f}")
        print(f"  wrong_usage_rate: {aggregate['wrong_usage_rate']:.4f}")
        print(f"  pass_rate:        {aggregate['pass_rate']:.4f}")


def _print_report(results: dict[str, Any]) -> None:
    _print_summary(results)
    print("delta mct - raw_provider:")
    for metric, value in results["delta"]["metrics"].items():
        print(f"  {metric}: {value:.4f}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
