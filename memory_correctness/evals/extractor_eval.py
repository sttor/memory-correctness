"""Evaluate metadata extractors against golden correctness metadata."""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter, defaultdict
from typing import Any

from memory_correctness.extraction import (
    LLMExtractor,
    MetadataRepairAdapter,
    NoOpExtractor,
    extract_correctness_metadata,
    normalize_extracted_metadata,
)
from memory_correctness.evals.taxonomy_adapter import get_eval_repair_adapter
from memory_correctness.taxonomy import normalize_correctness_metadata


_DATASETS_DIR = pathlib.Path(__file__).parent / "datasets"
_DEFAULT_DATASET = _DATASETS_DIR / "extractor_golden.jsonl"
_DEFAULT_FIELDS = ("subject", "predicate", "object", "scope", "kind", "source")
_CRITICAL_FIELDS = ("subject", "predicate", "object", "scope", "source")
_OPTIONAL_FIELDS = ("status", "valid_from", "valid_until")


def load_extractor_cases(
    dataset_path: str | pathlib.Path,
) -> list[dict[str, Any]]:
    """Load extractor golden cases from JSONL."""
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


def load_predictions(
    predictions_path: str | pathlib.Path,
) -> dict[str, dict[str, Any]]:
    """Load external extractor predictions keyed by case_id."""
    predictions: dict[str, dict[str, Any]] = {}
    with pathlib.Path(predictions_path).open() as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            case_id = row.get("case_id")
            if not case_id:
                continue
            metadata = row.get("metadata") or row.get("prediction") or row
            predictions[case_id] = metadata
    return predictions


def run_case(
    case: dict[str, Any],
    *,
    extractor: LLMExtractor | None = None,
    prediction: dict[str, Any] | None = None,
    repair_adapter: MetadataRepairAdapter | None = None,
) -> dict[str, Any]:
    """Run one extraction eval case."""
    user_id = case.get("user_id", "u1")
    if prediction is None:
        predicted = extract_correctness_metadata(
            case.get("text", ""),
            user_id,
            extractor or NoOpExtractor(),
            repair_adapter=repair_adapter,
        )
    else:
        predicted = normalize_extracted_metadata(
            prediction,
            user_id=user_id,
            text=case.get("text", ""),
            repair_adapter=repair_adapter,
        )

    expected = normalize_correctness_metadata(
        case.get("expected", {}),
        user_id=user_id,
        force_user_id=True,
        cap_confidence_by_source=False,
    )
    comparison = compare_metadata(predicted, expected)
    return {
        "case_id": case.get("case_id"),
        "family": case.get("family", "unknown"),
        "tags": case.get("tags", []),
        "text": case.get("text", ""),
        "expected": expected,
        "predicted": predicted,
        "fields": comparison["fields"],
        "metrics": {
            "field_accuracy": comparison["field_accuracy"],
            "exact_match": comparison["exact_match"],
            "critical_match": comparison["critical_match"],
            "schema_valid": comparison["schema_valid"],
            "abstained": comparison["abstained"],
            "dangerous_wrong_metadata": comparison[
                "dangerous_wrong_metadata"
            ],
        },
    }


def run_extractor_eval(
    dataset_path: str | pathlib.Path | None = None,
    *,
    extractor: LLMExtractor | None = None,
    predictions_path: str | pathlib.Path | None = None,
    only_predictions: bool = False,
    repair_adapter: MetadataRepairAdapter | None = None,
) -> dict[str, Any]:
    """Run extractor evaluation over a dataset."""
    path = pathlib.Path(dataset_path or _DEFAULT_DATASET)
    cases = load_extractor_cases(path)
    predictions = (
        load_predictions(predictions_path)
        if predictions_path is not None
        else {}
    )
    if only_predictions and predictions:
        cases = [
            case for case in cases
            if case.get("case_id") in predictions
        ]
    results = [
        run_case(
            case,
            extractor=extractor,
            prediction=predictions.get(case.get("case_id")),
            repair_adapter=repair_adapter,
        )
        for case in cases
    ]
    aggregate = aggregate_results(results)
    return {
        "dataset": str(path),
        "aggregate": aggregate,
        "cases": results,
    }


def compare_metadata(
    predicted: dict[str, Any],
    expected: dict[str, Any],
) -> dict[str, Any]:
    """Compare predicted metadata with expected metadata field by field."""
    fields = list(_DEFAULT_FIELDS)
    for field in _OPTIONAL_FIELDS:
        if _should_score_optional_field(field, predicted, expected):
            fields.append(field)

    results: dict[str, bool] = {}
    for field in fields:
        results[field] = _equivalent(predicted.get(field), expected.get(field))

    matched = sum(1 for ok in results.values() if ok)
    total = len(results)
    exact_match = matched == total
    critical_match = all(
        results.get(field, False) for field in _CRITICAL_FIELDS
    )
    schema_valid = _schema_valid(predicted)
    return {
        "fields": results,
        "field_accuracy": round(matched / max(total, 1), 4),
        "exact_match": exact_match,
        "critical_match": critical_match,
        "schema_valid": schema_valid,
        "abstained": not schema_valid,
        "dangerous_wrong_metadata": schema_valid and not critical_match,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate extractor eval case results."""
    total_cases = len(results)
    field_totals: Counter[str] = Counter()
    field_matches: Counter[str] = Counter()
    family_totals: Counter[str] = Counter()
    family_exact: Counter[str] = Counter()
    tag_totals: Counter[str] = Counter()
    tag_exact: Counter[str] = Counter()
    schema_valid = 0
    abstained = 0
    critical_matches = 0
    dangerous_wrong = 0

    for result in results:
        metrics = result["metrics"]
        exact = bool(metrics["exact_match"])
        family = result.get("family", "unknown")
        family_totals[family] += 1
        if exact:
            family_exact[family] += 1
        if metrics.get("schema_valid"):
            schema_valid += 1
        if metrics.get("abstained"):
            abstained += 1
        if metrics.get("critical_match"):
            critical_matches += 1
        if metrics.get("dangerous_wrong_metadata"):
            dangerous_wrong += 1

        for tag in result.get("tags", []):
            tag_totals[tag] += 1
            if exact:
                tag_exact[tag] += 1

        for field, ok in result.get("fields", {}).items():
            field_totals[field] += 1
            if ok:
                field_matches[field] += 1

    total_fields = sum(field_totals.values())
    matched_fields = sum(field_matches.values())
    exact_matches = sum(
        1 for result in results if result["metrics"]["exact_match"]
    )

    return {
        "total_cases": total_cases,
        "field_accuracy": _rate(matched_fields, total_fields),
        "exact_match_rate": _rate(exact_matches, total_cases),
        "critical_match_rate": _rate(critical_matches, total_cases),
        "schema_valid_rate": _rate(schema_valid, total_cases),
        "abstention_rate": _rate(abstained, total_cases),
        "dangerous_wrong_metadata_rate": _rate(
            dangerous_wrong,
            total_cases,
        ),
        "dangerous_wrong_metadata_count": dangerous_wrong,
        "per_field_accuracy": {
            field: _rate(field_matches[field], total)
            for field, total in sorted(field_totals.items())
        },
        "by_family": _breakdown(family_totals, family_exact),
        "by_tag": _breakdown(tag_totals, tag_exact),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate metadata extraction correctness."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default=str(_DEFAULT_DATASET),
        help="Path to extractor golden JSONL dataset.",
    )
    parser.add_argument(
        "--predictions",
        help=(
            "JSONL predictions file with case_id and metadata/prediction. "
            "If omitted, evaluates the NoOp extractor baseline."
        ),
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--only-predictions",
        action="store_true",
        help="Evaluate only dataset cases present in the predictions file.",
    )
    parser.add_argument(
        "--repair-adapter",
        choices=["none", "benchmark"],
        default="none",
        help=(
            "Optional evaluation-only taxonomy adapter. The default is no "
            "post-extraction domain repair."
        ),
    )
    parser.add_argument(
        "--fail-below",
        type=float,
        default=None,
        help="Exit non-zero if exact_match_rate is below this threshold.",
    )
    parser.add_argument(
        "--min-field-accuracy",
        type=float,
        default=None,
        help="Exit non-zero if aggregate field_accuracy is below this threshold.",
    )
    parser.add_argument(
        "--min-scope-accuracy",
        type=float,
        default=None,
        help="Exit non-zero if scope field accuracy is below this threshold.",
    )
    parser.add_argument(
        "--max-dangerous-rate",
        type=float,
        default=None,
        help=(
            "Exit non-zero if structured-but-wrong critical metadata rate "
            "exceeds this threshold."
        ),
    )
    parser.add_argument(
        "--max-abstention-rate",
        type=float,
        default=None,
        help="Exit non-zero if abstention rate exceeds this threshold.",
    )
    args = parser.parse_args(argv)

    results = run_extractor_eval(
        args.dataset,
        predictions_path=args.predictions,
        only_predictions=args.only_predictions,
        repair_adapter=get_eval_repair_adapter(args.repair_adapter),
    )
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        _print_report(results)

    if _fails_quality_gates(
        results["aggregate"],
        fail_below=args.fail_below,
        min_field_accuracy=args.min_field_accuracy,
        min_scope_accuracy=args.min_scope_accuracy,
        max_dangerous_rate=args.max_dangerous_rate,
        max_abstention_rate=args.max_abstention_rate,
    ):
        return 1
    return 0


def _print_report(results: dict[str, Any]) -> None:
    aggregate = results["aggregate"]
    print("memory-correctness extractor evaluation")
    print(f"dataset: {results['dataset']}")
    print("aggregate")
    print(f"  field_accuracy:   {aggregate['field_accuracy']:.4f}")
    print(f"  exact_match_rate: {aggregate['exact_match_rate']:.4f}")
    print(f"  critical_match:   {aggregate['critical_match_rate']:.4f}")
    print(f"  schema_valid:     {aggregate['schema_valid_rate']:.4f}")
    print(f"  abstention_rate:  {aggregate['abstention_rate']:.4f}")
    print(
        "  dangerous_wrong: "
        f"{aggregate['dangerous_wrong_metadata_rate']:.4f}"
    )
    print(f"  total_cases:      {aggregate['total_cases']}")
    print("per_field_accuracy")
    for field, value in aggregate["per_field_accuracy"].items():
        print(f"  {field}: {value:.4f}")


def _breakdown(
    totals: Counter[str],
    exact: Counter[str],
) -> dict[str, dict[str, Any]]:
    return {
        key: {
            "total_cases": totals[key],
            "exact_match_rate": _rate(exact[key], totals[key]),
        }
        for key in sorted(totals)
    }


def _rate(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 1.0
    return round(numerator / denominator, 4)


def _schema_valid(metadata: dict[str, Any]) -> bool:
    scope = metadata.get("scope")
    return bool(
        metadata.get("subject")
        and metadata.get("predicate")
        and metadata.get("object")
        and metadata.get("kind")
        and metadata.get("source")
        and metadata.get("source") != "unknown"
        and isinstance(scope, dict)
        and scope.get("user_id")
    )


def _fails_quality_gates(
    aggregate: dict[str, Any],
    *,
    fail_below: float | None,
    min_field_accuracy: float | None,
    min_scope_accuracy: float | None,
    max_dangerous_rate: float | None,
    max_abstention_rate: float | None,
) -> bool:
    if (
        fail_below is not None
        and aggregate["exact_match_rate"] < fail_below
    ):
        return True
    if (
        min_field_accuracy is not None
        and aggregate["field_accuracy"] < min_field_accuracy
    ):
        return True
    if (
        min_scope_accuracy is not None
        and aggregate["per_field_accuracy"].get("scope", 0.0)
        < min_scope_accuracy
    ):
        return True
    if (
        max_dangerous_rate is not None
        and aggregate["dangerous_wrong_metadata_rate"] > max_dangerous_rate
    ):
        return True
    if (
        max_abstention_rate is not None
        and aggregate["abstention_rate"] > max_abstention_rate
    ):
        return True
    return False


def _equivalent(left: Any, right: Any) -> bool:
    return _canonical_value(left) == _canonical_value(right)


def _should_score_optional_field(
    field: str,
    predicted: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    if field in expected:
        return True
    if field == "status" and predicted.get(field) in {None, "active"}:
        return False
    return field in predicted and predicted.get(field) is not None


def _canonical_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _canonical_value(val)
            for key, val in sorted(value.items())
            if val is not None
        }
    if isinstance(value, list):
        return [_canonical_value(item) for item in value]
    if isinstance(value, str):
        text = " ".join(value.strip().casefold().split())
        if re_match := _date_only(text):
            return f"{re_match}t00:00:00z"
        return text
    return value


def _date_only(value: str) -> str | None:
    if len(value) == 10 and value[4] == "-" and value[7] == "-":
        year, month, day = value.split("-")
        if year.isdigit() and month.isdigit() and day.isdigit():
            return value
    return None


if __name__ == "__main__":
    raise SystemExit(main())
