"""Generate real extractor predictions for golden-set evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import pathlib
import time
from typing import Any

from memory_correctness.evals.extractor_eval import (
    aggregate_results,
    load_extractor_cases,
    load_predictions,
    run_case,
)
from memory_correctness.evals.taxonomy_adapter import get_eval_repair_adapter
from memory_correctness.extraction import (
    GeminiExtractor,
    LLMExtractor,
    MetadataRepairAdapter,
    OpenAICompatibleHTTPExtractor,
    extract_correctness_metadata,
)


_DATASETS_DIR = pathlib.Path(__file__).parent / "datasets"
_DEFAULT_DATASET = _DATASETS_DIR / "extractor_golden.jsonl"
_DEFAULT_OUT = pathlib.Path("benchmarks") / "results" / "extractor_predictions.jsonl"


def generate_predictions(
    *,
    dataset_path: str | pathlib.Path = _DEFAULT_DATASET,
    output_path: str | pathlib.Path = _DEFAULT_OUT,
    extractor: LLMExtractor,
    max_cases: int | None = None,
    stratified: bool = False,
    resume: bool = True,
    sleep_seconds: float = 0.0,
    repair_adapter: MetadataRepairAdapter | None = None,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Generate extractor predictions and return scored evaluation results."""
    cases = load_extractor_cases(dataset_path)
    if stratified and max_cases:
        cases = _stratified_cases(cases, max_cases)
    elif max_cases:
        cases = cases[:max_cases]

    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed(out) if resume else {}
    pending_cases = [
        case for case in cases
        if str(case.get("case_id", "")) not in completed
    ]
    mode = "a" if resume else "w"

    with out.open(mode) as handle:
        if concurrency <= 1:
            _write_predictions_sequential(
                handle,
                pending_cases,
                total_cases=len(cases),
                already_completed=len(completed),
                extractor=extractor,
                sleep_seconds=sleep_seconds,
                repair_adapter=repair_adapter,
            )
        else:
            _write_predictions_parallel(
                handle,
                pending_cases,
                total_cases=len(cases),
                already_completed=len(completed),
                extractor=extractor,
                sleep_seconds=sleep_seconds,
                repair_adapter=repair_adapter,
                concurrency=concurrency,
            )

    predictions = load_predictions(out)
    results = [
        run_case(
            case,
            prediction=predictions.get(case.get("case_id")),
            repair_adapter=repair_adapter,
        )
        for case in cases
    ]
    return {
        "dataset": str(dataset_path),
        "prediction_file": str(out),
        "aggregate": aggregate_results(results),
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate real-model extractor predictions."
    )
    parser.add_argument("dataset", nargs="?", default=str(_DEFAULT_DATASET))
    parser.add_argument("--output", default=str(_DEFAULT_OUT))
    parser.add_argument(
        "--provider",
        choices=["gemini", "azure-openai"],
        default="gemini",
    )
    parser.add_argument("--model", default=os.environ.get(
        "GEMINI_MODEL",
        "gemini-2.0-flash",
    ))
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument("--base-url-env", default="AZURE_OPENAI_ENDPOINT")
    parser.add_argument("--base-url")
    parser.add_argument("--env-file")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "Number of extractor calls to run concurrently. Use cautiously "
            "with hosted APIs because provider rate limits still apply."
        ),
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
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--min-field-accuracy", type=float, default=None)
    parser.add_argument("--min-scope-accuracy", type=float, default=None)
    parser.add_argument("--max-dangerous-rate", type=float, default=None)
    parser.add_argument("--max-abstention-rate", type=float, default=None)
    args = parser.parse_args(argv)

    if args.env_file:
        _load_env_file(args.env_file)

    extractor = _build_extractor(
        args.provider,
        args.model,
        args.api_key_env,
        base_url=args.base_url,
        base_url_env=args.base_url_env,
    )
    results = generate_predictions(
        dataset_path=args.dataset,
        output_path=args.output,
        extractor=extractor,
        max_cases=args.max_cases,
        stratified=args.stratified,
        resume=not args.no_resume,
        sleep_seconds=args.sleep_seconds,
        repair_adapter=get_eval_repair_adapter(args.repair_adapter),
        concurrency=args.concurrency,
    )

    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        _print_summary(results, output_path=args.output, model=args.model)

    aggregate = results["aggregate"]
    if args.min_field_accuracy is not None and (
        aggregate["field_accuracy"] < args.min_field_accuracy
    ):
        return 1
    if args.min_scope_accuracy is not None and (
        aggregate["per_field_accuracy"].get("scope", 0.0)
        < args.min_scope_accuracy
    ):
        return 1
    if args.max_dangerous_rate is not None and (
        aggregate["dangerous_wrong_metadata_rate"]
        > args.max_dangerous_rate
    ):
        return 1
    if args.max_abstention_rate is not None and (
        aggregate["abstention_rate"] > args.max_abstention_rate
    ):
        return 1
    return 0


def _build_extractor(
    provider: str,
    model: str,
    api_key_env: str,
    *,
    base_url: str | None = None,
    base_url_env: str | None = None,
) -> LLMExtractor:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"missing {api_key_env}")

    if provider == "gemini":
        return GeminiExtractor(api_key=api_key, model=model)
    if provider == "azure-openai":
        resolved_base_url = base_url or (
            os.environ.get(base_url_env or "")
            if base_url_env
            else None
        )
        if not resolved_base_url:
            raise RuntimeError("missing Azure/OpenAI base URL")
        return OpenAICompatibleHTTPExtractor(
            api_key=api_key,
            model=model,
            base_url=resolved_base_url,
            api_key_header="api-key",
        )
    raise ValueError(provider)


def _load_env_file(path: str | pathlib.Path) -> None:
    for line in pathlib.Path(path).read_text(errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(
            key.strip(),
            value.strip().strip('"').strip("'"),
        )


def _load_completed(path: pathlib.Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("case_id"):
                completed.add(str(row["case_id"]))
    return completed


def _write_predictions_sequential(
    handle,
    cases: list[dict[str, Any]],
    *,
    total_cases: int,
    already_completed: int,
    extractor: LLMExtractor,
    sleep_seconds: float,
    repair_adapter: MetadataRepairAdapter | None,
) -> None:
    written = already_completed
    for case in cases:
        row = _generate_prediction_row(
            case,
            extractor=extractor,
            repair_adapter=repair_adapter,
        )
        _write_prediction_row(handle, row)
        written += 1
        if written % 25 == 0:
            print(f"generated {written}/{total_cases}", flush=True)
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)


def _write_predictions_parallel(
    handle,
    cases: list[dict[str, Any]],
    *,
    total_cases: int,
    already_completed: int,
    extractor: LLMExtractor,
    sleep_seconds: float,
    repair_adapter: MetadataRepairAdapter | None,
    concurrency: int,
) -> None:
    written = already_completed
    workers = max(1, concurrency)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _generate_prediction_row,
                case,
                extractor=extractor,
                repair_adapter=repair_adapter,
                sleep_seconds=sleep_seconds,
            )
            for case in cases
        ]
        for future in as_completed(futures):
            _write_prediction_row(handle, future.result())
            written += 1
            if written % 25 == 0:
                print(f"generated {written}/{total_cases}", flush=True)


def _generate_prediction_row(
    case: dict[str, Any],
    *,
    extractor: LLMExtractor,
    repair_adapter: MetadataRepairAdapter | None,
    sleep_seconds: float = 0.0,
) -> dict[str, Any]:
    metadata = extract_correctness_metadata(
        str(case.get("text", "")),
        str(case.get("user_id", "u1")),
        extractor,
        repair_adapter=repair_adapter,
    )
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)
    return {
        "case_id": str(case.get("case_id", "")),
        "metadata": metadata,
    }


def _write_prediction_row(handle, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")))
    handle.write("\n")
    handle.flush()


def _stratified_cases(
    cases: list[dict[str, Any]],
    max_cases: int,
) -> list[dict[str, Any]]:
    families: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        families.setdefault(str(case.get("family", "unknown")), []).append(case)

    selected: list[dict[str, Any]] = []
    while len(selected) < max_cases:
        added = False
        for family in sorted(families):
            bucket = families[family]
            if not bucket:
                continue
            selected.append(bucket.pop(0))
            added = True
            if len(selected) >= max_cases:
                break
        if not added:
            break
    return selected


def _print_summary(
    results: dict[str, Any],
    *,
    output_path: str,
    model: str,
) -> None:
    aggregate = results["aggregate"]
    print("memory-correctness real extractor predictions")
    print(f"model: {model}")
    print(f"dataset: {results['dataset']}")
    print(f"predictions: {output_path}")
    print(f"total_cases: {aggregate['total_cases']}")
    print(f"field_accuracy: {aggregate['field_accuracy']:.4f}")
    print(f"exact_match_rate: {aggregate['exact_match_rate']:.4f}")
    print(f"critical_match_rate: {aggregate['critical_match_rate']:.4f}")
    print(f"schema_valid_rate: {aggregate['schema_valid_rate']:.4f}")
    print(f"abstention_rate: {aggregate['abstention_rate']:.4f}")
    print(
        "dangerous_wrong_metadata_rate: "
        f"{aggregate['dangerous_wrong_metadata_rate']:.4f}"
    )
    print("per_field_accuracy")
    for field, value in aggregate["per_field_accuracy"].items():
        print(f"  {field}: {value:.4f}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
