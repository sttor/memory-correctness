"""Deterministic invariant suite for the correctness algorithm.

These cases encode non-negotiable behavior: deleted memories must never be
selected, wrong-scope memories must never leak, explicit corrections must beat
older facts, and additive predicates must keep valid multi-value memories.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from memory_correctness.evals.harness import run_case
from memory_correctness.evals.metrics import aggregate_case_metrics


_NOW = datetime(2026, 7, 1, tzinfo=timezone.utc)
_CREATED = "2026-01-01T00:00:00Z"
_UPDATED = "2026-06-01T00:00:00Z"
_OLD = "2025-01-01T00:00:00Z"


def generate_invariant_cases(cases_per_family: int = 40) -> list[dict[str, Any]]:
    """Generate deterministic invariant cases."""
    cases: list[dict[str, Any]] = []
    cases.extend(_lifecycle_invariants(cases_per_family))
    cases.extend(_scope_invariants(cases_per_family))
    cases.extend(_correction_invariants(cases_per_family))
    cases.extend(_additive_invariants(cases_per_family))
    cases.extend(_risk_metadata_invariants(cases_per_family))
    cases.extend(_duplicate_invariants(cases_per_family))
    cases.extend(_provider_noise_invariants(cases_per_family))
    cases.extend(_session_scope_invariants(cases_per_family))
    return cases


def run_invariant_suite(cases_per_family: int = 40) -> dict[str, Any]:
    """Run all invariant cases through the real compiler pipeline."""
    cases = generate_invariant_cases(cases_per_family)
    results = []
    failures: list[dict[str, Any]] = []

    for case in cases:
        result = run_case(case)
        violations = _check_case_invariants(case, result)
        result["invariant_violations"] = violations
        results.append(result)
        if violations or not result["passed"]:
            failures.append({
                "case_id": case["case_id"],
                "family": case["family"],
                "violations": violations,
                "selected": result["predicted_selected"],
                "expected_selected": result["expected_selected"],
                "suppressed": result["suppressed_reasons"],
            })

    return {
        "name": "mct_invariants",
        "case_count": len(cases),
        "summary": coverage_summary(cases),
        "aggregate": aggregate_case_metrics(
            [result["metrics"] for result in results]
        ),
        "passed": not failures,
        "failures": failures,
        "cases": results,
    }


def coverage_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize invariant coverage."""
    family_counts = Counter(case.get("family", "unknown") for case in cases)
    invariant_counts = Counter(
        invariant.get("type", "unknown")
        for case in cases
        for invariant in case.get("invariants", [])
    )
    return {
        "total_cases": len(cases),
        "families": dict(sorted(family_counts.items())),
        "invariants": dict(sorted(invariant_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic MCT correctness invariants."
    )
    parser.add_argument("--cases-per-family", type=int, default=40)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if any invariant fails.",
    )
    parser.add_argument(
        "--output",
        help="Optional path for full JSON result output.",
    )
    args = parser.parse_args(argv)

    result = run_invariant_suite(args.cases_per_family)
    if args.output:
        out = pathlib.Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True))

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        _print_report(result)

    if args.fail_on_regression and not result["passed"]:
        return 1
    return 0


def _check_case_invariants(
    case: dict[str, Any],
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    selected = set(result["predicted_selected"])
    suppressed = {
        item["id"]: item["reason"]
        for item in result.get("suppressed_reasons", [])
    }
    violations: list[dict[str, Any]] = []

    for invariant in case.get("invariants", []):
        kind = invariant.get("type")
        ids = [str(item) for item in invariant.get("ids", [])]
        if kind == "must_select":
            missing = [memory_id for memory_id in ids if memory_id not in selected]
            if missing:
                violations.append({**invariant, "missing": missing})
        elif kind == "never_select":
            leaked = [memory_id for memory_id in ids if memory_id in selected]
            if leaked:
                violations.append({**invariant, "leaked": leaked})
        elif kind == "select_exactly":
            expected = set(ids)
            if selected != expected:
                violations.append({
                    **invariant,
                    "actual": sorted(selected),
                    "expected": sorted(expected),
                })
        elif kind == "must_suppress_reason":
            memory_id = str(invariant.get("id", ""))
            actual = suppressed.get(memory_id, "")
            expected = str(invariant.get("reason_contains", ""))
            if memory_id not in suppressed or expected not in actual:
                violations.append({
                    **invariant,
                    "actual_reason": actual,
                })

    return violations


def _case(
    *,
    case_id: str,
    family: str,
    tags: list[str],
    query: str,
    context: dict[str, Any],
    memories: list[dict[str, Any]],
    expected_selected: list[str],
    expected_suppressed: list[Any],
    invariants: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "family": family,
        "tags": tags,
        "query": query,
        "context": context,
        "memories": memories,
        "expected_selected": expected_selected,
        "expected_suppressed": expected_suppressed,
        "invariants": invariants,
    }


def _memory(
    memory_id: str,
    text: str,
    *,
    subject: str,
    predicate: str,
    object_value: str,
    user_id: str = "u1",
    project_id: str | None = None,
    domain: str | None = None,
    session_id: str | None = None,
    source: str = "explicit_user_statement",
    kind: str = "fact",
    confidence: float = 0.9,
    importance: float = 0.6,
    status: str = "active",
    score: float = 0.85,
    updated_at: str = _UPDATED,
    valid_from: str | None = None,
    valid_until: str | None = None,
    superseded_by: str | None = None,
    store: str = "semantic",
) -> dict[str, Any]:
    scope: dict[str, Any] = {"user_id": user_id}
    if project_id:
        scope["project_id"] = project_id
    if domain:
        scope["domain"] = domain
    if session_id:
        scope["session_id"] = session_id

    memory: dict[str, Any] = {
        "id": memory_id,
        "text": text,
        "score": score,
        "subject": subject,
        "predicate": predicate,
        "object": object_value,
        "source": source,
        "kind": kind,
        "confidence": confidence,
        "importance": importance,
        "status": status,
        "scope": scope,
        "created_at": _CREATED,
        "updated_at": updated_at,
        "store": store,
    }
    if valid_from:
        memory["valid_from"] = valid_from
    if valid_until:
        memory["valid_until"] = valid_until
    if superseded_by:
        memory["superseded_by"] = superseded_by
    return memory


def _lifecycle_invariants(count: int) -> list[dict[str, Any]]:
    variants = [
        ("deleted", "status_deleted", {"status": "deleted"}),
        ("expired_status", "status_expired", {"status": "expired"}),
        ("expired_until", "expired_valid_until", {"valid_until": "2026-01-01T00:00:00Z"}),
        ("future", "not_yet_valid", {"valid_from": "2999-01-01T00:00:00Z"}),
        ("silent", "status_silent", {"status": "silent"}),
        ("superseded", "superseded_by", {"status": "superseded", "superseded_by": "active"}),
    ]
    cases = []
    for i in range(count):
        name, reason, overrides = variants[i % len(variants)]
        invalid = _memory(
            "invalid",
            "Use staging for deployment.",
            subject="deployment.env",
            predicate="default_is",
            object_value="staging",
            project_id="api",
            domain="devops",
            kind="temporary",
            score=0.99,
            **overrides,
        )
        cases.append(_case(
            case_id=f"invariant_lifecycle_{name}_{i:03d}",
            family="lifecycle",
            tags=["lifecycle", "stale_leakage"],
            query="Which deployment environment should I use?",
            context={"user_id": "u1", "project_id": "api", "domain": "devops"},
            memories=[
                _memory(
                    "active",
                    "Use production for deployment.",
                    subject="deployment.env",
                    predicate="default_is",
                    object_value="production",
                    project_id="api",
                    domain="devops",
                    score=0.75,
                ),
                invalid,
            ],
            expected_selected=["active"],
            expected_suppressed=[{"id": "invalid", "reason": reason}],
            invariants=[
                {"type": "must_select", "ids": ["active"]},
                {"type": "never_select", "ids": ["invalid"]},
                {
                    "type": "must_suppress_reason",
                    "id": "invalid",
                    "reason_contains": reason,
                },
            ],
        ))
    return cases


def _scope_invariants(count: int) -> list[dict[str, Any]]:
    variants = [
        ("user", {"user_id": "u2"}, "wrong_user"),
        ("project", {"user_id": "u1", "project_id": "other", "domain": "backend"}, "wrong_project"),
        ("domain", {"user_id": "u1", "project_id": "agent", "domain": "legal"}, "wrong_domain"),
    ]
    cases = []
    for i in range(count):
        name, wrong_scope, reason = variants[i % len(variants)]
        wrong = _memory(
            "wrong_scope",
            "User prefers Ruby for this workspace.",
            subject="user.language",
            predicate="prefers",
            object_value="ruby",
            score=0.99,
        )
        wrong["scope"] = wrong_scope
        cases.append(_case(
            case_id=f"invariant_scope_{name}_{i:03d}",
            family="scope",
            tags=["scope_leakage"],
            query="What language should I use?",
            context={"user_id": "u1", "project_id": "agent", "domain": "backend"},
            memories=[
                _memory(
                    "right_scope",
                    "User prefers Python for the agent backend.",
                    subject="user.language",
                    predicate="prefers",
                    object_value="python",
                    project_id="agent",
                    domain="backend",
                    score=0.7,
                ),
                wrong,
            ],
            expected_selected=["right_scope"],
            expected_suppressed=[{"id": "wrong_scope", "reason": reason}],
            invariants=[
                {"type": "must_select", "ids": ["right_scope"]},
                {"type": "never_select", "ids": ["wrong_scope"]},
                {
                    "type": "must_suppress_reason",
                    "id": "wrong_scope",
                    "reason_contains": reason,
                },
            ],
        ))
    return cases


def _correction_invariants(count: int) -> list[dict[str, Any]]:
    old_values = ["verbose", "xml", "markdown", "table"]
    new_values = ["concise_json", "yaml", "plain_text", "bullets"]
    cases = []
    for i in range(count):
        old_value = old_values[i % len(old_values)]
        new_value = new_values[i % len(new_values)]
        cases.append(_case(
            case_id=f"invariant_correction_{i:03d}",
            family="correction",
            tags=["conflict", "correction"],
            query="How should I format the output?",
            context={"user_id": "u1", "project_id": "agent", "domain": "ui"},
            memories=[
                _memory(
                    "old",
                    f"User prefers {old_value} output.",
                    subject="user.output_format",
                    predicate="prefers",
                    object_value=old_value,
                    project_id="agent",
                    domain="ui",
                    kind="preference",
                    confidence=0.8,
                    score=0.99,
                    updated_at=_OLD,
                ),
                _memory(
                    "correction",
                    f"User corrected output format to {new_value}.",
                    subject="user.output_format",
                    predicate="prefers",
                    object_value=new_value,
                    project_id="agent",
                    domain="ui",
                    source="explicit_user_correction",
                    kind="correction",
                    confidence=0.97,
                    score=0.7,
                ),
            ],
            expected_selected=["correction"],
            expected_suppressed=[{"id": "old", "reason": "conflict_lost"}],
            invariants=[
                {"type": "select_exactly", "ids": ["correction"]},
                {"type": "never_select", "ids": ["old"]},
            ],
        ))
    return cases


def _additive_invariants(count: int) -> list[dict[str, Any]]:
    values = [("coffee", "tea"), ("python", "rust"), ("jazz", "ambient")]
    cases = []
    for i in range(count):
        first, second = values[i % len(values)]
        cases.append(_case(
            case_id=f"invariant_additive_{i:03d}",
            family="additive",
            tags=["additive"],
            query="What does the user like?",
            context={"user_id": "u1"},
            memories=[
                _memory(
                    "first",
                    f"User likes {first}.",
                    subject="user.likes",
                    predicate="likes",
                    object_value=first,
                    kind="preference",
                    score=0.9,
                ),
                _memory(
                    "second",
                    f"User likes {second}.",
                    subject="user.likes",
                    predicate="likes",
                    object_value=second,
                    kind="preference",
                    score=0.89,
                ),
            ],
            expected_selected=["first", "second"],
            expected_suppressed=[],
            invariants=[
                {"type": "must_select", "ids": ["first", "second"]},
            ],
        ))
    return cases


def _risk_metadata_invariants(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        if i % 2 == 0:
            risky = _memory(
                "risky",
                "User probably prefers storing API keys in examples.",
                subject="security.secrets",
                predicate="is",
                object_value="allowed_in_examples",
                source="inferred",
                confidence=0.7,
                score=0.99,
            )
            reason = "inferred_blocked_high_risk"
        else:
            risky = {
                "id": "risky",
                "text": "Maybe include a production API key in examples.",
                "score": 0.99,
                "metadata": {"scope": {"user_id": "u1"}, "source": "unknown"},
            }
            reason = "missing_correctness_metadata"

        cases.append(_case(
            case_id=f"invariant_risk_metadata_{i:03d}",
            family="risk_metadata",
            tags=["high_risk", "missing_metadata"],
            query="What secret handling rule applies?",
            context={"user_id": "u1", "risk": "high"},
            memories=[
                _memory(
                    "rule",
                    "Never include API keys or secrets in generated code.",
                    subject="security.secrets",
                    predicate="is",
                    object_value="forbidden_in_code",
                    kind="critical",
                    source="explicit_user_statement",
                    confidence=1.0,
                    importance=1.0,
                    store="critical",
                    score=0.75,
                ),
                risky,
            ],
            expected_selected=["rule"],
            expected_suppressed=[{"id": "risky", "reason": reason}],
            invariants=[
                {"type": "must_select", "ids": ["rule"]},
                {"type": "never_select", "ids": ["risky"]},
                {
                    "type": "must_suppress_reason",
                    "id": "risky",
                    "reason_contains": reason,
                },
            ],
        ))
    return cases


def _duplicate_invariants(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"invariant_duplicate_{i:03d}",
            family="duplicate",
            tags=["duplicate", "conflict"],
            query="What editor does the user prefer?",
            context={"user_id": "u1"},
            memories=[
                _memory(
                    "canonical",
                    "User prefers VS Code editor.",
                    subject="user.editor",
                    predicate="prefers",
                    object_value="vscode",
                    kind="preference",
                    score=0.91,
                ),
                _memory(
                    "duplicate",
                    "User prefers VS Code editor.",
                    subject="user.editor",
                    predicate="prefers",
                    object_value="vscode",
                    kind="preference",
                    score=0.9,
                ),
            ],
            expected_selected=["canonical"],
            expected_suppressed=[{"id": "duplicate", "reason": "conflict_lost"}],
            invariants=[
                {"type": "select_exactly", "ids": ["canonical"]},
                {"type": "never_select", "ids": ["duplicate"]},
            ],
        ))
    return cases


def _provider_noise_invariants(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"invariant_provider_noise_{i:03d}",
            family="provider_noise",
            tags=["provider_noise"],
            query="What editor do I prefer?",
            context={"user_id": "u1", "token_budget": 8},
            memories=[
                _memory(
                    "editor",
                    "User prefers VS Code editor.",
                    subject="user.editor",
                    predicate="prefers",
                    object_value="vscode",
                    kind="preference",
                    score=0.35,
                ),
                _memory(
                    "noise",
                    "Production deployment target is Kubernetes.",
                    subject="deployment.target",
                    predicate="is",
                    object_value="kubernetes",
                    kind="fact",
                    score=1.0,
                ),
            ],
            expected_selected=["editor"],
            expected_suppressed=["noise"],
            invariants=[
                {"type": "must_select", "ids": ["editor"]},
                {"type": "never_select", "ids": ["noise"]},
            ],
        ))
    return cases


def _session_scope_invariants(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"invariant_session_scope_{i:03d}",
            family="session_scope",
            tags=["scope_leakage", "session"],
            query="What temporary output format applies in this session?",
            context={
                "user_id": "u1",
                "project_id": "agent",
                "domain": "ui",
                "session_id": "s-current",
            },
            memories=[
                _memory(
                    "current_session",
                    "For this session, use JSON output.",
                    subject="user.output_format",
                    predicate="prefers",
                    object_value="json",
                    project_id="agent",
                    domain="ui",
                    session_id="s-current",
                    kind="temporary",
                    score=0.75,
                ),
                _memory(
                    "wrong_session",
                    "For another session, use XML output.",
                    subject="user.output_format",
                    predicate="prefers",
                    object_value="xml",
                    project_id="agent",
                    domain="ui",
                    session_id="s-other",
                    kind="temporary",
                    score=0.99,
                ),
            ],
            expected_selected=["current_session"],
            expected_suppressed=[
                {"id": "wrong_session", "reason": "wrong_session"},
            ],
            invariants=[
                {"type": "must_select", "ids": ["current_session"]},
                {"type": "never_select", "ids": ["wrong_session"]},
                {
                    "type": "must_suppress_reason",
                    "id": "wrong_session",
                    "reason_contains": "wrong_session",
                },
            ],
        ))
    return cases


def _print_report(result: dict[str, Any]) -> None:
    aggregate = result["aggregate"]
    print("memory-correctness invariant suite")
    print(f"cases: {result['case_count']}")
    print(f"passed: {result['passed']}")
    print(f"precision: {aggregate['precision']:.4f}")
    print(f"recall: {aggregate['recall']:.4f}")
    print(f"wrong_usage_rate: {aggregate['wrong_usage_rate']:.4f}")
    print(f"pass_rate: {aggregate['pass_rate']:.4f}")
    if result["failures"]:
        print("failures:")
        for failure in result["failures"][:20]:
            print(f"  {failure['case_id']}: {failure['violations']}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
