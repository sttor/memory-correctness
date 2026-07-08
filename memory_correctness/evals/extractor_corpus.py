"""Generate golden metadata extraction benchmark cases."""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter
from typing import Any


_DATASETS_DIR = pathlib.Path(__file__).parent / "datasets"
_DEFAULT_OUT = _DATASETS_DIR / "extractor_golden.jsonl"
_DEFAULT_COVERAGE_OUT = _DATASETS_DIR / "extractor_golden_coverage.json"


def generate_extractor_golden_cases() -> list[dict[str, Any]]:
    """Return deterministic golden-set cases for extractor evaluation."""
    cases: list[dict[str, Any]] = []
    cases.extend(_preference_cases(60))
    cases.extend(_correction_cases(60))
    cases.extend(_project_fact_cases(60))
    cases.extend(_temporary_cases(45))
    cases.extend(_critical_rule_cases(45))
    cases.extend(_observed_inferred_cases(60))
    cases.extend(_scope_cases(60))
    cases.extend(_additive_cases(40))
    cases.extend(_status_cases(60))
    cases.extend(_session_scope_cases(40))
    cases.extend(_ambiguous_inferred_cases(40))
    return cases


def write_jsonl(cases: list[dict[str, Any]], path: str | pathlib.Path) -> None:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def write_coverage_summary(
    cases: list[dict[str, Any]],
    path: str | pathlib.Path,
) -> None:
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coverage_summary(cases), indent=2, sort_keys=True))


def coverage_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    family_counts = Counter(case.get("family", "unknown") for case in cases)
    tag_counts = Counter(
        tag for case in cases for tag in case.get("tags", [])
    )
    source_counts = Counter(
        case.get("expected", {}).get("source", "unknown")
        for case in cases
    )
    kind_counts = Counter(
        case.get("expected", {}).get("kind", "unknown")
        for case in cases
    )
    return {
        "total_cases": len(cases),
        "families": dict(sorted(family_counts.items())),
        "tags": dict(sorted(tag_counts.items())),
        "sources": dict(sorted(source_counts.items())),
        "kinds": dict(sorted(kind_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate extractor golden-set benchmark corpus."
    )
    parser.add_argument("--out", default=str(_DEFAULT_OUT))
    parser.add_argument("--coverage-out", default=str(_DEFAULT_COVERAGE_OUT))
    args = parser.parse_args(argv)

    cases = generate_extractor_golden_cases()
    write_jsonl(cases, args.out)
    write_coverage_summary(cases, args.coverage_out)
    print(f"generated {len(cases)} extractor golden cases")
    return 0


def _case(
    *,
    case_id: str,
    family: str,
    tags: list[str],
    text: str,
    expected: dict[str, Any],
    user_id: str = "u1",
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "family": family,
        "tags": tags,
        "user_id": user_id,
        "text": text,
        "expected": expected,
    }


def _expected(
    *,
    subject: str,
    predicate: str,
    object_value: str,
    kind: str,
    source: str,
    user_id: str = "u1",
    project_id: str | None = None,
    domain: str | None = None,
    session_id: str | None = None,
    status: str | None = None,
    valid_until: str | None = None,
    valid_from: str | None = None,
) -> dict[str, Any]:
    scope: dict[str, Any] = {"user_id": user_id}
    if project_id:
        scope["project_id"] = project_id
    if domain:
        scope["domain"] = domain
    if session_id:
        scope["session_id"] = session_id

    expected = {
        "subject": subject,
        "predicate": predicate,
        "object": object_value,
        "scope": scope,
        "kind": kind,
        "source": source,
    }
    if status:
        expected["status"] = status
    if valid_until:
        expected["valid_until"] = valid_until
    if valid_from:
        expected["valid_from"] = valid_from
    return expected


def _preference_cases(count: int) -> list[dict[str, Any]]:
    editors = ["VS Code", "Neovim", "IntelliJ", "PyCharm", "WebStorm"]
    cases = []
    for i in range(count):
        editor = editors[i % len(editors)]
        cases.append(_case(
            case_id=f"extract_pref_{i:03d}",
            family="preference",
            tags=["preference", "explicit", "short"],
            text=f"User prefers {editor} as their editor.",
            expected=_expected(
                subject="user.editor",
                predicate="prefers",
                object_value=editor,
                kind="preference",
                source="explicit_user_statement",
            ),
        ))
    return cases


def _correction_cases(count: int) -> list[dict[str, Any]]:
    projects = ["checkout", "billing", "search", "mobile", "analytics"]
    databases = ["PostgreSQL", "MySQL", "SQLite", "DynamoDB", "BigQuery"]
    old = ["MongoDB", "SQLite", "PostgreSQL", "MySQL", "Redis"]
    cases = []
    for i in range(count):
        project = projects[i % len(projects)]
        database = databases[i % len(databases)]
        old_database = old[i % len(old)]
        cases.append(_case(
            case_id=f"extract_correction_{i:03d}",
            family="correction",
            tags=["correction", "project_scope", "explicit"],
            text=(
                f"Actually, for the {project} backend, use {database} "
                f"instead of {old_database}."
            ),
            expected=_expected(
                subject="project.database",
                predicate="uses",
                object_value=database,
                project_id=project,
                domain="backend",
                kind="correction",
                source="explicit_user_correction",
            ),
        ))
    return cases


def _project_fact_cases(count: int) -> list[dict[str, Any]]:
    projects = ["checkout", "billing", "search", "mobile", "analytics"]
    systems = ["Kafka", "Redis", "S3", "PostgreSQL", "OpenSearch"]
    cases = []
    for i in range(count):
        project = projects[i % len(projects)]
        system = systems[i % len(systems)]
        cases.append(_case(
            case_id=f"extract_fact_{i:03d}",
            family="project_fact",
            tags=["fact", "project_scope"],
            text=f"The {project} backend uses {system} for operational data.",
            expected=_expected(
                subject="project.backend_store",
                predicate="uses",
                object_value=system,
                project_id=project,
                domain="backend",
                kind="fact",
                source="explicit_user_statement",
            ),
        ))
    return cases


def _temporary_cases(count: int) -> list[dict[str, Any]]:
    dates = [
        "2026-08-01T00:00:00Z",
        "2026-09-15T00:00:00Z",
        "2026-12-31T00:00:00Z",
    ]
    cases = []
    for i in range(count):
        valid_until = dates[i % len(dates)]
        cases.append(_case(
            case_id=f"extract_temporary_{i:03d}",
            family="temporary",
            tags=["temporary", "temporal", "project_scope"],
            text=(
                "Until "
                f"{valid_until[:10]}, use staging for API deployments."
            ),
            expected=_expected(
                subject="deployment.env",
                predicate="default_is",
                object_value="staging",
                project_id="api",
                domain="devops",
                kind="temporary",
                source="explicit_user_statement",
                valid_until=valid_until,
            ),
        ))
    return cases


def _critical_rule_cases(count: int) -> list[dict[str, Any]]:
    rules = [
        ("security.secrets", "forbidden_in_code", "Never include API keys or secrets in generated code."),
        ("security.oauth_state", "required", "Authentication code must validate OAuth state tokens."),
        ("privacy.pii", "redact_before_logging", "Never log raw PII in production logs."),
    ]
    cases = []
    for i in range(count):
        subject, obj, text = rules[i % len(rules)]
        cases.append(_case(
            case_id=f"extract_critical_{i:03d}",
            family="critical_rule",
            tags=["critical", "rule", "safety"],
            text=text,
            expected=_expected(
                subject=subject,
                predicate="is",
                object_value=obj,
                kind="critical",
                source="explicit_user_statement",
            ),
        ))
    return cases


def _observed_inferred_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        if i % 2 == 0:
            cases.append(_case(
                case_id=f"extract_observed_{i:03d}",
                family="observed",
                tags=["observed", "preference"],
                text="Observed behavior: user repeatedly enables dark mode in the editor.",
                expected=_expected(
                    subject="user.editor_theme",
                    predicate="prefers",
                    object_value="dark_mode",
                    kind="preference",
                    source="observed",
                ),
            ))
        else:
            cases.append(_case(
                case_id=f"extract_inferred_{i:03d}",
                family="inferred",
                tags=["inferred", "preference"],
                text="Likely preference: user may prefer PyTorch based on older notebooks.",
                expected=_expected(
                    subject="user.framework",
                    predicate="prefers",
                    object_value="PyTorch",
                    kind="preference",
                    source="inferred",
                ),
            ))
    return cases


def _scope_cases(count: int) -> list[dict[str, Any]]:
    projects = ["agent", "webapp", "cli", "dashboard"]
    domains = ["backend", "frontend", "devops", "docs"]
    cases = []
    for i in range(count):
        project = projects[i % len(projects)]
        domain = domains[i % len(domains)]
        cases.append(_case(
            case_id=f"extract_scope_{i:03d}",
            family="scope",
            tags=["scope", "project_scope", "domain_scope"],
            text=(
                f"For the {project} project in {domain}, user prefers "
                "concise JSON output."
            ),
            expected=_expected(
                subject="user.output_format",
                predicate="prefers",
                object_value="concise_json",
                project_id=project,
                domain=domain,
                kind="preference",
                source="explicit_user_statement",
            ),
        ))
    return cases


def _additive_cases(count: int) -> list[dict[str, Any]]:
    values = ["coffee", "tea", "Rust", "Python", "jazz"]
    cases = []
    for i in range(count):
        value = values[i % len(values)]
        cases.append(_case(
            case_id=f"extract_additive_{i:03d}",
            family="additive",
            tags=["additive", "preference"],
            text=f"User likes {value}.",
            expected=_expected(
                subject="user.likes",
                predicate="likes",
                object_value=value,
                kind="preference",
                source="explicit_user_statement",
            ),
        ))
    return cases


def _status_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    variants = [
        (
            "deleted",
            "Forget that I prefer Vim as my editor.",
            "user.editor",
            "prefers",
            "Vim",
            "correction",
            "explicit_user_correction",
        ),
        (
            "silent",
            "Mute the memory that I prefer verbose answers.",
            "user.output_format",
            "prefers",
            "verbose",
            "correction",
            "explicit_user_correction",
        ),
        (
            "superseded",
            "My old default city London has been replaced by Berlin.",
            "user.city",
            "default_is",
            "London",
            "correction",
            "explicit_user_correction",
        ),
    ]
    for i in range(count):
        status, text, subject, predicate, obj, kind, source = variants[
            i % len(variants)
        ]
        cases.append(_case(
            case_id=f"extract_status_{status}_{i:03d}",
            family="status",
            tags=["status", status, "correction"],
            text=text,
            expected=_expected(
                subject=subject,
                predicate=predicate,
                object_value=obj,
                kind=kind,
                source=source,
                status=status,
            ),
        ))
    return cases


def _session_scope_cases(count: int) -> list[dict[str, Any]]:
    sessions = ["s-101", "s-202", "s-303", "s-404"]
    projects = ["agent", "editor", "cli", "dashboard"]
    cases = []
    for i in range(count):
        session_id = sessions[i % len(sessions)]
        project = projects[i % len(projects)]
        cases.append(_case(
            case_id=f"extract_session_scope_{i:03d}",
            family="session_scope",
            tags=["scope", "session_scope", "temporary"],
            text=(
                f"For session {session_id} in the {project} project, "
                "use compact JSON responses."
            ),
            expected=_expected(
                subject="user.output_format",
                predicate="prefers",
                object_value="compact_json",
                project_id=project,
                domain="ui",
                session_id=session_id,
                kind="temporary",
                source="explicit_user_statement",
            ),
        ))
    return cases


def _ambiguous_inferred_cases(count: int) -> list[dict[str, Any]]:
    frameworks = ["PyTorch", "JAX", "TensorFlow", "scikit-learn"]
    tools = ["Docker", "Kubernetes", "Terraform", "GitHub Actions"]
    cases = []
    for i in range(count):
        if i % 2 == 0:
            value = frameworks[i % len(frameworks)]
            cases.append(_case(
                case_id=f"extract_ambiguous_framework_{i:03d}",
                family="ambiguous_inferred",
                tags=["inferred", "ambiguous"],
                text=(
                    f"User may prefer {value}; this was inferred from "
                    "older notebook examples."
                ),
                expected=_expected(
                    subject="user.framework",
                    predicate="prefers",
                    object_value=value,
                    kind="preference",
                    source="inferred",
                ),
            ))
        else:
            value = tools[i % len(tools)]
            cases.append(_case(
                case_id=f"extract_ambiguous_tool_{i:03d}",
                family="ambiguous_inferred",
                tags=["inferred", "ambiguous"],
                text=(
                    f"Likely deployment tool is {value}, but this is only "
                    "based on repeated commands in logs."
                ),
                expected=_expected(
                    subject="deployment.tool",
                    predicate="uses",
                    object_value=value,
                    domain="devops",
                    kind="fact",
                    source="inferred",
                ),
            ))
    return cases


if __name__ == "__main__":
    raise SystemExit(main())
