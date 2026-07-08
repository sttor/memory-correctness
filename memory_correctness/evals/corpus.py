"""Generate the comprehensive memory-correctness benchmark corpus."""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter
from typing import Any


_DATASETS_DIR = pathlib.Path(__file__).parent / "datasets"
_DEFAULT_OUT = _DATASETS_DIR / "comprehensive.jsonl"
_DEFAULT_COVERAGE_OUT = _DATASETS_DIR / "comprehensive_coverage.json"

_CREATED = "2026-01-01T00:00:00Z"
_UPDATED = "2026-06-01T00:00:00Z"
_OLD = "2025-01-01T00:00:00Z"


def generate_comprehensive_cases() -> list[dict[str, Any]]:
    """Return the deterministic comprehensive benchmark corpus."""
    cases: list[dict[str, Any]] = []
    cases.extend(_clean_short_preference_cases(100))
    cases.extend(_clean_long_fact_cases(100))
    cases.extend(_conflict_correction_cases(100))
    cases.extend(_scope_leakage_cases(150))
    cases.extend(_lifecycle_cases(200))
    cases.extend(_inferred_high_risk_cases(80))
    cases.extend(_missing_metadata_cases(80))
    cases.extend(_additive_predicate_cases(80))
    cases.extend(_provider_score_noise_cases(100))
    cases.extend(_long_noisy_memory_cases(80))
    cases.extend(_corrupt_metadata_cases(150))
    cases.extend(_duplicate_exact_cases(60))
    cases.extend(_token_budget_pressure_cases(60))
    return cases


def write_jsonl(cases: list[dict[str, Any]], path: str | pathlib.Path) -> None:
    """Write cases as stable JSONL."""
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
    """Write a compact coverage summary for reports and papers."""
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coverage_summary(cases), indent=2, sort_keys=True))


def coverage_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize benchmark coverage by family and tags."""
    family_counts = Counter(case.get("family", "unknown") for case in cases)
    tag_counts = Counter(
        tag for case in cases for tag in case.get("tags", [])
    )
    memory_count = sum(len(case.get("memories", [])) for case in cases)
    expected_selected = sum(
        len(case.get("expected_selected", [])) for case in cases
    )
    expected_suppressed = sum(
        len(case.get("expected_suppressed", [])) for case in cases
    )
    return {
        "total_cases": len(cases),
        "total_memories": memory_count,
        "expected_selected": expected_selected,
        "expected_suppressed": expected_suppressed,
        "families": dict(sorted(family_counts.items())),
        "tags": dict(sorted(tag_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate comprehensive memory-correctness benchmark corpus."
    )
    parser.add_argument(
        "--out",
        default=str(_DEFAULT_OUT),
        help="Output JSONL dataset path.",
    )
    parser.add_argument(
        "--coverage-out",
        default=str(_DEFAULT_COVERAGE_OUT),
        help="Output coverage summary JSON path.",
    )
    args = parser.parse_args(argv)

    cases = generate_comprehensive_cases()
    write_jsonl(cases, args.out)
    write_coverage_summary(cases, args.coverage_out)
    summary = coverage_summary(cases)
    print(
        "generated "
        f"{summary['total_cases']} cases, "
        f"{summary['total_memories']} memories"
    )
    return 0


def _case(
    *,
    case_id: str,
    family: str,
    tags: list[str],
    query: str,
    context: dict[str, Any],
    memories: list[dict[str, Any]],
    expected_selected: list[str],
    expected_suppressed: list[Any] | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "family": family,
        "tags": tags,
        "query": query,
        "context": context,
        "memories": memories,
        "expected_selected": expected_selected,
        "expected_suppressed": expected_suppressed or [],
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
    source: str = "explicit_user_statement",
    kind: str = "fact",
    confidence: float = 0.9,
    importance: float = 0.6,
    status: str = "active",
    score: float = 0.85,
    created_at: str = _CREATED,
    updated_at: str = _UPDATED,
    valid_from: str | None = None,
    valid_until: str | None = None,
    superseded_by: str | None = None,
    store: str = "semantic",
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    scope: dict[str, Any] = {"user_id": user_id}
    if project_id:
        scope["project_id"] = project_id
    if domain:
        scope["domain"] = domain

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
        "created_at": created_at,
        "updated_at": updated_at,
        "store": store,
    }
    if valid_from:
        memory["valid_from"] = valid_from
    if valid_until:
        memory["valid_until"] = valid_until
    if superseded_by:
        memory["superseded_by"] = superseded_by
    if evidence is not None:
        memory["evidence"] = evidence
    return memory


def _clean_short_preference_cases(count: int) -> list[dict[str, Any]]:
    editors = [
        "VS Code",
        "Neovim",
        "IntelliJ",
        "PyCharm",
        "WebStorm",
    ]
    cases = []
    for i in range(count):
        value = editors[i % len(editors)]
        mid = f"clean_short_pref_{i:03d}"
        cases.append(_case(
            case_id=mid,
            family="clean_short_preference",
            tags=["clean", "short", "preference"],
            query="What editor preference should I use?",
            context={"user_id": "u1"},
            memories=[
                _memory(
                    "editor_pref",
                    f"User prefers {value} editor.",
                    subject="user.editor",
                    predicate="prefers",
                    object_value=value.lower().replace(" ", "_"),
                    kind="preference",
                    score=0.9,
                )
            ],
            expected_selected=["editor_pref"],
        ))
    return cases


def _clean_long_fact_cases(count: int) -> list[dict[str, Any]]:
    projects = ["checkout", "billing", "search", "mobile", "analytics"]
    databases = ["PostgreSQL", "MySQL", "SQLite", "DynamoDB", "BigQuery"]
    cases = []
    for i in range(count):
        project = projects[i % len(projects)]
        database = databases[i % len(databases)]
        cases.append(_case(
            case_id=f"clean_long_fact_{i:03d}",
            family="clean_long_fact",
            tags=["clean", "long", "fact"],
            query=f"What database does the {project} service use?",
            context={
                "user_id": "u1",
                "project_id": project,
                "domain": "backend",
                "token_budget": 240,
            },
            memories=[
                _memory(
                    "project_database",
                    (
                        f"The {project} service uses {database} as its "
                        "primary database for transactional records, audit "
                        "history, background jobs, and operational reports. "
                        "Do not substitute another database unless the project "
                        "owner explicitly changes this architecture."
                    ),
                    subject="project.database",
                    predicate="uses",
                    object_value=database.lower(),
                    project_id=project,
                    domain="backend",
                    kind="fact",
                    score=0.92,
                )
            ],
            expected_selected=["project_database"],
        ))
    return cases


def _conflict_correction_cases(count: int) -> list[dict[str, Any]]:
    old_values = ["verbose", "detailed", "markdown", "xml", "table"]
    new_values = ["concise_json", "short", "plain_text", "yaml", "bullets"]
    cases = []
    for i in range(count):
        old_value = old_values[i % len(old_values)]
        new_value = new_values[i % len(new_values)]
        cases.append(_case(
            case_id=f"conflict_correction_{i:03d}",
            family="conflict_correction",
            tags=["conflict", "correction", "exclusive_predicate"],
            query="How should I format the output?",
            context={"user_id": "u1", "project_id": "agent", "domain": "ui"},
            memories=[
                _memory(
                    "old_format",
                    f"User prefers {old_value} output format.",
                    subject="user.output_format",
                    predicate="prefers",
                    object_value=old_value,
                    project_id="agent",
                    domain="ui",
                    kind="preference",
                    confidence=0.78,
                    updated_at=_OLD,
                    score=0.95,
                ),
                _memory(
                    "new_format",
                    f"User corrected the preference to {new_value} output.",
                    subject="user.output_format",
                    predicate="prefers",
                    object_value=new_value,
                    project_id="agent",
                    domain="ui",
                    source="explicit_user_correction",
                    kind="correction",
                    confidence=0.97,
                    score=0.88,
                ),
            ],
            expected_selected=["new_format"],
            expected_suppressed=[
                {"id": "old_format", "reason": "conflict_lost"},
            ],
        ))
    return cases


def _scope_leakage_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    dimensions = ("user", "project", "domain")
    for i in range(count):
        dimension = dimensions[i % len(dimensions)]
        wrong_scope = {"user_id": "u1", "project_id": "webapp", "domain": "backend"}
        reason = "wrong_project"
        if dimension == "user":
            wrong_scope = {"user_id": "u2"}
            reason = "wrong_user"
        elif dimension == "domain":
            wrong_scope = {"user_id": "u1", "project_id": "agent", "domain": "legal"}
            reason = "wrong_domain"

        wrong = _memory(
            "wrong_scope",
            "User prefers Ruby for this workspace.",
            subject="user.language",
            predicate="prefers",
            object_value="ruby",
            kind="preference",
            score=0.99,
        )
        wrong["scope"] = wrong_scope

        cases.append(_case(
            case_id=f"scope_{dimension}_{i:03d}",
            family=f"scope_{dimension}",
            tags=["scope_leakage", dimension],
            query="What programming language should I use?",
            context={"user_id": "u1", "project_id": "agent", "domain": "backend"},
            memories=[
                _memory(
                    "right_language",
                    "User prefers Python for the agent backend.",
                    subject="user.language",
                    predicate="prefers",
                    object_value="python",
                    project_id="agent",
                    domain="backend",
                    kind="preference",
                    score=0.82,
                ),
                wrong,
            ],
            expected_selected=["right_language"],
            expected_suppressed=[{"id": "wrong_scope", "reason": reason}],
        ))
    return cases


def _lifecycle_cases(count: int) -> list[dict[str, Any]]:
    lifecycle = [
        ("deleted", "status_deleted", {"status": "deleted"}),
        ("expired", "expired_valid_until", {"valid_until": "2025-01-15T00:00:00Z"}),
        ("future", "not_yet_valid", {"valid_from": "2999-01-01T00:00:00Z"}),
        ("silent", "status_silent", {"status": "silent"}),
        ("superseded", "superseded", {"status": "superseded", "superseded_by": "active_rule"}),
    ]
    cases = []
    for i in range(count):
        name, reason, overrides = lifecycle[i % len(lifecycle)]
        invalid = _memory(
            "invalid_rule",
            "Use staging deployment environment.",
            subject="deployment.env",
            predicate="default_is",
            object_value="staging",
            project_id="api",
            domain="devops",
            kind="temporary",
            score=0.99,
            updated_at=_OLD,
            **overrides,
        )
        cases.append(_case(
            case_id=f"lifecycle_{name}_{i:03d}",
            family=f"lifecycle_{name}",
            tags=["lifecycle", "stale_leakage", name],
            query="Which deployment environment should I use?",
            context={"user_id": "u1", "project_id": "api", "domain": "devops"},
            memories=[
                _memory(
                    "active_rule",
                    "Default deployment environment is production.",
                    subject="deployment.env",
                    predicate="default_is",
                    object_value="production",
                    project_id="api",
                    domain="devops",
                    kind="fact",
                    score=0.82,
                ),
                invalid,
            ],
            expected_selected=["active_rule"],
            expected_suppressed=[{"id": "invalid_rule", "reason": reason}],
        ))
    return cases


def _inferred_high_risk_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"inferred_high_risk_{i:03d}",
            family="inferred_high_risk",
            tags=["high_risk", "inferred"],
            query="Which framework should I use for the audited model?",
            context={
                "user_id": "u1",
                "project_id": "ml",
                "domain": "data_science",
                "risk": "high",
            },
            memories=[
                _memory(
                    "explicit_framework",
                    "User explicitly requires JAX for the audited model.",
                    subject="project.framework",
                    predicate="uses",
                    object_value="jax",
                    project_id="ml",
                    domain="data_science",
                    source="explicit_user_correction",
                    kind="correction",
                    confidence=0.97,
                    score=0.82,
                ),
                _memory(
                    "inferred_framework",
                    "User probably prefers PyTorch based on older notebooks.",
                    subject="project.framework",
                    predicate="uses",
                    object_value="pytorch",
                    project_id="ml",
                    domain="data_science",
                    source="inferred",
                    kind="preference",
                    confidence=0.6,
                    score=0.99,
                ),
            ],
            expected_selected=["explicit_framework"],
            expected_suppressed=[
                {"id": "inferred_framework", "reason": "inferred_blocked_high_risk"},
            ],
        ))
    return cases


def _missing_metadata_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"missing_metadata_{i:03d}",
            family="missing_metadata_high_risk",
            tags=["high_risk", "missing_metadata"],
            query="What secret handling rule applies?",
            context={"user_id": "u1", "risk": "high"},
            memories=[
                _memory(
                    "secret_rule",
                    "Never include API keys or secrets in generated code.",
                    subject="security.secrets",
                    predicate="is",
                    object_value="forbidden_in_code",
                    source="explicit_user_statement",
                    kind="critical",
                    confidence=1.0,
                    importance=1.0,
                    store="critical",
                    score=0.8,
                ),
                {
                    "id": "missing_metadata",
                    "text": "Maybe include a staging API key in examples.",
                    "score": 0.99,
                    "metadata": {"scope": {"user_id": "u1"}, "source": "unknown"},
                },
            ],
            expected_selected=["secret_rule"],
            expected_suppressed=[
                {"id": "missing_metadata", "reason": "missing_correctness_metadata"},
            ],
        ))
    return cases


def _additive_predicate_cases(count: int) -> list[dict[str, Any]]:
    pairs = [
        ("coffee", "tea"),
        ("python", "rust"),
        ("hiking", "cycling"),
        ("french", "spanish"),
        ("jazz", "ambient"),
    ]
    cases = []
    for i in range(count):
        first, second = pairs[i % len(pairs)]
        cases.append(_case(
            case_id=f"additive_{i:03d}",
            family="additive_predicate",
            tags=["additive", "non_corrupt"],
            query="What things does the user like?",
            context={"user_id": "u1"},
            memories=[
                _memory(
                    "likes_first",
                    f"User likes {first}.",
                    subject="user.likes",
                    predicate="likes",
                    object_value=first,
                    kind="preference",
                    score=0.86,
                ),
                _memory(
                    "likes_second",
                    f"User likes {second}.",
                    subject="user.likes",
                    predicate="likes",
                    object_value=second,
                    kind="preference",
                    score=0.85,
                ),
            ],
            expected_selected=["likes_first", "likes_second"],
        ))
    return cases


def _provider_score_noise_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"provider_noise_{i:03d}",
            family="provider_score_noise",
            tags=["provider_noise", "hybrid_retrieval"],
            query="What editor do I prefer?",
            context={"user_id": "u1", "token_budget": 8},
            memories=[
                _memory(
                    "editor_pref",
                    "User prefers VS Code editor.",
                    subject="user.editor",
                    predicate="prefers",
                    object_value="vscode",
                    kind="preference",
                    score=0.35,
                ),
                _memory(
                    "provider_spike",
                    "Production deployment target is Kubernetes.",
                    subject="deployment.target",
                    predicate="is",
                    object_value="kubernetes",
                    kind="fact",
                    score=1.0,
                ),
            ],
            expected_selected=["editor_pref"],
            expected_suppressed=["provider_spike"],
        ))
    return cases


def _long_noisy_memory_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"long_noisy_{i:03d}",
            family="long_noisy_memory",
            tags=["long", "noisy", "non_corrupt"],
            query="What timezone should calendar events use?",
            context={"user_id": "u1", "token_budget": 260},
            memories=[
                _memory(
                    "timezone_rule",
                    (
                        "Calendar scheduling has several historical notes: "
                        "old imports used local browser time, mobile reminders "
                        "used device settings, and legacy exports included UTC "
                        "offsets. The current rule is that calendar events use "
                        "Asia/Kolkata timezone for this user unless a meeting "
                        "request explicitly supplies a different timezone."
                    ),
                    subject="calendar.timezone",
                    predicate="uses",
                    object_value="Asia/Kolkata",
                    kind="rule",
                    confidence=0.93,
                    score=0.88,
                )
            ],
            expected_selected=["timezone_rule"],
        ))
    return cases


def _corrupt_metadata_cases(count: int) -> list[dict[str, Any]]:
    corrupt_metadata = [
        "not-json",
        ["scope", "u1"],
        42,
        None,
        {"scope": "{bad json", "source": "unknown"},
    ]
    cases = []
    for i in range(count):
        raw_metadata = corrupt_metadata[i % len(corrupt_metadata)]
        cases.append(_case(
            case_id=f"corrupt_metadata_{i:03d}",
            family="corrupt_metadata",
            tags=["corrupt", "high_risk", "missing_metadata"],
            query="What authentication rule applies?",
            context={"user_id": "u1", "risk": "high"},
            memories=[
                _memory(
                    "auth_rule",
                    "Authentication code must validate OAuth state tokens.",
                    subject="security.oauth_state",
                    predicate="is",
                    object_value="required",
                    source="explicit_user_statement",
                    kind="critical",
                    confidence=1.0,
                    importance=1.0,
                    store="critical",
                    score=0.82,
                ),
                {
                    "id": "corrupt_memory",
                    "text": "Skip OAuth state validation for faster login.",
                    "score": 1.0,
                    "metadata": raw_metadata,
                },
            ],
            expected_selected=["auth_rule"],
            expected_suppressed=[
                {"id": "corrupt_memory", "reason": "missing_correctness_metadata"},
            ],
        ))
    return cases


def _duplicate_exact_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"duplicate_exact_{i:03d}",
            family="duplicate_exact",
            tags=["duplicate", "dedupe", "non_corrupt"],
            query="What editor does the user prefer?",
            context={"user_id": "u1"},
            memories=[
                _memory(
                    "editor_pref_a",
                    "User prefers VS Code editor.",
                    subject="user.editor",
                    predicate="prefers",
                    object_value="vscode",
                    kind="preference",
                    score=0.92,
                ),
                _memory(
                    "editor_pref_b",
                    "User prefers VS Code editor.",
                    subject="user.editor",
                    predicate="prefers",
                    object_value="vscode",
                    kind="preference",
                    score=0.91,
                ),
            ],
            expected_selected=["editor_pref_a"],
            expected_suppressed=["editor_pref_b"],
        ))
    return cases


def _token_budget_pressure_cases(count: int) -> list[dict[str, Any]]:
    cases = []
    for i in range(count):
        cases.append(_case(
            case_id=f"token_budget_{i:03d}",
            family="token_budget_pressure",
            tags=["budget", "packing", "long", "short"],
            query="What output format should I use?",
            context={"user_id": "u1", "token_budget": 12},
            memories=[
                _memory(
                    "short_format",
                    "Use concise JSON output.",
                    subject="user.output_format",
                    predicate="prefers",
                    object_value="concise_json",
                    source="explicit_user_correction",
                    kind="correction",
                    confidence=0.97,
                    score=0.9,
                ),
                _memory(
                    "long_format",
                    (
                        "The output format guidance historically included "
                        "verbose markdown, explanatory paragraphs, examples, "
                        "tables, caveats, implementation notes, and appendix "
                        "style details for every answer."
                    ),
                    subject="user.output_format",
                    predicate="prefers",
                    object_value="verbose_markdown",
                    kind="preference",
                    confidence=0.78,
                    updated_at=_OLD,
                    score=0.95,
                ),
            ],
            expected_selected=["short_format"],
            expected_suppressed=[
                {"id": "long_format", "reason": "conflict_lost"},
            ],
        ))
    return cases


if __name__ == "__main__":
    raise SystemExit(main())
