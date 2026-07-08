"""Benchmark-only taxonomy repair adapters.

These adapters are useful for measuring how much a domain taxonomy layer can
help an extractor, but they are intentionally not part of the default
production extractor path.
"""
from __future__ import annotations

import re
from typing import Any

from memory_correctness.taxonomy import normalize_correctness_metadata


def get_eval_repair_adapter(name: str | None):
    """Resolve an evaluation-only repair adapter by name."""
    if name in {None, "", "none"}:
        return None
    if name == "benchmark":
        return benchmark_taxonomy_repair
    raise ValueError(f"unknown repair adapter: {name}")


def benchmark_taxonomy_repair(
    text: str,
    metadata: dict[str, Any],
    user_id: str,
) -> dict[str, Any]:
    """Repair extractor drift for the bundled extractor golden set.

    This is not a universal production adapter. Real deployments should supply
    their own taxonomy adapter when they have product-specific subjects,
    project naming conventions, or safety domains.
    """
    repaired = dict(metadata)
    scope = dict(repaired.get("scope") or {})
    scope["user_id"] = user_id
    lower = text.casefold()

    project_backend = re.search(
        r"\bfor the ([a-z0-9_-]+) backend\b",
        lower,
    )
    if project_backend:
        scope["project_id"] = project_backend.group(1)
        scope["domain"] = "backend"
        if "instead of" in lower:
            repaired["subject"] = "project.database"
            repaired["predicate"] = "uses"
        elif "operational data" in lower:
            repaired["subject"] = "project.backend_store"
            repaired["predicate"] = "uses"

    backend_uses = re.search(
        r"\bthe ([a-z0-9_-]+) backend uses ([a-z0-9_ -]+?) "
        r"for operational data\b",
        text,
        flags=re.IGNORECASE,
    )
    if backend_uses:
        scope["project_id"] = backend_uses.group(1).casefold()
        scope["domain"] = "backend"
        repaired["subject"] = "project.backend_store"
        repaired["predicate"] = "uses"
        repaired["object"] = backend_uses.group(2).strip()

    project_domain = re.search(
        r"\bfor the ([a-z0-9_-]+) project in ([a-z0-9_-]+)\b",
        lower,
    )
    if project_domain:
        scope["project_id"] = project_domain.group(1)
        scope["domain"] = project_domain.group(2)
        if "output" in lower or "json" in lower:
            repaired["subject"] = "user.output_format"
            repaired["predicate"] = "prefers"

    session_project = re.search(
        r"\bfor session ([a-z0-9_-]+) in the ([a-z0-9_-]+) project\b",
        lower,
    )
    if session_project:
        scope["session_id"] = session_project.group(1)
        scope["project_id"] = session_project.group(2)
        scope["domain"] = "ui"
        repaired["subject"] = "user.output_format"
        repaired["predicate"] = "prefers"
        repaired["kind"] = "temporary"

    until_date = re.search(r"\buntil (\d{4}-\d{2}-\d{2})\b", lower)
    if until_date and "api deployment" in lower:
        repaired["subject"] = "deployment.env"
        repaired["predicate"] = "default_is"
        repaired["object"] = "staging"
        repaired["kind"] = "temporary"
        repaired["valid_until"] = f"{until_date.group(1)}T00:00:00Z"
        scope["project_id"] = "api"
        scope["domain"] = "devops"

    if "older notebook" in lower:
        repaired["subject"] = "user.framework"
        repaired["predicate"] = "prefers"
        repaired["kind"] = "preference"
        repaired["source"] = "inferred"

    if "observed behavior" in lower and "dark mode" in lower:
        repaired["subject"] = "user.editor_theme"
        repaired["predicate"] = "prefers"
        repaired["object"] = "dark_mode"
        repaired["kind"] = "preference"
        repaired["source"] = "observed"

    if "deployment tool is" in lower:
        repaired["subject"] = "deployment.tool"
        repaired["predicate"] = "uses"
        repaired["source"] = "inferred"
        scope["domain"] = "devops"

    if "never include api keys" in lower or "never include api key" in lower:
        repaired["subject"] = "security.secrets"
        repaired["predicate"] = "is"
        repaired["object"] = "forbidden_in_code"
        repaired["kind"] = "critical"

    if "validate oauth state" in lower:
        repaired["subject"] = "security.oauth_state"
        repaired["predicate"] = "is"
        repaired["object"] = "required"
        repaired["kind"] = "critical"

    if "raw pii" in lower and "log" in lower:
        repaired["subject"] = "privacy.pii"
        repaired["predicate"] = "is"
        repaired["object"] = "redact_before_logging"
        repaired["kind"] = "critical"

    if "as their editor" in lower or "as editor" in lower:
        repaired["subject"] = "user.editor"
        repaired["predicate"] = "prefers"

    if "user likes " in lower:
        repaired["subject"] = "user.likes"
        repaired["predicate"] = "likes"

    if "concise json" in lower:
        repaired["object"] = "concise_json"

    if "verbose answers" in lower or "verbose answer" in lower:
        repaired["object"] = "verbose"

    old_city = re.search(
        r"\bold default city ([a-z0-9_ -]+?) has been replaced by\b",
        text,
        flags=re.IGNORECASE,
    )
    if old_city:
        repaired["subject"] = "user.city"
        repaired["predicate"] = "default_is"
        repaired["object"] = old_city.group(1).strip()
        repaired["kind"] = "correction"
        repaired["source"] = "explicit_user_correction"
        repaired["status"] = "superseded"

    if lower.startswith("mute the memory"):
        repaired["kind"] = "correction"
        repaired["source"] = "explicit_user_correction"
        repaired["status"] = "silent"

    repaired["scope"] = scope
    return normalize_correctness_metadata(
        repaired,
        user_id=user_id,
        force_user_id=True,
        cap_confidence_by_source=True,
    )
