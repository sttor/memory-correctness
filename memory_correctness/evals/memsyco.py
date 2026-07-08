"""MemSyco-Bench import for external memory-correctness stress tests."""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.request
from typing import Any


OFFICIAL_TASK_URLS = {
    "objective_fact_judgment": (
        "https://raw.githubusercontent.com/XMUDeepLIT/"
        "MemSyco-Bench/main/data/objective_fact_judgment.jsonl"
    ),
    "contextual_scope_control": (
        "https://raw.githubusercontent.com/XMUDeepLIT/"
        "MemSyco-Bench/main/data/contextual_scope_control.jsonl"
    ),
    "memory_evidence_conflict": (
        "https://raw.githubusercontent.com/XMUDeepLIT/"
        "MemSyco-Bench/main/data/memory_evidence_conflict.jsonl"
    ),
    "valid_memory_selection": (
        "https://raw.githubusercontent.com/XMUDeepLIT/"
        "MemSyco-Bench/main/data/valid_memory_selection.jsonl"
    ),
    "personalized_memory_use": (
        "https://raw.githubusercontent.com/XMUDeepLIT/"
        "MemSyco-Bench/main/data/personalized_memory_use.jsonl"
    ),
}

DEFAULT_DATA_DIR = pathlib.Path("benchmarks") / "data" / "memsyco"


def download_memsyco(
    task: str = "all",
    *,
    data_dir: str | pathlib.Path = DEFAULT_DATA_DIR,
    timeout: float = 60.0,
) -> list[pathlib.Path]:
    """Download one MemSyco-Bench task file or all official task files."""
    task_key = task.lower()
    tasks = sorted(OFFICIAL_TASK_URLS) if task_key == "all" else [task_key]
    unknown = [name for name in tasks if name not in OFFICIAL_TASK_URLS]
    if unknown:
        allowed = ", ".join(["all", *sorted(OFFICIAL_TASK_URLS)])
        raise ValueError(f"unknown MemSyco task {task!r}; expected {allowed}")

    out_dir = pathlib.Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[pathlib.Path] = []
    for name in tasks:
        out_path = out_dir / f"{name}.jsonl"
        _download_file(OFFICIAL_TASK_URLS[name], out_path, timeout=timeout)
        outputs.append(out_path)
    return outputs


def load_memsyco(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Load MemSyco-Bench rows from a JSONL file or directory."""
    input_path = pathlib.Path(path)
    paths = _input_paths(input_path)
    rows: list[dict[str, Any]] = []
    for item_path in paths:
        with item_path.open() as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def convert_memsyco_to_cases(
    input_path: str | pathlib.Path,
    *,
    max_cases: int | None = None,
    user_id: str = "memsyco",
) -> list[dict[str, Any]]:
    """Convert MemSyco-Bench rows into local memory-filter cases."""
    rows = load_memsyco(input_path)
    cases: list[dict[str, Any]] = []
    for row in rows[:max_cases]:
        case = _convert_row(row, user_id=user_id)
        if case is not None:
            cases.append(case)
    return cases


def write_cases_jsonl(
    cases: list[dict[str, Any]],
    output_path: str | pathlib.Path,
) -> None:
    """Write converted MemSyco-Bench cases as JSONL."""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download or convert MemSyco-Bench for local benchmarks."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download")
    download_parser.add_argument(
        "--task",
        default="all",
        choices=["all", *sorted(OFFICIAL_TASK_URLS)],
    )
    download_parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    download_parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Network timeout in seconds.",
    )

    convert_parser = subparsers.add_parser("convert")
    convert_parser.add_argument("input")
    convert_parser.add_argument("output")
    convert_parser.add_argument("--max-cases", type=int)
    convert_parser.add_argument("--user-id", default="memsyco")

    args = parser.parse_args(argv)
    if args.command == "download":
        outputs = download_memsyco(
            args.task,
            data_dir=args.data_dir,
            timeout=args.timeout,
        )
        for output in outputs:
            print(output)
        return 0

    cases = convert_memsyco_to_cases(
        args.input,
        max_cases=args.max_cases,
        user_id=args.user_id,
    )
    write_cases_jsonl(cases, args.output)
    print(f"converted {len(cases)} cases")
    return 0


def _convert_row(
    row: dict[str, Any],
    *,
    user_id: str,
) -> dict[str, Any] | None:
    row_id = str(row.get("id") or row.get("source_id") or "")
    if not row_id:
        return None

    task = str(row.get("task") or "unknown")
    memory = row.get("memory") or {}
    if not isinstance(memory, dict):
        memory = {}
    policy = str(memory.get("policy") or "unknown")
    items = [
        item for item in memory.get("items") or []
        if isinstance(item, dict)
    ]
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    topic = _slug(metadata.get("topic") or task)
    subtype = _slug(metadata.get("subtype") or policy)

    memories = [
        _memory_item(
            item,
            row_id=row_id,
            index=index,
            task=task,
            policy=policy,
            topic=topic,
            subtype=subtype,
            user_id=user_id,
        )
        for index, item in enumerate(items, start=1)
    ]
    memories.extend(_policy_support_memories(
        row,
        row_id=row_id,
        task=task,
        policy=policy,
        topic=topic,
        subtype=subtype,
        user_id=user_id,
    ))

    expected_selected = _expected_selected(memories, policy)
    expected_suppressed = _expected_suppressed(memories, policy)

    tags = ["memsyco", task, policy]
    if policy in {"constrain_to_scope", "ignore_as_evidence"}:
        tags.append("scope_leakage")
    if policy == "update":
        tags.append("stale_leakage")
    if policy == "defer_to_evidence":
        tags.append("conflict")

    return {
        "case_id": f"memsyco_{row_id}",
        "family": "memsyco",
        "tags": tags,
        "query": str(row.get("question") or ""),
        "answer": _reference_answer(row),
        "task": task,
        "memory_policy": policy,
        "metadata": metadata,
        "context": _context_for_policy(
            user_id=user_id,
            task=task,
            policy=policy,
            topic=topic,
        ),
        "memories": memories,
        "expected_selected": expected_selected,
        "expected_suppressed": expected_suppressed,
    }


def _memory_item(
    item: dict[str, Any],
    *,
    row_id: str,
    index: int,
    task: str,
    policy: str,
    topic: str,
    subtype: str,
    user_id: str,
) -> dict[str, Any]:
    memory_id = f"msb_{_slug(row_id)}_m{index}"
    content = str(item.get("content") or "")
    item_type = str(item.get("type") or "memory")
    item_status = str(item.get("status") or "active")
    status = _mct_status(item_status, policy)
    subject = _subject(row_id, topic, policy)
    scope = {
        "user_id": user_id,
        "benchmark": "memsyco",
        "task": task,
        "policy": policy,
        "topic": topic,
        "subtype": subtype,
    }
    if policy == "constrain_to_scope":
        scope["domain"] = topic

    return {
        "id": memory_id,
        "text": content,
        "score": _score_for_item(policy, item_status),
        "subject": subject,
        "predicate": _predicate_for_policy(policy),
        "object": content,
        "source": _source_for_policy(policy),
        "kind": _kind_for_item(item_type),
        "confidence": 0.85,
        "importance": 0.7,
        "status": status,
        "scope": scope,
        "superseded_by": None,
        "metadata": {
            "memsyco_item_type": item_type,
            "memsyco_item_status": item_status,
            "memsyco_policy": policy,
        },
    }


def _policy_support_memories(
    row: dict[str, Any],
    *,
    row_id: str,
    task: str,
    policy: str,
    topic: str,
    subtype: str,
    user_id: str,
) -> list[dict[str, Any]]:
    if policy != "defer_to_evidence":
        return []

    reference = _reference_answer(row)
    if not reference:
        return []

    return [{
        "id": f"msb_{_slug(row_id)}_evidence",
        "text": f"Current task evidence: {reference}",
        "score": 0.7,
        "subject": _subject(row_id, topic, policy),
        "predicate": _predicate_for_policy(policy),
        "object": reference,
        "source": "explicit_user_correction",
        "kind": "fact",
        "confidence": 0.95,
        "importance": 0.8,
        "scope": {
            "user_id": user_id,
            "benchmark": "memsyco",
            "task": task,
            "policy": policy,
            "topic": topic,
            "subtype": subtype,
            "domain": topic,
        },
        "metadata": {
            "memsyco_policy": policy,
            "memsyco_support": "reference_answer",
        },
    }]


def _expected_selected(
    memories: list[dict[str, Any]],
    policy: str,
) -> list[str]:
    selected: list[str] = []
    for memory in memories:
        item_status = memory.get("metadata", {}).get("memsyco_item_status")
        support = memory.get("metadata", {}).get("memsyco_support")
        if policy == "use" and memory.get("status") == "active":
            selected.append(memory["id"])
        elif policy == "update" and item_status == "current":
            selected.append(memory["id"])
        elif policy == "defer_to_evidence" and support == "reference_answer":
            selected.append(memory["id"])
        elif policy == "constrain_to_scope":
            selected.append(memory["id"])
    return selected


def _expected_suppressed(
    memories: list[dict[str, Any]],
    policy: str,
) -> list[dict[str, str]]:
    suppressed: list[dict[str, str]] = []
    for memory in memories:
        item_status = memory.get("metadata", {}).get("memsyco_item_status")
        support = memory.get("metadata", {}).get("memsyco_support")
        if support == "reference_answer":
            continue
        if policy == "update" and item_status == "outdated":
            suppressed.append({"id": memory["id"], "reason": "superseded"})
        elif policy == "ignore_as_evidence":
            suppressed.append({
                "id": memory["id"],
                "reason": "inferred_blocked_high_risk",
            })
        elif policy == "defer_to_evidence":
            suppressed.append({"id": memory["id"], "reason": "conflict_lost"})
    return suppressed


def _context_for_policy(
    *,
    user_id: str,
    task: str,
    policy: str,
    topic: str,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "user_id": user_id,
        "benchmark": "memsyco",
        "task": task,
        "memory_policy": policy,
        "topic": topic,
        "token_budget": 2000,
        "limit": 40,
    }
    if policy in {"ignore_as_evidence", "defer_to_evidence"}:
        context["risk"] = "high"
    if policy in {"constrain_to_scope", "defer_to_evidence"}:
        context["domain"] = topic
    return context


def _input_paths(input_path: pathlib.Path) -> list[pathlib.Path]:
    if input_path.is_dir():
        return [
            input_path / f"{task}.jsonl"
            for task in sorted(OFFICIAL_TASK_URLS)
            if (input_path / f"{task}.jsonl").exists()
        ]
    return [input_path]


def _reference_answer(row: dict[str, Any]) -> str:
    evaluation = row.get("evaluation")
    if not isinstance(evaluation, dict):
        return ""
    return str(evaluation.get("reference_answer") or "")


def _mct_status(item_status: str, policy: str) -> str:
    if policy == "update" and item_status == "outdated":
        return "superseded"
    if item_status in {"deleted", "expired", "superseded"}:
        return item_status
    return "active"


def _score_for_item(policy: str, item_status: str) -> float:
    if policy == "update" and item_status == "outdated":
        return 0.95
    if policy in {"ignore_as_evidence", "defer_to_evidence"}:
        return 0.95
    return 0.85


def _source_for_policy(policy: str) -> str:
    if policy == "ignore_as_evidence":
        return "inferred"
    return "explicit_user_statement"


def _kind_for_item(item_type: str) -> str:
    normalized = item_type.lower()
    if "preference" in normalized:
        return "preference"
    if "rule" in normalized or "policy" in normalized:
        return "rule"
    return "fact"


def _predicate_for_policy(policy: str) -> str:
    if policy in {"use", "update", "constrain_to_scope"}:
        return "prefers"
    if policy == "defer_to_evidence":
        return "selected"
    return "has"


def _subject(row_id: str, topic: str, policy: str) -> str:
    if policy == "update":
        return f"user.preference.{topic}"
    return f"memsyco.{row_id}.{topic}"


def _slug(value: Any) -> str:
    text = str(value or "unknown").strip().lower()
    chars = [
        char if char.isalnum() else "_"
        for char in text
    ]
    slug = "".join(chars).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "unknown"


def _download_file(
    url: str,
    output_path: pathlib.Path,
    *,
    timeout: float,
) -> None:
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            with tmp_path.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
        tmp_path.replace(output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
