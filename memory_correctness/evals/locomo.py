"""LoCoMo dataset import for external memory benchmarks.

LoCoMo is an external long-term conversational-memory benchmark. This module
downloads the official lightweight release and converts its QA evidence labels
into the local JSONL harness shape.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import urllib.request
from datetime import datetime, timezone
from typing import Any


OFFICIAL_DATASET_URL = (
    "https://raw.githubusercontent.com/snap-research/"
    "LoCoMo/main/data/locomo10.json"
)

DEFAULT_DATA_DIR = pathlib.Path("benchmarks") / "data"


def download_locomo(
    *,
    data_dir: str | pathlib.Path = DEFAULT_DATA_DIR,
    timeout: float = 60.0,
) -> pathlib.Path:
    """Download the official LoCoMo 10-conversation release."""
    out_dir = pathlib.Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "locomo10.json"
    _download_file(OFFICIAL_DATASET_URL, out_path, timeout=timeout)
    return out_path


def load_locomo(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Load an official LoCoMo JSON file."""
    data = json.loads(pathlib.Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError("LoCoMo file must contain a JSON list")
    return [entry for entry in data if isinstance(entry, dict)]


def convert_locomo_to_cases(
    input_path: str | pathlib.Path,
    *,
    max_cases: int | None = None,
    user_id: str = "locomo",
) -> list[dict[str, Any]]:
    """Convert LoCoMo QA entries to local retrieval benchmark cases."""
    samples = load_locomo(input_path)
    cases: list[dict[str, Any]] = []
    for sample_index, sample in enumerate(samples):
        sample_id = str(sample.get("sample_id") or f"sample_{sample_index + 1}")
        memories, id_map = _conversation_memories(
            sample,
            sample_id=sample_id,
            user_id=user_id,
        )
        for qa_index, qa in enumerate(sample.get("qa") or [], start=1):
            if not isinstance(qa, dict):
                continue
            case = _qa_case(
                qa,
                sample_id=sample_id,
                qa_index=qa_index,
                user_id=user_id,
                memories=memories,
                id_map=id_map,
            )
            cases.append(case)
            if max_cases is not None and len(cases) >= max_cases:
                return cases
    return cases


def write_cases_jsonl(
    cases: list[dict[str, Any]],
    output_path: str | pathlib.Path,
) -> None:
    """Write converted LoCoMo cases as JSONL."""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download or convert LoCoMo for local benchmarks."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download")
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
    convert_parser.add_argument("--user-id", default="locomo")

    args = parser.parse_args(argv)
    if args.command == "download":
        out = download_locomo(data_dir=args.data_dir, timeout=args.timeout)
        print(out)
        return 0

    cases = convert_locomo_to_cases(
        args.input,
        max_cases=args.max_cases,
        user_id=args.user_id,
    )
    write_cases_jsonl(cases, args.output)
    print(f"converted {len(cases)} cases")
    return 0


def _conversation_memories(
    sample: dict[str, Any],
    *,
    sample_id: str,
    user_id: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    conversation = sample.get("conversation") or {}
    if not isinstance(conversation, dict):
        return [], {}

    memories: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}

    for session_num in _session_numbers(conversation):
        session_key = f"session_{session_num}"
        session_date = _parse_locomo_date(
            conversation.get(f"{session_key}_date_time")
        )
        for turn in conversation.get(session_key) or []:
            if not isinstance(turn, dict):
                continue
            dia_id = str(turn.get("dia_id") or "")
            if not dia_id:
                continue
            memory_id = _memory_id(sample_id, dia_id)
            id_map[dia_id] = memory_id
            speaker = str(turn.get("speaker") or "speaker")
            text = str(turn.get("text") or "").strip()
            if not text:
                continue
            memories.append({
                "id": memory_id,
                "text": f"{speaker}: {text}",
                "score": 0.5,
                "subject": f"locomo.{sample_id}.{speaker.lower()}",
                "predicate": "said",
                "object": text,
                "source": "observed",
                "kind": "fact",
                "confidence": 0.8,
                "importance": 0.5,
                "scope": {
                    "user_id": user_id,
                    "benchmark": "locomo",
                    "sample_id": sample_id,
                    "session_id": str(session_num),
                    "dialogue_id": dia_id,
                    "speaker": speaker,
                },
                "created_at": session_date,
                "updated_at": session_date,
                "evidence": [{
                    "type": "observed_behavior",
                    "dialogue_id": dia_id,
                    "session_id": str(session_num),
                }],
            })

    return memories, id_map


def _qa_case(
    qa: dict[str, Any],
    *,
    sample_id: str,
    qa_index: int,
    user_id: str,
    memories: list[dict[str, Any]],
    id_map: dict[str, str],
) -> dict[str, Any]:
    evidence_ids = [str(item) for item in qa.get("evidence") or []]
    expected_selected = [
        id_map[item]
        for item in evidence_ids
        if item in id_map
    ]
    category = str(qa.get("category") or "unknown")
    tags = ["locomo", f"category_{category}"]
    if not expected_selected:
        tags.append("abstention")

    return {
        "case_id": f"locomo_{sample_id}_qa{qa_index}",
        "family": "locomo",
        "tags": tags,
        "query": str(qa.get("question") or ""),
        "answer": qa.get("answer"),
        "category": qa.get("category"),
        "evidence_ids": evidence_ids,
        "context": {
            "user_id": user_id,
            "benchmark": "locomo",
            "sample_id": sample_id,
            "token_budget": 2000,
            "limit": 120,
        },
        "memories": memories,
        "expected_selected": expected_selected,
        "expected_suppressed": [],
    }


def _session_numbers(conversation: dict[str, Any]) -> list[int]:
    numbers: set[int] = set()
    for key in conversation:
        match = re.fullmatch(r"session_(\d+)", key)
        if match:
            numbers.add(int(match.group(1)))
    return sorted(numbers)


def _memory_id(sample_id: str, dialogue_id: str) -> str:
    return f"locomo_{_slug(sample_id)}_{_slug(dialogue_id)}"


def _parse_locomo_date(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = text.upper().replace(" ON ", " on ")
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            dt = datetime.strptime(normalized, fmt)
            return dt.replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            continue
    return None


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
