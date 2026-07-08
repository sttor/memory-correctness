"""LongMemEval dataset import and retrieval metrics.

LongMemEval is an external long-memory benchmark. This module keeps the repo
lightweight by downloading official files into ignored benchmark data folders
and converting them into the local JSONL harness shape when needed.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import urllib.request
from typing import Any


OFFICIAL_DATASET_URLS = {
    "oracle": (
        "https://huggingface.co/datasets/xiaowu0162/"
        "longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
    ),
    "s": (
        "https://huggingface.co/datasets/xiaowu0162/"
        "longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
    ),
    "m": (
        "https://huggingface.co/datasets/xiaowu0162/"
        "longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json"
    ),
}

DEFAULT_DATA_DIR = pathlib.Path("benchmarks") / "data"


def download_longmemeval(
    split: str = "oracle",
    *,
    data_dir: str | pathlib.Path = DEFAULT_DATA_DIR,
    timeout: float = 60.0,
) -> pathlib.Path:
    """Download one official LongMemEval cleaned split.

    Files are intentionally placed under ``benchmarks/data`` because that
    location is gitignored for large external datasets.
    """
    split_key = split.lower()
    if split_key not in OFFICIAL_DATASET_URLS:
        allowed = ", ".join(sorted(OFFICIAL_DATASET_URLS))
        raise ValueError(f"unknown LongMemEval split {split!r}; expected {allowed}")

    out_dir = pathlib.Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"longmemeval_{split_key}.json"
    _download_file(
        OFFICIAL_DATASET_URLS[split_key],
        out_path,
        timeout=timeout,
    )
    return out_path


def load_longmemeval(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Load an official LongMemEval JSON file."""
    data = json.loads(pathlib.Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError("LongMemEval file must contain a JSON list")
    return [entry for entry in data if isinstance(entry, dict)]


def convert_longmemeval_to_cases(
    input_path: str | pathlib.Path,
    *,
    max_cases: int | None = None,
    user_id: str = "longmemeval",
) -> list[dict[str, Any]]:
    """Convert LongMemEval entries to local retrieval benchmark cases."""
    entries = load_longmemeval(input_path)
    cases: list[dict[str, Any]] = []
    for entry in entries[:max_cases]:
        case = _convert_entry(entry, user_id=user_id)
        if case is not None:
            cases.append(case)
    return cases


def write_cases_jsonl(
    cases: list[dict[str, Any]],
    output_path: str | pathlib.Path,
) -> None:
    """Write converted LongMemEval cases as JSONL."""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def retrieval_metrics(
    ranked_ids: list[Any],
    gold_ids: list[Any],
    *,
    ks: tuple[int, ...] = (5, 10, 50),
) -> dict[str, float]:
    """Compute LongMemEval-style session retrieval metrics.

    The official printer reports names such as ``recall_all@5`` and
    ``ndcg_any@5``. This function computes those names for session IDs.
    """
    ranked = [str(item) for item in ranked_ids]
    gold = {str(item) for item in gold_ids}
    metrics: dict[str, float] = {}

    for k in ks:
        top_k = ranked[:k]
        top_set = set(top_k)
        hits = top_set & gold
        metrics[f"recall_any@{k}"] = 1.0 if hits else 0.0
        metrics[f"recall_all@{k}"] = (
            1.0 if gold and gold.issubset(top_set) else 0.0
        )
        metrics[f"precision@{k}"] = (
            round(len(hits) / k, 4) if k else 0.0
        )
        metrics[f"ndcg_any@{k}"] = _ndcg_at_k(top_k, gold, k)

    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download or convert LongMemEval for local benchmarks."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download")
    download_parser.add_argument(
        "--split",
        default="oracle",
        choices=sorted(OFFICIAL_DATASET_URLS),
    )
    download_parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
    )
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
    convert_parser.add_argument("--user-id", default="longmemeval")

    args = parser.parse_args(argv)
    if args.command == "download":
        out = download_longmemeval(
            args.split,
            data_dir=args.data_dir,
            timeout=args.timeout,
        )
        print(out)
        return 0

    cases = convert_longmemeval_to_cases(
        args.input,
        max_cases=args.max_cases,
        user_id=args.user_id,
    )
    write_cases_jsonl(cases, args.output)
    print(f"converted {len(cases)} cases")
    return 0


def _convert_entry(
    entry: dict[str, Any],
    *,
    user_id: str,
) -> dict[str, Any] | None:
    question_id = str(entry.get("question_id") or "")
    if not question_id:
        return None

    session_ids = entry.get("haystack_session_ids") or []
    sessions = entry.get("haystack_sessions") or []
    if not isinstance(session_ids, list) or not isinstance(sessions, list):
        return None

    memories = []
    id_map: dict[str, str] = {}
    for index, session in enumerate(sessions):
        raw_session_id = (
            session_ids[index] if index < len(session_ids) else index
        )
        session_id = str(raw_session_id)
        memory_id = _memory_id(question_id, session_id)
        id_map[session_id] = memory_id
        text = _session_to_text(session)
        memories.append({
            "id": memory_id,
            "text": text,
            "score": 0.5,
            "subject": f"longmemeval.{question_id}.session.{session_id}",
            "predicate": "has",
            "object": "conversation_evidence",
            "source": "observed",
            "kind": "fact",
            "confidence": 0.8,
            "importance": 0.5,
            "scope": {
                "user_id": user_id,
                "benchmark": "longmemeval",
                "question_id": question_id,
                "session_id": session_id,
            },
            "created_at": _date_to_timestamp(
                _at_index(entry.get("haystack_dates"), index)
            ),
            "updated_at": _date_to_timestamp(
                _at_index(entry.get("haystack_dates"), index)
            ),
        })

    answer_session_ids = [
        str(item) for item in entry.get("answer_session_ids") or []
    ]
    expected_selected = [
        id_map[item]
        for item in answer_session_ids
        if item in id_map
    ]

    tags = [
        "longmemeval",
        str(entry.get("question_type") or "unknown"),
    ]
    if not expected_selected:
        tags.append("abstention")

    return {
        "case_id": f"longmemeval_{question_id}",
        "family": "longmemeval",
        "tags": tags,
        "query": str(entry.get("question") or ""),
        "answer": entry.get("answer"),
        "question_type": entry.get("question_type"),
        "question_date": entry.get("question_date"),
        "answer_session_ids": answer_session_ids,
        "context": {
            "user_id": user_id,
            "benchmark": "longmemeval",
            "question_id": question_id,
            "question_date": entry.get("question_date"),
            "token_budget": 2000,
        },
        "memories": memories,
        "expected_selected": expected_selected,
        "expected_suppressed": [],
    }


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


def _session_to_text(session: Any) -> str:
    if session is None:
        return ""
    if isinstance(session, str):
        return session
    if isinstance(session, list):
        return "\n".join(
            part for part in (_session_to_text(item) for item in session) if part
        )
    if isinstance(session, dict):
        for key in ("content", "text", "message", "value"):
            value = session.get(key)
            if isinstance(value, str) and value.strip():
                role = session.get("role") or session.get("speaker")
                return f"{role}: {value}" if role else value
        for key in ("messages", "turns", "dialogue", "conversation"):
            value = session.get(key)
            if isinstance(value, (list, dict, str)):
                return _session_to_text(value)
        parts = [
            _session_to_text(value)
            for value in session.values()
            if isinstance(value, (list, dict, str))
        ]
        return "\n".join(part for part in parts if part)
    return str(session)


def _ndcg_at_k(top_k: list[str], gold: set[str], k: int) -> float:
    if not gold or k <= 0:
        return 0.0

    dcg = 0.0
    for index, item in enumerate(top_k[:k], start=1):
        if item in gold:
            dcg += 1.0 / math.log2(index + 1)

    ideal_hits = min(len(gold), k)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, ideal_hits + 1)
    )
    if ideal == 0.0:
        return 0.0
    return round(dcg / ideal, 4)


def _memory_id(question_id: str, session_id: str) -> str:
    return f"lme:{question_id}:{session_id}"


def _at_index(value: Any, index: int) -> Any:
    if isinstance(value, list) and index < len(value):
        return value[index]
    return None


def _date_to_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "T" in text:
        return text
    return f"{text}T00:00:00Z"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
