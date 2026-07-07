"""basic_usage.py — Complete example using DictStore and SQLiteSidecar.

No external dependencies needed. Run this to see the full pipeline in action.

    python examples/basic_usage.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory_correctness import MemoryCorrectnessCompiler
from memory_correctness.models import CompilerConfig
from memory_correctness.sidecar.sqlite import SQLiteSidecar
from memory_correctness.stores.dict_store import DictStore


def main():
    # 1. Create a memory store with some pre-loaded memories
    memories = [
        {
            "id": "mem_1",
            "text": "User prefers detailed explanations with examples.",
            "score": 0.91,
            "metadata": {
                "subject": "user.answer_style",
                "predicate": "prefers",
                "object": "detailed_with_examples",
                "source": "explicit_user_statement",
                "kind": "preference",
                "confidence": 0.8,
                "importance": 0.6,
                "scope": {"user_id": "u1", "project_id": "agentgenome"},
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-15T00:00:00Z",
            },
        },
        {
            "id": "mem_2",
            "text": "User now prefers short direct technical explanations.",
            "score": 0.86,
            "metadata": {
                "subject": "user.answer_style",
                "predicate": "prefers",
                "object": "short_direct_technical",
                "source": "explicit_user_correction",
                "kind": "correction",
                "confidence": 0.95,
                "importance": 0.8,
                "scope": {
                    "user_id": "u1",
                    "project_id": "agentgenome",
                    "domain": "technical_design",
                },
                "created_at": "2026-07-01T00:00:00Z",
                "updated_at": "2026-07-01T00:00:00Z",
            },
        },
        {
            "id": "mem_3",
            "text": "User likes UPSC explanations in Hindi-English.",
            "score": 0.75,
            "metadata": {
                "subject": "user.explanation_style",
                "predicate": "prefers",
                "object": "hinglish_upsc",
                "source": "observed",
                "kind": "preference",
                "confidence": 0.5,
                "importance": 0.3,
                "scope": {"user_id": "u1", "domain": "upsc"},
                "created_at": "2025-06-01T00:00:00Z",
                "updated_at": "2025-06-01T00:00:00Z",
            },
        },
        {
            "id": "mem_4",
            "text": "NEVER include API keys in generated code.",
            "score": 0.70,
            "metadata": {
                "subject": "security.secrets",
                "predicate": "is",
                "object": "forbidden_in_code",
                "source": "explicit_user_statement",
                "kind": "critical",
                "confidence": 1.0,
                "importance": 1.0,
                "scope": {"user_id": "u1"},
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-01T00:00:00Z",
            },
        },
    ]

    store = DictStore(memories=memories)
    sidecar = SQLiteSidecar(":memory:")

    # 2. Create the compiler
    config = CompilerConfig(
        score_threshold=0.35,
        default_token_budget=700,
    )
    compiler = MemoryCorrectnessCompiler(
        store=store, sidecar=sidecar, config=config
    )

    # 3. Compile memory context
    result = compiler.compile(
        user_id="u1",
        message="Explain the implementation in pseudocode.",
        context={
            "project_id": "agentgenome",
            "domain": "technical_design",
            "risk": "normal",
            "token_budget": 700,
        },
    )

    # 4. Print results
    print("=" * 60)
    print("MEMORY CONTEXT (sent to LLM)")
    print("=" * 60)
    print(result.memory_context)
    print()

    print("=" * 60)
    print("SELECTED MEMORIES")
    print("=" * 60)
    for mem in result.selected:
        print(f"  [{mem.id}] {mem.text}")
        print(f"    kind={mem.kind} source={mem.source} confidence={mem.confidence}")
    print()

    print("=" * 60)
    print("SUPPRESSED MEMORIES")
    print("=" * 60)
    for s in result.suppressed:
        print(f"  [{s.get('memory_id')}] reason={s.get('reason')}")
        if s.get("winner"):
            print(f"    winner={s['winner']}")
        if s.get("score") is not None:
            print(f"    score={s['score']}")
    print()

    print("=" * 60)
    print("DEBUG STATS")
    print("=" * 60)
    stats = result.debug.get("stats", {})
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print()

    # 5. Demonstrate feedback
    print("=" * 60)
    print("FEEDBACK: Marking selected as successful")
    print("=" * 60)
    compiler.mark_success(result.selected_memory_ids)
    print("  Done.")
    print()


if __name__ == "__main__":
    main()
