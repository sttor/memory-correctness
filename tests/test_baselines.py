import json

from memory_correctness.evals.baselines import (
    aggregate_by_tag,
    run_baseline_comparison,
    run_raw_provider_baseline,
    run_raw_provider_case,
    run_store_mct_case,
    run_store_retrieval_case,
    seed_case_memories,
)
from memory_correctness.stores.base import MemoryStore


class FakeProviderStore(MemoryStore):
    name = "fake_provider"

    def __init__(self):
        self.memories = {}

    def search(self, user_id, query, limit=80, filters=None):
        results = list(self.memories.values())
        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:limit]

    def add(self, user_id, text, metadata=None):
        metadata = dict(metadata or {})
        provider_id = f"provider_{metadata['eval_id']}"
        self.memories[provider_id] = {
            "id": provider_id,
            "text": text,
            "score": metadata.get("eval_score", 0.5),
            "metadata": metadata,
        }
        return {"id": provider_id}

    def update(self, memory_id, metadata):
        self.memories[memory_id].setdefault("metadata", {}).update(metadata)
        return {"id": memory_id}

    def delete(self, memory_id):
        return {"deleted": self.memories.pop(memory_id, None) is not None}


def test_raw_provider_case_selects_by_score_without_suppression():
    result = run_raw_provider_case({
        "case_id": "raw_conflict",
        "query": "What editor?",
        "context": {"user_id": "u1"},
        "memories": [
            {"id": "correct", "text": "User prefers VS Code.", "score": 0.7},
            {"id": "wrong", "text": "User prefers Vim.", "score": 0.9},
        ],
        "expected_selected": ["correct"],
        "expected_suppressed": [{"id": "wrong", "reason": "conflict_lost"}],
    })

    assert result["predicted_selected"] == ["wrong", "correct"]
    assert result["metrics"]["precision"] == 0.5
    assert result["metrics"]["wrong_usage_rate"] == 1.0
    assert not result["passed"]


def test_raw_provider_baseline_is_worse_than_mct_on_adversarial_dataset():
    comparison = run_baseline_comparison(
        "memory_correctness/evals/datasets/adversarial.jsonl"
    )

    raw = comparison["baselines"]["raw_provider"]["aggregate"]
    mct = comparison["baselines"]["mct"]["aggregate"]

    assert raw["wrong_usage_rate"] > mct["wrong_usage_rate"]
    assert raw["pass_rate"] < mct["pass_rate"]
    assert mct["pass_rate"] == 1.0


def test_raw_provider_baseline_loads_jsonl(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps({
            "case_id": "simple",
            "family": "fixture",
            "tags": ["scope_leakage"],
            "query": "Which editor?",
            "context": {"user_id": "u1"},
            "memories": [
                {"id": "a", "text": "VS Code", "score": 0.9},
            ],
            "expected_selected": ["a"],
            "expected_suppressed": [],
        })
        + "\n"
    )

    result = run_raw_provider_baseline(dataset)

    assert result["aggregate"]["total_cases"] == 1
    assert result["by_family"]["fixture"]["pass_rate"] == 1.0
    assert result["by_tag"]["scope_leakage"]["pass_rate"] == 1.0


def test_seed_case_memories_maps_provider_ids_to_eval_ids():
    store = FakeProviderStore()
    id_map = seed_case_memories(
        store,
        {
            "context": {"user_id": "u1"},
            "memories": [
                {
                    "id": "m1",
                    "text": "User prefers short answers.",
                    "score": 0.9,
                }
            ],
        },
    )

    assert id_map == {"provider_m1": "m1"}
    assert store.memories["provider_m1"]["metadata"]["eval_id"] == "m1"


def test_store_retrieval_case_maps_provider_ids_back_to_eval_ids():
    store = FakeProviderStore()
    result = run_store_retrieval_case(
        store,
        {
            "case_id": "provider_raw",
            "query": "editor",
            "context": {"user_id": "u1"},
            "memories": [
                {
                    "id": "right",
                    "text": "User prefers VS Code.",
                    "score": 0.7,
                },
                {
                    "id": "wrong",
                    "text": "User prefers Vim.",
                    "score": 0.9,
                },
            ],
            "expected_selected": ["right"],
            "expected_suppressed": [
                {"id": "wrong", "reason": "conflict_lost"},
            ],
        },
    )

    assert result["predicted_selected"] == ["wrong", "right"]
    assert result["metrics"]["wrong_usage_rate"] == 1.0


def test_store_mct_case_maps_selected_and_suppressed_to_eval_ids():
    store = FakeProviderStore()
    result = run_store_mct_case(
        store,
        {
            "case_id": "provider_mct",
            "query": "What editor?",
            "context": {"user_id": "u1"},
            "memories": [
                {
                    "id": "old",
                    "text": "User prefers Vim.",
                    "score": 0.95,
                    "subject": "user.editor",
                    "predicate": "prefers",
                    "object": "vim",
                    "source": "explicit_user_statement",
                    "kind": "preference",
                    "confidence": 0.8,
                    "scope": {"user_id": "u1"},
                },
                {
                    "id": "new",
                    "text": "User now prefers VS Code.",
                    "score": 0.7,
                    "subject": "user.editor",
                    "predicate": "prefers",
                    "object": "vscode",
                    "source": "explicit_user_correction",
                    "kind": "correction",
                    "confidence": 0.95,
                    "scope": {"user_id": "u1"},
                },
            ],
            "expected_selected": ["new"],
            "expected_suppressed": [
                {"id": "old", "reason": "conflict_lost"},
            ],
        },
    )

    assert result["predicted_selected"] == ["new"]
    assert result["suppressed_reasons"] == [
        {"id": "old", "reason": "conflict_lost"},
    ]
    assert result["passed"]


def test_aggregate_by_tag_counts_cases_for_each_tag():
    grouped = aggregate_by_tag([
        {
            "tags": ["a", "b"],
            "metrics": {
                "precision": 1.0,
                "recall": 1.0,
                "wrong_usage_rate": 0.0,
                "scope_leakage_rate": 0.0,
                "stale_leakage_rate": 0.0,
                "conflict_winner_accuracy": None,
                "suppression_reason_accuracy": None,
                "counts": {},
            },
        }
    ])

    assert grouped["a"]["total_cases"] == 1
    assert grouped["b"]["total_cases"] == 1
