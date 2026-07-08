import json

from memory_correctness.evals.harness import load_cases, run_case, run_harness


def test_load_cases_assigns_default_case_ids(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps({
            "query": "test",
            "context": {"user_id": "u1"},
            "memories": [],
            "expected_selected": [],
            "expected_suppressed": [],
        })
        + "\n"
    )

    cases = load_cases(dataset)

    assert cases[0]["case_id"] == "cases_1"


def test_run_case_reports_selected_and_suppressed_reasons():
    result = run_case({
        "case_id": "wrong_user_case",
        "query": "What editor?",
        "context": {"user_id": "u1"},
        "memories": [
            {
                "id": "right",
                "text": "User u1 prefers VS Code.",
                "subject": "user.editor",
                "predicate": "prefers",
                "object": "vscode",
                "source": "explicit_user_statement",
                "kind": "preference",
                "confidence": 0.9,
                "scope": {"user_id": "u1"},
            },
            {
                "id": "wrong",
                "text": "User u2 prefers Neovim.",
                "subject": "user.editor",
                "predicate": "prefers",
                "object": "neovim",
                "source": "explicit_user_statement",
                "kind": "preference",
                "confidence": 0.9,
                "scope": {"user_id": "u2"},
            },
        ],
        "expected_selected": ["right"],
        "expected_suppressed": [
            {"id": "wrong", "reason": "wrong_user"},
        ],
    })

    assert result["passed"]
    assert result["predicted_selected"] == ["right"]
    assert result["suppressed_reasons"] == [
        {"id": "wrong", "reason": "wrong_user"},
    ]


def test_bundled_adversarial_dataset_passes():
    results = run_harness()

    assert results["aggregate"]["total_cases"] == 9
    assert results["aggregate"]["wrong_usage_rate"] == 0.0
    assert results["aggregate"]["scope_leakage_rate"] == 0.0
    assert results["aggregate"]["stale_leakage_rate"] == 0.0
    assert results["aggregate"]["conflict_winner_accuracy"] == 1.0
    assert results["aggregate"]["suppression_reason_accuracy"] == 1.0
    assert results["aggregate"]["pass_rate"] == 1.0
