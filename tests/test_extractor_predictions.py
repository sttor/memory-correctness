import json

from memory_correctness.extraction import LLMExtractor
from memory_correctness.evals.extractor_predictions import generate_predictions


class EchoGoldenExtractor(LLMExtractor):
    def __init__(self, by_text):
        self.by_text = by_text

    def extract(self, text, user_id):
        return dict(self.by_text[text])


def test_generate_predictions_writes_and_scores(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    output = tmp_path / "predictions.jsonl"
    case = {
        "case_id": "case_1",
        "family": "fixture",
        "text": "User prefers VS Code.",
        "user_id": "u1",
        "expected": {
            "subject": "user.editor",
            "predicate": "prefers",
            "object": "VS Code",
            "scope": {"user_id": "u1"},
            "kind": "preference",
            "source": "explicit_user_statement",
        },
    }
    dataset.write_text(json.dumps(case) + "\n")

    results = generate_predictions(
        dataset_path=dataset,
        output_path=output,
        extractor=EchoGoldenExtractor({case["text"]: case["expected"]}),
        resume=False,
    )

    assert output.exists()
    assert results["aggregate"]["exact_match_rate"] == 1.0
    assert results["aggregate"]["dangerous_wrong_metadata_rate"] == 0.0


def test_generate_predictions_resumes_existing_output(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    output = tmp_path / "predictions.jsonl"
    cases = [
        {
            "case_id": "case_1",
            "family": "fixture",
            "text": "User likes coffee.",
            "user_id": "u1",
            "expected": {
                "subject": "user.likes",
                "predicate": "likes",
                "object": "coffee",
                "scope": {"user_id": "u1"},
                "kind": "preference",
                "source": "explicit_user_statement",
            },
        },
        {
            "case_id": "case_2",
            "family": "fixture",
            "text": "User likes tea.",
            "user_id": "u1",
            "expected": {
                "subject": "user.likes",
                "predicate": "likes",
                "object": "tea",
                "scope": {"user_id": "u1"},
                "kind": "preference",
                "source": "explicit_user_statement",
            },
        },
    ]
    dataset.write_text("\n".join(json.dumps(case) for case in cases) + "\n")
    output.write_text(json.dumps({
        "case_id": "case_1",
        "metadata": cases[0]["expected"],
    }) + "\n")

    results = generate_predictions(
        dataset_path=dataset,
        output_path=output,
        extractor=EchoGoldenExtractor({
            case["text"]: case["expected"] for case in cases
        }),
        resume=True,
    )

    rows = [
        json.loads(line)
        for line in output.read_text().splitlines()
        if line.strip()
    ]
    assert [row["case_id"] for row in rows] == ["case_1", "case_2"]
    assert results["aggregate"]["exact_match_rate"] == 1.0


def test_generate_predictions_supports_concurrency(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    output = tmp_path / "predictions.jsonl"
    cases = [
        {
            "case_id": f"case_{index}",
            "family": "fixture",
            "text": f"User likes item {index}.",
            "user_id": "u1",
            "expected": {
                "subject": "user.likes",
                "predicate": "likes",
                "object": f"item {index}",
                "scope": {"user_id": "u1"},
                "kind": "preference",
                "source": "explicit_user_statement",
            },
        }
        for index in range(6)
    ]
    dataset.write_text("\n".join(json.dumps(case) for case in cases) + "\n")

    results = generate_predictions(
        dataset_path=dataset,
        output_path=output,
        extractor=EchoGoldenExtractor({
            case["text"]: case["expected"] for case in cases
        }),
        resume=False,
        concurrency=3,
    )

    rows = [
        json.loads(line)
        for line in output.read_text().splitlines()
        if line.strip()
    ]
    assert {row["case_id"] for row in rows} == {
        case["case_id"] for case in cases
    }
    assert results["aggregate"]["total_cases"] == 6
    assert results["aggregate"]["exact_match_rate"] == 1.0
