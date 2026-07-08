import json

from memory_correctness.evals.locomo import (
    OFFICIAL_DATASET_URL,
    convert_locomo_to_cases,
    load_locomo,
    write_cases_jsonl,
)


def test_official_locomo_url_is_declared():
    assert "snap-research/LoCoMo" in OFFICIAL_DATASET_URL
    assert OFFICIAL_DATASET_URL.endswith("data/locomo10.json")


def test_convert_locomo_qa_to_harness_case(tmp_path):
    source = tmp_path / "locomo.json"
    source.write_text(json.dumps([
        {
            "sample_id": "conv-26",
            "conversation": {
                "speaker_a": "Caroline",
                "speaker_b": "Melanie",
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [
                    {
                        "speaker": "Caroline",
                        "dia_id": "D1:1",
                        "text": "Good to see you!",
                    },
                    {
                        "speaker": "Melanie",
                        "dia_id": "D1:2",
                        "text": "I painted a lake sunrise last year.",
                    },
                ],
            },
            "qa": [
                {
                    "question": "When did Melanie paint a sunrise?",
                    "answer": 2022,
                    "evidence": ["D1:2"],
                    "category": 2,
                }
            ],
        }
    ]))

    cases = convert_locomo_to_cases(source)

    assert len(cases) == 1
    case = cases[0]
    assert case["case_id"] == "locomo_conv-26_qa1"
    assert case["query"] == "When did Melanie paint a sunrise?"
    assert case["expected_selected"] == ["locomo_conv_26_d1_2"]
    assert case["memories"][1]["id"] == "locomo_conv_26_d1_2"
    assert case["memories"][1]["scope"]["dialogue_id"] == "D1:2"
    assert case["memories"][1]["created_at"] == "2023-05-08T13:56:00+00:00"


def test_write_and_load_converted_locomo_cases(tmp_path):
    output = tmp_path / "cases.jsonl"
    cases = [{
        "case_id": "locomo_q1",
        "query": "q",
        "context": {"user_id": "locomo"},
        "memories": [],
        "expected_selected": [],
        "expected_suppressed": [],
    }]

    write_cases_jsonl(cases, output)

    assert output.read_text().strip()


def test_load_locomo_requires_json_list(tmp_path):
    source = tmp_path / "bad.json"
    source.write_text(json.dumps({"sample_id": "conv-1"}))

    try:
        load_locomo(source)
    except ValueError as exc:
        assert "JSON list" in str(exc)
    else:
        raise AssertionError("expected ValueError")
