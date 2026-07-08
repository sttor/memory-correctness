import json

from memory_correctness.evals.longmemeval import (
    OFFICIAL_DATASET_URLS,
    convert_longmemeval_to_cases,
    load_longmemeval,
    retrieval_metrics,
    write_cases_jsonl,
)


def test_official_longmemeval_urls_are_declared():
    assert set(OFFICIAL_DATASET_URLS) == {"oracle", "s", "m"}
    assert "longmemeval_oracle.json" in OFFICIAL_DATASET_URLS["oracle"]


def test_convert_longmemeval_entry_to_harness_case(tmp_path):
    source = tmp_path / "lme.json"
    source.write_text(json.dumps([
        {
            "question_id": "q1",
            "question_type": "knowledge_update",
            "question": "Which city does Alex live in now?",
            "answer": "Paris",
            "question_date": "2024-06-01",
            "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2024-01-01", "2024-05-01"],
            "haystack_sessions": [
                [{"role": "user", "content": "I live in Berlin."}],
                [{"role": "user", "content": "I moved to Paris."}],
            ],
            "answer_session_ids": ["s2"],
        }
    ]))

    cases = convert_longmemeval_to_cases(source)

    assert len(cases) == 1
    case = cases[0]
    assert case["case_id"] == "longmemeval_q1"
    assert case["query"] == "Which city does Alex live in now?"
    assert case["expected_selected"] == ["lme:q1:s2"]
    assert case["memories"][1]["id"] == "lme:q1:s2"
    assert "user: I moved to Paris." in case["memories"][1]["text"]
    assert case["memories"][1]["scope"]["benchmark"] == "longmemeval"


def test_write_and_load_converted_cases(tmp_path):
    output = tmp_path / "cases.jsonl"
    cases = [{
        "case_id": "longmemeval_q1",
        "query": "q",
        "context": {"user_id": "longmemeval"},
        "memories": [],
        "expected_selected": [],
        "expected_suppressed": [],
    }]

    write_cases_jsonl(cases, output)

    assert output.read_text().strip()


def test_load_longmemeval_requires_json_list(tmp_path):
    source = tmp_path / "bad.json"
    source.write_text(json.dumps({"question_id": "q1"}))

    try:
        load_longmemeval(source)
    except ValueError as exc:
        assert "JSON list" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_retrieval_metrics_match_answer_sessions():
    metrics = retrieval_metrics(
        ["s3", "s2", "s1"],
        ["s1", "s2"],
        ks=(1, 2, 3),
    )

    assert metrics["recall_any@1"] == 0.0
    assert metrics["recall_any@2"] == 1.0
    assert metrics["recall_all@2"] == 0.0
    assert metrics["recall_all@3"] == 1.0
    assert metrics["ndcg_any@3"] > metrics["ndcg_any@2"]
