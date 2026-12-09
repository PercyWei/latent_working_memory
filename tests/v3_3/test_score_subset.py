"""官方子集评分的并发、原题对应关系及部分失败续评。"""

import json
import sys
from threading import Barrier

import pytest

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval import judge
from latent_working_memory.v3_3.exploration import score_subset
from latent_working_memory.v3_3.exploration.results import RunOutput


@pytest.fixture
def data_dir(tmp_path):
    for stem, date in (("oracle", "2020/01/15"), ("s_cleaned", "2020/02/15")):
        rows = [{
            "question_id": qid, "question_type": "single-session-user",
            "question": f"Question for {qid}", "question_date": date, "answer": f"Answer for {qid}",
            "haystack_dates": ["2020/01/01"],
            "haystack_sessions": [[{"role": "user", "content": "Private history."}]],
        } for qid in ("a", "b_abs", "c", "d")]
        write_json(tmp_path / f"longmemeval_{stem}.json", rows)
    return tmp_path


def test_real_condition_output_with_official_concurrent_prompt_and_cli_resume(
    tmp_path, data_dir, monkeypatch,
):
    ids = ["c", "b_abs"]
    settings = {"benchmark": "longmemeval", "method": "icae", "checkpoint": "weights",
                "model": "Mistral-7B", "source": "s", "distractors": "all"}
    run = RunOutput(tmp_path / "step1/longmemeval/icae/weights/cr4_chronological_s",
                    {**settings, "question_ids": ids})
    for qid in ids:
        run.record("s_dall_full_g0", settings,
                   {"question_id": qid, "hypothesis": f"Prediction for {qid}"})
    run.finish()
    directory = run.directory / "s_dall_full_g0"
    predictions = directory / "predictions.jsonl"
    calls = []
    barrier = Barrier(2, timeout=5)

    def mock_completion(model, messages, **options):
        assert model == judge.JUDGE_MODEL and options == judge.JUDGE_OPTIONS
        content = messages[0]["content"]
        assert "Private history." not in content
        qid = next(q for q in ids if f"Question for {q}\n" in content)
        assert f"Answer for {qid}" in content and f"Model Response: Prediction for {qid}" in content
        assert ("unanswerable question" in content) == (qid == "b_abs")
        calls.append(qid)
        barrier.wait()
        answer = "no" if qid == "b_abs" else "yes"
        return {"choices": [{"finish_reason": "stop", "message": {"content": answer}}]}

    monkeypatch.setattr(judge, "chat_completion", mock_completion)
    summary = score_subset.score_subset(predictions, data_dir, concurrency=2)
    assert sorted(calls) == sorted(ids)
    assert summary["metrics"]["score"] == 0.5
    assert summary["metrics"]["abstention"] == {"score": 0, "samples": 1}
    assert summary["answerable"]["samples"] == summary["answerable"]["score"] == 1
    rows = [json.loads(line) for line in (directory / "details.jsonl").read_text().splitlines()]
    assert [r["question_id"] for r in rows] == ids
    assert all(r["metadata"]["question_date"] == "2020/02/15" for r in rows)
    with pytest.raises(FileExistsError, match="resume"):
        score_subset.score_subset(predictions, data_dir)
    monkeypatch.setattr(sys, "argv", [
        "score_subset", "--predictions", str(predictions), "--benchmark-data", str(data_dir),
        "--concurrency", "2", "--resume",
    ])
    score_subset.main()
    assert len(calls) == 2
    assert json.loads((directory / "judge_summary.json").read_text()) == summary


def test_partial_failure_checks_inputs_and_resumes_pending(tmp_path, data_dir, monkeypatch):
    predictions = tmp_path / "predictions.jsonl"
    details = tmp_path / "details.jsonl"
    rows = [{"question_id": "d", "hypothesis": "first"}, {"question_id": "a", "hypothesis": ""}]
    write_jsonl(predictions, rows)
    calls = []

    def mock_judge(sample, hypothesis):
        calls.append((sample.id, hypothesis))
        if sample.id == "d" and calls.count(("d", "first")) == 1:
            raise RuntimeError("temporary API failure")
        return {"model": judge.JUDGE_MODEL, "label": bool(hypothesis)}

    monkeypatch.setattr(score_subset, "judge_answer", mock_judge)
    with pytest.raises(RuntimeError, match="temporary API failure"):
        score_subset.score_subset(predictions, data_dir, concurrency=2)
    saved = json.loads(details.read_text())
    assert saved["question_id"] == "a"
    assert not (tmp_path / "judge_summary.json").exists()
    write_jsonl(predictions, [{**rows[0], "hypothesis": "new"}, rows[1]])
    with pytest.raises(ValueError, match="inputs differ"):
        score_subset.score_subset(predictions, data_dir, resume=True)
    write_jsonl(predictions, rows)
    write_jsonl(details, [{**saved, "hypothesis": "stale"}])
    with pytest.raises(ValueError, match="saved judge input differs"):
        score_subset.score_subset(predictions, data_dir, resume=True)
    write_jsonl(details, [{**saved, "autoeval_label": {"model": judge.JUDGE_MODEL, "label": "no"}}])
    with pytest.raises(ValueError, match="boolean"):
        score_subset.score_subset(predictions, data_dir, resume=True)
    assert len(calls) == 2
    write_jsonl(details, [saved])
    summary = score_subset.score_subset(predictions, data_dir, concurrency=2, resume=True)
    assert sorted(calls) == [("a", ""), ("d", "first"), ("d", "first")]
    assert summary["metrics"]["score"] == 0.5
    saved_ids = [json.loads(line)["question_id"] for line in details.read_text().splitlines()]
    assert saved_ids == ["d", "a"]


@pytest.mark.parametrize("ids", [[], ["a", "a"], ["unknown"]])
def test_rejects_invalid_subset_before_judging(tmp_path, data_dir, ids):
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, ({"question_id": qid, "hypothesis": ""} for qid in ids))
    with pytest.raises(ValueError, match="known, unique"):
        score_subset.score_subset(predictions, data_dir)
    assert not (tmp_path / "scoring_config.json").exists()
