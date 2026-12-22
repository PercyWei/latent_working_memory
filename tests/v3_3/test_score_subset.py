"""子集的官方评分、语义拒答判定和部分失败续评。"""

import json
import sys
from threading import Barrier

import pytest

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval import judge
from benchmarks.vendor.longmemeval import get_anscheck_prompt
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
        } for qid in ("a", "b_abs", "c", "d", "e", "f", "g", "h")]
        write_json(tmp_path / f"longmemeval_{stem}.json", rows)
    return tmp_path


def test_real_condition_output_with_official_concurrent_prompt_and_cli_resume(
    tmp_path, data_dir, monkeypatch,
):
    ids = ["c", "b_abs"]
    settings = {"benchmark": "longmemeval", "method": "icae", "checkpoint": "weights",
                "pool": "weights", "pool_kind": "independent",
                "model": "Mistral-7B", "source": "s", "distractors": "all"}
    run = RunOutput(tmp_path / "step1/longmemeval/independent/icae/weights/cr4_chronological_s",
                    {**settings, "question_ids": ids})
    for qid in ids:
        run.record("s_dall_full_g0", settings,
                   {"question_id": qid, "hypothesis": f"Prediction for {qid}"})
    run.finish()
    directory = run.directory / "s_dall_full_g0"
    predictions = directory / "predictions.jsonl"
    calls = []
    barrier = Barrier(2, timeout=5)

    def mock_completion(model, messages, provider=None, **options):
        assert provider is None
        assert model == judge.JUDGE_MODEL and options == judge.JUDGE_OPTIONS
        content = messages[0]["content"]
        assert "Private history." not in content
        qid = next(q for q in ids if f"Question for {q}\n" in content)
        assert messages == [{"role": "user", "content": get_anscheck_prompt(
            "single-session-user", f"Question for {qid}", f"Answer for {qid}",
            f"Prediction for {qid}", abstention=qid == "b_abs",
        )}]
        calls.append(qid)
        barrier.wait()
        answer = "no" if qid == "b_abs" else "yes"
        return {"choices": [{"finish_reason": "stop", "message": {"content": answer}}]}

    monkeypatch.setattr(judge, "chat_completion", mock_completion)
    monkeypatch.setattr(score_subset, "chat_completion", lambda *args, **kwargs: pytest.fail("extra judge call"))
    summary = score_subset.score_subset(predictions, data_dir, concurrency=2)
    assert sorted(calls) == sorted(ids)
    assert summary["metrics"]["score"] == 0.5
    assert summary["metrics"]["abstention"] == {"score": 0, "samples": 1}
    assert summary["answerable"]["samples"] == summary["answerable"]["score"] == 1
    assert summary["refusal"] == {
        "overall": {"samples": 2, "rate": 0},
        "answerable": {"samples": 1, "rate": 0},
        "abstention": {"samples": 1, "rate": 0},
    }
    rows = [json.loads(line) for line in (directory / "details.jsonl").read_text().splitlines()]
    assert [r["question_id"] for r in rows] == ids
    assert all(r["metadata"]["question_date"] == "2020/02/15" for r in rows)
    assert [r["autoeval_label"] for r in rows] == [
        {"model": judge.JUDGE_MODEL, "label": True}, {"model": judge.JUDGE_MODEL, "label": False},
    ]
    assert [r["refusal_label"] for r in rows] == [
        {"model": "rule", "label": False, "source": "correct_answer"},
        {"model": judge.JUDGE_MODEL, "label": False, "source": "official_abstention_judge"},
    ]
    with pytest.raises(FileExistsError, match="resume"):
        score_subset.score_subset(predictions, data_dir)
    monkeypatch.setattr(sys, "argv", [
        "score_subset", "--predictions", str(predictions), "--benchmark-data", str(data_dir),
        "--concurrency", "2", "--resume",
    ])
    score_subset.main()
    assert len(calls) == 2
    assert json.loads((directory / "judge_summary.json").read_text()) == summary


def test_refusal_short_circuits_and_scores_only_residual_wrong_answers(tmp_path, data_dir, monkeypatch):
    cases = {
        "a": ("  ", False, "generation_failure", False),
        "b_abs": ("The records do not say.", True, "official_abstention_judge", True),
        "c": ("No information available.", True, "correct_answer", False),
        "d": ("No information available.", False, "generation_failure", False),
        "e": ("I cannot answer.", False, "generation_failure", False),
        "f": (" NO information available. ", False, "template_refusal", True),
        "g": ("The records do not specify the date.", False, "refusal_judge", True),
        "h": ("The event took place on Tuesday.", False, "refusal_judge", False),
    }
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, ({"question_id": qid, "hypothesis": case[0]} for qid, case in cases.items()))
    write_jsonl(tmp_path / "records.jsonl", [
        {"question_id": "e", "budget_repetition": True},
        {"question_id": "d", "first_eos": True},
        {"question_id": "b_abs", "first_eos": True},
    ])
    official_calls, refusal_calls = [], []

    def mock_judge(sample, hypothesis):
        official_calls.append(sample.id)
        assert hypothesis == cases[sample.id][0]
        return {"model": judge.JUDGE_MODEL, "label": cases[sample.id][1]}

    def mock_completion(model, messages, **options):
        assert model == judge.JUDGE_MODEL and options == judge.JUDGE_OPTIONS
        prompt = messages[0]["content"]
        assert "Return only yes or no." in prompt
        qid = next(qid for qid in ("g", "h") if f"Question for {qid}\n" in prompt)
        assert f"Model Response: {cases[qid][0]}" in prompt
        refusal_calls.append(qid)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "YES" if qid == "g" else "no"}}]}

    monkeypatch.setattr(score_subset, "judge_answer", mock_judge)
    monkeypatch.setattr(score_subset, "chat_completion", mock_completion)
    summary = score_subset.score_subset(predictions, data_dir, concurrency=1)
    assert official_calls == list(cases)
    assert refusal_calls == ["g", "h"]
    assert json.loads((tmp_path / "scoring_config.json").read_text())["refusal_prompt_version"] == "v1"
    assert json.loads((tmp_path / "judge_summary.json").read_text())["refusal"] == summary["refusal"] == {
        "overall": {"samples": 8, "rate": 3 / 8},
        "answerable": {"samples": 7, "rate": 2 / 7},
        "abstention": {"samples": 1, "rate": 1},
    }
    rows = [json.loads(line) for line in (tmp_path / "details.jsonl").read_text().splitlines()]
    for row in rows:
        _, official, source, refusal = cases[row["question_id"]]
        assert row["autoeval_label"] == {"model": judge.JUDGE_MODEL, "label": official}
        model = judge.JUDGE_MODEL if source in ("official_abstention_judge", "refusal_judge") else "rule"
        assert row["refusal_label"] == {"model": model, "label": refusal, "source": source}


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
    write_jsonl(details, [{**saved, "refusal_label": {"model": "rule", "label": 0}}])
    with pytest.raises(ValueError, match="boolean refusal judgment"):
        score_subset.score_subset(predictions, data_dir, resume=True)
    assert len(calls) == 2
    write_jsonl(details, [saved])
    summary = score_subset.score_subset(predictions, data_dir, concurrency=2, resume=True)
    assert sorted(calls) == [("a", ""), ("d", "first"), ("d", "first")]
    assert summary["metrics"]["score"] == 0.5
    assert summary["refusal"]["abstention"] == {"samples": 0, "rate": None}
    saved_ids = [json.loads(line)["question_id"] for line in details.read_text().splitlines()]
    assert saved_ids == ["d", "a"]


@pytest.mark.parametrize("ids", [[], ["a", "a"], ["unknown"]])
def test_rejects_invalid_subset_before_judging(tmp_path, data_dir, ids):
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, ({"question_id": qid, "hypothesis": ""} for qid in ids))
    with pytest.raises(ValueError, match="known, unique"):
        score_subset.score_subset(predictions, data_dir)
    assert not (tmp_path / "scoring_config.json").exists()
