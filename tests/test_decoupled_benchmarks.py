"""离线检查分阶段评估的覆盖率、逐题统计、评分续跑与进程间回调。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pytest

from benchmarks.documents import PreparedConversation, PreparedQuestion, skipped_answer
from benchmarks.io import write_json, write_jsonl
from benchmarks.longbench_pro import evaluate as pro
from benchmarks.longbench_pro import score as pro_score
from benchmarks.longbench_pro.data import DATASET_FILE
from benchmarks.longmemeval import evaluate as memory
from benchmarks.longmemeval import judge
from benchmarks.longmemeval.generate import run_generation
from benchmarks.longmemeval.score import score_run
from benchmarks.vendor.longbench_pro import PRIMARY_TASKS


SPLIT = "longmemeval_s_cleaned"


class _Reader:
    """仅模拟生成模型，超窗正文没有解码状态。"""

    def __init__(self, settings):
        self.settings = settings

    def prepare_contexts(self, documents):
        return [
            PreparedConversation(
                None if "outside" in text else text,
                [PreparedQuestion(q, None) for q in questions],
                {"context_chars": len(text)},
            )
            for text, questions in documents
        ]

    def answer_batch(self, states, questions, complete):
        for state, q in zip(states, questions, strict=True):
            if state is None:
                complete(q, skipped_answer("window", prompt_tokens=77))
            else:
                complete(q, {
                    "prediction": "Oslo", "stop_reason": "eos", "generated_tokens": 1,
                    "question_id": "collision", "context": "collision", "score": -1,
                    "reference": "collision", "autoeval_label": "collision",
                })


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _summarize(rows, contexts):
    assert all(r["context"] == contexts[r["document_id"]] for r in rows)
    return {"documents": len(contexts), "ids": [r["question_id"] for r in rows]}


def _memory_row(qid, text):
    return {
        "question_id": qid, "question_type": "single-session-user", "question": "City?",
        "answer": "Oslo", "question_date": "2025/03/01", "haystack_dates": ["2025/02/01"],
        "haystack_sessions": [[{"role": "user", "content": text}]],
    }


@pytest.fixture
def worker_env(monkeypatch):
    tests = str(Path(__file__).resolve().parent)
    monkeypatch.setenv("PYTHONPATH", tests + os.pathsep + os.getenv("PYTHONPATH", ""))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")


def test_longmemeval_generation_judge_and_resume(tmp_path, monkeypatch):
    rows = [_memory_row("a", "Oslo"), _memory_row("b_abs", "outside"), _memory_row("c", "Oslo")]
    write_json(tmp_path / f"{SPLIT}.json", rows)
    params = (SPLIT, tmp_path, tmp_path, "run", "test", {"max_new_tokens": 10}, _Reader)
    path = run_generation(*params)
    directory = path.parent
    assert _read(path) == [
        {"question_id": "a", "hypothesis": "Oslo"},
        {"question_id": "b_abs", "hypothesis": ""},
        {"question_id": "c", "hypothesis": "Oslo"},
    ]
    calls = []

    def complete(model, messages, **kwargs):
        calls.append(messages)
        if len(calls) == 2:
            raise RuntimeError("interrupted judge")
        return {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(judge, "chat_completion", complete)
    with pytest.raises(RuntimeError, match="interrupted judge"):
        score_run(directory, concurrency=1)
    assert run_generation(*params, resume=True, devices=[]) == path
    partial = directory / "details.jsonl"
    a, skipped = _read(partial)
    write_jsonl(partial, [a, {**skipped, "skip_reason": "changed"}])
    with pytest.raises(ValueError, match="saved judgment differs"):
        score_run(directory, resume=True)
    write_jsonl(partial, [a, skipped])
    summary = score_run(directory, resume=True, summarize_method=_summarize)
    assert len(calls) == 3
    assert summary["method_metrics"] == {"documents": 2, "ids": ["a", "b_abs", "c"]}
    metrics = summary["metrics"]
    assert metrics["samples"] == 3
    assert metrics["answered_samples"] == 2 and metrics["skipped_samples"] == 1
    assert metrics["coverage"] == 2 / 3 and metrics["score"] == 1
    assert metrics["abstention"]["samples"] == 1 and metrics["abstention"]["score"] is None
    assert metrics["groups"][0]["score"] == 1
    a, skipped, c = _read(directory / "details.jsonl")
    assert a["autoeval_label"]["label"] is True and c["reference"] == "Oslo"
    assert a["stop_reason"] == "eos" and c["generated_tokens"] == 1
    assert skipped["hypothesis"] is skipped["autoeval_label"] is None
    assert skipped["skip_reason"] == "window" and skipped["prompt_tokens"] == 77
    assert score_run(directory, resume=True) == summary and len(calls) == 3
    stats_path = directory / "generation_stats.jsonl"
    stats = _read(stats_path)
    write_jsonl(stats_path, [{**stats[0], "generated_tokens": 2}, *stats[1:]])
    with pytest.raises(ValueError, match="differ"):
        score_run(directory, resume=True)
    write_jsonl(stats_path, reversed(stats))
    with pytest.raises(ValueError, match="order"):
        run_generation(*params, resume=True)
    stats_path.unlink()
    with pytest.raises(FileNotFoundError):
        score_run(directory, resume=True)


def test_all_skipped_longmemeval_cli_needs_no_credentials(tmp_path, worker_env):
    write_json(tmp_path / f"{SPLIT}.json", [_memory_row("a", "outside")])
    parser = argparse.ArgumentParser()
    memory.add_evaluation_arguments(parser, tmp_path)
    args = parser.parse_args([
        "--benchmark-data", str(tmp_path), "--output-id", "skip", "--judge-provider", "unused",
    ])
    path = memory.run_evaluation(args, "test", {}, _Reader, "test", summarize_method=_summarize)
    summary = json.loads((path.parent / "summary.json").read_text())
    assert summary["metrics"]["score"] is None and summary["metrics"]["coverage"] == 0
    assert summary["method_metrics"] == {"documents": 1, "ids": ["a"]}


def test_longbench_pro_hook_official_files_and_skipped_summary(tmp_path, worker_env):
    row = {
        "id": "a", "context": "Oslo", "language": "English", "token_length": "8k",
        "primary_task": PRIMARY_TASKS[2], "secondary_task": "T3.2 Single-Hop Fact QA",
        "contextual_requirement": "Partial", "difficulty": "Easy", "answer": ["Oslo"],
        "question_nonthinking": "City?", "question_thinking": "Which city?",
    }
    write_json(tmp_path / DATASET_FILE, [row, {**row, "id": "b", "context": "outside"}])
    parser = argparse.ArgumentParser()
    pro.add_evaluation_arguments(parser, tmp_path)
    args = parser.parse_args(["--benchmark-data", str(tmp_path), "--output-id", "run"])
    summary = pro.run_evaluation(args, "test", {}, _Reader, "test", summarize_method=_summarize)
    directory = tmp_path / "eval/run/longbench_pro"
    assert summary == json.loads((directory / "summary.json").read_text())
    assert summary["method_metrics"] == {"documents": 2, "ids": ["a", "b"]}
    assert _read(directory / "predictions.jsonl") == [
        {"question_id": "a", "prediction": "Oslo"}, {"question_id": "b", "prediction": ""},
    ]
    stats = directory / "generation_stats.jsonl"
    assert summary["scoring_config"]["generation_stats_sha256"] == hashlib.sha256(
        stats.read_bytes()
    ).hexdigest()
    metrics = summary["metrics"]
    assert metrics["coverage"] == 0.5 and metrics["score"] == metrics["pass_at_1"] == 1
    assert metrics["missing_predictions"] == 1 and metrics["failed_samples"] == 0
    assert metrics["groups"][1]["score"] == 1 and metrics["groups"][1]["samples"] == 2
    details = directory / "details.jsonl"
    a, skipped = _read(details)
    assert a["score"] == 1 and a["stop_reason"] == "eos"
    assert skipped["score"] is skipped["prediction"] is skipped["passed"] is None
    assert skipped["status"] == "skipped" and skipped["skip_reason"] == "window"
    write_jsonl(details, [a, {**skipped, "score": 1}])
    with pytest.raises(ValueError, match="details differ"):
        pro_score.score_run(directory, resume=True)

    write_json(tmp_path / DATASET_FILE, [{
        **row, "context": "outside", "primary_task": PRIMARY_TASKS[3],
        "secondary_task": "T4.2 Query-Focused Summary",
    }])
    args.output_id, args.skip_scoring = "skip", True
    pro.run_evaluation(args, "test", {}, _Reader, "test")
    directory = tmp_path / "eval/skip/longbench_pro"
    summary = pro_score.score_run(directory, embedding_model_path=tmp_path / "missing")
    assert summary["scoring_config"]["needs_embedding"] is False
    assert summary["metrics"]["score"] is summary["metrics"]["pass_at_1"] is None
    assert summary["metrics"]["coverage"] == 0
    args.skip_scoring, args.resume = False, True
    args.embedding_model_path = tmp_path / "missing"
    assert pro.run_evaluation(args, "test", {}, _Reader, "test") == summary
