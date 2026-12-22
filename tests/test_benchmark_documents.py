"""离线运行实际 worker，核对共享的跳过、方法统计和分组评分约定。"""

import argparse
import json
import os
from pathlib import Path

import pytest

from benchmarks.babilong import evaluate as babilong
from benchmarks.documents import (
    PreparedConversation, PreparedQuestion, skipped_answer, validate_answer,
)
from benchmarks.io import write_json, write_jsonl
from benchmarks.locomo import evaluate as locomo
from benchmarks.longbench_qa import evaluate as longbench
from benchmarks.musique import evaluate as musique
from benchmarks.musique.data import EXTENDED_FILE
from benchmarks.qasper import evaluate as qasper
from benchmarks.qasper.data import SPLIT_FILES


class _Adapter:
    """仅替代模型，第二篇正文超窗。"""

    def __init__(self, settings):
        self.settings = settings

    def prepare_contexts(self, documents):
        return [
            PreparedConversation(
                None if "outside" in text else text,
                [PreparedQuestion(q, q.prompt.removeprefix(text)) for q in questions],
                {"context_tokens": len(text.split())},
            )
            for text, questions in documents
        ]

    def answer_batch(self, states, questions, complete):
        for text, q in zip(states, questions, strict=True):
            if text is None:
                complete(q, skipped_answer("window", prompt_tokens=77, model_window=60))
                continue
            if "input_variant" in self.settings:
                assert q.sample.prompt == "garden\n\nQuestion: Where?"
                assert q.sample.max_new_tokens == 32
            complete(q, {
                "prediction": " garden \n", "stop_reason": "max_new_tokens",
                "input_truncated": True, "retained_tokens": 3, "generation_seconds": 0.2,
                "id": "collision", "question_id": "collision", "score": -1,
                "context": {"context_tokens": -1}, "predicted_answer": "collision",
            })


def _fixtures(tmp_path, evaluator):
    if evaluator is locomo:
        write_json(tmp_path / "locomo10.json", [
            {"sample_id": text, "conversation": {
                "speaker_a": "A", "speaker_b": "B", "session_1_date_time": "1 Jan",
                "session_1": [{"speaker": "A", "text": text}],
            }, "qa": [{"category": 4, "question": "Where?", "answer": "garden"}]}
            for text in ("garden", "outside")
        ])
        return "locomo", []
    if evaluator is qasper:
        positive = {"answer": {"unanswerable": False, "extractive_spans": ["garden"]}}
        negative = {"answer": {"unanswerable": True}}
        write_json(tmp_path / SPLIT_FILES["test"], {
            text: {"full_text": [{"section_name": None, "paragraphs": [text]}], "qas": [
                {"question_id": text, "question": "Where?", "answers": refs},
            ]} for text, refs in [("garden", [negative, positive]), ("outside", [negative])]
        })
        return "qasper/test", []
    if evaluator is musique:
        write_jsonl(tmp_path / EXTENDED_FILE, [
            {"id": f"{i}hop_a", "source": "musique-dev-ext", "split": "dev", "context": text,
             "question": "Where?", "answer": "garden", "answer_aliases": []}
            for i, text in enumerate(("garden", "outside"), 2)
        ])
        return "musique/dev/ext", ["--input-variant", "ext"]
    if evaluator is longbench:
        write_jsonl(tmp_path / "qasper.jsonl", [
            {"_id": text, "context": text, "length": 10, "input": "Where?", "answers": ["garden"]}
            for text in ("garden", "outside")
        ])
        return "longbench_qa", ["--subsets", "qasper"]
    (tmp_path / "qa1").mkdir()
    write_json(tmp_path / "qa1/0k.json", [
        {"input": text, "question": "Where is Mary?", "target": "garden"}
        for text in ("garden", "outside")
    ])
    return "babilong", ["--tasks", "qa1", "--lengths", "0k"]


@pytest.mark.parametrize("evaluator", [locomo, qasper, musique, longbench, babilong])
def test_inline_skip_and_method_hook(evaluator, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    tests = str(Path(__file__).parent.resolve())
    monkeypatch.setenv("PYTHONPATH", tests + os.pathsep + os.getenv("PYTHONPATH", ""))
    task, options = _fixtures(tmp_path, evaluator)
    parser = argparse.ArgumentParser()
    evaluator.add_evaluation_arguments(parser, tmp_path)
    args = parser.parse_args([
        "--benchmark-data", str(tmp_path), "--no-llm-as-judge", "--output-id", "run",
        "--batch-size-per-gpu", "2", *options,
    ])

    def summarize(rows, contexts):
        assert [r["context"] for r in rows] == list(contexts.values())
        assert all(stats["context_tokens"] > 0 for stats in contexts.values())
        return {"documents": len(contexts), "retained": rows[0]["retained_tokens"]}

    params = (args, "test", {}, _Adapter, "run")
    summary = evaluator.run_evaluation(*params, summarize_method=summarize)
    directory = tmp_path / "eval/run" / task
    assert json.loads((directory / "summary.json").read_text()) == summary
    assert summary["method_metrics"] == {"documents": 2, "retained": 3}
    metrics = summary["metrics"]
    assert metrics["score"] == 1 and metrics["samples"] == 2
    assert metrics["coverage"] == 0.5
    assert metrics["skipped_samples"] == metrics["answered_samples"] == 1
    if evaluator is not locomo:
        assert metrics["missing_predictions"] == 1
    details = directory / "details.jsonl"
    initial = details.read_bytes()
    answered, skipped = [json.loads(line) for line in initial.splitlines()]
    key = "prediction" if evaluator is locomo else "predicted_answer"
    assert answered[key].strip() == "garden" and answered["score"] == 1
    assert answered["id" if evaluator is locomo else "question_id"] != "collision"
    assert answered["input_truncated"] and answered["generation_seconds"] == 0.2
    assert answered["stop_reason"] == "max_new_tokens"
    assert skipped[key] is skipped["score"] is None and skipped["status"] == "skipped"
    assert skipped["skip_reason"] == "window" and skipped["model_window"] == 60
    if evaluator is qasper:
        assert answered["answerability"] == "mixed" and answered["answer_type"] == "extractive"
        assert skipped["answerability"] == "unanswerable" and skipped["answer_type"] == "none"
        assert [g["score"] for g in metrics["by_answerability"]] == [None, None, 1]
    if evaluator is musique:
        assert answered[key] == "garden" and metrics["exact_match"] == 1
        assert skipped["exact_match"] is metrics["groups"][1]["score"] is None
    args.resume = True
    resumed = evaluator.run_evaluation(*params, summarize_method=lambda *_: {})
    assert "method_metrics" not in resumed and resumed["metrics"] == metrics
    assert details.read_bytes() == initial


@pytest.mark.parametrize("answer", [
    {"prediction": None}, {"prediction": "x", "status": "skipped", "skip_reason": "window"},
    {"prediction": None, "status": "skipped"}, skipped_answer("   "),
])
def test_validate_answer_rejects_invalid_skips(answer):
    with pytest.raises(ValueError, match="qid"):
        validate_answer(answer, "qid")


def test_babilong_excludes_uncovered_cells_from_macro_and_micro():
    missing = {**skipped_answer("window"), "score": None, "length": "8k", "task": "qa1"}
    rows = [
        missing, {"length": "0k", "task": "qa1", "score": 1},
        {"length": "0k", "task": "qa1", "score": 1},
        {"length": "8k", "task": "qa2", "score": 0},
    ]
    scores = babilong.summarize_scores(rows)
    assert scores["score"] == 0.5 and scores["micro_score"] == 2 / 3
    assert scores["by_length"][1]["coverage"] == 0.5
    assert scores["by_task"][0]["score"] == 1
    assert scores["groups"][1]["score"] is None
    empty = babilong.summarize_scores([missing])
    assert empty["score"] is empty["micro_score"] is None
