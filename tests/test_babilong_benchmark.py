"""用离线样本测试 BABILong 的下载、题序、评分、共享正文与续评。"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest

from benchmarks import answer_judge, judge_score
from benchmarks.babilong.data import (
    SYSTEM_PROMPT, babilong_data_identity, load_babilong, normalize_lengths, normalize_tasks,
    question_suffix,
)
from benchmarks.babilong.evaluate import add_evaluation_arguments, run_evaluation, summarize_scores
from benchmarks.dashboard_data import judge_groups
from benchmarks.documents import PreparedConversation, PreparedQuestion
from benchmarks.io import write_json, write_jsonl
from benchmarks.vendor.babilong import (
    DATASET_REVISION, DEFAULT_LENGTHS, DEFAULT_TASKS, EVALUATOR_REVISION, SUPPORTED_TASKS,
    TASK_INSTRUCTIONS, TASK_LABELS, TASK_POST_PROMPTS, preprocess_output, score_answer,
)


ROOT = Path(__file__).resolve().parents[1]


def _row(index=0, history="Mary went to the garden."):
    return {"input": f" {history}\n", "question": f" Where is Mary {index}? ", "target": " garden "}


def _write_data(directory, task, length, rows):
    path = directory / task / f"{length}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, rows)


def test_official_matching():
    assert tuple(TASK_INSTRUCTIONS) == tuple(TASK_POST_PROMPTS) == tuple(TASK_LABELS)
    assert tuple(TASK_LABELS) == SUPPORTED_TASKS
    for stop in (".", "<Context>", "<example>"):
        assert score_answer("qa1", "Garden", f"Mary is in the GARDEN{stop} office", "Where?")
    assert preprocess_output("Garden Question: office") == "garden question: office"
    assert score_answer("qa2", "office", "The milk is in the OFFICE.", "Where is the milk?")
    assert not score_answer("qa2", "office", "kitchen or office", "Where is the milk?")
    assert not score_answer("qa1", "garden", "", "Where is Mary?")
    question = "Where was the apple before the kitchen?"
    output = "Before the kitchen the apple was in the bathroom."
    assert score_answer("qa3", "bathroom", output, question)
    assert not score_answer("qa3", "kitchen", output, question)
    assert score_answer("qa5", "Bill", "BILL", "Who gave Mary the apple?")
    assert score_answer("qa8", "apple,milk", "Milk, apple", "What does Mary carry?")
    for wrong in ("milk", "apple, milk, football"):
        assert not score_answer("qa8", "apple,milk", wrong, "What does Mary carry?")
    assert score_answer("qa19", "e,n", "E,N", "Which way?")


def test_data_selection_identity_and_raw_layout(tmp_path):
    assert normalize_tasks() == DEFAULT_TASKS == ("qa1", "qa2", "qa3")
    assert normalize_lengths() == DEFAULT_LENGTHS == ("0k", "8k", "16k")
    assert normalize_tasks(["qa11", "qa2", "qa11"]) == ("qa2", "qa11")
    assert normalize_lengths(["1M", "16k", "8k", "8k"]) == ("8k", "16k", "1M")
    for normalize in (normalize_tasks, normalize_lengths):
        for invalid in ([], ["unknown"]):
            with pytest.raises(ValueError):
                normalize(invalid)
    with pytest.raises(FileNotFoundError, match="qa1/0k.json"):
        load_babilong(tmp_path)

    filenames = []
    for task in DEFAULT_TASKS:
        for length in DEFAULT_LENGTHS:
            _write_data(tmp_path / "data", task, length, [_row(), _row(1)])
            filenames.append(f"{task}/{length}.json")

    samples = load_babilong(tmp_path, reversed(DEFAULT_TASKS), reversed(DEFAULT_LENGTHS))
    assert samples == load_babilong(tmp_path / "data")
    assert [s.id for s in samples] == [
        f"{task}:{length}:{index}"
        for task in DEFAULT_TASKS for length in DEFAULT_LENGTHS for index in range(2)
    ]
    assert samples[0].history == "Mary went to the garden."
    assert samples[1].question == "Where is Mary 1?" and samples[1].target == "garden"
    identity = babilong_data_identity(samples, tmp_path, DEFAULT_TASKS, DEFAULT_LENGTHS)
    assert identity == {
        "directory": str(tmp_path.resolve()), "tasks": list(DEFAULT_TASKS),
        "lengths": list(DEFAULT_LENGTHS), "filenames": filenames,
        "source_release": DATASET_REVISION, "samples": 18, "fingerprint": identity["fingerprint"],
    }
    assert len(bytes.fromhex(identity["fingerprint"])) == 32
    _write_data(tmp_path, "qa1", "0k", [_row(history="changed"), _row(1)])
    changed = load_babilong(tmp_path)
    assert changed[0].history == "changed"
    updated = babilong_data_identity(changed, tmp_path, DEFAULT_TASKS, DEFAULT_LENGTHS)
    assert updated["fingerprint"] != identity["fingerprint"]


@pytest.mark.parametrize("records,message", [
    ([], "array"), ({}, "array"), ([1], "object"), ([{}], "input"),
    ([{**_row(), "input": "  "}], "input"), ([{**_row(), "question": 1}], "question"),
    ([{**_row(), "target": None}], "target"), ([{**_row(), "target": "\n"}], "target"),
])
def test_invalid_data(tmp_path, records, message):
    _write_data(tmp_path, "qa1", "0k", records)
    with pytest.raises(ValueError, match=message):
        load_babilong(tmp_path, ["qa1"], ["0k"])


def _fully_covered(count):
    return {
        "samples": count, "answered_samples": count, "skipped_samples": 0,
        "coverage": 1 if count else None,
    }


def test_macro_micro_and_empty_cells():
    with pytest.raises(ValueError, match="empty"):
        summarize_scores([])
    rows = [
        {"task": "qa1", "length": "0k", "score": 1.0},
        {"task": "qa1", "length": "0k", "score": 1.0},
        {"task": "qa1", "length": "8k", "score": 0.0},
        {"task": "qa2", "length": "0k", "score": 0.0},
    ]
    result = summarize_scores(rows, ["qa3", "qa2", "qa1"], ["16k", "0k", "8k"])
    assert result["metric"] == "accuracy" and result["aggregation"] == "macro_by_task_length"
    assert result["samples"] == 4 and result["missing_predictions"] == 0
    assert result["score"] == 1 / 3 and result["micro_score"] == 1 / 2
    assert result["groups"] == [
        {"task": task, "length": length, **_fully_covered(count), "score": score}
        for (task, length), (count, score) in zip(
            [(t, length) for t in DEFAULT_TASKS for length in DEFAULT_LENGTHS],
            [(2, 1), (1, 0), (0, None), (1, 0)] + [(0, None)] * 5,
            strict=True,
        )
    ]
    assert result["by_task"] == [
        {"task": "qa1", **_fully_covered(3), "score": 0.5, "micro_score": 2 / 3},
        {"task": "qa2", **_fully_covered(1), "score": 0.0, "micro_score": 0.0},
        {"task": "qa3", **_fully_covered(0), "score": None, "micro_score": None},
    ]
    assert result["by_length"] == [
        {"length": "0k", **_fully_covered(3), "score": 0.5, "micro_score": 2 / 3},
        {"length": "8k", **_fully_covered(1), "score": 0.0, "micro_score": 0.0},
        {"length": "16k", **_fully_covered(0), "score": None, "micro_score": None},
    ]


class _Reader:
    """只替代模型，记录真实 worker 准备的正文和问题。"""

    def __init__(self, settings):
        self.log = Path(settings["trace"]) / f"gpu-{os.environ['CUDA_VISIBLE_DEVICES']}.jsonl"

    def prepare_contexts(self, documents):
        prepared = []
        for history, questions in documents:
            with self.log.open("a") as stream:
                print(json.dumps([history, [asdict(q) for q in questions]]), file=stream)
            prepared.append(PreparedConversation(history, [
                PreparedQuestion(q, q.prompt.removeprefix(history)) for q in questions
            ]))
        return prepared

    def answer_batch(self, states, questions, complete):
        for history, q in zip(states, questions, strict=True):
            assert q.sample.prompt == history + q.inputs
            prediction = " garden. \n" if q.sample.id.startswith("qa1:") else "office"
            if q.sample.id == os.getenv("BABILONG_INVALID_ID"):
                prediction = None
            complete(q, {"prediction": prediction})


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def evaluate(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "tests") + os.pathsep + os.getenv("PYTHONPATH", ""))
    parser = argparse.ArgumentParser()
    add_evaluation_arguments(parser, tmp_path)
    argv = ["--benchmark-data", str(tmp_path), "--output-id", "run",
            "--batch-size-per-gpu", "2", "--no-llm-as-judge"]

    def run(*options):
        args = parser.parse_args([*argv, *options])
        return run_evaluation(args, "test", {"trace": str(tmp_path)}, _Reader, "test")

    return run


def test_workers_shared_history_and_outputs(tmp_path, monkeypatch, evaluate):
    for task in DEFAULT_TASKS:
        for length in DEFAULT_LENGTHS:
            _write_data(tmp_path, task, length, [_row(history=f"Story {length}")])
    with pytest.raises(ValueError, match="max-new-tokens"):
        evaluate("--max-new-tokens", "0")
    summary = evaluate()
    directory = tmp_path / "eval/run/babilong"
    config = json.loads((directory / "evaluation_config.json").read_text())
    assert summary == {**config, "metrics": summary["metrics"]}
    assert json.loads((directory / "summary.json").read_text()) == summary
    assert config["benchmark"] == "babilong" and config["split"] == "test"
    assert config["tasks"] == list(DEFAULT_TASKS) and config["lengths"] == list(DEFAULT_LENGTHS)
    assert config["scoring"] == {"metric": "accuracy", "source_commit": EVALUATOR_REVISION}
    assert config["settings"] == {
        "trace": str(tmp_path), "system_prompt": SYSTEM_PROMPT, "prompt_mode": "zero_shot",
        "decoding": "greedy", "max_new_tokens": 20,
    }
    samples = load_babilong(tmp_path)
    logs = [tmp_path / f"gpu-{device}.jsonl" for device in (0, 1)]
    documents = [doc for path in logs for doc in _lines(path)]
    assert sorted(doc[0] for doc in documents) == sorted({s.history for s in samples})
    for history, questions in documents:
        expected = [s for s in samples if s.history == history]
        for q, sample in zip(questions, expected, strict=True):
            suffix = question_suffix(sample.task, sample.question)
            assert suffix == (
                f"\n\n{TASK_INSTRUCTIONS[sample.task]}\n\n{TASK_POST_PROMPTS[sample.task]}"
                f"\n\nQuestion: {sample.question}"
            )
            assert q == {"id": sample.id, "prompt": history + suffix, "max_new_tokens": 20}
    rows = _lines(directory / "details.jsonl")
    for row, sample in zip(rows, samples, strict=True):
        correct = sample.task == "qa1"
        assert row == {
            "question_id": sample.id, "task": sample.task, "length": sample.length,
            "sample_index": sample.sample_index, "question": sample.question,
            "predicted_answer": "garden." if correct else "office", "target": sample.target,
            "correct": correct, "score": float(correct),
        }
    assert _lines(directory / "predictions.jsonl") == [
        {k: row[k] for k in ("question_id", "predicted_answer")} for row in rows
    ]
    assert summary["metrics"] == summarize_scores(rows)
    assert summary["metrics"]["score"] == 1 / 3
    assert not list((directory / "progress").glob("*.json"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert evaluate("--resume") == summary
    assert documents == [doc for path in logs for doc in _lines(path)]
    with pytest.raises(ValueError, match="differ"):
        evaluate("--resume", "--max-new-tokens", "12")
    _write_data(tmp_path, "qa1", "0k", [_row(history="changed")])
    with pytest.raises(ValueError, match="differ"):
        evaluate("--resume")


def test_resume_interrupted_history(tmp_path, monkeypatch, evaluate):
    _write_data(tmp_path, "qa1", "0k", [_row(i) for i in range(3)])
    options = ["--tasks", "qa1", "--lengths", "0k", "--max-new-tokens", "15"]
    monkeypatch.setenv("BABILONG_INVALID_ID", "qa1:0k:1")
    with pytest.raises(RuntimeError, match="qa1:0k:1: adapter must return a string prediction"):
        evaluate(*options)
    directory = tmp_path / "eval/run/babilong"
    assert (directory / "progress/0.json").is_file()
    assert not (directory / "summary.json").exists()
    monkeypatch.delenv("BABILONG_INVALID_ID")
    summary = evaluate(*options, "--resume")
    assert summary["metrics"]["samples"] == 3 and summary["metrics"]["score"] == 1.0
    _, (_, remaining) = _lines(tmp_path / "gpu-0.jsonl")
    assert [q["id"] for q in remaining] == ["qa1:0k:1", "qa1:0k:2"]
    assert all(q["max_new_tokens"] == 15 for q in remaining)
    assert not list((directory / "progress").glob("*.json"))


def test_default_judge_launch_and_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "tests") + os.pathsep + os.getenv("PYTHONPATH", ""))
    _write_data(tmp_path, "qa1", "0k", [_row()])
    parser = argparse.ArgumentParser()
    add_evaluation_arguments(parser, tmp_path)
    argv = ["--benchmark-data", str(tmp_path), "--output-id", "run",
            "--tasks", "qa1", "--lengths", "0k"]
    params = ("test", {"trace": str(tmp_path)}, _Reader, "test")
    directory = tmp_path / "eval/run/babilong"
    launch = Mock()
    monkeypatch.setattr("benchmarks.babilong.evaluate.run_answer_judge", launch)

    run_evaluation(parser.parse_args(argv), *params)
    launch.assert_called_once_with(directory, False, None)
    launch.reset_mock()
    run_evaluation(parser.parse_args([*argv, "--resume", "--judge-provider", "official"]), *params)
    launch.assert_called_once_with(directory, True, "official")
    launch.reset_mock()
    run_evaluation(parser.parse_args([*argv, "--resume", "--no-llm-as-judge"]), *params)
    launch.assert_not_called()


def test_judge_score_macro_micro_and_resume(tmp_path, monkeypatch):
    tasks, lengths = ["qa1", "qa8"], ["0k", "8k"]
    rows = [
        {"question_id": f"{task}:{length}:{index}", "task": task, "length": length,
         "question": question, "target": target, "predicted_answer": prediction, "score": 1.0}
        for task, length, index, question, target, prediction in [
            ("qa1", "0k", 0, "Where is Mary?", "garden", "Garden."),
            ("qa1", "0k", 1, "Where is John?", "office", "Office."),
            ("qa1", "8k", 0, "Where is Bill?", "kitchen", "office"),
            ("qa8", "8k", 0, "What does Mary carry?", "apple,milk", "milk"),
        ]
    ]
    metrics = summarize_scores(rows, tasks, lengths)
    summary = {"benchmark": "babilong", "tasks": tasks, "lengths": lengths, "metrics": metrics,
               "data": {"samples": len(rows), "fingerprint": "tiny"}}
    write_jsonl(tmp_path / "details.jsonl", rows)
    requests = []

    def completion(model, messages, **options):
        assert messages[0] == {"role": "system",
                               "content": answer_judge.judge_system_prompt("babilong")}
        item = json.loads(messages[1]["content"])
        requests.append(item)
        if len(requests) == 3:
            raise TimeoutError
        result = {"correct": item["prediction"] in ("Garden.", "Office."), "reason": "test"}
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}]}

    monkeypatch.setattr(answer_judge, "chat_completion", completion)
    argv = ["--run-dir", str(tmp_path), "--concurrency", "1"]
    missing = metrics["groups"].pop()
    write_json(tmp_path / "summary.json", summary)
    with pytest.raises(ValueError, match="group"):
        judge_score.main(argv)
    assert not requests

    metrics["groups"].append(missing)
    write_json(tmp_path / "summary.json", summary)
    with pytest.raises(TimeoutError):
        judge_score.main(argv)
    assert [r["question_id"] for r in _lines(tmp_path / "judge_details.jsonl")] == [
        r["question_id"] for r in rows[:2]
    ]
    judge_score.main([*argv, "--resume"])
    assert requests == [
        {"task": r["task"], "question": r["question"], "references": [r["target"]],
         "prediction": r["predicted_answer"]}
        for r in [*rows[:3], *rows[2:]]
    ]
    judge = json.loads((tmp_path / "judge_summary.json").read_text())
    assert judge["metrics"] == {
        "metric": "judge_accuracy", "aggregation": "macro_by_task_length",
        "score": 1 / 3, "micro_score": 1 / 2, **_fully_covered(4),
        "groups": [
            {"task": "qa1", "length": "0k", **_fully_covered(2), "score": 1.0},
            {"task": "qa1", "length": "8k", **_fully_covered(1), "score": 0.0},
            {"task": "qa8", "length": "0k", **_fully_covered(0), "score": None},
            {"task": "qa8", "length": "8k", **_fully_covered(1), "score": 0.0},
        ],
        "by_task": [
            {"task": "qa1", **_fully_covered(3), "score": 0.5, "micro_score": 2 / 3},
            {"task": "qa8", **_fully_covered(1), "score": 0.0, "micro_score": 0.0},
        ],
        "by_length": [
            {"length": "0k", **_fully_covered(2), "score": 1.0, "micro_score": 1.0},
            {"length": "8k", **_fully_covered(2), "score": 0.0, "micro_score": 0.0},
        ],
    }
    assert [label for label, _ in judge_groups({"summary": judge})] == [
        "总体", "qa1 · 0k", "qa1 · 8k", "qa8 · 0k", "qa8 · 8k",
    ]


def test_offline_download(tmp_path):
    raw, data = tmp_path / "raw", tmp_path / "benchmarks"
    source = tmp_path / "datasets/RMT-team/babilong/resolve" / DATASET_REVISION / "data"
    for task in DEFAULT_TASKS:
        for length in DEFAULT_LENGTHS:
            _write_data(source, task, length, [_row(history=f"{task}-{length}")])
    command = ["bash", ROOT / "benchmarks/scripts/download_benchmarks.sh",
               "--benchmark", "babilong", "--raw-root", raw, "--data-root", data]
    env = {**os.environ, "HF_ENDPOINT": tmp_path.as_uri()}
    subprocess.run(command, check=True, env=env)
    for sample in load_babilong(data / "babilong"):
        relative = Path(sample.task) / f"{sample.length}.json"
        link = data / "babilong" / relative
        assert link.is_symlink() and not link.readlink().is_absolute()
        assert link.resolve() == raw / "babilong/data" / relative
        assert sample.history == f"{sample.task}-{sample.length}"
    _write_data(raw / "babilong/data", "qa1", "0k", [_row(history="kept")])
    (data / "babilong/qa1/0k.json").unlink()
    (raw / "babilong/data/qa1/8k.json").write_text("")
    subprocess.run(command, check=True, env=env)
    samples = load_babilong(data / "babilong", ["qa1"])
    assert [sample.history for sample in samples] == ["kept", "qa1-8k", "qa1-16k"]
