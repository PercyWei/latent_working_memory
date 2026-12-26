"""用微型 LongBench 英文问答样本核对数据、生成、评分和各方法入口。"""

import argparse
from dataclasses import asdict
from importlib.machinery import ModuleSpec
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from tokenizers import Tokenizer, models

from benchmarks import answer_judge, judge_score
from benchmarks.documents import PreparedConversation, PreparedQuestion
from benchmarks.io import write_json, write_jsonl
from benchmarks.longbench_qa.data import (
    SUBSET_QUESTION_FORMATS, SYSTEM_PROMPT, load_longbench_qa, longbench_qa_data_identity,
    normalize_subsets,
)
from benchmarks.longbench_qa.evaluate import (
    add_evaluation_arguments, run_evaluation, summarize_scores,
)
from benchmarks.vendor.longbench import (
    DATASET_REVISION, EVALUATOR_REVISION, QA_SUBSETS, normalize_answer, qa_f1_score, score_answer,
)


ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ("narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique")


def _row(subset, index=0):
    return {
        "_id": str(index), "dataset": subset, "context": f" {subset} 文本\n", "length": 42,
        "input": f"Which city {index}?", "answers": ["Oslo", "Kristiania"],
    }


def test_longbench_f1():
    assert normalize_answer(" AN   egg, the A-Team!\n a 1.2") == "egg ateam 12"
    assert qa_f1_score("cat cat bird", "cat dog") == pytest.approx(2 / 5)
    assert score_answer("The OSLO!", ["London", "Oslo"]) == 1
    for pair in (("", ""), ("Oslo", ""), ("", "Oslo"), ("A!", "the")):
        assert qa_f1_score(*pair) == 0


def test_data_order_identity_and_subsets(tmp_path):
    assert normalize_subsets() == QA_SUBSETS == SUBSETS
    assert normalize_subsets(["musique", "qasper", "musique"]) == ("qasper", "musique")
    for invalid in ([], ["musique", "unknown"]):
        with pytest.raises(ValueError):
            normalize_subsets(invalid)
    for name in SUBSETS:
        write_jsonl(tmp_path / f"{name}.jsonl", [_row(name)])
    samples = load_longbench_qa(tmp_path, reversed(SUBSETS))
    assert [s.dataset for s in samples] == list(SUBSETS)
    assert [s.id for s in samples] == [f"{name}:0" for name in SUBSETS]
    assert [s.task_type for s in samples] == ["single_doc_qa"] * 3 + ["multi_doc_qa"] * 3
    assert all(s.source_id == "0" and s.references == ("Oslo", "Kristiania") for s in samples)
    identity = longbench_qa_data_identity(samples, tmp_path, SUBSETS)
    assert identity["filenames"] == [f"{name}.jsonl" for name in SUBSETS]
    assert identity["source_release"] == DATASET_REVISION and identity["split"] == "test"
    assert identity == longbench_qa_data_identity(load_longbench_qa(tmp_path), tmp_path, SUBSETS)
    row = _row("musique")
    del row["dataset"]
    write_jsonl(tmp_path / "musique.jsonl", [{**row, "context": "changed"}])
    changed = longbench_qa_data_identity(load_longbench_qa(tmp_path), tmp_path, SUBSETS)
    assert changed["fingerprint"] != identity["fingerprint"]


@pytest.mark.parametrize("field,value", [
    ("_id", ""), ("_id", 0), ("context", " "), ("input", None), ("answers", []),
    ("answers", "Oslo"), ("answers", ["Oslo", " "]), ("answers", [1]), ("dataset", "qasper"),
    ("length", True), ("length", -1), ("length", 2.5),
])
def test_invalid_data(tmp_path, field, value):
    write_jsonl(tmp_path / "musique.jsonl", [{**_row("musique"), field: value}])
    with pytest.raises(ValueError, match=field):
        load_longbench_qa(tmp_path, ["musique"])


def test_duplicate_question_id(tmp_path):
    write_jsonl(tmp_path / "musique.jsonl", [_row("musique")] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_longbench_qa(tmp_path, ["musique"])


def test_document_ids_use_verbatim_text_and_subset(tmp_path):
    for name in ("qasper", "musique"):
        write_jsonl(tmp_path / f"{name}.jsonl", [
            {**_row(name, i), "context": text}
            for i, text in enumerate(("文\n🙂", "文\n🙂", "文\n🙂 "))
        ])
    first, second, other, *musique = load_longbench_qa(tmp_path, ["qasper", "musique"])
    assert first.context_chars == 3 and other.context_chars == 4
    assert first.document_id == second.document_id != other.document_id
    assert first.document_id != musique[0].document_id
    assert musique[0].document_id == load_longbench_qa(tmp_path, ["musique"])[0].document_id


class _Reader:
    """仅替代模型，记录各卡实际准备的正文和问题。"""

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
        for q in questions:
            prediction = " Oslo \n" if q.sample.id.startswith("qasper:") else "Rome"
            if q.sample.id == os.getenv("INVALID_PREDICTION_ID"):
                prediction = None
            complete(q, {"prediction": prediction})


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("override", [None, 17])
def test_evaluation_worker_and_resume(tmp_path, monkeypatch, override):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "tests") + os.pathsep + os.getenv("PYTHONPATH", ""))
    for subset, count in zip(SUBSETS, (2, 4, 1, 1, 1, 1), strict=True):
        write_jsonl(tmp_path / f"{subset}.jsonl", [_row(subset, i) for i in range(count)])
    parser = argparse.ArgumentParser()
    add_evaluation_arguments(parser, tmp_path)
    argv = ["--benchmark-data", str(tmp_path), "--output-id", "run", "--no-llm-as-judge"]
    if override:
        argv.extend(["--max-new-tokens", str(override), "--subsets", "musique", "qasper"])
    params = ("test", {"trace": str(tmp_path)}, _Reader, "test")
    with pytest.raises(ValueError, match="max-new-tokens"):
        run_evaluation(parser.parse_args([*argv, "--max-new-tokens", "0"]), *params)
    summary = run_evaluation(parser.parse_args(argv), *params)
    directory = tmp_path / "eval/run/longbench_qa"
    assert json.loads((directory / "summary.json").read_text()) == summary
    assert summary["benchmark"] == "longbench_qa" and summary["split"] == "test"
    assert summary["scoring"] == {"metric": "answer_f1", "source_commit": EVALUATOR_REVISION}
    subsets = ["qasper", "musique"] if override else list(SUBSETS)
    assert summary["subsets"] == subsets
    budgets = dict(zip(SUBSETS, (128, 128, 64, 32, 32, 32), strict=True))
    assert summary["settings"]["max_new_tokens"] == (override or budgets)
    assert summary["settings"]["system_prompt"] == SYSTEM_PROMPT
    assert summary["settings"]["question_formats"] == {
        s: SUBSET_QUESTION_FORMATS[s] for s in subsets
    }
    assert "No information available." not in SYSTEM_PROMPT
    assert '"unanswerable"' in SUBSET_QUESTION_FORMATS["qasper"]
    samples = load_longbench_qa(tmp_path, subsets)
    logs = [tmp_path / f"gpu-{i}.jsonl" for i in (0, 1)]
    documents = [doc for path in logs for doc in _lines(path)]
    assert len(documents) == len({s.history for s in samples})
    for history, questions in documents:
        expected = [s for s in samples if s.history == history]
        assert [q["id"] for q in questions] == [s.id for s in expected]
        for question, s in zip(questions, expected, strict=True):
            assert question["max_new_tokens"] == (override or budgets[s.dataset])
            suffix = SUBSET_QUESTION_FORMATS[s.dataset].format(question=s.question)
            assert question["prompt"] == s.history + suffix
    details = _lines(directory / "details.jsonl")
    assert [r["question_id"] for r in details] == [s.id for s in samples]
    for row, s in zip(details, samples, strict=True):
        assert row == {
            "question_id": s.id, "source_id": s.source_id, "dataset": s.dataset,
            "document_id": s.document_id, "context_chars": len(s.history),
            "task_type": s.task_type, "question": s.question, "length": s.length,
            "predicted_answer": "Oslo" if s.dataset == "qasper" else "Rome",
            "references": list(s.references), "score": int(s.dataset == "qasper"),
        }
    assert _lines(directory / "predictions.jsonl") == [
        {k: row[k] for k in ("question_id", "predicted_answer")} for row in details
    ]
    metrics = summary["metrics"]
    assert metrics == summarize_scores(details)
    assert metrics["aggregation"] == "macro_by_dataset"
    assert metrics["score"] == 1 / len(subsets) and metrics["micro_score"] == 4 / len(samples)
    assert not list((directory / "progress").glob("*.json"))
    assert run_evaluation(parser.parse_args([*argv, "--resume"]), *params) == summary
    assert documents == [doc for path in logs for doc in _lines(path)]
    with pytest.raises(ValueError, match="differ"):
        run_evaluation(parser.parse_args([*argv, "--resume", "--max-new-tokens", "12"]), *params)


def test_resume_interrupted_document(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "tests") + os.pathsep + os.getenv("PYTHONPATH", ""))
    write_jsonl(tmp_path / "qasper.jsonl", [_row("qasper", i) for i in range(3)])
    parser = argparse.ArgumentParser()
    add_evaluation_arguments(parser, tmp_path)
    argv = ["--benchmark-data", str(tmp_path), "--output-id", "run",
            "--subsets", "qasper", "--no-llm-as-judge"]
    params = ("test", {"trace": str(tmp_path)}, _Reader, "test")
    monkeypatch.setenv("INVALID_PREDICTION_ID", "qasper:1")
    with pytest.raises(RuntimeError, match="qasper:1: adapter must return a string prediction"):
        run_evaluation(parser.parse_args(argv), *params)
    directory = tmp_path / "eval/run/longbench_qa"
    assert (directory / "progress/0.json").is_file()
    assert not (directory / "summary.json").exists()
    monkeypatch.delenv("INVALID_PREDICTION_ID")
    summary = run_evaluation(parser.parse_args([*argv, "--resume"]), *params)
    assert summary["metrics"]["samples"] == 3
    _, (_, remaining) = _lines(tmp_path / "gpu-0.jsonl")
    assert [q["id"] for q in remaining] == ["qasper:1", "qasper:2"]
    assert not list((directory / "progress").glob("*.json"))


def test_judge_macro_accuracy_and_resume(tmp_path, monkeypatch):
    rows = [
        {"question_id": f"{name}:{i}", "dataset": name, "question": f"Which city {i}?",
         "references": ["Oslo"], "predicted_answer": "Oslo", "score": 1.0}
        for name, count in (("qasper", 2), ("musique", 4)) for i in range(count)
    ]
    with pytest.raises(ValueError):
        summarize_scores([])
    metrics = summarize_scores(rows, ["musique", "narrativeqa", "qasper"])
    assert metrics["groups"][0]["score"] is None and metrics["score"] == 1.0
    summary = {"benchmark": "longbench_qa", "metrics": metrics,
               "data": {"samples": len(rows), "fingerprint": "tiny"}}
    write_json(tmp_path / "summary.json", summary)
    write_jsonl(tmp_path / "details.jsonl", rows)
    requests = []
    interrupt = True

    def completion(model, messages, **options):
        item = json.loads(messages[1]["content"])
        if interrupt and len(requests) == 2:
            raise TimeoutError
        requests.append(item)
        result = {"correct": item["dataset"] == "qasper", "reason": "test verdict"}
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}]}

    monkeypatch.setattr(answer_judge, "chat_completion", completion)
    argv = ["--run-dir", str(tmp_path), "--concurrency", "1"]
    with pytest.raises(TimeoutError):
        judge_score.main(argv)
    assert len(_lines(tmp_path / "judge_details.jsonl")) == 2
    interrupt = False
    judge_score.main([*argv, "--resume"])
    assert requests == [
        {"question": r["question"], "references": r["references"],
         "prediction": r["predicted_answer"], "dataset": r["dataset"]} for r in rows
    ]
    scores = json.loads((tmp_path / "judge_summary.json").read_text())["metrics"]
    assert scores["score"] == 0.5 and scores["micro_score"] == 1 / 3
    assert scores["aggregation"] == "macro_by_dataset"
    assert [g["score"] for g in scores["groups"]] == [None, 1, 0]


def test_judge_answer_repairs_escapes_and_retries_invalid_json(monkeypatch):
    row = {
        "question_id": "multifieldqa_en:case1",
        "dataset": "multifieldqa_en",
        "question": "What is the scaling form?",
        "references": ["f(x)"],
        "predicted_answer": "f(x)",
    }
    prompt = answer_judge.judge_system_prompt("longbench_qa")

    # 1. Single-call recovery for code fence, unescaped LaTeX backslash, and literal newline.
    monkeypatch.setattr(
        answer_judge, "chat_completion",
        lambda model, messages, provider=None, **options: {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "```json\n{\"correct\": true, \"reason\": \"Matches \\Delta\nform.\"}\n```"},
            }]
        },
    )
    assert answer_judge.judge_answer("longbench_qa", row, prompt) == {
        "correct": True, "reason": "Matches \\Delta\nform.",
    }

    # 2. Malformed/unterminated JSON retries with corrective prompt and expanded token cap.
    calls = []

    def flaky(model, messages, provider=None, **options):
        calls.append((messages, options))
        if len(calls) == 1:
            return {"choices": [{"finish_reason": "stop", "message": {"content": "{\"correct\": true, \"reason\": \"cut"}}]}
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"correct": False, "reason": "Missing term."})}}]}

    monkeypatch.setattr(answer_judge, "chat_completion", flaky)
    assert answer_judge.judge_answer("longbench_qa", row, prompt) == {
        "correct": False, "reason": "Missing term.",
    }
    assert len(calls) == 2
    assert calls[0][1]["max_completion_tokens"] == answer_judge.JUDGE_OPTIONS["max_completion_tokens"]
    assert calls[1][1]["max_completion_tokens"] == 256
    assert calls[1][0][-1]["role"] == "user" and "valid JSON" in calls[1][0][-1]["content"]

    # 3. Persistent invalid reply raises ValueError after 3 attempts.
    attempts = 0

    def always_bad(model, messages, provider=None, **options):
        nonlocal attempts
        attempts += 1
        return {"choices": [{"finish_reason": "stop", "message": {"content": "not json"}}]}

    monkeypatch.setattr(answer_judge, "chat_completion", always_bad)
    with pytest.raises(ValueError, match="multifieldqa_en:case1: invalid judge reply"):
        answer_judge.judge_answer("longbench_qa", row, prompt)
    assert attempts == 3


@pytest.mark.parametrize("method", [
    "vanilla", "icae", "autocompressors", "sdcc", "lclm",
    "latentpress", "gmsa", "cocom", "pisco",
])
def test_method_entry_points(method, tmp_path, monkeypatch, capsys):
    vanilla = method == "vanilla"
    base = "latent_working_memory.baselines.vanilla" if vanilla else f"reproductions.{method}.evaluation"
    folder = ROOT / (f"src/latent_working_memory/baselines/{method}" if vanilla else f"reproductions/{method}")
    script = folder / "scripts/eval_longbench_qa.sh"
    module = f"{base}.eval_longbench_qa"
    assert script.is_file() and os.access(script, os.X_OK) and module in script.read_text()
    subprocess.run(["bash", "-n", script], check=True)
    # 两个独立 CUDA 环境仅替代外部算子，参数、配置和上游模型模块仍使用项目实现。
    kernels = {
        "icae": ("cut_cross_entropy",),
        "autocompressors": ("flash_attn", "flash_attn.bert_padding", "flash_attn.layers.rotary"),
    }.get(method, ())
    if method == "autocompressors":
        monkeypatch.syspath_prepend(str(folder / "source/AutoCompressors"))
    for kernel in kernels:
        monkeypatch.setitem(sys.modules, kernel, Mock(__spec__=ModuleSpec(kernel, None)))
    monkeypatch.setattr(sys, "argv", [module, "--help"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module(module, run_name="__main__")
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert all(opt in help_text for opt in ("--subsets", "--max-new-tokens", *SUBSETS))
    if method not in ("vanilla", "icae", "autocompressors"):
        return
    model = tmp_path / "model"
    model.mkdir()
    tokenizer = Tokenizer(models.WordLevel({"unknown": 0, SYSTEM_PROMPT: 1}, unk_token="unknown"))
    tokenizer.save(str(model / "tokenizer.json"))
    write_json(model / "tokenizer_config.json", {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": "{{messages[0].content}}{{messages[1].content}}",
    })
    write_json(model / "config.json", {"model_type": "llama", "vocab_size": 2})
    write_jsonl(tmp_path / "qasper.jsonl", [_row("qasper")])
    args = ["--subsets", "qasper", "--benchmark-data", str(tmp_path),
            "--output-root", str(tmp_path), "--output-id", "tiny", "--no-llm-as-judge"]
    if method != "autocompressors":
        args.extend(["--model-path", str(model)])
    if not vanilla:
        args.extend(["--checkpoint", str(model)])
    if method == "icae":
        args.extend(["--stage", "finetuned"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=RuntimeError("worker launch")))
    monkeypatch.setattr(sys, "argv", [module, *args])
    with pytest.raises(RuntimeError, match="worker launch"):
        runpy.run_module(module, run_name="__main__")
    plan = json.loads((tmp_path / "eval/model/tiny/evaluation_config.json").read_text())
    settings = plan["settings"]
    if method == "icae":
        assert settings["input_format"]["reader_prefix_ids"] == [1]
    elif vanilla:
        assert plan["adapter"]["module"] == module and settings["prefill_chunk_size"] == 4096
    else:
        assert settings["fit_segments"]
        assert settings["attention_implementation"] == "flash_attention_2"
        assert settings["input_format"]["answer_prefix"] == "\nAnswer:"


def test_offline_download(tmp_path):
    raw, data = tmp_path / "raw", tmp_path / "benchmarks"
    archive = raw / "longbench/data.zip"
    archive.parent.mkdir(parents=True)
    with ZipFile(archive, "w") as package:
        for name in SUBSETS:
            package.writestr(f"data/{name}.jsonl", json.dumps(_row(name)) + "\n")
    command = ["bash", ROOT / "benchmarks/scripts/download_benchmarks.sh",
               "--benchmark", "longbench_qa", "--raw-root", raw, "--data-root", data]
    env = {**os.environ, "HF_ENDPOINT": tmp_path.as_uri()}
    subprocess.run(command, check=True, env=env)
    assert archive.is_file()
    for name in SUBSETS:
        link = data / f"longbench_qa/{name}.jsonl"
        assert link.is_symlink() and not link.readlink().is_absolute()
        assert link.resolve() == raw / f"longbench/{name}.jsonl"
        assert _lines(link) == [_row(name)]

    # 用本地 file:// 模拟下载。只补齐空文件，保留已有正文并清理脚本下载的包。
    source = tmp_path / "datasets/THUDM/LongBench/resolve" / DATASET_REVISION / "data.zip"
    source.parent.mkdir(parents=True)
    archive.rename(source)
    original = raw / "longbench/qasper.jsonl"
    write_jsonl(original, [_row("qasper", 42)])
    empty = raw / "longbench/musique.jsonl"
    empty.write_text("")
    subprocess.run(command, check=True, env=env)
    assert not archive.exists()
    assert _lines(empty) == [_row("musique")]
    assert _lines(original) == [_row("qasper", 42)]
