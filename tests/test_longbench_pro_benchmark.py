"""用离线样本、独立 worker 和微型 Qwen3 核对 LongBench Pro 生成与评分。"""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from benchmarks.documents import PreparedConversation, PreparedQuestion
from benchmarks.io import write_json, write_jsonl
from benchmarks.longbench_pro import score
from benchmarks.longbench_pro.data import (
    DATASET_FILE, format_question_suffix, load_longbench_pro, longbench_pro_data_identity,
    normalize_contextual_requirements, normalize_languages, normalize_primary_tasks,
    normalize_token_lengths, subset_scope,
)
from benchmarks.longbench_pro.embedding import (
    last_token_pool, load_embedding_scorer, resolve_default_embedding_model_path,
)
from benchmarks.longbench_pro.evaluate import add_evaluation_arguments, run_evaluation
from benchmarks.vendor import longbench_pro as official
from benchmarks.vendor.longbench_pro import (
    CONTEXTUAL_REQUIREMENTS, DATASET_REVISION, EVALUATOR_REVISION, LANGUAGES, PRIMARY_TASKS,
    TOKEN_LENGTHS,
)


ROOT = Path(__file__).resolve().parents[1]
QA = "T3.2 Single-Hop Fact QA"
SUMMARY = "T4.2 Query-Focused Summary"
CITATION = "T5.2 Key-Statement Citation Alignment"
DEFAULTS = (("English",), ("8k", "16k"), ("Full", "Partial"), PRIMARY_TASKS)


def test_answer_area_and_line_metrics():
    assert official.get_answer_area("x [Answer] y [Answer] A [答案] B ") == "A [答案] B"
    assert official.get_answer_area("[答案] x [答案]\n 答案 ") == "答案"
    assert official.normalize_answers(["  A  B ", "X\nY"]) == ["a b", "x y"]
    assert official.normalize_prediction("xx [答案] A  B\n  C  ") == ["a b", "c"]
    assert official.score_prediction(QA, ["new york"], "[Answer] New   York\nother") == (True, 1)
    assert official.accuracy_score(["A", "B"], "b\na") == 0
    assert official.f1_score(["a", "A", "b"], "[答案] A\na\nc\nd") == pytest.approx(2 / 5)
    assert official.f1_score(["a"], "b") == 0
    assert official.score_prediction(
        "T8.2 Single-Source Targeted Aggregation", ["New York", "C", "B"],
        "[Answer] ignore [Answer]\nNEW   york\n C  \n BC",
    ) == (True, 2 / 3)
    assert official.sub_em_score(["a", "a", "c"], "x [答案] b [答案] A\nb") == 2 / 3
    assert official.score_prediction(QA, ["x"], "") == (False, 0.0)
    assert official.score_prediction(QA, ["x"], "y") == (True, 0.0)


def test_pairwise_accuracy_with_partial_and_repeated_predictions():
    answers = ["A", "B", "C"]
    assert official.pairwise_accuracy_score(["a"], "a\nb") == 0
    assert official.pairwise_accuracy_score(answers, "A") == 0
    assert official.pairwise_accuracy_score(answers, "A\nC") == 1
    assert official.pairwise_accuracy_score(answers, "B\nA\nx") == 0
    # A 的位置被最后一次出现覆盖，只剩 A-C 和 B-C 保序，分母仍按四行计。
    assert official.score_prediction(
        "T2.1 Global Timeline Reconstruction", answers, "[Answer] a\nb\nA\nC",
    ) == (True, 2 / 6)


def test_ndcg_linear_gains_cutoff_and_last_duplicate_wins():
    answers = ["A", "B", "C"]
    discount = 1 / math.log2(3)
    ideal = 3 + 2 * discount + 1 / 2
    assert official.score_prediction(
        "T1.2 Key-Snippet Retrieval", answers, "[答案] a\nB\nC",
    ) == (True, 1.0)
    for prediction, dcg in (
        ("C\nA\nB", 1 + 3 * discount + 2 / 2),
        ("X\nA\nB\nC", 3 * discount + 2 / 2),
        ("A\nB\nA\nC", 2 + 3 * discount + 1 / 2),
    ):
        assert official.ndcg_score(answers, prediction) == pytest.approx(dcg / ideal, abs=1e-15)
    assert official.ndcg_score(["A", "B", "A"], "a\nb") == pytest.approx(
        (1 + 2 * discount) / (2 + discount), abs=1e-15
    )


def test_summary_union_lcs_and_missing_chinese_tokenizer(monkeypatch):
    # 两侧各四个不同词，各句 LCS 并集为 {a, b, c}，重复的 a、b 各计一次。
    hypothesis, reference = "a a b. c a x.", "a b. b c d."
    expected = 2 * 0.75**2 / (1.5 + 1e-8)
    assert official.rouge_l_f1_score(hypothesis, reference) == pytest.approx(expected, abs=1e-15)
    assert official.summary_max_rouge_l(["z", reference], hypothesis) == pytest.approx(expected)
    # 首句的两条等长路径按官方回溯取 a，和第二句的 a 合并后仍为一个词。
    assert official.rouge_l_f1_score("a b. a", "b a") == pytest.approx(0.5)
    assert official.rouge_l_f1_score("...", reference) == 0
    assert official.rouge_l_f1_score(hypothesis, "") == 0
    monkeypatch.setitem(sys.modules, "jieba", None)
    with pytest.raises(RuntimeError, match="jieba"):
        official.summary_max_rouge_l(["北京"], "北京", is_zh=True)


def test_summary_weights_normalization_and_pass_rule():
    scorer = Mock()
    scorer.max_cosine_similarity.return_value = 0.6
    succeeded, value = official.score_prediction(
        SUMMARY, [" ALPHA ", "  NEW  YORK "], " [Answer]\n Alpha ", embedding_scorer=scorer,
    )
    scorer.max_cosine_similarity.assert_called_once_with(["alpha", "new york"], "[answer] alpha")
    assert succeeded and value == pytest.approx(0.5 * (0.6 + 1 / (1.5 + 1e-8)))
    assert official.summary_score(None, ["alpha"], "  ") == 0
    assert official.summary_score(None, [], "x") == 0
    with pytest.raises(ValueError):
        official.summary_score(None, ["a"], "a")
    assert official.summary_score(scorer, ["a"], "a", alpha=1, beta=1) == 1
    scorer.max_cosine_similarity.return_value = -1
    assert official.summary_score(scorer, ["a"], "b") == 0
    assert not official.is_passed(PRIMARY_TASKS[3], 0.65)
    assert official.is_passed(PRIMARY_TASKS[3], 0.65001)
    assert not official.is_passed(PRIMARY_TASKS[2], 0.99999)
    assert official.is_passed(PRIMARY_TASKS[2], 1)


def test_embedding_cpu_left_padding_and_truncation(tmp_path):
    hidden = torch.arange(12).reshape(2, 3, 2)
    left = torch.tensor([[0, 0, 1], [1, 1, 1]])
    assert torch.equal(last_token_pool(hidden, left), hidden[:, -1])
    assert torch.equal(last_token_pool(hidden, left.flip(1)), hidden[[0, 1], [0, 2]])
    assert resolve_default_embedding_model_path() == Path.home() / "models/Qwen3-Embedding-8B"
    with pytest.raises(FileNotFoundError, match="hf download Qwen/Qwen3-Embedding-8B"):
        load_embedding_scorer(tmp_path / "missing", device="cpu")

    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "a": 3, "b": 4, "c": 5}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
        padding_side="left", model_max_length=8,
    ).save_pretrained(tmp_path)
    config = Qwen3Config(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=4,
        pad_token_id=0, eos_token_id=1,
    )
    Qwen3Model(config).save_pretrained(tmp_path)
    scorer = load_embedding_scorer(
        tmp_path, device="cpu", batch_size=2, attn_implementation="eager",
    )
    texts = ["a", "c b a c b", "a b"]
    vectors = scorer.encode(texts)
    assert vectors.shape == (3, 16) and vectors.device.type == "cpu"
    assert vectors.dtype == torch.float32 and not vectors.requires_grad
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(3))
    torch.testing.assert_close(vectors, scorer.encode(["a", "c b a c", "a b"], batch_size=1))
    assert scorer.max_cosine_similarity(["b", "a"], "a") == pytest.approx(1)
    assert -1 <= scorer.max_cosine_similarity(["b"], "a") <= 1


def _row(qid, **fields):
    return {
        "id": qid, "context": " Oslo is in Norway.\n", "language": "English",
        "token_length": "8k", "primary_task": PRIMARY_TASKS[2], "secondary_task": QA,
        "contextual_requirement": "Partial", "difficulty": "Easy",
        "question_nonthinking": f"City {qid}?", "question_thinking": f"Explain {qid}.",
        "answer": ["Oslo"], **fields,
    }


def test_data_selection_order_prompts_and_identity(tmp_path):
    full = (LANGUAGES, TOKEN_LENGTHS, CONTEXTUAL_REQUIREMENTS, PRIMARY_TASKS)
    normalizers = (normalize_languages, normalize_token_lengths, normalize_contextual_requirements,
                   normalize_primary_tasks)
    for normalize, default, choices in zip(normalizers, DEFAULTS, full, strict=True):
        assert normalize() == default
        assert normalize([*reversed(choices), choices[-1]]) == choices
        for invalid in ([], [choices[0], "unknown"]):
            with pytest.raises(ValueError):
                normalize(invalid)
    custom = (("English",), ("16k",), ("Full",), (PRIMARY_TASKS[2],))
    assert subset_scope(*DEFAULTS) == "project_subset"
    assert subset_scope(*full) == "full"
    assert subset_scope(*custom) == "custom_subset"
    records = [
        _row("z", language="Chinese"), _row("b", token_length="16k", contextual_requirement="Full"),
        _row("x", token_length="32k"), _row("a", answer=["Oslo", "Kristiania"]),
        _row("f", token_length="16k", contextual_requirement="Full", primary_task=PRIMARY_TASKS[3],
             secondary_task=SUMMARY),
    ]
    write_json(tmp_path / DATASET_FILE, records)
    samples = load_longbench_pro(tmp_path)
    assert [s.id for s in samples] == ["b", "a", "f"]
    assert [s.id for s in load_longbench_pro(tmp_path, *full)] == ["z", "b", "x", "a", "f"]
    assert load_longbench_pro(tmp_path, *custom) == (samples[0],)
    with pytest.raises(ValueError):
        load_longbench_pro(tmp_path, token_lengths=["256k"])
    assert samples[1].answers == ("Oslo", "Kristiania")
    assert samples[1].context == records[3]["context"]
    assert format_question_suffix(samples[1]) == "\n\n\n\nCity a?"
    assert format_question_suffix(samples[1], "thinking") == "\n\n\n\nExplain a."
    with pytest.raises(ValueError):
        format_question_suffix(samples[1], "unknown")
    data = longbench_pro_data_identity(samples, tmp_path, *DEFAULTS)
    assert data["filename"] == "longbench_pro.json" and data["split"] == "test"
    assert data["samples"] == 3 and data["subset_scope"] == "project_subset"
    assert data["source_release"] == DATASET_REVISION and len(data["fingerprint"]) == 64
    records[3]["context"] = "changed"
    write_json(tmp_path / DATASET_FILE, records)
    changed = longbench_pro_data_identity(load_longbench_pro(tmp_path), tmp_path, *DEFAULTS)
    assert changed["fingerprint"] != data["fingerprint"]


@pytest.mark.parametrize("field,value", [
    ("id", ""), ("id", 1), ("context", "  "), ("language", "EN"), ("token_length", "8K"),
    ("primary_task", "QA"), ("secondary_task", "Unknown"), ("contextual_requirement", "None"),
    ("difficulty", "Medium"), ("question_thinking", ""), ("question_nonthinking", None),
    ("answer", []), ("answer", "Oslo"), ("answer", ["Oslo", " "]), ("answer", [5]),
])
def test_invalid_fields_even_outside_subset(tmp_path, field, value):
    invalid = {**_row("b", language="Chinese"), field: value}
    write_json(tmp_path / DATASET_FILE, [_row("a"), invalid])
    with pytest.raises(ValueError, match=field):
        load_longbench_pro(tmp_path)


def test_invalid_data_or_duplicate_ids(tmp_path):
    missing = _row("b")
    del missing["question_nonthinking"]
    for records in ({}, [], [1], [_row("a"), missing], [_row("a"), _row("a", language="Chinese")]):
        write_json(tmp_path / DATASET_FILE, records)
        with pytest.raises(ValueError):
            load_longbench_pro(tmp_path)


class _Reader:
    """仅替代外部生成模型，记录 worker 收到的每份正文及其全部问题。"""

    def __init__(self, settings):
        self.log = Path(settings["trace"]) / f"gpu-{os.environ['CUDA_VISIBLE_DEVICES']}.jsonl"

    def prepare_contexts(self, documents):
        prepared = []
        with self.log.open("a") as stream:
            for context, questions in documents:
                print(json.dumps([context, [asdict(q) for q in questions]]), file=stream)
                prepared.append(PreparedConversation(context, [
                    PreparedQuestion(q, q.prompt.removeprefix(context)) for q in questions
                ]))
        return prepared

    def answer_batch(self, states, questions, complete):
        for question in questions:
            qid = question.sample.id
            prediction = "  " if qid == "empty" else " Oslo \n"
            if qid == os.getenv("INVALID_PREDICTION_ID"):
                prediction = None
            complete(question, {"prediction": prediction})


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "tests") + os.pathsep + os.getenv("PYTHONPATH", ""))
    parser = argparse.ArgumentParser()
    add_evaluation_arguments(parser, tmp_path)

    def evaluate(*options):
        args = parser.parse_args([
            "--benchmark-data", str(tmp_path), "--output-id", "run",
            "--embedding-model-path", str(tmp_path / "missing"), *options,
        ])
        return run_evaluation(args, "test", {"trace": str(tmp_path)}, _Reader, "test")

    return evaluate, tmp_path / "eval/run/longbench_pro"


def _mixed_rows():
    return [
        _row("summary", context="Another passage.", token_length="16k", difficulty="Hard",
             primary_task=PRIMARY_TASKS[3], secondary_task=SUMMARY, contextual_requirement="Full"),
        _row("right"), _row("empty", token_length="16k"),
        _row("citation", context="Another passage.", difficulty="Moderate",
             primary_task=PRIMARY_TASKS[4], secondary_task=CITATION, contextual_requirement="Full",
             answer=["Oslo", "Rome"]),
        _row("wrong", answer=["Paris"]),
    ]


def test_generation_workers_and_skip_scoring(tmp_path, evaluation, monkeypatch):
    evaluate, directory = evaluation
    rows = _mixed_rows()
    write_json(tmp_path / DATASET_FILE, rows)
    with pytest.raises(FileNotFoundError, match="hf download"):
        evaluate()
    assert not list(tmp_path.glob("gpu-*.jsonl"))
    result = evaluate("--skip-scoring", "--batch-size-per-gpu", "2")
    plan = json.loads((directory / "evaluation_config.json").read_text())
    assert result["data"] == plan["data"]
    assert plan["benchmark"] == "longbench_pro" and plan["split"] == "test"
    assert plan["subset_scope"] == "project_subset" and plan["method"] == "test"
    assert plan["evaluation_mode"] == "single_greedy" and plan["prompt_mode"] == "nonthinking"
    assert plan["settings"] == {
        "trace": str(tmp_path), "system_prompt": None, "question_separator": "\n\n\n\n",
        "decoding": "greedy", "max_new_tokens": 1024,
    }
    assert plan["scoring"] == {"metric": "official_score", "source_commit": EVALUATOR_REVISION}
    assert not (directory / "scoring_config.json").exists()
    assert not (directory / "summary.json").exists()
    assert not (directory / "details.jsonl").exists()
    assert not list((directory / "progress").glob("[0-9]*.json"))
    assert _lines(directory / "predictions.jsonl") == [
        {"question_id": row["id"], "prediction": "" if row["id"] == "empty" else "Oslo"}
        for row in rows
    ]
    logs = [tmp_path / f"gpu-{i}.jsonl" for i in (0, 1)]
    documents = [doc for log in logs for doc in _lines(log)]
    assert len(documents) == len({r["context"] for r in rows}) == 2
    for context, questions in documents:
        assert questions == [
            {"id": r["id"], "prompt": context + "\n\n\n\n" + r["question_nonthinking"],
             "max_new_tokens": 1024}
            for r in rows if r["context"] == context
        ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # 模拟预测已合并而逐题文件尚未清理时中断。
    leftover = directory / "progress/0.json"
    write_json(leftover, _lines(directory / "predictions.jsonl")[0])
    assert evaluate("--resume", "--skip-scoring") == result
    assert not leftover.exists()
    assert [doc for log in logs for doc in _lines(log)] == documents
    with pytest.raises(ValueError, match="differ"):
        evaluate("--resume", "--skip-scoring", "--max-new-tokens", "20")


def test_interrupted_worker_resume_and_subprocess_scoring(tmp_path, evaluation, monkeypatch):
    evaluate, directory = evaluation
    write_json(tmp_path / DATASET_FILE, [_row("a"), _row("b"), _row("c")])
    options = ["--primary-tasks", PRIMARY_TASKS[2], "--max-new-tokens", "17"]
    monkeypatch.setenv("INVALID_PREDICTION_ID", "b")
    with pytest.raises(RuntimeError, match="b: adapter must return a string prediction"):
        evaluate(*options)
    assert json.loads((directory / "progress/0.json").read_text()) == {
        "question_id": "a", "prediction": "Oslo",
    }
    assert not (directory / "predictions.jsonl").exists()
    monkeypatch.delenv("INVALID_PREDICTION_ID")
    summary = evaluate(*options, "--resume")
    assert summary == json.loads((directory / "summary.json").read_text())
    assert summary["subset_scope"] == "custom_subset"
    assert summary["metrics"]["score"] == summary["metrics"]["pass_at_1"] == 1
    assert summary["metrics"]["samples"] == 3
    assert summary["scoring_config"]["needs_embedding"] is False
    assert summary["scoring_config"]["embedding_model"] is None
    _, (_, pending) = _lines(tmp_path / "gpu-0.jsonl")
    assert [q["id"] for q in pending] == ["b", "c"]
    assert all(q["max_new_tokens"] == 17 for q in pending)
    assert not list((directory / "progress").glob("[0-9]*.json"))


def test_standalone_scoring_moved_data_and_resume(tmp_path):
    rows = _mixed_rows()
    local = tmp_path / "local"
    local.mkdir()
    write_json(local / DATASET_FILE, rows)
    selected = (*DEFAULTS[:3], PRIMARY_TASKS[2:5])
    samples = load_longbench_pro(local, *selected)
    data = longbench_pro_data_identity(samples, "/remote", *selected)
    config = {"benchmark": "longbench_pro", "data": data}
    write_json(tmp_path / "evaluation_config.json", config)
    predictions = [
        {"question_id": r["id"], "prediction": "" if r["id"] == "empty" else "Oslo"}
        for r in rows
    ]
    path = tmp_path / "predictions.jsonl"
    first, *rest = predictions
    for invalid in (
        predictions[:-1], [*predictions, first], [*rest, first],
        [{**first, "prediction": None}, *rest], [{"question_id": "summary"}, *rest],
        [{**first, "extra": True}, *rest],
    ):
        write_jsonl(path, invalid)
        with pytest.raises(ValueError):
            score.score_run(tmp_path, data_dir=local)
    write_jsonl(path, predictions)
    scorer = Mock()
    scorer.max_cosine_similarity.return_value = 0.6
    model = tmp_path / "Qwen3-Embedding-8B"
    options = {"data_dir": local, "embedding_model_path": model}
    summary = score.score_run(tmp_path, embedding_scorer=scorer, **options)
    scorer.max_cosine_similarity.assert_called_once_with(["oslo"], "oslo")
    scoring = json.loads((tmp_path / "scoring_config.json").read_text())
    assert scoring == {
        "benchmark": "longbench_pro", "evaluator_revision": EVALUATOR_REVISION,
        "data_fingerprint": data["fingerprint"],
        "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "needs_embedding": True,
        "embedding_model": {"path": str(model.resolve()), "name": model.name},
        "summary_weights": {"semantic": 0.5, "rouge_l": 0.5},
    }
    assert summary == json.loads((tmp_path / "summary.json").read_text())
    assert summary["scoring_config"] == scoring
    details = _lines(tmp_path / "details.jsonl")
    assert [r["question_id"] for r in details] == [s.id for s in samples]
    assert [r["prediction"] for r in details] == [p["prediction"] for p in predictions]
    assert [r["scoring_succeeded"] for r in details] == [True, True, False, True, True]
    assert [r["passed"] for r in details] == [True, True, False, False, False]
    assert [r["score"] for r in details] == pytest.approx([0.8, 1, 0, 2 / 3, 0])
    assert [r["metric_name"] for r in details] == [
        "Summary", "Accuracy", "Accuracy", "F1_Score", "Accuracy",
    ]
    _check_metrics(summary["metrics"], details)

    with pytest.raises(FileExistsError):
        score.score_run(tmp_path, **options)
    # 本地没有嵌入模型，已完成的评分应直接复用。
    assert score.score_run(tmp_path, resume=True, **options) == summary
    score.main(["--run-dir", str(tmp_path), "--benchmark-data", str(local), "--resume",
                "--embedding-model-path", str(model), "--device", "cpu"])
    with pytest.raises(ValueError, match="differ"):
        score.score_run(tmp_path, True, local, tmp_path / "another-model")
    write_jsonl(path, [{**first, "prediction": "London"}, *rest])
    with pytest.raises(ValueError, match="differ"):
        score.score_run(tmp_path, resume=True, **options)
    write_jsonl(path, predictions)
    rows[0]["context"] = "changed"
    write_json(local / DATASET_FILE, rows)
    with pytest.raises(ValueError, match="differ"):
        score.score_run(tmp_path, resume=True, **options)


def _check_metrics(metrics, details):
    with pytest.raises(ValueError):
        score.summarize_scores([])
    assert metrics == score.summarize_scores(details)
    assert metrics["metric"] == "official_score"
    assert metrics["score"] == pytest.approx((0.8 + 1 + 2 / 3) / 5)
    assert metrics["pass_at_1"] == 2 / 5
    assert metrics["samples"] == 5 and metrics["failed_samples"] == 1
    assert metrics["missing_predictions"] == 0
    dimensions = metrics["dimensions"]
    assert metrics["groups"] == dimensions["contextual_requirement"] == [
        {"contextual_requirement": "Full", "samples": 2,
         "answered_samples": 2, "skipped_samples": 0, "coverage": 1,
         "score": pytest.approx((0.8 + 2 / 3) / 2), "pass_at_1": 1 / 2},
        {"contextual_requirement": "Partial", "samples": 3,
         "answered_samples": 3, "skipped_samples": 0, "coverage": 1,
         "score": 1 / 3, "pass_at_1": 1 / 3},
    ]
    assert {field: [group[field] for group in groups] for field, groups in dimensions.items()} == {
        "contextual_requirement": ["Full", "Partial"], "token_length": ["8k", "16k"],
        "primary_task": list(PRIMARY_TASKS[2:5]), "secondary_task": [QA, SUMMARY, CITATION],
        "difficulty": ["Easy", "Moderate", "Hard"], "language": ["English"],
    }
    assert [r["metric_name"] for r in dimensions["secondary_task"]] == [
        "Accuracy", "Summary", "F1_Score",
    ]
    assert [r["score"] for r in dimensions["token_length"]] == pytest.approx([(1 + 2 / 3) / 3, 0.4])
    assert [r["pass_at_1"] for r in dimensions["primary_task"]] == [1 / 3, 1, 0]
    for table, key, counts, scores in (
        ("by_requirement_and_length", "contextual_requirement", [1, 1, 2, 1], [2 / 3, 0.8, 0.5, 0]),
        ("by_task_and_length", "primary_task",
         [2, 1, 0, 1, 1, 0], [0.5, 0, None, 0.8, 2 / 3, None]),
    ):
        assert [(r[key], r["token_length"]) for r in metrics[table]] == [
            (g[key], length) for g in dimensions[key] for length in ("8k", "16k")
        ]
        assert [r["samples"] for r in metrics[table]] == counts
        assert [r["score"] for r in metrics[table]] == pytest.approx(scores)


def test_offline_download(tmp_path):
    raw, data = tmp_path / "raw", tmp_path / "benchmarks"
    source = tmp_path / "datasets/caskcsg/LongBench-Pro/resolve" / DATASET_REVISION / DATASET_FILE
    source.parent.mkdir(parents=True)
    write_json(source, [_row("original")])
    command = ["bash", ROOT / "benchmarks/scripts/download_benchmarks.sh",
               "--benchmark", "longbench_pro", "--raw-root", raw, "--data-root", data]
    env = {**os.environ, "HF_ENDPOINT": tmp_path.as_uri()}
    subprocess.run(command, check=True, env=env)
    original = raw / "longbench_pro/longbench_pro.json"
    link = data / "longbench_pro/longbench_pro.json"
    assert link.is_symlink() and not link.readlink().is_absolute()
    assert link.resolve() == original and json.loads(link.read_text()) == [_row("original")]
    link.unlink()
    write_json(source, [_row("changed")])
    subprocess.run(command, check=True, env=env)
    assert link.is_symlink() and json.loads(link.read_text()) == [_row("original")]
    original.write_text("")
    subprocess.run(command, check=True, env=env)
    assert json.loads(link.read_text()) == [_row("changed")]
