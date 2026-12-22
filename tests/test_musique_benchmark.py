"""验证公共 MuSiQue 输入与独立 QA 的文本、分词和评估产物对齐。"""

import argparse
from dataclasses import replace
import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from benchmarks import answer_judge, judge_score
from benchmarks.documents import QuestionInput
from benchmarks.io import write_json, write_jsonl
from benchmarks.musique.data import (
    EXTENDED_FILE, INPUT_VARIANTS, QUESTION_FORMAT, SPLIT_FILES, SYSTEM_PROMPT,
    load_musique, load_musique_with_evidence, musique_data_identity,
)
from benchmarks.musique.evaluate import add_evaluation_arguments, summarize_scores
from benchmarks.musique.extend import main as extend
from latent_working_memory.full_context.musique import _encode_document
from latent_working_memory.prompts import QAInputBuilder, qa_input_format
from latent_working_memory.v3_3_1 import ExperimentConfig
from latent_working_memory.v3_3_1.evaluation.qa import _prepare_musique
from latent_working_memory.v3_3_1.evaluation.qa_sources import ScoredRun
from latent_working_memory.v3_3_1.training.samples import QA_SYSTEM_PROMPT


def test_official_defaults_and_ext_options(tmp_path):
    parser = argparse.ArgumentParser()
    add_evaluation_arguments(parser, tmp_path)
    assert INPUT_VARIANTS == ("official", "ext")
    args = parser.parse_args([])
    assert (args.input_variant, args.max_new_tokens) == ("official", 32)
    args = parser.parse_args(["--input-variant", "ext", "--max-new-tokens", "128"])
    assert (args.input_variant, args.max_new_tokens) == ("ext", 128)
    assert SYSTEM_PROMPT == QA_SYSTEM_PROMPT
    write_jsonl(tmp_path / SPLIT_FILES["dev"], [{
        "id": "2hop_a", "question": "Which river?", "answerable": True,
        "answer": "Nile", "answer_aliases": ["The Nile"], "question_decomposition": [{}, {}],
        "paragraphs": [{"title": title, "paragraph_text": title} for title in ("B", "A")],
    }])
    sample, = load_musique("dev", tmp_path)
    assert sample.history == "Title: B\nB\n\nTitle: A\nA"
    assert sample.hops == 2 and sample.references == ("Nile", "The Nile")


def test_official_evidence_follows_history_and_stays_out_of_identity(tmp_path):
    row = {
        "id": "2hop_a", "question": "Which river?", "answerable": True,
        "answer": "Nile", "answer_aliases": [], "question_decomposition": [{}, {}],
        "paragraphs": [
            {"title": title, "paragraph_text": text, "is_supporting": support}
            for title, text, support in (
                ("河流", "尼罗河", True), ("Other", "Unused", False), ("City", "Cairo", True),
            )
        ],
    }
    path = tmp_path / SPLIT_FILES["dev"]
    write_jsonl(path, [row])
    samples = load_musique("dev", tmp_path)
    (sample, spans), = load_musique_with_evidence("dev", tmp_path)
    assert samples == (sample,) and not hasattr(sample, "supporting_spans")
    assert tuple(sample.history[a:b] for a, b in spans) == (
        "Title: 河流\n尼罗河", "Title: City\nCairo",
    )
    identity = musique_data_identity(samples, tmp_path, "dev")
    row["paragraphs"][1]["is_supporting"] = True
    write_jsonl(path, [row])
    assert identity == musique_data_identity(load_musique("dev", tmp_path), tmp_path, "dev")


@pytest.fixture
def local_tokenizer(tmp_path):
    vocab = {token: i for i, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<end>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + ' ' + m.content + '<end>' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    model_path = tmp_path / "tokenizer"
    tokenizer.save_pretrained(model_path)
    return tokenizer, model_path


def test_materialized_ext_matches_independent_qa_token_for_token(tmp_path, local_tokenizer):
    tokenizer, model_path = local_tokenizer
    paragraphs = [{"title": f"标题 {i}", "text": f"Body {i}."} for i in range(8)]
    paragraphs.append({"title": "Too large", "text": "abc " * 8300})
    rows = [{
        "id": f"2hop_{i}", "source": "musique-dev-ext", "split": "dev",
        "question": "Which river?", "answer": "Nile", "answer_aliases": ["The Nile"],
        "paragraphs": paragraphs, "supporting_indices": [2, 5], "hop_order": [5, 2],
    } for i in range(2)]
    pool = tmp_path / "dev.jsonl"
    write_jsonl(pool, rows)
    extend([
        "--pool", str(pool), "--output-dir", str(tmp_path), "--model-path", str(model_path),
    ])
    samples = load_musique("dev", tmp_path, "ext")
    annotated = load_musique_with_evidence("dev", tmp_path, "ext")
    assert tuple(sample for sample, _ in annotated) == samples
    assert samples[0].history != samples[1].history
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer), SYSTEM_PROMPT)
    config = ExperimentConfig(stage="stage_a", seed=42)
    for index, (sample, row) in enumerate(zip(samples, rows, strict=True)):
        assert sample.id == row["id"] and sample.references == ("Nile", "The Nile")
        assert sample.history.endswith("\n\n") and "Too large" not in sample.history
        assert not hasattr(sample, "supporting_spans")
        spans = annotated[index][1]
        support = ["[标题 2]\nBody 2.", "[标题 5]\nBody 5."]
        assert [sample.history[a:b] for a, b in spans] == sorted(support, key=sample.history.index)
        _, _, packed = _prepare_musique((index, row), tokenizer, config, 32768)
        context_ids = [token for chunk in packed["chunks"] for token in chunk.token_ids]
        assert sample.history == tokenizer.decode(context_ids)
        prompt = sample.history + QUESTION_FORMAT.format(question=sample.question)
        prefix, (question,) = _encode_document(
            sample.history, [QuestionInput(sample.id, prompt, 32)], builder,
        )
        assert prefix == packed["system_ids"] + context_ids
        assert question.inputs == packed["question_ids"]
    settings = {"input_variant": "ext"}
    identity = musique_data_identity(samples, tmp_path, "dev", settings)
    assert identity["filename"] == EXTENDED_FILE
    assert identity == musique_data_identity(samples, tmp_path, "dev", {**settings, "seed": 9})
    edited = (replace(samples[0], history="new"), samples[1])
    assert identity != musique_data_identity(edited, tmp_path, "dev", settings)
    write_jsonl(tmp_path / EXTENDED_FILE, [{**rows[0], "context": "  "}])
    with pytest.raises(ValueError, match="nonempty context"):
        load_musique("dev", tmp_path, "ext")


def test_build_ext_from_musique_and_reserved_wikipedia(tmp_path, local_tokenizer):
    tokenizer, model_path = local_tokenizer
    qa = tmp_path / SPLIT_FILES["dev"]
    write_jsonl(qa, [{
        "id": "2hop_a", "question": "Which river?", "answerable": True,
        "answer": "Nile", "answer_aliases": ["The Nile"],
        "question_decomposition": [
            {"paragraph_support_idx": 20, "answer": "Cairo"},
            {"paragraph_support_idx": 10, "answer": "Nile"},
        ],
        "paragraphs": [
            {"idx": 10, "title": "River", "paragraph_text": "Nile", "is_supporting": True},
            {"idx": 20, "title": "City", "paragraph_text": "Cairo", "is_supporting": True},
        ],
    }])
    wiki = tmp_path / "wikipedia.jsonl"
    write_jsonl(wiki, [{"title": f"Page {i}", "text": "river " * 280} for i in range(172)])
    excluded = tmp_path / "train.jsonl"
    write_jsonl(excluded, [{"id": "train", "paragraphs": [{"title": "Page 4"}]}])
    folder = tmp_path / "pool"
    args = ["--output-dir", str(tmp_path), "--model-path", str(model_path)]
    extend([
        "--qa", str(qa), "--wikipedia", str(wiki), "--exclude-pool", str(excluded),
        "--save-pool-dir", str(folder), *args,
    ])
    pool = folder / "dev.jsonl"
    row = json.loads(pool.read_text(encoding="utf-8"))
    assert (row["source"], row["split"], row["hop_order"]) == ("musique-dev-ext", "dev", [1, 0])
    # 固定旧协议下的入池顺序与最终正文顺序，独立检查两次随机抽样。
    assert row["token_count"] == 20323
    assert [p["title"] for p in row["paragraphs"][2:]] == [
        f"Page {i}" for i in (12, 27, 34, 71, 62, 38, 49, 171, 114, 53, 58, 121)
    ]
    (sample, spans), = load_musique_with_evidence("dev", tmp_path, "ext")
    assert [line for line in sample.history.splitlines() if line.startswith("[")] == [
        "[Page 49]", "[Page 171]", "[Page 27]", "[Page 58]", "[Page 121]", "[Page 62]",
        "[Page 53]", "[City]", "[Page 114]", "[River]", "[Page 34]", "[Page 12]", "[Page 38]",
        "[Page 71]",
    ]
    assert {sample.history[a:b] for a, b in spans} == {"[River]\nNile", "[City]\nCairo"}
    config = ExperimentConfig(stage="stage_a", seed=42)
    _, _, packed = _prepare_musique((0, row), tokenizer, config, 32768)
    assert tokenizer.encode(sample.history, add_special_tokens=False) == [
        token for chunk in packed["chunks"] for token in chunk.token_ids
    ]
    fixed = tmp_path / EXTENDED_FILE
    built = fixed.read_bytes()
    fixed.unlink()
    extend(["--pool", str(pool), *args])
    assert fixed.read_bytes() == built


@pytest.mark.parametrize("args", [
    ["--pool", "pool", "--qa", "qa"],
    ["--pool", "pool", "--wikipedia", "wiki"],
    ["--qa", "qa"],
])
def test_extend_rejects_mixed_or_incomplete_inputs(args):
    with pytest.raises(SystemExit, match="2"):
        extend(args)


@pytest.mark.parametrize("spans", [
    None, "bad", [1], [[0]], [[0, 1, 2]], [[False, 1]], [[0, 1.0]], [[-1, 1]], [[1, 1]], [[1, 4]],
])
def test_only_opt_in_loader_validates_extended_evidence(tmp_path, spans):
    row = {
        "id": "2hop_a", "source": "musique-dev-ext", "split": "dev",
        "question": "Which river?", "context": "abc", "answer": "Nile", "answer_aliases": [],
    }
    path = tmp_path / EXTENDED_FILE
    write_jsonl(path, [{**row, "supporting_spans": [[0, 3]]}])
    settings = {"input_variant": "ext"}
    samples = load_musique("dev", tmp_path, "ext")
    identity = musique_data_identity(samples, tmp_path, "dev", settings)
    assert load_musique_with_evidence("dev", tmp_path, "ext") == ((samples[0], ((0, 3),)),)
    write_jsonl(path, [row if spans is None else {**row, "supporting_spans": spans}])
    reloaded = load_musique("dev", tmp_path, "ext")
    assert identity == musique_data_identity(reloaded, tmp_path, "dev", settings)
    with pytest.raises(ValueError, match="supporting_spans"):
        load_musique_with_evidence("dev", tmp_path, "ext")


def test_ext_judgment_reuse_excludes_skips(tmp_path, monkeypatch):
    fields = {"question": "Which river?", "references": ["Nile"], "hops": 2}
    rows = [
        {**fields, "question_id": "2hop_0", "predicted_answer": "Nile",
         "score": 1, "exact_match": 1},
        {**fields, "question_id": "2hop_1", "predicted_answer": None, "status": "skipped",
         "skip_reason": "window", "score": None, "exact_match": None},
    ]
    write_jsonl(tmp_path / "details.jsonl", rows)
    write_json(tmp_path / "summary.json", {
        "method": "full-context", "benchmark": "musique", "settings": {"input_variant": "ext"},
        "data": {"fingerprint": "fixture", "samples": 2}, "metrics": summarize_scores(rows),
    })
    calls = []

    def completion(model, messages, **options):
        calls.append(json.loads(messages[-1]["content"])["prediction"])
        reply = json.dumps({"correct": True, "reason": "Same river."})
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    monkeypatch.setattr(answer_judge, "chat_completion", completion)
    metrics = judge_score.score_run(tmp_path)["metrics"]
    assert calls == ["Nile"] and metrics["coverage"] == 0.5 and metrics["score"] == 1
    run = ScoredRun.load(tmp_path, "musique")
    (key, prediction, correct, reason), = run.answers()
    assert key[:2] == ("musique-dev-ext", "2hop_0")
    assert (prediction, correct, reason) == ("Nile", True, "Same river.")
