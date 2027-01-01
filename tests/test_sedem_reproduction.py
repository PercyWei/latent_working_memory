"""用本地微型 Qwen3 验证 SeDeM 的三阶段训练、共享记忆与两段注入。"""

from contextlib import ExitStack
from importlib import import_module
import json
import math
import os
from pathlib import Path
import random
import subprocess
from unittest.mock import create_autospec

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from benchmarks.comparison_runs import run_identity
from benchmarks.documents import QuestionInput, evaluate_documents
from benchmarks.longbench_pro.data import SYSTEM_PROMPT
from benchmarks.output import evaluation_directory
from reproductions.sedem import prepare_data, training
from reproductions.sedem.evaluation import model
from reproductions.sedem.evaluation.adapter import summarize_metrics
from reproductions.sedem.modeling import load_model, load_selector, make_config
from reproductions.sedem.source.sedem.sedem.selector import (
    selection_infonce_loss, selection_margin_loss,
)
from reproductions.sedem.windowing import window_document
from test_latentpress_reproduction import tiny_decoder
from test_reproduction_tracking import mock_swanlab


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ("locomo", "longmemeval", "qasper", "musique", "longbench_qa", "babilong",
              "longbench_pro")


@pytest.fixture(scope="module", autouse=True)
def offline_cpu():
    state = random.getstate()
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setattr(torch.cuda, "is_available", lambda: False)
        yield
    random.setstate(state)


def test_prepare_stage1_token_budget(tmp_path):
    _, tok = tiny_decoder()
    tok.save_pretrained(tmp_path / "base")
    raw = tmp_path / "raw"
    raw.mkdir()
    source = raw / "train.jsonl"
    source.write_text("".join(
        json.dumps({"text": text}) + "\n"
        for text in ["  ", "ab", "A\n\nBC", "abcdefgh", "unused"]
    ))
    output = tmp_path / "prepared" / "stage1.jsonl"
    for flag, path in [("--input-dir", raw), ("--input-files", source)]:
        prepare_data.main([
            "stage1", flag, str(path), "--model-path", str(tmp_path / "base"),
            "--target-tokens", "9", "--min-tokens", "4", "--max-doc-tokens", "5",
            "--output", str(output),
        ])
        assert [json.loads(line) for line in output.read_text().splitlines()] == [
            {"text": "A\n\nBC"}, {"text": "abcde"},
        ]
        stats = json.loads(output.with_name("preparation.json").read_text())["stage1"]
        assert (stats["num_samples"], stats["num_tokens"], stats["target_tokens"]) == (2, 9, 9)


@pytest.fixture
def multihop_files(tmp_path):
    qa = {"question": "Where?", "answer": "Oslo"}
    hotpot = {
        **qa, "context": {"title": ["Other", "City"], "sentences": [["x" * 200], ["Oslo."]]},
        "supporting_facts": {"title": ["City"], "sent_id": [0]},
    }
    musique = {
        **qa, "answerable": True, "paragraphs": [
            {"title": "Other", "paragraph_text": "y" * 200, "is_supporting": False},
            {"title": "Missing", "paragraph_text": " ", "is_supporting": True},
            {"title": "City", "paragraph_text": "Oslo.", "is_supporting": True},
        ],
    }
    hotpot_path = tmp_path / "hotpot.json"
    hotpot_path.write_text(json.dumps([
        hotpot, {**hotpot, "split": "dev"}, {**hotpot, "source": "QASPER"},
    ]))
    musique_path = tmp_path / "musique.jsonl"
    musique_path.write_text("".join(json.dumps(row) + "\n" for row in [
        {**musique, "answerable": False}, musique, {**musique, "split": "test"},
    ]))
    return ["--hotpotqa-file", str(hotpot_path), "--musique-file", str(musique_path)]


def test_prepare_stage2_local_mix_and_shuffle(tmp_path, multihop_files):
    squad = tmp_path / "squad.json"
    squad.write_text(json.dumps({"data": [{"paragraphs": [{
        "context": "Tea in Paris.", "qas": [
            {"question": "Where?", "answers": [{"text": "Paris"}, {"text": "France"}]},
            {"question": "Blank?", "answers": []},
        ],
    }]}]}))
    alpaca = tmp_path / "longalpaca.json"
    alpaca.write_text("".join(json.dumps(row) + "\n" for row in [
        {"instruction": "What?", "input": "Study.", "output": "Tea."},
        {"instruction": "Paper. Now the paper ends. \nQuestion: Why?", "input": None,
         "output": "To learn."},
        {"conversations": [
            {"role": "user", "content": "Guide. Now the review guideline ends. How?"},
            {"role": "assistant", "content": "Read."},
        ]},
        {"instruction": "No document", "input": "", "output": " "},
    ]))
    output = tmp_path / "stage2.jsonl"
    args = ["stage2", *multihop_files, "--squad-file", str(squad),
            "--longalpaca-file", str(alpaca), "--output", str(output)]
    prepare_data.main(args)
    original = output.read_text()
    rows = [json.loads(line) for line in original.splitlines()]
    assert len(rows) == 6
    assert {(r["source"], r["context"], r["question"], r["answer"]) for r in rows} == {
        ("squad", "Tea in Paris.", "Where?", "Paris"),
        ("hotpotqa", "Other: " + "x" * 200 + "\n\nCity: Oslo.", "Where?", "Oslo"),
        ("musique", "City: Oslo.", "Where?", "Oslo"),
        ("longalpaca", "Study.", "What?", "Tea."),
        ("longalpaca", "Paper.", "Why?", "To learn."),
        ("longalpaca", "Guide.", "How?", "Read."),
    }
    prepare_data.main([*args, "--seed", "42"])
    assert output.read_text() == original
    prepare_data.main([*args, "--seed", "123"])
    assert output.read_text() != original
    squad.write_text(json.dumps({
        "context": "In Rome.", "question": "Where?", "answers": {"text": ["Rome"]},
    }))
    prepare_data.main([*args, "--max-per-source", "1"])
    capped = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(capped) == 4
    assert [r["answer"] for r in capped if r["source"] == "squad"] == ["Rome"]


def test_prepare_selector_evidence_blocks(tmp_path, multihop_files):
    _, tok = tiny_decoder()
    twowiki = tmp_path / "twowiki.parquet"
    context = [["Other", ["z" * 200]], ["City", ["Oslo."]]]
    pq.write_table(pa.Table.from_pylist([
        {"question": "Where?", "answer": "Oslo", "context": json.dumps(context),
         "supporting_facts": json.dumps(facts)}
        for facts in [[], [["Other", 0], ["City", 0]], [["City", 0]]]
    ]), twowiki)
    output = tmp_path / "selector.jsonl"
    prepare_data.main([
        "selector", *multihop_files, "--twowiki-file", str(twowiki), "--output", str(output),
    ])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert sorted(row["source"] for row in rows) == ["hotpotqa", "musique", "twowiki"]
    for row in rows:
        assert row["question"] == "Where?" and row["answer"] == "Oslo"
        assert row["supporting_indices"] == [1] and row["paragraphs"][1] == "City: Oslo."
        doc = window_document(tok, row)
        assert len(doc.lengths) == 2 and doc.supporting_blocks == [1]


def test_continuous_windows_and_evidence():
    _, tok = tiny_decoder()
    paragraphs = ["a" * 180, "b" * 80, "End"]
    text = "\n\n".join(paragraphs)
    # 这个 tokenizer 把双换行合为一个 token。第二段始于第 1 块，结束于第 2 块。
    expected = tok.encode(text, add_special_tokens=False)
    doc = window_document(tok, {"paragraphs": paragraphs, "supporting_indices": [1]})
    assert doc.ids == expected and doc.lengths == [128, 128, 9]
    assert doc.supporting_blocks == [1, 2]
    for spans, blocks in [([[0, 128]], [0]), ([[127, 129]], [0, 1]), ([[256, 258]], [1, 2])]:
        doc = window_document(tok, {"context": text, "supporting_spans": spans})
        assert doc.ids == expected and doc.supporting_blocks == blocks
    row = {"paragraphs": paragraphs, "answer": "End"}
    assert window_document(tok, row).supporting_blocks == [2]
    doc = window_document(tok, row, max_length=200)
    assert doc.ids == expected[:200] and doc.lengths == [128, 72] and not doc.supporting_blocks
    with pytest.raises(ValueError, match="supporting_indices"):
        window_document(tok, {"paragraphs": paragraphs, "supporting_indices": [3]})


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("sedem")
    base = root / "base"
    lm, tok = tiny_decoder()
    lm.save_pretrained(base)
    tok.save_pretrained(base)
    text = "Coffee in Oslo. " * 3
    qa = {"paragraphs": [text, "Tea in Paris."], "question": "Where?", "answer": "Paris",
          "supporting_indices": [1]}
    for stage, row, options in [
        ("stage1", {"text": text}, ["--memory-slots", "4", "--lora-r", "2", "--lora-alpha", "4"]),
        ("stage2", qa, ["--checkpoint", str(root / "stage1")]),
        ("selector", qa, ["--checkpoint", str(root / "stage2")]),
    ]:
        source = root / f"{stage}.jsonl"
        source.write_text(json.dumps(row) + "\n")
        training.main([
            stage, "--train-file", str(source), "--model-path", str(base), "--output-dir",
            str(root / stage), "--steps", "2", "--save-steps", "1", "--grad-accum", "1",
            "--lr", "0.001", "--swanlab-mode", "disabled", *options,
        ])
    return base, root / "stage2", root / "selector"


def test_training_checkpoints(paths):
    base, second, selector = paths
    config = make_config(base)
    assert (config["memory_slots"], config["compression_factor"]) == (32, 4)
    assert (config["lora_r"], config["lora_alpha"]) == (64, 128)
    assert config["hidden_size"] == 16
    assert (config["extraction_layer"], config["injection_layer"]) == (1, 1)
    for stage in ("stage1", "stage2", "selector"):
        directory = base.parent / stage
        info = json.loads((directory / "training_summary.json").read_text())
        assert (info["stage"], info["steps"], info["num_samples"]) == (stage, 2, 1)
        metrics = [json.loads(s) for s in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in metrics] == [1, 2]
        assert all(math.isfinite(r["loss"]) and r["loss"] > 0 and r["grad_norm"] > 0
                   for r in metrics)
        if stage == "selector":
            reader = load_model(base, second, torch.device("cpu"))
            module = load_selector(selector, reader)
            name = "selector.safetensors"
            prefixes = ["scorer.q_proj", "scorer.k_proj"]
        else:
            reader = load_model(base, directory, torch.device("cpu"), stage)
            module = reader
            name = "model.safetensors"
            prefixes = ["compressor.", "decompressor."]
            assert all(not p.requires_grad for p in reader.backbone.parameters())
            assert reader.backbone.config._attn_implementation == "eager"
            assert reader.decoder.config._attn_implementation == "eager"
            assert all(p.dtype == torch.float32 for p in reader.parameters())
            if stage == "stage2":
                prefixes += [f"{p}_proj.lora_B" for p in ("q", "k", "v", "o")]
                encoder_embed = reader.backbone.get_input_embeddings()
                decoder_embed = reader.decoder.get_input_embeddings()
                assert encoder_embed is not decoder_embed
                assert encoder_embed.weight is decoder_embed.weight
        weights = load_file(directory / name)
        assert weights.keys() == {k for k, p in module.named_parameters() if p.requires_grad}
        assert all(torch.equal(module.get_parameter(k), v) for k, v in weights.items())
        old = load_file(directory / "checkpoint-1" / name)
        for prefix in prefixes:
            assert any(prefix in k and not torch.equal(v, old[k]) for k, v in weights.items())


@pytest.mark.parametrize("lambda_margin", [0.0, 0.75])
def test_selector_loss_with_optional_margin(paths, tmp_path, lambda_margin):
    base, second, _ = paths
    source = base.parent / "selector.jsonl"
    args = training.parse_args([
        "selector", "--model-path", str(base), "--checkpoint", str(second),
        "--train-file", str(source), "--output-dir", str(tmp_path),
        "--selector-temperature", "0.3", "--margin", "15", "--lambda-margin", str(lambda_margin),
    ])
    objective = training.TrainingObjective(args, torch.device("cpu"))
    row = json.loads(source.read_text())
    doc = window_document(objective.tokenizer, row, objective.model.segment_length)
    observed = []
    with objective.selector.register_forward_hook(
        lambda module, inputs, output: observed.append(output[0].detach().double())
    ):
        loss = objective([row])
    scores, = observed
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[doc.supporting_blocks] = True
    infonce = selection_infonce_loss(scores, mask, temperature=0.3).float()
    margin = selection_margin_loss(scores, mask, margin=15).float()
    assert margin > 0
    torch.testing.assert_close(loss, infonce + lambda_margin * margin)
    components = objective._last_components
    assert all(not value.requires_grad for value in components.values())
    torch.testing.assert_close(components["loss_infonce"], infonce)
    torch.testing.assert_close(components["loss_margin"], margin if lambda_margin else margin * 0)


def test_training_loss_metrics(paths):
    base, second, selector = paths
    stage1_weights = {"loss_next_token": 1.0, "loss_rec": 1.0, "loss_tok": 0.0, "loss_distill": 0.5}
    stage2_weights = {"loss_next_token": 1.0, "loss_rec": 0.25, "loss_tok": 0.0}
    for directory, terms, max_length in [
        (base.parent / "stage1", stage1_weights, 1536),
        (second, stage2_weights, 4096),
        (selector, {"loss_infonce": 1.0, "loss_margin": 0.5}, 4096),
    ]:
        info = json.loads((directory / "training_summary.json").read_text())
        assert info["max_length"] == max_length
        assert info["distill_loss_weight"] == terms.get("loss_distill", 0.0)
        if directory.name != "selector":
            assert info["rec_loss_weight"] == terms["loss_rec"]
            assert info["ctx_token_loss_weight"] == 0.0
        for line in (directory / "metrics.jsonl").read_text().splitlines():
            record = json.loads(line)
            assert {k for k in record if k.startswith("loss_")} == terms.keys()
            assert all(math.isfinite(record[k]) for k in terms)
            if directory.name != "selector":
                assert record["loss_tok"] == 0.0
            expected = sum(weight * record[k] for k, weight in terms.items())
            assert record["loss"] == pytest.approx(expected)


def test_sedem_swanlab_training(paths, tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    base, _, _ = paths
    output = tmp_path / "experiment" / "stage1"
    training.main([
        "stage1", "--model-path", str(base), "--train-file", str(base.parent / "stage1.jsonl"),
        "--output-dir", str(output), "--memory-slots", "4", "--steps", "2", "--grad-accum", "2",
        "--swanlab-tags", "study:reconstruction",
    ])
    init.assert_called_once()
    options = init.call_args.kwargs
    assert options["project"] == "sedem-reproduction"
    assert options["name"] == "experiment_stage1"
    assert options["group"] == "sedem_stage1"
    assert options["job_type"] == "train"
    assert options["tags"] == [
        "method:sedem", "scope:reproduction", "stage:stage1", "study:reconstruction",
    ]
    assert options["resume"] == "never"
    assert options["config"]["effective_batch_size"] == 2
    assert options["config"]["model_path"] == str(base)
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    calls = init.return_value.log.call_args_list
    assert [row["step"] for row in rows] == [1, 2]
    for row, logged in zip(rows, calls, strict=True):
        assert row["step_seconds"] > 0
        assert "peak_memory_gib" not in row
        assert logged.kwargs == {"step": row["step"]}
        assert logged.args[0] == {
            **{f"train/{key}": row[key] for key in (
                "loss", "loss_next_token", "loss_rec", "loss_tok", "loss_distill",
                "grad_norm", "lr",
            )},
            "resources/elapsed_seconds": row["elapsed_seconds"],
            "resources/step_seconds": row["step_seconds"],
        }


def test_training_injection_matches_full_logits_and_gradients(paths):
    base, _, _ = paths
    reader = load_model(base, base.parent / "stage1", torch.device("cpu"), "stage1").train()
    doc = window_document(reader.tokenizer, {"text": "Coffee in Oslo."}, reader.segment_length)
    memory = reader.decompress(reader.encode_document(doc)[0], len(doc.ids))
    text = reader.prompt_embeddings(doc.ids[3:8], token=0)
    layer = reader._injection_layer
    expected_text, full = reader.forward_with_injection(
        text, memory, layer, return_decomp_logits=True,
    )
    expected_loss = F.cross_entropy(full[0, :-1].float(), torch.tensor(doc.ids[1:]))
    widths = []
    with reader.backbone.lm_head.register_forward_pre_hook(
        lambda module, inputs: widths.append(inputs[0].size(1))
    ):
        logits, loss = reader.forward_training_injection(
            text, memory, layer, doc.ids, tok_chunk_size=4,
        )
    assert widths == [text.size(1), 4, 4, 4, 2]
    torch.testing.assert_close(logits, expected_text)
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(
        torch.autograd.grad(loss, memory)[0], torch.autograd.grad(expected_loss, memory)[0],
    )
    with torch.no_grad():
        _, short = reader.forward_training_injection(text, memory, layer, doc.ids[:1])
        assert short is None


@torch.no_grad()
def test_teacher_slice_uses_frozen_backbone(paths):
    base, second, _ = paths
    reader = load_model(base, second, torch.device("cpu")).eval()
    ids = reader.tokenizer.encode("Coffee in Oslo.", add_special_tokens=False) + [reader.eos_id]
    start, width = 4, 6
    expected = reader.backbone(torch.tensor([ids])).logits[:, start:start + width]
    widths = []
    with reader.backbone.lm_head.register_forward_pre_hook(
        lambda module, inputs: widths.append(inputs[0].size(1))
    ):
        actual = reader.teacher_logits_slice(ids, start, width)
    assert widths == [width]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("tail", [3, 7])
def test_raw_reconstruction_matches_upstream_segment_mean(paths, tail):
    base, _, _ = paths
    reader = load_model(base, base.parent / "stage1", torch.device("cpu"), "stage1")
    width = reader.segment_length
    doc = window_document(reader.tokenizer, {"text": "X" * width + "Y" * tail}, width)
    bank, hidden, _ = reader.encode_document(doc)
    raw = reader.decompress_raw(bank, len(doc.ids))
    actual = training._hidden_state_reconstruction_loss(
        raw, hidden, doc.lengths, reader.memory_slots,
    )
    expected = reader.hidden_state_reconstruction_loss(
        bank.reshape(1, -1, reader.dim), hidden.reshape(1, -1, reader.dim),
        len(doc.lengths), width, len(doc.ids),
    )
    torch.testing.assert_close(actual, expected)


def test_distillation_matches_upstream_window_alignment(paths):
    base, _, _ = paths
    reader = load_model(base, base.parent / "stage1", torch.device("cpu"), "stage1")
    reader.distill_loss_weight = 1.0
    reader.distill_temperature = 2.5
    reader._fwd_step = 0
    doc = window_document(reader.tokenizer, {"text": "Coffee in Oslo."}, reader.segment_length)
    memory = reader.decompress(reader.encode_document(doc)[0], len(doc.ids))
    start, width = 3, 6
    target = [*doc.ids[start:start + width], reader.eos_id]
    teacher_ids = [*doc.ids, reader.eos_id]
    text = reader.prompt_embeddings(target, token=0)
    student = reader.forward_with_injection(text, memory, reader._injection_layer)
    expected = reader.distillation_loss(
        student, torch.tensor([teacher_ids]), torch.tensor([[-100, *target]]),
        teacher_offset=torch.tensor([start]),
    )
    actual = training._distillation_loss(
        student[:, 1:1 + width], reader.teacher_logits_slice(teacher_ids, start, width),
        reader.distill_temperature,
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("learned", [False, True])
def test_shared_bank_and_mixed_skips(paths, learned):
    base, second, selector = paths
    settings = model.checkpoint_settings(base, second, selector if learned else None, top_k=2)
    adapter = model.load_adapter(settings)
    reader = adapter.model
    history = "A" * 16 + "B" * 16 + "C" * 5
    questions = [QuestionInput("a", history + "\n\nFirst?", 2),
                 QuestionInput("skip", history + "\n\nSecond?", adapter.window),
                 QuestionInput("b", history + "\n\nThird?", 2)]
    calls, results = [], {}

    def observe(name, module):
        def record(mod, args):
            calls.append(name)
        stack.enter_context(module.register_forward_pre_hook(record))

    with ExitStack() as stack:
        observe("encoder", reader.backbone)
        observe("early", reader.backbone.model.layers[0])
        observe("unused", reader.backbone.model.layers[1])
        observe("compress", reader.compressor)
        observe("decompress", reader.decompressor)
        observe("decoder", reader._get_decoder_internals()[0][0])
        if learned:
            observe("keys", adapter.selector.scorer.k_proj)
        evaluate_documents([(history, questions)], adapter, 2,
                           lambda q, a, stats: results.update({q.id: (a, stats)}))
        assert list(results) == ["a", "skip", "b"]
        assert calls.count("encoder") == calls.count("early") == calls.count("compress") == 1
        assert "unused" not in calls
        assert calls.count("keys") == int(learned)
        assert calls.count("decompress") == 2
        assert results["skip"][0]["skip_reason"] == "model_window_exceeded"
        for key in ("a", "b"):
            answer, stats = results[key]
            assert stats == {"context_tokens": 37, "num_blocks": 3, "memory_tokens": 12,
                             "segment_length": 16, "memory_slots": 4, "compression_factor": 4}
            assert answer["selected_blocks"] == (2 if learned else 3)
            assert answer["decompressed_positions"] in ((21, 32) if learned else (37,))
            assert isinstance(answer["prediction"], str) and answer["generation_seconds"] >= 0
            assert answer["stop_reason"] in ("eos", "max_new_tokens")
            assert answer["generated_tokens"] == len(answer["generated_token_ids"]) > 0
        calls.clear()
        evaluate_documents([(history, [questions[1]])], adapter, 1,
                           lambda q, a, stats: results.update({q.id: (a, stats)}))
        assert calls.count("encoder") == int(learned)
        assert not {"decoder", "decompress"}.intersection(calls)
        assert results["skip"][0]["prediction"] is None


@torch.inference_mode()
def test_joint_encoding_matches_independent_causal_rows(paths):
    adapter = model.load_adapter(model.checkpoint_settings(*paths, top_k=1))
    reader = adapter.model
    history = "A" * 16 + "B" * 16 + "short"
    question = "Which paragraph is short?"
    doc, = adapter.prepare_contexts([
        (history, [QuestionInput("a", history + "\n\n" + question, 2)]),
    ])

    def extract(text):
        ids = reader.tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
        output = reader.backbone(ids, output_hidden_states=True, use_cache=False)
        return output.hidden_states[reader.extraction_layer]

    independent = [extract(history[i:i + 16]) for i in range(0, len(history), 16)]
    padded = torch.nn.utils.rnn.pad_sequence([h[0] for h in independent], batch_first=True)
    expected = reader.compressor(padded)
    torch.testing.assert_close(doc.state, expected)
    scores = adapter.selector(extract(question), expected[None])
    picked = scores.argmax().item()
    inputs = doc.questions[0].inputs
    assert inputs.indices == [picked]
    assert inputs.statistics["decompressed_positions"] == independent[picked].size(1)


@torch.inference_mode()
def test_longbench_pro_and_tail_at_window_boundary(paths):
    base, second, selector = paths
    settings = model.checkpoint_settings(base, second, selector / "selector.safetensors")
    adapter = model.load_adapter({**settings, "system_prompt": SYSTEM_PROMPT})
    history = "X" * 19
    task = "\n\n\n\nAnswer."
    ids = adapter.tokenizer.encode("user|" + task + "|assistant|", add_special_tokens=False)
    adapter.window = 19 + 1 + len(ids) + 2
    questions = [QuestionInput(str(b), history + task, b) for b in (2, 3)]
    doc, = adapter.prepare_contexts([(history, questions)])
    assert doc.state.shape == (2, 4, 16)
    before = doc.state.clone()
    first, other = doc.questions
    assert first.inputs.ids == ids and first.inputs.indices == [0, 1]
    assert first.inputs.statistics["decompressed_positions"] == 19
    assert first.inputs.statistics["prompt_tokens"] == adapter.window - 2
    assert other.inputs["skip_reason"] == "model_window_exceeded"
    answers = []
    adapter.answer_batch([doc.state] * 2, doc.questions, lambda q, a: answers.append(a))
    assert len(answers) == 2 and torch.equal(doc.state, before)
    assert answers[1]["status"] == "skipped"


@torch.inference_mode()
@pytest.mark.parametrize("attention", ["eager", "sdpa", "flash_attention_2"])
def test_injection_masks_cache_and_greedy_parity(paths, attention, monkeypatch):
    base, second, _ = paths
    reader = load_model(base, second, torch.device("cpu")).eval()
    window = window_document(reader.tokenizer, {"context": "Sample."}, reader.segment_length)
    memory = reader.decompress(reader.encode_document(window)[0], len(window.ids))
    layer = reader._injection_layer
    layers = reader._get_decoder_internals()[0]
    text = reader.prompt_embeddings([7, 13, 15, 20], 1)
    seen = []

    def observe(module, args, kwargs):
        mask = kwargs["attention_mask"]
        seen.append((module.self_attn.layer_idx, args[0].size(1)))
        if attention == "flash_attention_2":
            assert mask is None
        else:
            assert mask.ndim == 4 and mask.shape[:2] == (1, 1)
            rows, cols = mask.shape[-2:]
            expected = torch.arange(cols)[None] > torch.arange(cols - rows, cols)[:, None]
            assert torch.equal(mask[0, 0] < 0, expected)

    # 只替换 CPU 不具备的外部 FA2 内核，用 HF eager 执行同一右下对齐的因果计算。
    def causal_flash(module, query, key, value, attention_mask, **kwargs):
        assert attention_mask is None
        rows, cols = query.size(-2), key.size(-2)
        mask = query.new_full((rows, cols), -torch.inf).triu(cols - rows + 1)
        return eager_attention_forward(module, query, key, value, mask[None, None], **kwargs)

    if attention == "flash_attention_2":
        monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, attention, causal_flash)
    reader.decoder.config._attn_implementation = attention
    with ExitStack() as stack:
        for block in layers:
            stack.enter_context(block.register_forward_pre_hook(observe, with_kwargs=True))
        reference = reader.forward_with_injection(text, memory, layer, inference_only=True)
        assert seen == [(0, 5), (1, 12), (2, 12)]
        seen.clear()
        prefill, _, _ = reader.forward_with_injection_cached(text, memory, layer)
        assert seen == [(0, 5), (1, 12), (2, 12)]
        torch.testing.assert_close(prefill, reference, rtol=0, atol=0)
        seen.clear()
        logits, first, second = reader.forward_with_injection_cached(
            text, memory, layer, prefill_chunk_size=3,
        )
        assert max(n for _, n in seen) == 3
        for _ in range(4):
            assert first.get_seq_length(0) == text.size(1)
            assert second.get_seq_length(layer) == memory.size(1) + text.size(1)
            full = reader.forward_with_injection(text, memory, layer)[:, -1:]
            torch.testing.assert_close(logits, full, atol=1e-6, rtol=1e-6)
            token = logits.argmax(-1)
            assert torch.equal(token, full.argmax(-1))
            new = reader._decoder_embed_tokens(token)
            logits, first, second = reader.forward_with_injection_cached(
                new, memory, layer, first, second, text.size(1),
            )
            text = torch.cat([text, new], dim=1)


def test_metrics():
    conversations = {"a": {"context_tokens": 32, "memory_tokens": 8},
                     "b": {"context_tokens": 8, "memory_tokens": 4}}
    skipped = {"status": "skipped", "selected_blocks": 100, "decompressed_positions": 1600}
    records = [{"generated_tokens": 3, "stop_reason": "max_new_tokens", "selected_blocks": 2,
                "decompressed_positions": 32}, skipped,
               {"generated_tokens": 1, "stop_reason": "eos", "selected_blocks": 1,
                "decompressed_positions": 8}]
    assert summarize_metrics(records, conversations) == {
        "mean_memory_tokens": 6, "mean_retention_ratio": 0.375, "mean_selected_blocks": 1.5,
        "mean_decompressed_positions": 20, "mean_generated_tokens": 2, "mean_ecr": None,
        "max_new_tokens_samples": 1, "max_new_tokens_rate": 0.5,
    }
    assert summarize_metrics([], {})["mean_memory_tokens"] is None
    assert summarize_metrics([], {})["mean_ecr"] is None
    empty = summarize_metrics([skipped], conversations)
    assert empty["max_new_tokens_samples"] == 0 and empty["max_new_tokens_rate"] is None
    assert empty["mean_selected_blocks"] is empty["mean_generated_tokens"] is None
    assert empty["mean_ecr"] is None


def test_ecr_uses_decompressed_positions_per_question():
    a = {"context_tokens": 24, "memory_tokens": 8}
    b = {"context_tokens": 48, "memory_tokens": 12}
    full = summarize_metrics([{"context": a, "decompressed_positions": 24}], {"a": a})
    assert full["mean_ecr"] == 1.0

    top_k = summarize_metrics([
        {"dataset": "qasper", "context": a, "decompressed_positions": 16},
        {"dataset": "qasper", "context": a, "decompressed_positions": 8},
        {"dataset": "hotpotqa", "context": b, "decompressed_positions": 16},
        {"dataset": "musique", "context": b, "decompressed_positions": 16, "status": "skipped"},
    ], {"a": a, "b": b})
    assert top_k["mean_ecr"] == (24 / 16 + 24 / 8 + 48 / 16) / 3
    assert top_k["ecr_by_dataset"] == {"qasper": 2.25, "hotpotqa": 3.0, "musique": None}


@pytest.mark.parametrize("name", BENCHMARKS)
@pytest.mark.parametrize("learned", [False, True])
def test_entrypoints_and_identity(paths, name, learned, monkeypatch):
    base, second, selector = paths
    entry = import_module(f"reproductions.sedem.evaluation.eval_{name}")
    # 公共调度器会启动 GPU worker 和外部裁判，这里只验证调用契约。
    launch = create_autospec(entry.run_evaluation)
    monkeypatch.setattr(entry, "run_evaluation", launch)
    options = ["--selector-checkpoint", str(selector)] if learned else []
    entry.main(["--model-path", str(base), "--checkpoint", str(second), *options])
    launch.assert_called_once()
    args, method, settings, factory = launch.call_args.args
    assert method == "sedem" and factory is model.load_adapter
    assert settings["selection_mode"] == ("learned" if learned else "off")
    assert settings["top_k"] == 8 and settings["prefill_chunk_size"] == 4096
    assert settings["attention_implementation"] == "eager" and not settings["mixed_precision"]
    assert args.output_root == ROOT / "artifacts/reproductions/sedem"
    kwargs = launch.call_args.kwargs
    label = "k8_m4_c4" if learned else "all_m4_c4"
    assert kwargs == {"output_name": label, "checkpoint_name": second.name,
                      "summarize_method": summarize_metrics}
    directory = evaluation_directory(args, name, label, second.name)
    assert directory == args.output_root / "eval" / second.name / f"{label}_{name}"
    order = (0, 8, 4, 4) if learned else (1, 0, 4, 4)
    assert run_identity({"method": method, "settings": settings}) == (
        str(second), second.name, order, label,
    )


def test_prepare_data_defaults_and_local_sources(tmp_path, monkeypatch):
    assert (
        prepare_data.parse_args(["stage1", "--model-path", "m"]).output
        == Path("data/reproductions/sedem/stage1/train.jsonl")
    )
    for stage in ("stage2", "selector"):
        assert (
            prepare_data.parse_args([stage]).output
            == Path("data/reproductions/sedem") / stage / "train.jsonl"
        )
    script = (ROOT / "reproductions/sedem/scripts/prepare_data.sh").read_text()
    assert 'HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"' in script
    monkeypatch.chdir(tmp_path)
    for source in prepare_data.LOCAL_SOURCES:
        assert prepare_data._local_source(source) is None
    parquet = Path("data/raw/squad/plain_text/train-00000-of-00001.parquet")
    parquet.parent.mkdir(parents=True)
    parquet.write_bytes(b"p")
    assert prepare_data._local_source("squad") is None
    official = Path("data/raw/squad/train-v1.1.json")
    official.write_text("{}")
    assert prepare_data._local_source("squad") == official


def test_scripts():
    scripts = ROOT / "reproductions/sedem/scripts"
    names = {f"eval_{task}.sh" for task in BENCHMARKS}
    names.update(f"train_{stage}.sh" for stage in ("stage1", "stage2", "selector"))
    names.add("prepare_data.sh")
    assert {s.name for s in scripts.glob("*.sh")} == names
    for path in [*scripts.glob("*.sh"), ROOT / "reproductions/setup_eval_env.sh"]:
        assert os.access(path, os.X_OK)
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_qwen3_wider_attention_training_and_generation(tmp_path):
    _, tok = tiny_decoder()
    config = Qwen3Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, attention_bias=False,
        tie_word_embeddings=True, max_position_embeddings=2048, eos_token_id=tok.eos_token_id,
    )
    base = tmp_path / "base"
    Qwen3ForCausalLM(config).save_pretrained(base)
    tok.save_pretrained(base)
    paragraphs = ["Coffee in Oslo. " * 2, "Tea in Paris."]
    history = "\n\n".join(paragraphs)
    qa = {"question": "Where is the tea?", "answer": "Paris"}
    for stage, row, options in [
        ("stage1", {"text": history},
         ["--memory-slots", "4", "--lora-r", "2", "--lora-alpha", "4"]),
        ("stage2", {**qa, "context": history}, ["--checkpoint", str(tmp_path / "stage1")]),
        ("selector", {**qa, "paragraphs": paragraphs, "supporting_indices": [1]},
         ["--checkpoint", str(tmp_path / "stage2")]),
    ]:
        source = tmp_path / f"{stage}.jsonl"
        source.write_text(json.dumps(row) + "\n")
        training.main([
            stage, "--model-path", str(base), "--train-file", str(source), "--steps", "1",
            "--grad-accum", "1", "--output-dir", str(tmp_path / stage),
            "--swanlab-mode", "disabled", *options,
        ])
        metric = json.loads((tmp_path / stage / "metrics.jsonl").read_text())
        assert math.isfinite(metric["loss"]) and metric["grad_norm"] > 0 and metric["lr"] > 0

    adapter = model.load_adapter(model.checkpoint_settings(
        base, tmp_path / "stage2", tmp_path / "selector", top_k=1, prefill_chunk_size=8,
    ))
    decoder = adapter.model.decoder
    assert decoder.get_input_embeddings().weight is decoder.get_output_embeddings().weight
    attention = adapter.model._get_decoder_internals()[0][0].self_attn
    assert attention.q_proj.weight.shape == (128, 64)
    assert attention.o_proj.weight.shape == (64, 128)
    question = QuestionInput("tea", history + "\n\n" + qa["question"], 2)
    answers = []
    evaluate_documents([(history, [question])], adapter, 1, lambda q, a, stats: answers.append(a))
    answer, = answers
    assert answer["selected_blocks"] == 1
    assert 0 < answer["generated_tokens"] == len(answer["generated_token_ids"]) <= 2


def test_parse_args_stage_defaults(paths, tmp_path, monkeypatch):
    base, second, _ = paths
    source = base.parent / "stage1.jsonl"
    expected = {
        "stage1": (1536, 3e-4, 1.0, 0.0, 0.5, []),
        "stage2": (4096, 5e-5, 0.25, 0.0, 0.0, ["--checkpoint", str(base.parent / "stage1")]),
        "selector": (4096, 1e-3, 0.25, 0.0, 0.0, ["--checkpoint", str(second)]),
    }
    for stage, (max_len, lr, rec_w, tok_w, distill_w, extra) in expected.items():
        for world_size, grad_accum in (("1", 8), ("2", 4)):
            monkeypatch.setenv("WORLD_SIZE", world_size)
            args = training.parse_args([
                stage, "--model-path", str(base), "--train-file", str(source),
                "--output-dir", str(tmp_path / stage), *extra,
            ])
            assert args.max_length == max_len
            assert args.lr == lr
            assert args.rec_loss_weight == rec_w
            assert args.ctx_token_loss_weight == tok_w
            assert args.distill_loss_weight == distill_w
            assert args.grad_accum == grad_accum
            assert args.swanlab_project == "sedem-reproduction"
            assert args.swanlab_mode == "online"

    with pytest.raises(SystemExit):
        training.parse_args([
            "stage1", "--model-path", str(base), "--train-file", str(source),
            "--output-dir", str(tmp_path / "bad"), "--batch-size", "0",
        ])

    tok_args = training.parse_args([
        "stage1", "--model-path", str(base), "--train-file", str(source),
        "--output-dir", str(tmp_path / "tok"), "--memory-slots", "4",
        "--ctx-token-loss-weight", "1.0",
    ])
    objective = training.TrainingObjective(tok_args, torch.device("cpu"))
    loss = objective([json.loads(source.read_text())])
    loss_tok = objective._last_components["loss_tok"]
    assert torch.isfinite(loss) and torch.isfinite(loss_tok) and loss_tok > 0
