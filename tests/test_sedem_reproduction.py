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

import pytest
from safetensors.torch import load_file
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from benchmarks.comparison_runs import run_identity
from benchmarks.documents import QuestionInput, evaluate_documents
from benchmarks.longbench_pro.data import SYSTEM_PROMPT
from benchmarks.output import evaluation_directory
from reproductions.sedem import training
from reproductions.sedem.evaluation import model
from reproductions.sedem.evaluation.adapter import summarize_metrics
from reproductions.sedem.modeling import load_model, load_selector, make_config
from reproductions.sedem.windowing import window_document
from test_latentpress_reproduction import tiny_decoder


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
            str(root / stage), "--steps", "2", "--save-steps", "1", "--lr", "0.001", *options,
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
        "mean_decompressed_positions": 20, "mean_generated_tokens": 2,
        "max_new_tokens_samples": 1, "max_new_tokens_rate": 0.5,
    }
    assert summarize_metrics([], {})["mean_memory_tokens"] is None
    empty = summarize_metrics([skipped], conversations)
    assert empty["max_new_tokens_samples"] == 0 and empty["max_new_tokens_rate"] is None
    assert empty["mean_selected_blocks"] is empty["mean_generated_tokens"] is None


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


def test_scripts():
    scripts = ROOT / "reproductions/sedem/scripts"
    names = {f"eval_{task}.sh" for task in BENCHMARKS}
    names.update(f"train_{stage}.sh" for stage in ("stage1", "stage2", "selector"))
    assert {s.name for s in scripts.glob("*.sh")} == names
    for path in [*scripts.glob("*.sh"), ROOT / "reproductions/setup_eval_env.sh"]:
        assert os.access(path, os.X_OK)
        subprocess.run(["bash", "-n", str(path)], check=True)
