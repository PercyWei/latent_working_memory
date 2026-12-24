"""在 CPU 上用微型 Qwen3 和原版 simple 编码器核对 LatentPress。"""

import argparse
import ast
import json
from math import ceil, isfinite
from pathlib import Path
import random
from string import printable
import subprocess
import sys

import pytest
from safetensors.torch import load_file, save_file
from streamlit.testing.v1 import AppTest
from tokenizers import Tokenizer, decoders, models, processors
import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import comparison_runs
from benchmarks.data import LOCOMO_COMMIT
from benchmarks.documents import QuestionInput
from benchmarks.locomo.records import summarize
from latent_working_memory.prompts import qa_input_format
from latent_working_memory.v3_3.exploration.backends import LatentPressBackend, load_backend
from reproductions.latentpress import training
from reproductions.latentpress.evaluation import dashboard, model
from reproductions.latentpress.evaluation.locomo_adapter import summarize_metrics
from reproductions.latentpress.modeling import LatentPressCompressor
from reproductions.latentpress.source.latentpress.softtoken.compressor import (
    SoftTokenCompressor, _make_causal_mask,
)
from test_reproduction_tracking import assert_training_run, mock_swanlab


@pytest.fixture
def download_command(tmp_path, monkeypatch):
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/sh\nexit 1\n")
    curl.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    return [Path(training.__file__).parent / "scripts/download_data.sh", "--output-dir", tmp_path / "out"]


@pytest.mark.parametrize("option,code", [("--help", 0), ("--unknown", 2)])
def test_download_data_options(download_command, option, code):
    result = subprocess.run([*download_command, option], capture_output=True)
    assert result.returncode == code


def test_download_skips_existing_train_file(tmp_path, download_command):
    assert training.TRAIN_FILE == Path("data/reproductions/latentpress/longbench_sourceqa_train_balanced.json")
    destination = tmp_path / "out" / training.TRAIN_FILE.name
    destination.parent.mkdir()
    destination.write_text("[]")
    result = subprocess.run(download_command, check=True, capture_output=True, text=True)
    assert f"已存在，跳过下载：{destination}" in result.stdout


@pytest.mark.parametrize("dataset", ["ultrachat", "all"])
def test_download_skips_selected_datasets(tmp_path, download_command, dataset):
    assert training.ULTRACHAT_TRAIN_FILE == Path("data/reproductions/latentpress/ultrachat_train.json")
    output = tmp_path / "out"
    output.mkdir()
    files = [output / training.ULTRACHAT_TRAIN_FILE.name]
    if dataset == "all":
        files.append(output / training.TRAIN_FILE.name)
    for path in files:
        path.write_text("[]")
    result = subprocess.run([*download_command, "--dataset", dataset], check=True,
                            capture_output=True, text=True)
    for path in files:
        assert f"已存在，跳过下载：{path}" in result.stdout


def test_download_rejects_unknown_dataset(download_command):
    result = subprocess.run([*download_command, "--dataset", "unknown"], capture_output=True)
    assert result.returncode == 2


@torch.random.fork_rng(devices=[])
def tiny_decoder(attention="eager"):
    torch.random.default_generator.manual_seed(42)
    vocab = {s: i for i, s in enumerate(["<pad>", "<eos>", *printable, "\n\n"])}
    raw = Tokenizer(models.BPE(vocab, [("\n", "\n")], unk_token="<pad>"))
    raw.decoder = decoders.Fuse()
    raw.post_processor = processors.TemplateProcessing(
        single="$A <eos>", special_tokens=[("<eos>", 1)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>",
        chat_template=(
            "{% for m in messages %}{{ m.role + '|' + m.content + '|' }}{% endfor %}"
            "{% if add_generation_prompt %}assistant|{% endif %}"
            "{% if enable_thinking is not false %}think{% endif %}"
        ),
    )
    config = Qwen3Config(
        hidden_size=16, intermediate_size=24, num_hidden_layers=3, head_dim=8,
        num_attention_heads=2, num_key_value_heads=2, vocab_size=len(tokenizer),
        attn_implementation=attention, max_position_embeddings=2048,
    )
    return Qwen3ForCausalLM(config).eval(), tokenizer


def test_only_fp32_head_updates_through_frozen_bf16_decoder():
    decoder, _ = tiny_decoder()
    decoder.bfloat16()
    original = {name: p.detach().clone() for name, p in decoder.named_parameters()}
    comp = LatentPressCompressor(decoder).train()
    assert comp.adapter.training and comp.gate.training and not decoder.training
    assert comp.embed_tokens is decoder.model.embed_tokens
    assert comp.rotary_emb is decoder.model.rotary_emb
    assert list(comp.layers) == list(decoder.model.layers[:2])
    trainable = {name: p for name, p in comp.named_parameters() if p.requires_grad}
    assert set(trainable) == {"adapter.weight", "gate.weight", "gate.bias"}
    assert all(p.dtype == torch.float32 for p in trainable.values())
    assert torch.equal(comp.adapter.weight, torch.eye(16))
    assert torch.count_nonzero(comp.gate.weight) == 0 and comp.gate.bias.item() == -2
    before = {name: p.detach().clone() for name, p in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-4)
    slots = comp.encode(torch.arange(19)[None])
    assert slots.dtype == torch.bfloat16 and slots.shape == (1, 3, 16)
    decoder(inputs_embeds=slots).logits[0, -1, 3].float().backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) for p in trainable.values())
    optimizer.step()
    assert all(not torch.equal(p, before[name]) for name, p in trainable.items())
    for name, p in decoder.named_parameters():
        assert not p.requires_grad and p.grad is None and torch.equal(p, original[name])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("padding", [None, "right", "left"])
@torch.inference_mode()
def test_causal_visibility_and_slots_match_upstream(dtype, attention, padding):
    decoder, _ = tiny_decoder(attention)
    decoder.to(dtype)
    comp = LatentPressCompressor(decoder, factor=4)
    upstream = SoftTokenCompressor(decoder, factor=4)
    ids = torch.arange(22).reshape(2, 11)
    mask = torch.ones_like(ids)
    if padding == "right":
        mask[1, -3:] = 0
    elif padding == "left":
        mask[1, :3] = 0
    seen = []

    def capture(_module, _args, kwargs):
        seen.append(kwargs["attention_mask"])

    with comp.layers[0].register_forward_pre_hook(capture, with_kwargs=True):
        slots = comp.encode(ids, mask)
    [actual] = seen
    expected = _make_causal_mask(mask, decoder.dtype)
    if actual is None:
        # 无 padding 时 SDPA 直接使用内置因果约束。
        assert attention == "sdpa" and not padding
    else:
        if actual.dtype == torch.bool:
            # 无填充时，布尔因果掩码可逐项转换为等价加法偏置。
            assert attention == "sdpa" and not padding
            actual = torch.where(actual, torch.zeros_like(expected), torch.finfo(dtype).min)
        torch.testing.assert_close(actual.expand_as(expected), expected, rtol=0, atol=0)
    torch.testing.assert_close(slots, upstream.encode(ids, mask), rtol=0, atol=0)


@pytest.mark.parametrize("padding", [False, True])
def test_flash_attention_receives_no_quadratic_mask_on_cpu(padding):
    decoder, _ = tiny_decoder()
    comp = LatentPressCompressor(decoder)
    decoder.config._attn_implementation = "flash_attention_2"
    ids = torch.arange(16).reshape(2, 8)
    mask = torch.ones_like(ids)
    if padding:
        mask[1, -1] = 0

    class BeforeAttention(Exception):
        pass

    def inspect_mask(_module, _args, kwargs):
        # 只执行真实的 FA2 掩码构造，在调用 CUDA 内核之前停止。
        causal = kwargs["attention_mask"]
        if padding:
            assert torch.equal(causal, mask)
        else:
            assert causal is None
        raise BeforeAttention

    with comp.layers[0].register_forward_pre_hook(inspect_mask, with_kwargs=True):
        with pytest.raises(BeforeAttention):
            comp.encode(ids, mask)


@pytest.mark.parametrize("window,limit,batches", [
    (8, 2, [(2, 8), (2, 8), (1, 8), (1, 3)]),
    (8, 0, [(5, 8), (1, 3)]),
    (0, 2, [(1, 43)]),
])
@torch.inference_mode()
def test_window_batches_and_zero_padded_tail_match_encode_long(window, limit, batches):
    decoder, _ = tiny_decoder()
    comp = LatentPressCompressor(decoder, factor=4)
    upstream = SoftTokenCompressor(decoder, factor=4)
    ids = torch.arange(43)[None]
    shapes = []

    def capture(_module, args):
        shapes.append(tuple(args[0].shape))

    with comp.embed_tokens.register_forward_pre_hook(capture):
        slots = comp.encode_windowed(ids, window=window, max_encode_batch_size=limit)
    assert shapes == batches and slots.shape == (1, ceil(43 / 4), 16)
    expected = upstream.encode_long(ids, window=window) if window else upstream.encode(ids)
    torch.testing.assert_close(slots, expected, rtol=1e-6, atol=1e-8)
    with pytest.raises(ValueError, match="window"):
        comp.encode_windowed(ids, window=7)


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    decoder, tokenizer = tiny_decoder()
    path = tmp_path / "tiny"
    decoder.save_pretrained(path)
    tokenizer.save_pretrained(path)
    # 按 BF16 直接加载，保留 Qwen3 以 FP32 计算的 RoPE 频率。
    decoder = Qwen3ForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
    )
    return path, decoder, tokenizer


@torch.inference_mode()
def upstream_answer_ce(decoder, tokenizer, passage, qas):
    """按上游的 chat 模板和 teacher forcing 位置，独立计算初始两条 QA 的平均损失。"""
    upstream = SoftTokenCompressor(decoder)
    slots = upstream.encode(tokenizer(passage, return_tensors="pt").input_ids)
    instruction = ("\n\nAnswer the question using only the conversation above. "
                   "Give a short answer.\nQuestion: ")
    losses = []
    for qa in qas:
        prompt = tokenizer.encode("user|", add_special_tokens=False)
        suffix = tokenizer.encode(instruction + qa["q"] + "|assistant|", add_special_tokens=False)
        answer = tokenizer.encode(qa["a"], add_special_tokens=False) + [tokenizer.eos_token_id]
        inputs = torch.cat([
            upstream.embed_tokens(torch.tensor([prompt])), slots,
            upstream.embed_tokens(torch.tensor([suffix + answer])),
        ], dim=1)
        logits = decoder(inputs_embeds=inputs).logits[0, -len(answer) - 1:-1].float()
        losses.append(torch.nn.functional.cross_entropy(logits, torch.tensor(answer)).item())
    return sum(losses) / len(losses)


def test_latentpress_swanlab_defaults_and_missing_key(tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    train_file = tmp_path / "qa.json"
    train_file.touch()
    argv = [
        "--model-path", str(tmp_path), "--train-file", str(train_file),
        "--output-dir", str(tmp_path / "trained"),
    ]
    args = training.parse_args(argv)
    assert args.swanlab_mode == "online"
    assert args.swanlab_project == "latentpress-reproduction"
    with pytest.raises(ValueError, match="SWANLAB_API_KEY"):
        training.main(argv)
    init.assert_not_called()


def test_latentpress_swanlab_training(tmp_path, local_model, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    train_file = tmp_path / "ultrachat.json"
    train_file.write_text(json.dumps([{"turns": [{"content": "Ed lives in Oslo."}]}]))
    argv = [
        "--model-path", str(local_model[0]), "--train-file", str(train_file),
        "--objective", "uniform_fkl", "--steps", "2", "--factor", "4", "--max-len", "16",
    ]
    baseline, output = tmp_path / "baseline", tmp_path / "trial"
    initial_state = random.getstate()
    training.main([*argv, "--output-dir", str(baseline), "--swanlab-mode", "disabled"])
    init.assert_not_called()
    python_state, torch_state = random.getstate(), torch.get_rng_state()
    random.setstate(initial_state)
    training.main([*argv, "--output-dir", str(output)])
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)
    weights = load_file(output / "adapter.safetensors")
    torch.testing.assert_close(weights, load_file(baseline / "adapter.safetensors"), rtol=0, atol=0)
    assert_training_run(
        init, output, "latentpress", "uniform_fkl",
        train_keys=("loss", "ema", "recon_loss", "fkl_loss", "grad_norm", "lr"),
    )
    assert init.call_args.kwargs["name"] == "trial"
    config = init.call_args.kwargs["config"]
    assert config["trainable_parameters"] == sum(p.numel() for p in weights.values())
    assert (config["factor"], config["enc_layers"], config["steps"]) == (4, 2, 2)
    checkpoint = json.loads((output / "config.json").read_text())
    assert not any(key.startswith("swanlab_") for key in checkpoint)
    assert "trainable_parameters" not in checkpoint
    summary = json.loads((output / "training_summary.json").read_text())
    assert summary["peak_memory_mb"] == 0


def test_two_steps_sourceqa_and_checkpoint_roundtrip(tmp_path, local_model):
    path, decoder, tokenizer = local_model
    passage = "Ed lives in Oslo."
    qas = [{"q": "Who?", "a": "Ed"}, {"q": "Where?", "a": "Oslo"}]
    data = tmp_path / "sourceqa.json"
    data.write_text(json.dumps([{"passage": passage, "qas": qas}]))
    output = tmp_path / "trained"
    # seed 4 的第一次梯度累积依次抽到两条 QA。
    training.main([
        "--model-path", str(path), "--train-file", str(data), "--output-dir", str(output),
        "--steps", "2", "--qa-accum", "2", "--seed", "4", "--save-steps", "1",
        "--swanlab-mode", "disabled",
    ])
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    assert all(not row["skipped"] and isfinite(row["loss"]) and row["grad_norm"] > 0 for row in rows)
    assert rows[0]["loss"] == pytest.approx(upstream_answer_ce(decoder, tokenizer, passage, qas))
    assert rows[1]["ema"] == pytest.approx(0.9 * rows[0]["loss"] + 0.1 * rows[1]["loss"])
    summary = json.loads((output / "training_summary.json").read_text())
    assert summary["steps"] == summary["optimizer_steps"] == summary["num_samples"] == 2
    assert summary["skipped_steps"] == 0
    cfg = json.loads((output / "config.json").read_text())
    assert cfg["method"] == "latentpress" and cfg["mode"] == "simple" and cfg["pool_mode"] == "mean"
    assert cfg["train_encoder"] is False and cfg["factor"] == 8 and cfg["enc_layers"] == 2
    assert cfg["base_hidden_size"] == decoder.config.hidden_size
    assert not list(output.rglob("*.pt"))
    weights = load_file(output / "adapter.safetensors")
    assert set(weights) == {"adapter.weight", "gate.weight", "gate.bias"}
    intermediate = LatentPressCompressor.load_checkpoint(output / "checkpoint-1", decoder)
    restored = LatentPressCompressor.load_checkpoint(output, decoder)
    assert not torch.equal(intermediate.adapter.weight, restored.adapter.weight)
    parser = argparse.ArgumentParser()
    model.add_arguments(parser)
    args = parser.parse_args(["--model-path", str(path), "--checkpoint", str(output)])
    settings = model.configuration(parser, args)
    assert model.output_name(settings) == "cr8_w512"
    assert settings["input_format"] == qa_input_format(tokenizer)
    reader = model.load_adapter(settings)
    assert reader.decoder.dtype == torch.bfloat16 and not reader.decoder.training
    assert reader.decoder.config._attn_implementation == "eager"
    for name, saved in weights.items():
        assert saved.dtype == torch.float32
        assert torch.equal(saved, restored.get_parameter(name))
        assert torch.equal(saved, reader.compressor.get_parameter(name))


@torch.inference_mode()
def upstream_uniform_losses(decoder, batch, mask, fkl_weight):
    upstream = SoftTokenCompressor(decoder, factor=4)
    soft = upstream.encode(batch, mask)
    valid = mask[:, 1:].bool()
    logits = upstream.forward_with_soft(soft, batch, mask)[:, :-1][valid].float()
    recon = F.cross_entropy(logits, batch[:, 1:][valid])
    fkl = recon.new_zeros(())
    if fkl_weight:
        full = decoder(input_ids=batch, attention_mask=mask, use_cache=False).logits
        teacher = full[:, :-1][valid].float()
        fkl = F.kl_div(logits.log_softmax(-1), teacher.log_softmax(-1),
                       log_target=True, reduction="batchmean")
    return recon + fkl_weight * fkl, recon, fkl


@pytest.mark.parametrize("padding", [False, True])
@pytest.mark.parametrize("fkl_weight", [0.0, 1.0])
@torch.inference_mode()
def test_uniform_fkl_loss_matches_upstream(padding, fkl_weight):
    decoder, _ = tiny_decoder()
    decoder.bfloat16()
    # 放大微型模型的 logit 差异，使正向和反向 KL 在测试精度下可区分。
    decoder.lm_head.weight.mul_(8)
    comp = LatentPressCompressor(decoder, factor=4)
    batch = torch.arange(2, 24).reshape(2, 11)
    mask = torch.ones_like(batch)
    if padding:
        batch[1, -4:] = 0
        mask[1, -4:] = 0
    expected = upstream_uniform_losses(decoder, batch, mask, fkl_weight)
    actual = training.uniform_fkl_loss(comp, batch, mask, fkl_weight)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_two_steps_uniform_fkl_and_checkpoint_roundtrip(tmp_path, local_model, monkeypatch):
    path, decoder, tokenizer = local_model
    monkeypatch.chdir(tmp_path)
    data = training.ULTRACHAT_TRAIN_FILE
    data.parent.mkdir(parents=True)
    data.write_text(json.dumps([
        {"turns": [{"content": "Hi"}]},
        {"messages": [
            {"role": "user", "content": "Where?"}, {"role": "assistant", "content": "Oslo, Norway."},
        ]},
        {"turns": [{"content": "Excluded"}]},
    ]))
    output = tmp_path / "trained"
    training.main([
        "--model-path", str(path), "--output-dir", str(output), "--objective", "uniform_fkl",
        "--steps", "2", "--save-steps", "1", "--seed", "4", "--factor", "4",
        "--max-len", "16", "--max-samples", "2", "--n-chunks", "4",
        "--batch-size", "2", "--grad-accum", "2", "--fkl-weight", "0.5",
        "--swanlab-mode", "disabled",
    ])
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    for row in rows:
        assert not row["skipped"] and row["grad_norm"] > 0
        assert row["loss"] == pytest.approx(row["recon_loss"] + 0.5 * row["fkl_loss"])
    assert rows[1]["ema"] == pytest.approx(0.9 * rows[0]["loss"] + 0.1 * rows[1]["loss"])

    # 短对话右补齐，长对话保留两个完整块。seed 4 首步依次抽取 [0, 1] 和 [0, 2]。
    short = tokenizer("user: Hi", padding="max_length", max_length=16, return_tensors="pt").input_ids[0]
    long = tokenizer("user: Where?\nassistant: Oslo, Norway.", return_tensors="pt").input_ids[0]
    expected = []
    for chunk in (long[:16], long[16:32]):
        batch = torch.stack([short, chunk])
        mask = (batch != tokenizer.pad_token_id).long()
        expected.append(torch.stack(upstream_uniform_losses(decoder, batch, mask, 0.5)))
    actual = torch.tensor([rows[0][key] for key in ("loss", "recon_loss", "fkl_loss")])
    torch.testing.assert_close(actual, torch.stack(expected).mean(0), rtol=1e-5, atol=1e-5)

    cfg = json.loads((output / "config.json").read_text())
    assert cfg["objective"] == "uniform_fkl" and cfg["train_file"] == str(data.resolve())
    assert cfg["n_chunks"] == 4 and cfg["num_samples"] == 3
    assert cfg["batch_size"] == cfg["grad_accum"] == 2 and cfg["fkl_weight"] == 0.5
    intermediate = LatentPressCompressor.load_checkpoint(output / "checkpoint-1", decoder)
    reader = model.load_adapter(model.checkpoint_settings(path, output))
    backend = load_backend("latentpress", path, output)
    assert isinstance(backend, LatentPressBackend)
    assert not torch.equal(intermediate.adapter.weight, reader.compressor.adapter.weight)
    for name, weight in load_file(output / "adapter.safetensors").items():
        assert torch.equal(weight, reader.compressor.get_parameter(name))
        assert torch.equal(weight, backend.adapter.compressor.get_parameter(name))
    text = "Ed lives in Oslo."
    history = backend.encode({0: text}, [0], {0}, {})
    ids = tokenizer.encode(text, add_special_tokens=False)
    torch.testing.assert_close(history.slots, reader.encode_history_ids(ids))


@pytest.mark.parametrize("key,value", [
    ("method", "other"), ("mode", "full"), ("pool_mode", "attn"), ("train_encoder", True),
    ("factor", 0), ("factor", True), ("enc_layers", 0), ("base_hidden_size", 32),
])
def test_reject_invalid_config(tmp_path, key, value):
    decoder, _ = tiny_decoder()
    LatentPressCompressor(decoder).save_checkpoint(tmp_path, {})
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
    with pytest.raises(ValueError, match=key):
        LatentPressCompressor.load_checkpoint(tmp_path, decoder)


def test_reject_incompatible_head_weights(tmp_path):
    decoder, _ = tiny_decoder()
    LatentPressCompressor(decoder).save_checkpoint(tmp_path, {})
    path = tmp_path / "adapter.safetensors"
    weights = load_file(path)
    for bad in [
        {"gate.bias": weights["gate.bias"]}, {**weights, "extra": torch.ones(1)},
        {**weights, "gate.bias": torch.zeros(2)}, {**weights, "gate.bias": torch.zeros(1).half()},
    ]:
        save_file(bad, path)
        with pytest.raises(ValueError):
            LatentPressCompressor.load_checkpoint(tmp_path, decoder)


@torch.inference_mode()
def test_shared_prefix_matches_native_decoder_and_remains_read_only(tmp_path, local_model):
    path, decoder, tokenizer = local_model
    checkpoint = tmp_path / "cr4"
    LatentPressCompressor(decoder, factor=4).save_checkpoint(checkpoint, {})
    settings = model.checkpoint_settings(path, checkpoint, enc_window=8)
    reader = model.load_adapter({**settings, "system_prompt": "QA"})
    text = "user: Ed\n\nassistant: Oslo"
    tasks = ["\nWho?", "\nWhere?"]
    samples = [QuestionInput(str(i), text + task, 1) for i, task in enumerate(tasks)]
    [context] = reader.prepare_contexts([(text, samples)])
    ids = tokenizer.encode(text, add_special_tokens=False)
    upstream = SoftTokenCompressor(reader.decoder, factor=4)
    slots = upstream.encode_long(torch.tensor([ids]), window=8)[0]
    assert context.statistics == {
        "context_tokens": len(ids), "encoder_tokens": len(ids), "memory_tokens": len(slots),
        "compression_factor": 4, "enc_window": 8,
    }
    embed = reader.decoder.get_input_embeddings()
    prefix_ids = tokenizer.encode("system|QA|user|", add_special_tokens=False)
    assert reader.prefix_ids == prefix_ids
    prefix = torch.cat([embed(torch.tensor(prefix_ids)), slots])
    cache, length = context.state
    assert cache.get_seq_length() == length == len(prefix)
    expected = reader.decoder.model(inputs_embeds=prefix[None], use_cache=True).past_key_values
    results = {}
    reader.answer_batch([context.state] * 2, context.questions,
                        lambda q, row: results.update({q.sample.id: row}))
    for task, question in zip(tasks, context.questions, strict=True):
        suffix = tokenizer.encode(task + "|assistant|", add_special_tokens=False)
        assert question.inputs == suffix
        inputs = torch.cat([prefix, embed(torch.tensor(suffix))])
        token = reader.decoder(inputs_embeds=inputs[None]).logits[0, -1].argmax().item()
        row = results[question.sample.id]
        assert row["generated_token_ids"] == [token] and row["decode_batch_size"] == 2
        assert row["prediction"] == tokenizer.decode([token], skip_special_tokens=True).strip()
    for actual, reference in zip(cache.layers, expected.layers, strict=True):
        torch.testing.assert_close(actual.keys, reference.keys)
        torch.testing.assert_close(actual.values, reference.values)


def test_checkpoint_and_comparison_dashboards(tmp_path, monkeypatch):
    record = {
        "id": "q", "metadata": {"category": 1, "conversation_id": "c", "question": "Where?"},
        "references": ["Oslo"], "prediction": "Oslo", "score": 1,
    }
    # 目录名逆序，确认看板按配置中的倍率、窗长排序。
    for index, (factor, window) in enumerate([(8, 0), (4, 512), (4, 0)]):
        record["context"] = {"memory_tokens": 8 // factor, "context_tokens": 8}
        settings = {"factor": factor, "enc_window": window, "checkpoint": str(tmp_path)}
        plan = {"method": "latentpress", "settings": settings, "benchmark": "locomo",
                "data": {"source_commit": LOCOMO_COMMIT, "samples": 1, "fingerprint": "tiny"}}
        summary = summarize(plan, [record], summarize_metrics)
        label = f"cr{factor}_w{window}"
        assert model.output_name(settings) == label
        assert comparison_runs.run_identity(summary) == (
            str(tmp_path), tmp_path.name, (factor, window), label,
        )
        directory = tmp_path / f"run-{index}"
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "details.jsonl").write_text(json.dumps(record) + "\n")
    monkeypatch.setattr(sys, "argv", [dashboard.__file__, "--output-dir", str(tmp_path)])
    app = AppTest.from_file(dashboard.__file__).run()
    assert not app.exception and not app.error
    overview, details = [table.value for table in app.dataframe[-2:]]
    assert overview["压缩倍率"].tolist() == ["4×", "4×", "8×"]
    assert overview["编码窗长"].tolist() == ["整段", "512", "整段"]
    assert overview["平均保留比例 (%)"].tolist() == [25, 25, 12.5]
    assert details["记忆 token 数"].tolist() == [2, 2, 1]


def test_no_bare_expressions_for_streamlit_magic():
    tree = ast.parse(Path(dashboard.__file__).read_text())
    docstrings = {
        node.body[0] for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    assert not [node.lineno for node in ast.walk(tree)
                if isinstance(node, ast.Expr) and node not in docstrings
                and not isinstance(node.value, (ast.Call, ast.Yield, ast.YieldFrom))]
