"""离线核对 PISCO 上游压缩、两阶段监督、checkpoint 和公共 QA 读出。"""

from functools import partial
import json
from math import isfinite
from pathlib import Path
import random
import subprocess
import sys

import pytest
from safetensors.torch import load_file, save_file
from streamlit.testing.v1 import AppTest
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# 上游使用 pisco.* 绝对导入。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions/pisco/source/pisco"))

from pisco.collator_utils import add_memory_tokens_to_inputs
from pisco.model import PISCO, PISCOConfig

from benchmarks import comparison_runs
from benchmarks.data import LOCOMO_COMMIT
from benchmarks.documents import QuestionInput
from benchmarks.locomo.records import summarize
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.pisco import training
from reproductions.pisco.evaluation import dashboard, model
from reproductions.pisco.evaluation.locomo_adapter import summarize_metrics
from reproductions.pisco.modeling import (
    PISCOModel, chunk_session_slot_spans, load_pisco_checkpoint, n_mem, read_checkpoint_config,
    save_pisco_checkpoint,
)
from test_latentpress_reproduction import tiny_decoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.remove(str(ROOT / "reproductions/pisco/source/pisco"))

CPU = torch.device("cpu")
DOWNLOAD = ROOT / "reproductions/pisco/scripts/download_data.sh"


@pytest.fixture(autouse=True)
def offline_cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    state = random.getstate()
    random.seed(42)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield
    random.setstate(state)


@pytest.fixture
def paths(tmp_path):
    compressor, decoder = tmp_path / "compressor", tmp_path / "decoder"
    lm, tokenizer = tiny_decoder()
    lm.save_pretrained(decoder)
    tokenizer.save_pretrained(decoder)

    # 两端的词表、正文 token 数、隐藏维度均不同。编码端 BOS id 为 0。
    tokenizer.add_tokens(["Oslo", "coffee"])
    tokenizer.bos_token = tokenizer.pad_token
    tokenizer.pad_token = None
    tokenizer.save_pretrained(compressor)
    config = lm.config
    config.hidden_size = 8
    config.vocab_size = len(tokenizer)
    config.num_hidden_layers = 1
    config.layer_types = ["full_attention"]
    config.tie_word_embeddings = True
    Qwen3ForCausalLM(config).save_pretrained(compressor)
    return compressor, decoder


@pytest.fixture
def pisco(paths):
    return PISCOModel(*paths, CPU, compr_rate=4, mlp_hidden_dim=12, lora_r_decoder=2).eval()


def test_slot_counts_and_session_boundaries():
    assert [n_mem(length, 16) for length in (1, 15, 16, 127, 128)] == [1, 1, 2, 8, 9]
    assert n_mem(128, 4) == 33
    spans = chunk_session_slot_spans([(1, 5), (6, 15), (16, 24), (32, 34)], 36, 8, 4)
    # 前两段共享首窗，纯分隔符窗口 [24, 32) 归第三段，尾窗只有 4 个 token。
    assert spans == [(0, 3), (0, 6), (6, 12), (12, 14)]
    assert set().union(*(range(a, b) for a, b in spans)) == set(range(14))


@torch.inference_mode()
def test_windowed_compression_matches_upstream(paths, pisco, monkeypatch):
    config = PISCOConfig(
        compressor_model_name=str(paths[0]), decoder_model_name=str(paths[1]),
        compr_rate=4, compressor_mlp_hidden_dim=12, lora_r_decoder=2, attn_implementation="eager",
    )
    with monkeypatch.context() as local:
        for factory in (AutoConfig, AutoTokenizer, AutoModelForCausalLM):
            local.setattr(factory, "from_pretrained", partial(factory.from_pretrained, local_files_only=True))
        ref = PISCO(config).eval()
    # 上游单独构造的 MLP 默认为 FP32。只转换 MLP，保留 Qwen3 原生的 FP32 RoPE 频率。
    ref.connector.bfloat16()
    ref.compressor.load_state_dict(pisco.compressor.state_dict())
    ref.connector.load_state_dict(pisco.connector.state_dict())
    assert pisco.compressor_tokenizer.pad_token_id == pisco.compressor_tokenizer.bos_token_id == 0
    assert pisco.decoder_tokenizer.pad_token_id == 0
    assert pisco.compressor_mem_token_id == ref.compressor_tokenizer.mem_token_id
    assert (pisco.decoder_mem_token_id, pisco.ae_token_id) == (
        pisco.base_vocab_size, pisco.base_vocab_size + 1,
    )
    assert all(p.dtype == torch.bfloat16 for p in pisco.parameters())
    for lm in (pisco.compressor, pisco.decoder):
        assert lm.config._attn_implementation == "eager"

    def upstream(chunks):
        rows, _ = add_memory_tokens_to_inputs(chunks.tolist(), ref.compressor_tokenizer, 4)
        source = torch.tensor(rows)
        return ref.compress(source, torch.ones_like(source))

    ids = torch.arange(2, 46)
    windows = ids[:40].reshape(5, 8)
    expected = torch.cat([upstream(part[None]) for part in ids.split(8)])
    assert expected.shape == (5 * 3 + 2, 16)
    shapes = []

    def record_batch(module, args, kwargs):
        inputs = kwargs["input_ids"]
        shapes.append(inputs.shape)
        assert kwargs["attention_mask"].all()
        assert torch.equal(kwargs["position_ids"], torch.arange(inputs.shape[1]).expand_as(inputs))
        assert kwargs["use_cache"] is False

    for limit, batches in [(0, [(5, 11), (1, 6)]), (2, [(2, 11), (2, 11), (1, 11), (1, 6)])]:
        shapes.clear()
        with pisco.compressor.model.register_forward_pre_hook(record_batch, with_kwargs=True):
            actual = pisco.encode_windowed(ids, 8, limit)
        assert shapes == batches
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pisco.compress_chunks(windows), upstream(windows), rtol=0, atol=0)
    assert pisco.encode_windowed(ids, 9).shape == (15, 16)
    for window, limit in [(0, 1), (3, 1), (8.0, 1), (8, -1), (8, False)]:
        with pytest.raises(ValueError):
            pisco.encode_windowed(ids, window, limit)


def assert_target_loss(pisco, batch):
    output = pisco(**batch)
    labels = batch["labels"][:, 1:]
    token_loss = F.cross_entropy(output.logits[:, :-1].float().transpose(1, 2), labels,
                                 reduction="none")
    assert torch.equal(token_loss > 0, labels != -100)
    torch.testing.assert_close(output.loss, token_loss[labels != -100].mean())
    output.loss.backward()
    assert pisco.compressor.get_input_embeddings().weight.grad[pisco.compressor_mem_token_id].any()
    assert pisco.connector[0].weight.grad.any()
    assert any(p.grad is not None and p.grad.any() for k, p in pisco.named_parameters() if "lora_B" in k)


@pytest.mark.parametrize("ae_ratio", [0, 1])
def test_pretraining_masks_clear_prefix_through_last_mem(pisco, ae_ratio):
    rows = [{"text": "The red book belongs to Ann."}, {"text": "John likes coffee."}]
    collate = training.PretrainingCollator(pisco, compressor_max_length=16, ae_ratio=ae_ratio)
    batch = collate(rows)
    tok = pisco.decoder_tokenizer
    visible = []
    for i, row in enumerate(rows):
        ids, labels = batch["decoder_input_ids"][i], batch["labels"][i]
        last = (ids == pisco.decoder_mem_token_id).nonzero()[-1, 0].item()
        assert (labels[:last + 1] == -100).all()
        visible.append(tok.decode(ids[:last], skip_special_tokens=True))
        targets = ids[(torch.arange(len(ids)) > last) & batch["decoder_attention_mask"][i].bool()]
        assert targets[-1] == tok.eos_token_id and len(targets) > 1
        assert torch.equal(labels[labels != -100], targets)
        if ae_ratio:
            assert pisco.ae_token_id in ids[:last] and tok.decode(targets[:-1]) == row["text"]
        else:
            assert row["text"].endswith(tok.decode(targets[:-1]))
    if not ae_ratio:
        # 必须实际出现未压缩的普通前文，才能检出先屏蔽 <MEM> 再查位置的错误。
        assert any(visible)
    assert_target_loss(pisco, batch)


def test_finetuning_only_supervises_answer_and_eos(pisco):
    # 同一个 ID 在目标末尾受监督，在补齐区必须被屏蔽。
    pisco.decoder_tokenizer.pad_token = pisco.decoder_tokenizer.eos_token
    rows = [
        {"docs": ["Ed lives in Oslo.", "Ignore this."], "query": "Where?", "mistral_label": ["Oslo"]},
        {"docs": "Bo likes tea.", "question": "Who likes tea?", "answer": "Bo"},
    ]
    collate = training.FineTuningCollator(pisco, compressor_max_length=16, topk_docs=1)
    batch = collate(rows)
    changed = collate([{**rows[0], "query": "Why?"}, {**rows[1], "question": "When?"}])
    assert torch.equal(batch["compressor_input_ids"], changed["compressor_input_ids"])
    assert not torch.equal(batch["decoder_input_ids"], changed["decoder_input_ids"])
    assert (batch["decoder_attention_mask"] == 0).any()
    for i, (doc, question, answer) in enumerate([("Ed lives in Oslo.", "Where?", "Oslo"),
                                                 ("Bo likes tea.", "Who likes tea?", "Bo")]):
        text = pisco.compressor_tokenizer.encode(doc, add_special_tokens=False)
        count = len(text) // 4 + 1
        source = batch["compressor_input_ids"][i][batch["compressor_attention_mask"][i].bool()]
        assert source.tolist() == text + [pisco.compressor_mem_token_id] * count
        tok = pisco.decoder_tokenizer
        prefix = f"system|{QA_SYSTEM_PROMPT}|user|" + "<MEM>" * count + f"\n\n{question}|assistant|"
        target = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
        ids = batch["decoder_input_ids"][i]
        mask = batch["decoder_attention_mask"][i].bool()
        assert ids[mask].tolist() == tok.encode(prefix, add_special_tokens=False) + target
        labels = torch.full_like(ids, -100)
        labels[mask.nonzero().flatten()[-len(target):]] = torch.tensor(target)
        assert torch.equal(batch["labels"][i], labels)
    assert_target_loss(pisco, batch)


def test_finetuning_keeps_all_slots_and_eos_with_limited_answer_budget(pisco):
    row = {"docs": ["abcdefghij", "xyz"], "query": "Where?", "answer": ["", "Oslo"]}
    tok = pisco.decoder_tokenizer
    prefix = f"system|{QA_SYSTEM_PROMPT}|user|" + "<MEM>" * 4 + "\n\nWhere?|assistant|"
    ids = tok.encode(prefix, add_special_tokens=False)
    batch = training.FineTuningCollator(pisco, 8, len(ids) + 2, topk_docs=None)([row])
    # 第一篇截到 8 个 token，第二篇保留 3 个，分别贡献 3 和 1 个槽。
    sources = batch["compressor_input_ids"]
    assert (sources == pisco.compressor_mem_token_id).sum(1).tolist() == [3, 1]
    target = [tok.convert_tokens_to_ids("O"), tok.eos_token_id]
    assert batch["decoder_input_ids"][0].tolist() == ids + target
    assert batch["labels"][0].tolist() == [-100] * len(ids) + target
    with pytest.raises(ValueError, match="decoder-max-length"):
        training.FineTuningCollator(pisco, 8, len(ids) + 1)([row])


def test_two_stage_training_and_checkpoint_roundtrip(paths, tmp_path):
    compressor, decoder = paths
    tied, _ = tiny_decoder()
    tied.config.tie_word_embeddings = True
    tied.tie_weights()
    tied.save_pretrained(decoder)
    (tmp_path / "pretrain.jsonl").write_text(
        '{"text":"Ed lives in Oslo."}\n{"text":"Bo likes tea."}\n'
    )
    (tmp_path / "finetune.jsonl").write_text(
        '{"docs":["Ed lives in","Oslo."],"query":"Where?","mistral_label":["Oslo"]}\n'
        '{"docs":"Bo likes tea.","question":"Who?","answer":"Bo"}\n'
    )
    previous = None
    for stage, options in [
        ("pretrain", ["--compressor-path", str(compressor), "--compr-rate", "4",
                      "--mlp-hidden-dim", "12", "--lora-r", "2"]),
        ("finetune", ["--init-checkpoint", str(tmp_path / "pretrain")]),
    ]:
        out = tmp_path / stage
        training.main([
            "--model-path", str(decoder), "--stage", stage, "--output-dir", str(out),
            "--train-file", str(tmp_path / f"{stage}.jsonl"), "--steps", "2", "--batch-size", "2",
            "--grad-accum", "1", "--lr", "0.002", "--warmup-ratio", "0", "--save-steps", "1",
            "--logging-steps", "1", "--max-samples", "2", "--compressor-max-length", "8", *options,
        ])
        summary = json.loads((out / "training_summary.json").read_text())
        assert (summary["stage"], summary["steps"], summary["num_samples"]) == (stage, 2, 2)
        assert summary["query_dependent"] is False
        metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in metrics] == [1, 2]
        assert all(isfinite(r["loss"]) and r["loss"] > 0 and r["grad_norm"] > 0 for r in metrics)
        loaded = load_pisco_checkpoint(out, decoder, CPU)
        config = read_checkpoint_config(out)
        assert config.items() >= {
            "method": "pisco", "stage": stage, "compr_rate": 4, "compressor_mlp_hidden_dim": 12,
            "lora_decoder": True, "lora_r_decoder": 2, "compressor_hidden_size": 8,
            "decoder_hidden_size": 16, "compressor_vocab_size": len(loaded.compressor_tokenizer),
            "decoder_vocab_size": len(loaded.decoder_tokenizer),
        }.items()
        assert all(p.requires_grad for p in loaded.compressor.parameters())
        adapter = load_file(out / "decoder_adapter.safetensors")
        assert adapter.keys() == {k for k, p in loaded.decoder.named_parameters() if p.requires_grad}
        for name in ("lora_A", "lora_B", "embed_tokens", "lm_head"):
            assert any(name in k and v.count_nonzero() for k, v in adapter.items())
        connector = load_file(out / "connector.safetensors")
        assert connector.keys() == {"0.weight", "0.bias", "2.weight", "2.bias"}
        for module, state in [(loaded.decoder, adapter), (loaded.connector, connector),
                              (loaded.compressor, load_file(out / "compressor/model.safetensors"))]:
            for k, v in state.items():
                torch.testing.assert_close(module.get_parameter(k), v, rtol=0, atol=0)
        first = load_pisco_checkpoint(out / "checkpoint-1", decoder, CPU)
        for old in [first] if previous is None else [first, previous]:
            for name in ("compressor.", "connector.", "lora_B"):
                assert any(name in k and not torch.equal(p, old.get_parameter(k))
                           for k, p in loaded.named_parameters())
        previous = loaded


def test_epoch_training_flushes_partial_accumulation(paths, tmp_path):
    source = tmp_path / "three.jsonl"
    source.write_text('{"text":"one"}\n{"text":"two"}\n{"text":"three"}\n')
    for epochs in (1, 2):
        out = tmp_path / str(epochs)
        training.main([
            "--stage", "pretrain", "--compressor-path", str(paths[0]), "--model-path", str(paths[1]),
            "--train-file", str(source), "--output-dir", str(out), "--epochs", str(epochs),
            "--batch-size", "2", "--grad-accum", "3", "--save-steps", "1", "--warmup-ratio", "0",
            "--lr", "0.002", "--ae-ratio", "1", "--mlp-hidden-dim", "12", "--lora-r", "2",
        ])
        summary = json.loads((out / "training_summary.json").read_text())
        assert summary["num_samples"] == 3 and summary["steps"] == epochs
    # 只看总步数无法区分 2+2 和 3+1。第一步必须只使用第一轮的两个 microbatch。
    for file in ("compressor/model.safetensors", "connector.safetensors", "decoder_adapter.safetensors"):
        one = load_file(tmp_path / "1" / file)
        first = load_file(tmp_path / "2/checkpoint-1" / file)
        torch.testing.assert_close(one, first, rtol=0, atol=0)


def test_checkpoint_config_requires_typed_fields(pisco, tmp_path):
    save_pisco_checkpoint(pisco, tmp_path, "pretrain")
    config = read_checkpoint_config(tmp_path)
    for key, invalid in [
        ("method", "other"), ("stage", "train"), ("lora_decoder", 1), ("lora_r_decoder", 0),
        ("compr_rate", True), ("compressor_mlp_hidden_dim", 1.2), ("compressor_hidden_size", -1),
        ("decoder_hidden_size", None), ("compressor_vocab_size", "3"), ("decoder_vocab_size", 0),
    ]:
        for changed in [{**config, key: invalid}, {k: v for k, v in config.items() if k != key}]:
            (tmp_path / "config.json").write_text(json.dumps(changed))
            with pytest.raises(ValueError):
                read_checkpoint_config(tmp_path)


def test_checkpoint_rejects_mismatched_hidden_and_vocab_sizes(paths, pisco, tmp_path):
    out = tmp_path / "checkpoint"
    save_pisco_checkpoint(pisco, out, "finetune")
    config = read_checkpoint_config(out)
    for key in ("compressor_hidden_size", "decoder_hidden_size",
                "compressor_vocab_size", "decoder_vocab_size"):
        (out / "config.json").write_text(json.dumps({**config, key: config[key] + 1}))
        with pytest.raises(ValueError, match=key):
            load_pisco_checkpoint(out, paths[1], CPU)


@pytest.mark.parametrize("name", ["decoder_adapter", "connector"])
def test_checkpoint_requires_exact_tensor_contract(paths, pisco, tmp_path, name):
    out = tmp_path / "checkpoint"
    save_pisco_checkpoint(pisco, out, "finetune")
    weights = out / f"{name}.safetensors"
    state = {k: v.clone() for k, v in load_file(weights).items()}
    key = next(iter(state))
    for invalid, error in [
        ({k: v for k, v in state.items() if k != key}, f"Missing keys.*{key}"),
        ({**state, "extra.weight": torch.zeros(1)}, "Unexpected keys.*extra.weight"),
        ({**state, key: state[key][:-1]}, f"{key} shape/dtype mismatch"),
        ({**state, key: state[key].float()}, f"{key} shape/dtype mismatch"),
    ]:
        save_file(invalid, weights)
        with pytest.raises(RuntimeError, match=error):
            load_pisco_checkpoint(out, paths[1], CPU)


@torch.inference_mode()
def test_greedy_reader_reuses_prefix_and_excludes_both_special_tokens(paths, pisco, tmp_path):
    out = tmp_path / "reader"
    save_pisco_checkpoint(pisco, out, "finetune")
    settings = model.checkpoint_settings(paths[1], out, enc_window=8, prefill_chunk_size=5)
    reader = model.load_longmemeval_adapter({**settings, "system_prompt": "QA"})
    history, task = "Ed lives in Oslo.", "\n\nWhere?"
    question = QuestionInput("q", history + task, 1)
    [context] = reader.prepare_contexts([(history, [question])])
    ids = pisco.compressor_tokenizer.encode(history, add_special_tokens=False)
    slots = pisco.encode_windowed(torch.tensor(ids), 8)
    assert context.statistics["memory_tokens"] == len(slots)
    assert context.statistics["encoder_tokens"] == len(ids)
    tok = pisco.decoder_tokenizer
    assert reader.vocab_size == len(tok) - 2
    embed = pisco.decoder.get_input_embeddings()
    prefix, suffix = [embed(torch.tensor(tok.encode(s, add_special_tokens=False)))
                      for s in ("system|QA|user|", task + "|assistant|")]
    inputs = torch.cat((prefix, slots, suffix))[None]
    hidden = pisco.decoder.get_base_model().model(inputs_embeds=inputs).last_hidden_state[0, -1]
    head = reader.decoder.get_output_embeddings()
    head.weight[-2].copy_(hidden)
    head.weight[-1].copy_(hidden * 2)
    logits = head(hidden)
    assert logits.argmax().item() == pisco.ae_token_id
    expected = logits[:reader.vocab_size].argmax().item()
    answers = []
    reader.answer_batch([context.state] * 2, context.questions * 2, lambda _, row: answers.append(row))
    assert [row["generated_token_ids"] for row in answers] == [[expected], [expected]]
    cache, prefix_length = context.state
    assert cache.get_seq_length() == prefix_length


def test_download_options_and_skip_existing(tmp_path):
    assert subprocess.run([DOWNLOAD, "--help"], capture_output=True).returncode == 0
    assert subprocess.run([DOWNLOAD, "--dataset", "bad"], capture_output=True).returncode == 2
    files = [tmp_path / "pretrain_smollm2.jsonl", tmp_path / "finetune_pisco_rag.jsonl"]
    for path in files:
        path.write_text("{}\n")
    for dataset, expected in [("pretrain", files[:1]), ("finetune", files[1:]), ("all", files)]:
        result = subprocess.run([
            DOWNLOAD, "--dataset", dataset, "--output-dir", tmp_path, "--pretrain-samples", "2",
            "--finetune-samples", "3",
        ], capture_output=True, check=True, text=True)
        for path in files:
            assert (f"已存在，跳过下载：{path}" in result.stdout) == (path in expected)
            assert path.read_text() == "{}\n"


def test_comparison_and_checkpoint_dashboard(tmp_path, monkeypatch):
    row = {
        "id": "q", "metadata": {"category": 1, "conversation_id": "c", "question": "Where?"},
        "references": ["Oslo"], "prediction": "Oslo", "score": 1,
    }
    for i, (rate, window, count) in enumerate([(8, 128, 5), (4, 128, 9), (4, 16, 10)]):
        row["context"] = {"memory_tokens": count, "context_tokens": 32, "encoder_tokens": 32}
        settings = {"compr_rate": rate, "enc_window": window, "checkpoint": str(tmp_path)}
        plan = {"method": "pisco", "settings": settings, "benchmark": "locomo",
                "data": {"source_commit": LOCOMO_COMMIT, "samples": 1, "fingerprint": "tiny"}}
        summary = summarize(plan, [row], summarize_metrics)
        label = f"cr{rate}_w{window}"
        assert model.output_name(settings) == label
        assert comparison_runs.run_identity(summary) == (
            str(tmp_path), tmp_path.name, (rate, window), label,
        )
        directory = tmp_path / f"run-{i}"
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "details.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(sys, "argv", [dashboard.__file__, "--output-dir", str(tmp_path)])
    app = AppTest.from_file(dashboard.__file__).run()
    assert not app.exception and not app.error
    overview, details = [table.value for table in app.dataframe[-2:]]
    assert overview["压缩倍率"].tolist() == ["4×", "4×", "8×"]
    assert overview["编码窗长"].tolist() == ["16", "128", "128"]
    assert overview["平均保留比例 (%)"].tolist() == [31.25, 28.125, 15.625]
    assert details["记忆 token 数"].tolist() == [10, 9, 5]
