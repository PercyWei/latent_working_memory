"""用离线微型 Qwen2、Qwen3 和真实 Beacon Memory 核对训练、共享前缀和生成。"""

import argparse
from copy import deepcopy
from importlib import import_module
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import tarfile
from unittest.mock import Mock

import pytest
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models
import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from benchmarks.comparison_runs import run_identity
from benchmarks.documents import QuestionInput, evaluate_documents, skipped_answer
from benchmarks.longbench_pro.data import SYSTEM_PROMPT as LONG_BENCH_PRO_SYSTEM
from latent_working_memory.prompts import qa_input_format
from reproductions.activation_beacon import training
from reproductions.activation_beacon.evaluation import model
from reproductions.activation_beacon.evaluation.adapter import (
    ActivationBeaconAdapter,
    _fork_memory,
    summarize_metrics,
)
from reproductions.activation_beacon.modeling_qwen3 import (
    BeaconQwen3Config,
    BeaconQwen3ForCausalLM,
    Qwen3BeaconRotaryEmbedding,
    Qwen3Memory,
)
from reproductions.activation_beacon.source.activation_beacon.src.modeling_beacon import Memory
from reproductions.activation_beacon.source.activation_beacon.src.qwen2.modeling_qwen2 import (
    BeaconQwen2ForCausalLM,
    Qwen2Config,
)
from test_reproduction_tracking import mock_swanlab

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "reproductions/activation_beacon"
REVISION = "897baa67c0ffddbfccf4e6776ff55310d67809d4"
TASKS = ("locomo", "longmemeval", "qasper", "musique", "longbench_qa", "babilong", "longbench_pro")


def tiny_tokenizer():
    # 让正文末尾 a 与某一问题开头 b 跨边界合并。
    vocab = ["<pad>", "<eos>", "<unk>", "\n", *(chr(i) for i in range(32, 127)), "ab"]
    bpe = models.BPE({s: i for i, s in enumerate(vocab)}, [("a", "b")], unk_token="<unk>")
    raw = Tokenizer(bpe)
    raw.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
    )


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-beacon")
    tokenizer = tiny_tokenizer()
    tokenizer.chat_template = (
        "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
        "{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}"
        "{{ message.role + '|' + message.content + eos_token }}{% endfor %}"
        "{% if add_generation_prompt %}assistant|{% endif %}"
    )
    tokenizer.save_pretrained(path)
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        max_position_embeddings=64, rope_theta=1000000.0, attn_implementation="eager",
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        beacon_param=["q", "k", "v"], beacon_window=8, beacon_stride=8,
        beacon_ratio=[2, 4, 8, 16, 32], beacon_ratio_mix="adapt-1024",
        auto_map={"AutoConfig": "configuration_qwen2.Qwen2Config",
                  "AutoModelForCausalLM": "modeling_qwen2.Qwen2ForCausalLM"},
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(31)
        network = BeaconQwen2ForCausalLM(config).eval()
        for name, parameter in network.named_parameters():
            if "beacon_" in name:
                parameter.normal_(std=0.1)
        network.save_pretrained(path)
    for filename in ("configuration_qwen2.py", "modeling_qwen2.py"):
        (path / filename).write_text("raise RuntimeError('remote code executed')\n")
    return path


def settings_for(checkpoint, *args):
    parser = argparse.ArgumentParser()
    model.add_arguments(parser)
    options = parser.parse_args(["--checkpoint", str(checkpoint), *args])
    return {**model.configuration(parser, options), "system_prompt": "S"}


def test_local_checkpoint_and_last_ordinary_logits(checkpoint):
    settings = settings_for(checkpoint, "--beacon-ratio", "8",
                            "--beacon-window", "16", "--beacon-stride", "16")
    assert settings["upstream_revision"] == REVISION
    network = model.load_adapter(settings).model
    assert isinstance(network, BeaconQwen2ForCausalLM)
    assert not network.training and not network.memory.training
    assert network.config.beacon_ratio == [8]
    assert network.config.beacon_ratio_mix == "step-random"
    assert network.config.beacon_stride == network.config.beacon_window == 16
    assert network.config._attn_implementation == (
        "flash_attention_2" if torch.cuda.is_available() else "eager"
    )
    assert network.dtype == torch.bfloat16
    weights = load_file(checkpoint / "model.safetensors")
    assert "model.beacon_embed_tokens.weight" in weights
    for layer in range(2):
        for proj in "qkv":
            for key in ("weight", "bias"):
                assert f"model.layers.{layer}.self_attn.beacon_{proj}_proj.{key}" in weights
    assert weights.keys() == network.state_dict().keys()
    for name, value in network.state_dict().items():
        assert torch.equal(value.cpu(), weights[name].bfloat16())
    # 窗尾是 beacon，生成必须取最后一个普通 token 的 logits。
    ids = torch.arange(16, device=network.device)[None]
    logits = network(input_ids=ids).logits
    assert logits.shape[1] == 16
    network.memory.reset()
    assert torch.equal(network(input_ids=ids, logits_to_keep=1).logits, logits[:, -1:])


def fresh_decode(network, ids, budget):
    """每题重算完整聊天输入，手动对上游未裁剪的 logits 取 argmax。"""
    network.memory.reset()
    tokens = []
    inputs = torch.tensor([ids], device=network.device)
    for _ in range(budget):
        inputs = network(input_ids=inputs).logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(inputs.item())
        if tokens[-1] == network.config.eos_token_id:
            break
    network.memory.reset()
    return tokens


@pytest.mark.parametrize(("chunk", "sink"), [(8, 0), (3, 0), (8, 2)])
def test_shared_memory_isolation_and_exact_counts(checkpoint, chunk, sink):
    adapter = model.load_adapter(settings_for(checkpoint, "--prefill-chunk-size", str(chunk)))
    network = adapter.model
    network.memory.set(beacon_sink_size=sink)
    history = "x" * 24 + "a"
    questions = [QuestionInput(q, history + q, 5) for q in ("b?", "c?", "different?")]
    calls = []

    def observe(module, args, kwargs):
        assert not torch.is_autocast_enabled(network.device.type)
        calls.append(kwargs["input_ids"].tolist()[0])

    hook = network.register_forward_pre_hook(observe, with_kwargs=True)
    with torch.autocast(network.device.type, dtype=torch.bfloat16):
        doc, = adapter.prepare_contexts([(history, questions)])
    state = doc.state
    prefix = state.all_input_ids[0].tolist()
    assert prefix == adapter.tokenizer.encode("system|S<eos>user|" + history[:-1])
    assert [item for call in calls for item in call] == prefix
    assert max(map(len, calls)) <= chunk
    assert network.memory.all_sequence_length == 0
    # 38 个前缀 token，四个满窗共 8 个 beacon，尾窗含 6 个原始 KV 和 1 个 beacon。
    assert len(prefix) == 38
    assert state.get_memory_size() == (sink, 8, 7)
    assert doc.statistics == {
        "context_tokens": 25, "beacon_tokens": 9, "tail_tokens": 6, "sink_tokens": sink,
        "retained_kv_tokens": 15 + sink, "retention_ratio": (15 + sink) / 25,
        "beacon_ratio": 4, "beacon_window": 8, "beacon_stride": 8,
    }
    assert doc.questions[0].inputs[0] == adapter.tokenizer.convert_tokens_to_ids("ab")
    for turn in doc.questions:
        assert prefix + turn.inputs == adapter.prompt.encode(turn.sample.prompt)

    before = deepcopy(state)
    answers = []
    order = [*doc.questions, doc.questions[0]]
    calls.clear()
    with torch.autocast(network.device.type, dtype=torch.bfloat16):
        adapter.answer_batch([state] * len(order), order, lambda q, row: answers.append(row))
    hook.remove()
    assert network.memory.all_sequence_length == 0
    assert network.memory.get_memory_size() == (0, 0, 0)
    assert [call for call in calls if len(call) > 1] == [turn.inputs for turn in order]
    assert state.rng.bit_generator.state == before.rng.bit_generator.state
    for field in (
        "beacon_activations", "raw_activations", "sink_activations", "all_input_ids",
        "all_attention_mask", "_beacon_indices", "_all_beacon_sizes", "_start_idx", "_end_idx",
        "_step_idx", "_is_full_window", "_interleave_remainder", "_interleave_compression_ratio",
    ):
        torch.testing.assert_close(getattr(state, field), getattr(before, field), rtol=0, atol=0)
    for turn, answer in zip(order, answers, strict=True):
        expected = fresh_decode(network, adapter.prompt.encode(turn.sample.prompt), 5)
        assert answer["generated_token_ids"] == expected
        assert answer["generated_tokens"] == len(expected)
        assert answer["prompt_tokens"] == 15 + sink + len(turn.inputs)
        assert answer["generation_seconds"] >= 0
        reason = "eos" if expected[-1] == network.config.eos_token_id else "max_new_tokens"
        assert answer["stop_reason"] == reason


def test_skips_and_mixed_document_batch(checkpoint):
    adapter = model.load_adapter(settings_for(checkpoint, "--max-context-tokens", "82"))
    history = "x" * 82
    calls = []

    def observe(module, args, kwargs):
        calls.append(kwargs["input_ids"].shape[1])

    hook = adapter.model.register_forward_pre_hook(observe, with_kwargs=True)
    skipped, = adapter.prepare_contexts([
        (history + "x", [QuestionInput(q, history + "x" + q, 2) for q in ("?", "!")]),
    ])
    assert not calls and skipped.state is None
    assert all(q.inputs["skip_reason"] == "max_context_tokens_exceeded" for q in skipped.questions)
    # 96 个原始前缀 token 可通过 64 个位置的模型，保留 24 个 KV，问题后缀 12 个。
    docs = [
        (history, [QuestionInput("fit", history + "?", 28),
                   QuestionInput("over", history + "?", 29)]),
        ("short", [QuestionInput("other", "short!", 3)]),
        (history + "x", [QuestionInput("limit", history + "x?", 2)]),
    ]
    rows = {}

    def commit(q, answer, stats):
        rows[q.id] = {**answer, "context": stats}

    evaluate_documents(docs, adapter, 4, commit)
    hook.remove()
    assert list(rows) == ["fit", "over", "other", "limit"]
    assert rows["fit"]["context"]["retained_kv_tokens"] == 24
    assert rows["fit"]["prompt_tokens"] == 36
    assert rows["over"]["skip_reason"] == "model_window_exceeded"
    assert rows["limit"]["skip_reason"] == "max_context_tokens_exceeded"
    assert rows["over"]["prediction"] is rows["limit"]["prediction"] is None
    assert calls.count(12) == 2
    assert adapter.model.memory.all_sequence_length == 0
    assert rows["other"]["generated_token_ids"] == fresh_decode(
        adapter.model, adapter.prompt.encode("short!"), 3,
    )


def test_streaming_peak_and_longbench_pro_without_system(checkpoint):
    settings = settings_for(checkpoint)
    adapter = model.load_adapter({**settings, "system_prompt": LONG_BENCH_PRO_SYSTEM})
    assert adapter.prompt.system_prompt is None
    history = "x" * 12
    doc, = adapter.prepare_contexts([(history, [QuestionInput("q", history + "?", 2)])])
    assert doc.state.all_input_ids[0].tolist() == adapter.tokenizer.encode("user|" + history)
    # 第 29 个满窗在丢弃原始 KV 前需要 58 + 8 个位置。
    history = "x" * 227
    doc, = adapter.prepare_contexts([(history, [QuestionInput("q", history + "?", 2)])])
    assert doc.state is None and doc.questions[0].inputs["skip_reason"] == "model_window_exceeded"


def test_summary():
    skipped = skipped_answer("model_window_exceeded", generated_tokens=99, stop_reason="eos")
    assert summarize_metrics([], {}) == {}
    assert summarize_metrics([skipped], {"x": {"context_tokens": 4}}) == {}
    rows = [
        {"generated_tokens": 1, "stop_reason": "eos"}, skipped,
        {"generated_tokens": 6, "stop_reason": "max_new_tokens"},
    ]
    contexts = {
        "x": {"beacon_tokens": 2, "tail_tokens": 1, "retained_kv_tokens": 3,
              "retention_ratio": 0.3},
        "y": {"beacon_tokens": 4, "tail_tokens": 0, "retained_kv_tokens": 4,
              "retention_ratio": 0.25},
    }
    assert summarize_metrics(rows, contexts) == {
        "mean_beacon_tokens": 3, "mean_tail_tokens": 0.5, "mean_retained_kv_tokens": 3.5,
        "mean_retention_ratio": 0.275, "mean_generated_tokens": 3.5,
        "max_new_tokens_samples": 1, "max_new_tokens_rate": 0.5,
    }

    first = {**rows[0], "dataset": "qasper", "context": {**contexts["x"], "context_tokens": 10}}
    second = {**rows[2], "dataset": "musique", "context": {**contexts["y"], "context_tokens": 16}}
    metrics = summarize_metrics([first, first, second, {**second, **skipped}], contexts)
    assert metrics["mean_retention_ratio"] == 0.275
    assert metrics["mean_ecr"] == pytest.approx((2 * (10 / 3) + 4) / 3)
    assert metrics["ecr_by_dataset"] == {"qasper": 10 / 3, "musique": 4}


@pytest.mark.parametrize("task", TASKS)
def test_benchmark_entrypoint(checkpoint, task, monkeypatch):
    entry = import_module(f"reproductions.activation_beacon.evaluation.eval_{task}")
    run = Mock()
    monkeypatch.setattr(entry, "run_evaluation", run)
    entry.main(["--checkpoint", str(checkpoint)])
    run.assert_called_once()
    args, method, settings, factory = run.call_args.args
    assert args.output_root == ROOT / "artifacts/reproductions/activation_beacon"
    assert method == "activation-beacon" and factory is model.load_adapter
    assert (settings["system_prompt"] is None) == (task == "longbench_pro")
    assert settings["beacon_stride"] == 8
    assert settings["max_context_tokens"] is settings["prefill_chunk_size"] is None
    assert run.call_args.kwargs == {
        "output_name": "cr4_w8", "checkpoint_name": checkpoint.name,
        "summarize_method": summarize_metrics,
    }
    assert run_identity({"method": method, "settings": settings}) == (
        str(checkpoint.resolve()), checkpoint.name, (4, 8), "cr4_w8",
    )
    json.dumps(settings, allow_nan=False)


def test_executable_scripts():
    scripts = sorted((METHOD / "scripts").glob("*.sh"))
    evaluation = [script for script in scripts if script.stem.startswith("eval_")]
    assert {p.stem for p in evaluation} == {f"eval_{task}" for task in TASKS}
    assert {p.stem for p in scripts if p not in evaluation} == {
        "train_pretrain", "train_finetune", "extract_long_llm",
    }
    for script in evaluation:
        text = script.read_text()
        module = f"reproductions.activation_beacon.evaluation.{script.stem}"
        assert f'exec python -u -m {module} "$@"' in text
        assert "CUDA_VISIBLE_DEVICES" in text
    for stage in ("pretrain", "finetune"):
        text = (METHOD / "scripts" / f"train_{stage}.sh").read_text()
        assert "CUDA_VISIBLE_DEVICES" in text and "torchrun" in text
        assert f'reproductions.activation_beacon.training {stage} "$@"' in text
    for script in [*scripts, METHOD.parent / "setup_eval_env.sh"]:
        assert script.stat().st_mode & 0o111
        subprocess.run(["bash", "-n", script], check=True)


def test_extract_long_llm_defaults_and_skip(tmp_path):
    script = METHOD / "scripts/extract_long_llm.sh"
    text = script.read_text()
    assert 'data/raw/long-llm' in text
    assert 'https://hf-mirror.com' in text
    archive = tmp_path / "long-llm.tar.gz"
    members = (
        "long-llm/redpajama/train.json",
        "long-llm/longalpaca/train.json",
        "long-llm/booksum/train.16K.json",
        "long-llm/gpt/one_detail_book.train.16K.json",
        "long-llm/gpt/one_detail_paper.train.16K.json",
        "long-llm/needle/train.16K.json",
    )
    with tarfile.open(archive, "w:gz") as tar:
        for name in members:
            payload = b'{"text":"ok"}\n'
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    output = tmp_path / "out"
    subprocess.run([str(script), "--archive", str(archive), "--output-dir", str(output)],
                   check=True)
    for name in members:
        assert (output / name.removeprefix("long-llm/")).is_file()
    rerun = subprocess.run([str(script), "--output-dir", str(output)],
                           check=True, capture_output=True, text=True)
    assert "跳过提取" in rerun.stdout


@pytest.fixture(scope="module")
def qwen3_tokenizer():
    tokenizer = tiny_tokenizer()
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role + '|' + m.content + eos_token }}{% endfor %}"
        "{% if add_generation_prompt %}assistant|{% endif %}"
    )
    return tokenizer


@pytest.fixture(scope="module")
def qwen3_base(tmp_path_factory, qwen3_tokenizer):
    path = tmp_path_factory.mktemp("tiny-qwen3")
    config = Qwen3Config(
        vocab_size=len(qwen3_tokenizer), hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        attention_bias=False, tie_word_embeddings=True, max_position_embeddings=262144,
        rope_theta=1_000_000.0, eos_token_id=qwen3_tokenizer.eos_token_id,
        pad_token_id=qwen3_tokenizer.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        Qwen3ForCausalLM(config).save_pretrained(path)
    qwen3_tokenizer.save_pretrained(path)
    return path


@pytest.mark.parametrize(("attention", "scaling"), [
    ("eager", None), ("sdpa", {"rope_type": "linear", "factor": 2.0}),
])
@torch.inference_mode()
def test_native_qwen3_matches_hf(qwen3_base, attention, scaling):
    config = BeaconQwen3Config.from_pretrained(
        qwen3_base, rope_scaling=scaling, beacon_param=list("qkvo"),
        beacon_window=8, beacon_stride=8, beacon_ratio=[4],
    )
    network = BeaconQwen3ForCausalLM.from_pretrained(
        qwen3_base, config=config, attn_implementation=attention,
    )
    network._enable_beacon = False
    reference = Qwen3ForCausalLM.from_pretrained(
        qwen3_base, rope_scaling=scaling, attn_implementation=attention,
    )
    assert network.lm_head.weight is network.model.embed_tokens.weight
    assert torch.equal(
        network.model.beacon_embed_tokens.weight[0],
        reference.model.embed_tokens.weight[config.eos_token_id],
    )
    for layer in network.model.layers:
        for proj in "qkvo":
            beacon = getattr(layer.self_attn, f"beacon_{proj}_proj")
            ordinary = getattr(layer.self_attn, f"{proj}_proj")
            assert beacon.bias is ordinary.bias is None
            assert beacon.weight is not ordinary.weight
            assert torch.equal(beacon.weight, ordinary.weight)
    rotary, = [m for m in network.modules() if isinstance(m, Qwen3BeaconRotaryEmbedding)]
    assert rotary.inv_freq.dtype == torch.float32
    assert sum(b.numel() for b in network.buffers()) == config.head_dim // 2
    ids = torch.arange(3, 49).reshape(2, 23)
    expected = reference(input_ids=ids).logits
    torch.testing.assert_close(network(input_ids=ids).logits, expected)
    torch.testing.assert_close(network(input_ids=ids, logits_to_keep=1).logits, expected[:, -1:])
    network._enable_beacon = True
    for length in (8, 11):
        # 满窗最后一个位置为 Beacon，尾窗最后一个位置为普通 token。
        network.memory.reset()
        full = network(input_ids=ids[:, :length]).logits
        network.memory.reset()
        last = network(input_ids=ids[:, :length], logits_to_keep=1).logits
        torch.testing.assert_close(last, full[:, -1:])


@pytest.mark.parametrize("first_target", [5, 17])
def test_qwen3_checkpointed_beacon_gradients_and_sparse_loss(qwen3_base, first_target):
    config = BeaconQwen3Config.from_pretrained(
        qwen3_base, beacon_window=8, beacon_stride=8, beacon_ratio=[4],
    )
    network = BeaconQwen3ForCausalLM.from_pretrained(
        qwen3_base, config=config, attn_implementation="eager",
    ).train()
    for name, param in network.named_parameters():
        param.requires_grad_("beacon_" in name)
    network.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert network.is_gradient_checkpointing
    ids = torch.arange(3, 69).reshape(3, 22)
    labels = torch.full_like(ids, -100)
    # first_target=17 时，监督只来自无 Beacon 的尾窗，梯度必须穿过前两窗的 KV。
    labels[0, first_target:] = ids[0, first_target:]
    labels[1, -2:] = ids[1, -2:]
    ordinary, projected = [], []

    def capture_hidden(module, args, output):
        ordinary.append(output.detach()[:, network.memory._beacon_indices == 0])

    def count_tokens(module, args):
        projected.append(args[0].numel() // config.hidden_size)

    with (
        network.model.norm.register_forward_hook(capture_hidden),
        network.lm_head.register_forward_pre_hook(count_tokens),
    ):
        result = network(input_ids=ids, labels=labels)
    assert network.memory._all_beacon_sizes == [2, 2, 0]
    valid = (labels[:, 1:] != -100).sum(1)
    assert sum(projected) == valid.sum()
    full = network.lm_head(torch.cat(ordinary, dim=1))
    losses = F.cross_entropy(full[:, :-1].transpose(1, 2), labels[:, 1:], reduction="none")
    torch.testing.assert_close(result.batch_loss, losses.sum(1) / valid.clamp_min(1))
    torch.testing.assert_close(result.loss, losses.sum() / valid.sum())
    result.loss.backward()
    for name, param in network.named_parameters():
        if "beacon_" not in name:
            assert param.grad is None
        else:
            assert param.grad is not None and torch.isfinite(param.grad).all()
            # 最后一层 Beacon 查询只影响自身的输出，既无监督也不会写入下一层。
            if name != "model.layers.1.self_attn.beacon_q_proj.weight":
                assert param.grad.count_nonzero() > 0
    network.zero_grad(set_to_none=True)
    network.memory.reset()
    ignored = network(input_ids=ids, labels=torch.full_like(ids, -100))
    assert ignored.loss.item() == 0 and torch.equal(ignored.batch_loss, torch.zeros(3))
    ignored.loss.backward()
    assert all(p.grad is None or not p.grad.count_nonzero() for p in network.parameters())


def test_qwen3_compact_kv_and_final_window_gradients(qwen3_base):
    config = BeaconQwen3Config.from_pretrained(
        qwen3_base, beacon_window=8, beacon_stride=8, beacon_ratio=[4],
    )
    network = BeaconQwen3ForCausalLM.from_pretrained(
        qwen3_base, config=config, attn_implementation="eager",
    ).train()
    for name, param in network.named_parameters():
        param.requires_grad_("beacon_" in name)
    network.gradient_checkpointing_enable()
    ids = list(range(3, 33))
    # 左移标签后仅末窗有监督，前三窗必须通过缓存获得梯度。
    batch = training._collate([(ids, [-100] * 25 + ids[25:])], [0], pad=0)
    assert batch["attention_mask"] is None
    history = []

    def capture(module, args, output):
        history.append(args[3][0][0])
        if not network.memory.finish:
            assert output.past_key_values[0][0].shape[2] == 2

    with network.model.register_forward_hook(capture):
        result = network(**batch)
    memory = network.memory
    assert memory.get_memory_size() == (0, 6, 0)
    assert all(k is None and v is None for k, v, _, _ in result.past_key_values)
    assert len(history) == 4 and history[0] is None
    for i, past in enumerate(history[1:], 1):
        assert isinstance(past, tuple) and len(past) == i
        assert all(key is memory._beacon_key_chunks[0][j] for j, key in enumerate(past))

    chunks = []
    for layer in memory._beacon_key_chunks + memory._beacon_value_chunks:
        assert len(layer) == 3
        for tensor in layer:
            assert tensor.shape[2] == 2
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
            tensor.retain_grad()
            chunks.append(tensor)
    result.loss.backward()
    for tensor in chunks:
        assert tensor.grad is not None and tensor.grad.count_nonzero() > 0
    for layer in network.model.layers:
        for proj in (layer.self_attn.beacon_k_proj, layer.self_attn.beacon_v_proj):
            assert proj.weight.grad.count_nonzero() > 0


def test_qwen3_chunked_loss_and_gradients_match_upstream_memory():
    config = BeaconQwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
        beacon_window=520, beacon_stride=520, beacon_ratio=[8], attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        reference = BeaconQwen3ForCausalLM(config).train()
    network = deepcopy(reference)
    network.gradient_checkpointing_enable()
    rows = [[i % 31 + 1 for i in range(length)] for length in (529, 525)]
    batch = training._collate([(row, row) for row in rows], [0, 1], pad=0)
    assert batch["attention_mask"].sum(1).tolist() == [529, 525]

    # 用上游 Memory 缓存完整窗口返回的 KV，拼回普通 token 后一次计算交叉熵。
    memory = Memory(config)
    memory.prepare(**batch)
    hidden = []
    while not memory.finish:
        ids, mask, positions, past, _ = memory.step()
        output = reference.model(ids, mask, positions, past)
        memory.update_memory(output.past_key_values)
        hidden.append(output.last_hidden_state[:, memory._beacon_indices == 0])
    logits = reference.lm_head(torch.cat(hidden, dim=1)[:, :-1])
    targets = batch["labels"][:, 1:]
    losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    counts = (targets != -100).sum(1)
    loss = losses.sum() / counts.sum()
    loss.backward()

    projected = []
    with network.lm_head.register_forward_pre_hook(
        lambda module, args: projected.append(args[0].shape[0])
    ):
        result = network(**batch)
    assert projected == [1024, 16, 12]
    torch.testing.assert_close(result.loss, loss)
    torch.testing.assert_close(result.batch_loss, losses.sum(1) / counts)
    result.loss.backward()
    expected = dict(reference.named_parameters())
    for name, param in network.named_parameters():
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad, expected[name].grad, msg=name)


@pytest.mark.parametrize("ratio", [2, 4, 8])
def test_qwen3_interleave_indices_match_upstream(ratio):
    config = BeaconQwen3Config(
        vocab_size=32, num_hidden_layers=1, beacon_window=16, beacon_stride=16,
        beacon_ratio=[ratio], attn_implementation="flash_attention_2",
    )
    reference = Memory(config).eval()
    memory = Qwen3Memory(config).eval()
    ids = torch.arange(32).reshape(2, 16)
    for remainder in range(ratio):
        for length in range(1, 17 - remainder):
            chunk = ids[:, remainder:remainder + length]
            mask = torch.ones_like(chunk)
            mask[1, -1] = 0
            for state in (reference, memory):
                state.reset()
                if remainder:
                    prefix = ids[:, :remainder]
                    state.prepare(prefix, None, prefix)
                    state.step()
                state.prepare(chunk, mask, chunk)
            expected = reference.step()
            torch.testing.assert_close(memory.step(), expected)
            assert memory._interleave_remainder == reference._interleave_remainder
            positions = (expected[0][0] == config.vocab_size).nonzero().flatten()
            if positions.numel():
                torch.testing.assert_close(memory._step_beacon_positions, positions)
            else:
                assert memory._step_beacon_positions is None


@torch.inference_mode()
def test_qwen3_streaming_memory_fork(qwen3_base, qwen3_tokenizer):
    config = BeaconQwen3Config.from_pretrained(
        qwen3_base, beacon_window=8, beacon_stride=8, beacon_ratio=[4],
    )
    network = BeaconQwen3ForCausalLM.from_pretrained(
        qwen3_base, config=config, attn_implementation="eager",
    ).eval()
    adapter = ActivationBeaconAdapter(
        network, qwen3_tokenizer, qa_input_format(qwen3_tokenizer), prefill_chunk_size=3,
    )
    ids = torch.arange(3, 19)[None]
    prefix = adapter._prefill(ids[0, :13].tolist())
    branch = _fork_memory(prefix)
    for name in ("_beacon_key_chunks", "_beacon_value_chunks"):
        original, copied = getattr(prefix, name), getattr(branch, name)
        assert copied is not original
        assert all(a is not b for a, b in zip(original, copied, strict=True))
    assert branch._window_beacon_positions is not prefix._window_beacon_positions
    network(input_ids=ids)
    expected = network.memory.beacon_activations
    network.memory = branch
    network(input_ids=ids[:, 13:])
    assert prefix.get_memory_size() == (0, 2, 6)
    assert prefix._window_raw_len == 6
    assert torch.cat(prefix._window_beacon_positions).tolist() == [4]
    assert torch.cat(branch._window_beacon_positions).tolist() == [4, 9]
    torch.testing.assert_close(branch.beacon_activations, expected)

    # 只运行 Memory，CPU 也可检查 FA2 的分窗 padding 标记及其副本。
    config._attn_implementation = "flash_attention_2"
    memory = Qwen3Memory(config).eval()
    mask = torch.ones_like(ids)
    mask[:, -1] = 0
    memory.prepare(ids, mask, None)
    copied = _fork_memory(memory)
    assert copied._window_has_pad == memory._window_has_pad == [False, True]
    assert copied._window_has_pad is not memory._window_has_pad
    assert memory.step()[1] is None
    assert memory.step()[1][0, -2] == 0


@pytest.mark.parametrize(("text", "expected"), [("xyz123", "xyz1"), ("xy<eos>", "xy<eos>")])
def test_qwen3_text_truncation_and_eos(qwen3_tokenizer, text, expected):
    ids, labels = training._encode({"text": text}, qwen3_tokenizer, "pretrain", 1, 4)
    assert ids == labels == qwen3_tokenizer.encode(expected, add_special_tokens=False)


def test_qwen3_finetune_skips_overlong_conversation(qwen3_tokenizer):
    messages = [{"role": "user", "content": "where?"}, {"role": "assistant", "content": "Oslo"}]
    length = len(qwen3_tokenizer.apply_chat_template(messages, tokenize=True))
    row = {"conversations": messages}
    assert training._encode(row, qwen3_tokenizer, "finetune", 1, length - 1) is None


def test_parallel_index_matches_sequential_sampling(tmp_path, qwen3_base, qwen3_tokenizer):
    jsonl = tmp_path / "train.jsonl"
    array = tmp_path / "train.json"
    rows = [{"text": f"段落{i}" + "x" * (i % 19)} for i in range(300)]
    jsonl.write_text("\r\n\r\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
                     encoding="utf-8", newline="")
    array.write_text(" \n" + json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    files = [f"{jsonl}[31]", f"{array}[17]"]
    args = (files, qwen3_tokenizer, "pretrain", 6, 16)
    sequential = training.load_examples(*args, seed=23, workers=1)
    parallel = training.load_examples(
        *args, seed=23, workers=2, tokenizer_path=qwen3_base, parallel_min_bytes=0,
    )
    assert parallel.records == sequential.records
    assert [r[0] for r in parallel.records] == [jsonl.resolve()] * 31 + [array.resolve()] * 17
    for i, (_, _, _, length) in enumerate(parallel.records):
        assert len(parallel[i][0]) == length


def test_qwen3_finetune_mixed_data_cap_and_assistant_masks(tmp_path, qwen3_tokenizer):
    chat = tmp_path / "chat.jsonl"
    turns = [("user", "where?"), ("assistant", "Oslo"), ("user", "when?"), ("assistant", "May")]
    roles = {"user": "human", "assistant": "gpt"}
    messages = [{"role": r, "content": s} for r, s in turns]
    sharegpt = [{"from": roles[r], "value": s} for r, s in turns]
    chat.write_text("".join(json.dumps({"conversations": m}) + "\n" for m in (messages, sharegpt)))
    text = tmp_path / "train.json"
    text.write_text(json.dumps([{"text": "x" * 30}, {"text": "y" * 35}]))
    examples = training.load_examples([str(chat), f"{text}[1]"], qwen3_tokenizer, "finetune", 8, 80)
    assert len(examples) == 3
    expected = qwen3_tokenizer.apply_chat_template(messages, tokenize=True)
    encode = qwen3_tokenizer.encode
    targets = (
        [-100] * len(encode("user|where?<eos>assistant|")) + encode("Oslo<eos>")
        + [-100] * len(encode("user|when?<eos>assistant|")) + encode("May<eos>")
    )
    for ids, labels in (examples[0], examples[1]):
        assert ids == expected and labels == targets
    ids, labels = examples[2]
    assert ids == labels and ids[-1] == qwen3_tokenizer.eos_token_id


def test_qwen3_pretrain_finetune_and_forked_generation(tmp_path, qwen3_base):
    data = tmp_path / "text.jsonl"
    data.write_text("".join(json.dumps({"text": s}) + "\n" for s in ("x" * 35, "y" * 37)))
    chat = tmp_path / "chat.json"
    chat.write_text(json.dumps([{"conversations": [
        {"from": "human", "value": "The city is Oslo. Where?"},
        {"from": "gpt", "value": "Oslo"},
    ]}]))
    first, second = tmp_path / "pretrain", tmp_path / "finetune"
    common = [
        "--swanlab-mode", "disabled",
        "--steps", "2", "--save-steps", "1", "--grad-accum", "1",
        "--min-length", "9", "--max-length", "80",
        "--beacon-window", "8", "--beacon-ratio", "4", "--lr", "0.001",
    ]
    training.main([
        "pretrain", "--model-path", str(qwen3_base), "--train-file", str(data),
        "--batch-size", "2", "--output-dir", str(first), "--save-total-limit", "2", *common,
    ])
    training.main([
        "finetune", "--checkpoint", str(first), "--train-file", str(chat),
        "--batch-size", "1", "--output-dir", str(second), *common,
    ])
    assert (first / "checkpoint-1" / "model.safetensors").is_file()
    assert not list(second.glob("checkpoint-*"))
    original = load_file(qwen3_base / "model.safetensors")
    previous = original["model.embed_tokens.weight"][1:2]
    for path, count in [(first, 2), (second, 1)]:
        metrics = [json.loads(row) for row in (path / "metrics.jsonl").read_text().splitlines()]
        assert [m["step"] for m in metrics] == [1, 2]
        assert all(math.isfinite(m["loss"]) and m["grad_norm"] > 0 for m in metrics)
        assert metrics[1]["lr"] < metrics[0]["lr"]
        summary = json.loads((path / "training_summary.json").read_text())
        assert summary["steps"] == 2 and summary["samples"] == count
        weights = load_file(path / "model.safetensors")
        for key, value in original.items():
            assert torch.equal(weights[key], value.to(weights[key].dtype))
        trained = weights["model.beacon_embed_tokens.weight"]
        assert not torch.equal(previous.to(trained.dtype), trained)
        previous = trained

    adapter = model.load_adapter(settings_for(second, "--prefill-chunk-size", "3"))
    network = adapter.model
    assert isinstance(network, BeaconQwen3ForCausalLM)
    assert network.lm_head.weight is network.model.embed_tokens.weight
    assert torch.equal(network.model.beacon_embed_tokens.weight.cpu(), trained.bfloat16())
    history = "x" * 24 + "a"
    questions = [QuestionInput(q, history + q, 4) for q in ("b?", "why?")]
    doc, = adapter.prepare_contexts([(history, questions)])
    assert doc.state.get_memory_size() == (0, 8, 7)
    order = [*doc.questions, doc.questions[0]]
    answers = []
    adapter.answer_batch([doc.state] * len(order), order, lambda q, row: answers.append(row))
    assert network.memory.all_sequence_length == 0
    assert doc.state.get_memory_size() == (0, 8, 7)
    for turn, answer in zip(order, answers, strict=True):
        expected = fresh_decode(network, adapter.prompt.encode(turn.sample.prompt), 4)
        assert answer["generated_token_ids"] == expected


@pytest.fixture(scope="module")
def beacon_training_run(tmp_path_factory, qwen3_base):
    root = tmp_path_factory.mktemp("beacon-resume")
    data = root / "train.json"
    data.write_text(json.dumps([{"text": s * (17 + i)} for i, s in enumerate("vwxyz")]))

    def run(output, *extra, swanlab_mode="disabled"):
        args = training.parse_args([
            "pretrain", "--model-path", str(qwen3_base), "--train-file", str(data),
            "--output-dir", str(output), "--steps", "4", "--grad-accum", "2",
            "--min-length", "9", "--max-length", "32", "--beacon-window", "8",
            "--beacon-ratio", "2", "4", "--save-steps", "2", "--save-total-limit", "3",
            "--swanlab-mode", swanlab_mode, *extra,
        ])
        training._train(args, torch.device("cpu"), rank=0, world_size=1)

    reference = root / "reference"
    run(reference)
    return reference, run


def test_qwen3_swanlab_resume(tmp_path, monkeypatch, beacon_training_run):
    reference, run = beacon_training_run
    init = mock_swanlab(monkeypatch, tmp_path)
    output = tmp_path / "pretrain"
    run(output, swanlab_mode="online")
    init.assert_called_once()
    options = init.call_args.kwargs
    assert options["project"] == "activation-beacon-reproduction"
    assert options["name"] == f"{tmp_path.name}_pretrain"
    assert options["group"] == "activation-beacon_pretrain"
    assert options["job_type"] == "train"
    assert options["tags"] == ["method:activation-beacon", "scope:reproduction", "stage:pretrain"]
    config = options["config"]
    assert config["effective_batch_size"] == 2 and config["samples"] == 5
    assert config["steps"] == 4 and config["dtype"] == "torch.float32"
    assert config["output_dir"] == str(output.resolve())
    assert not any(key.startswith("swanlab_") for key in config)
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    log = init.return_value.log
    assert [call.kwargs["step"] for call in log.call_args_list] == [1, 2, 3, 4]
    for call, row in zip(log.call_args_list, rows, strict=True):
        assert row["step_seconds"] > 0 and "peak_memory_gib" not in row
        assert call.args[0] == {
            "train/loss": row["loss"], "train/grad_norm": row["grad_norm"], "train/lr": row["lr"],
            "resources/elapsed_seconds": row["elapsed_seconds"],
            "resources/step_seconds": row["step_seconds"],
        }

    with pytest.raises(ValueError, match="run_meta mismatch: lr"):
        run(output, "--resume", "--lr", "0.001", swanlab_mode="online")
    init.assert_called_once()
    identity = json.loads((output / "swanlab.json").read_text())
    log.reset_mock()
    run(output, "--resume", swanlab_mode="online")
    assert init.call_count == 2
    resumed = init.call_args.kwargs
    assert resumed["id"] == identity["id"] == init.return_value.id
    assert resumed["resume"] == "must"
    assert [call.kwargs["step"] for call in log.call_args_list] == [3, 4]
    torch.testing.assert_close(
        load_file(output / "model.safetensors"), load_file(reference / "model.safetensors"),
        atol=0, rtol=0,
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_qwen3_exact_resume(tmp_path, beacon_training_run, explicit):
    reference, run = beacon_training_run
    checkpoint = reference / "checkpoint-2"
    metrics = tmp_path / "metrics.jsonl"
    shutil.copyfile(reference / "metrics.jsonl", metrics)
    with metrics.open("a") as stream:
        stream.write('{"step": 3, "loss": -1}\n{"step":')
    if explicit:
        run(tmp_path, "--resume-from", str(checkpoint))
    else:
        shutil.copytree(checkpoint, tmp_path / checkpoint.name)
        (tmp_path / "checkpoint-3").mkdir()
        (tmp_path / ".checkpoint-4.tmp").mkdir()
        run(tmp_path, "--resume")

    expected = [json.loads(s) for s in (reference / "metrics.jsonl").read_text().splitlines()]
    actual = [json.loads(s) for s in metrics.read_text().splitlines()]
    assert [row["step"] for row in actual] == [1, 2, 3, 4]
    assert actual[:2] == expected[:2]
    assert actual[2]["elapsed_seconds"] >= expected[1]["elapsed_seconds"]
    for row, target in zip(actual[2:], expected[2:], strict=True):
        for key in ("loss", "grad_norm", "lr"):
            assert row[key] == target[key]
    torch.testing.assert_close(
        load_file(tmp_path / "model.safetensors"), load_file(reference / "model.safetensors"),
        atol=0, rtol=0,
    )
    assert not (tmp_path / "training_state.pt").exists()
    assert not (reference / "training_state.pt").exists()


def test_qwen3_resume_rejections_preserve_metrics(tmp_path, beacon_training_run):
    reference, run = beacon_training_run
    checkpoint = tmp_path / "checkpoint-4"
    checkpoint.mkdir()
    metrics = tmp_path / "metrics.jsonl"
    original = '{"step": 5}\n'
    metrics.write_text(original)
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        run(tmp_path, "--resume")
    with pytest.raises(FileNotFoundError, match="training_state.pt"):
        run(tmp_path, "--resume-from", str(checkpoint))
    source = reference / "checkpoint-2"
    with pytest.raises(ValueError, match="lr"):
        run(tmp_path, "--resume-from", str(source), "--lr", "0.001")
    state = torch.load(source / "training_state.pt", map_location="cpu", weights_only=False)
    assert state["format_version"] == 1 and state["consumed_batches"] == 4
    state["step"] = 4
    torch.save(state, checkpoint / "training_state.pt")
    with pytest.raises(ValueError, match="step"):
        run(tmp_path, "--resume")
    assert metrics.read_text() == original


def test_qwen3_fp32_master_resume_with_bf16_params(tmp_path, qwen3_base, qwen3_tokenizer):
    config = BeaconQwen3Config.from_pretrained(
        qwen3_base, beacon_window=8, beacon_stride=8, beacon_ratio=[2, 4],
    )
    network = BeaconQwen3ForCausalLM.from_pretrained(
        qwen3_base, config=config, dtype=torch.bfloat16, attn_implementation="eager",
    )
    name = "model.beacon_embed_tokens.weight"
    param = network.get_parameter(name)
    weight = torch.full_like(param, 1.001, dtype=torch.float32)
    expected = weight.clone()
    param.detach().copy_(weight)
    assert param.dtype == torch.bfloat16 and not torch.equal(param.float(), expected)
    training._save_checkpoint(
        network, qwen3_tokenizer, argparse.Namespace(output_dir=tmp_path, save_total_limit=1),
        rank=0, step=1, saved=[], device=torch.device("cpu"), run_meta={"steps": 2, "world_size": 1},
        consumed_batches=1, elapsed_seconds=0.5, param_names=[name], master=[weight],
        optimizer=torch.optim.AdamW([weight]),
    )
    weight.zero_()
    param.detach().zero_()
    state = torch.load(
        tmp_path / "checkpoint-1" / "training_state.pt", map_location="cpu", weights_only=False,
    )
    training._restore_master(state, [name], [param], [weight])
    torch.testing.assert_close(weight, expected, atol=0, rtol=0)
    torch.testing.assert_close(param, expected.bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize(("stage", "source"), [
    ("pretrain", "--model-path"), ("finetune", "--checkpoint"),
])
def test_parse_args_resume(stage, source):
    args = [stage, source, "model", "--train-file", "train.jsonl", "--output-dir", "out"]
    defaults = training.parse_args(args)
    assert defaults.swanlab_mode == "online"
    assert defaults.swanlab_project == "activation-beacon-reproduction"
    assert training.parse_args([*args, "--resume"]).resume
    explicit = ["--resume-from", "checkpoint-2"]
    assert training.parse_args([*args, *explicit]).resume_from == Path("checkpoint-2")
    with pytest.raises(SystemExit):
        training.parse_args([*args, "--resume", *explicit])


@pytest.mark.parametrize(("stage", "source"), [
    ("pretrain", "--model-path"), ("finetune", "--checkpoint"),
])
def test_parse_args_num_workers(stage, source):
    args = [stage, source, "model", "--train-file", "train.jsonl", "--output-dir", "out"]
    assert training.parse_args(args).num_workers >= 1
    with pytest.raises(SystemExit):
        training.parse_args([*args, "--num-workers", "0"])


def test_parse_args_default_beacon_ratios(tmp_path):
    pre = training.parse_args([
        "pretrain", "--model-path", str(tmp_path / "base"),
        "--train-file", str(tmp_path / "pt.jsonl"), "--output-dir", str(tmp_path / "out_pt"),
    ])
    ft = training.parse_args([
        "finetune", "--checkpoint", str(tmp_path / "out_pt"),
        "--train-file", str(tmp_path / "ft.jsonl"), "--output-dir", str(tmp_path / "out_ft"),
    ])
    assert pre.beacon_ratio == [2, 4, 8, 16, 32]
    assert ft.beacon_ratio == [2, 4, 8, 16]
