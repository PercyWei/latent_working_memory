"""用离线微型 Qwen2 和真实 Beacon Memory 核对压缩、共享前缀和生成。"""

import argparse
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models
import torch
from transformers import PreTrainedTokenizerFast

from benchmarks.comparison_runs import run_identity
from benchmarks.documents import QuestionInput, evaluate_documents, skipped_answer
from benchmarks.longbench_pro.data import SYSTEM_PROMPT as LONG_BENCH_PRO_SYSTEM
from reproductions.activation_beacon.evaluation import model
from reproductions.activation_beacon.evaluation.adapter import summarize_metrics
from reproductions.activation_beacon.source.activation_beacon.src.qwen2.modeling_qwen2 import (
    BeaconQwen2ForCausalLM,
    Qwen2Config,
)

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "reproductions/activation_beacon"
REVISION = "897baa67c0ffddbfccf4e6776ff55310d67809d4"
TASKS = ("locomo", "longmemeval", "qasper", "musique", "longbench_qa", "babilong", "longbench_pro")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-beacon")
    # 让正文末尾 a 与某一问题开头 b 跨边界合并。
    vocab = ["<pad>", "<eos>", "<unk>", "\n", *(chr(i) for i in range(32, 127)), "ab"]
    bpe = models.BPE({s: i for i, s in enumerate(vocab)}, [("a", "b")], unk_token="<unk>")
    raw = Tokenizer(bpe)
    raw.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
    )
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
    assert {p.stem for p in scripts} == {f"eval_{task}" for task in TASKS}
    for script in scripts:
        text = script.read_text()
        module = f"reproductions.activation_beacon.evaluation.{script.stem}"
        assert f'exec python -u -m {module} "$@"' in text
        assert "CUDA_VISIBLE_DEVICES" in text
    for script in [*scripts, METHOD.parent / "setup_eval_env.sh"]:
        assert script.stat().st_mode & 0o111
        subprocess.run(["bash", "-n", script], check=True)
