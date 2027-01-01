"""用离线微型 Qwen2 与 Qwen3 验证 SSA 的训练、文档缓存和公共评估入口。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib import import_module
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models
import torch
from torch.overrides import TorchFunctionMode
from transformers import (
    AutoTokenizer, DynamicCache, PreTrainedTokenizerFast,
    Qwen2Config, Qwen3Config, Qwen3ForCausalLM,
)

from benchmarks.comparison_runs import run_identity
from benchmarks.documents import (
    QuestionInput, add_method_metrics, evaluate_documents, skipped_answer,
)
from benchmarks.longbench_pro.data import SYSTEM_PROMPT as LONG_BENCH_PRO_SYSTEM
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.ssa import prepare_data, training
from reproductions.ssa.compact_attention import build_compact_plan, run_static_flex_attention
from reproductions.ssa.evaluation import model
from reproductions.ssa.evaluation.adapter import KVAccess, summarize_metrics
from reproductions.ssa.modeling_qwen3 import GistQwen3ForCausalLM, ensure_gist_tokens
from reproductions.ssa.source.ssa.attn_candidate import _DecodeKernelStepCache
from reproductions.ssa.source.ssa.gist_utils import Global_data
from reproductions.ssa.source.ssa.src.data import gist
from reproductions.ssa.source.ssa.gist_qwen2 import (
    GistQwen2ForCausalLM, eager_attention_forward_decoding,
)
from test_reproduction_tracking import mock_swanlab

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "reproductions/ssa"
TASKS = ("locomo", "longmemeval", "qasper", "musique", "longbench_qa", "babilong", "longbench_pro")
GIST_TOKENS = ["<gist>", "<Gist>", "<MGist>"]


def tiny_bpe():
    vocab = ["<pad>", "<eos>", "<unk>", "\n", *(chr(i) for i in range(32, 127)), "ab"]
    bpe = models.BPE({s: i for i, s in enumerate(vocab)}, [("a", "b")], unk_token="<unk>")
    raw = Tokenizer(bpe)
    raw.decoder = decoders.Fuse()
    return raw


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-ssa")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tiny_bpe(), pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
        additional_special_tokens=GIST_TOKENS,
        chat_template=(
            "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
            "{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}"
            "{{ message.role + '|' + message.content + eos_token }}{% endfor %}"
            "{% if add_generation_prompt %}assistant|{% endif %}"
        ),
    )
    tokenizer.save_pretrained(path)
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=1024, attn_implementation="eager",
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        GistQwen2ForCausalLM(config).bfloat16().eval().save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def qwen3_base(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-qwen3")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tiny_bpe(), pad_token="<|endoftext|>", eos_token="<|im_end|>",
        unk_token="<unk>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<|tool_call|>"],
        chat_template=(
            "{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content "
            "+ eos_token + '\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        ),
    )
    tokenizer.save_pretrained(path)
    config = Qwen3Config(
        vocab_size=len(tokenizer) + 13, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        attention_bias=False, tie_word_embeddings=True, max_position_embeddings=262144,
        rope_theta=1_000_000.0, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        Qwen3ForCausalLM(config).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def qwen3_checkpoint(tmp_path_factory, qwen3_base):
    path = tmp_path_factory.mktemp("tiny-ssa-qwen3")
    tokenizer = AutoTokenizer.from_pretrained(qwen3_base)
    network = GistQwen3ForCausalLM.from_pretrained(qwen3_base)
    ensure_gist_tokens(network, tokenizer)
    network.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def load_reader(checkpoint, system_prompt="S", **options):
    settings = model.checkpoint_settings(checkpoint, **options)
    return model.load_adapter({**settings, "system_prompt": system_prompt})


@pytest.mark.parametrize(("chunk_size", "meta_gist"), [([8], 0), ([4, 4], 1)])
def test_cpu_checkpoint_and_runtime(checkpoint, chunk_size, meta_gist):
    reader = load_reader(checkpoint, chunk_size=chunk_size, meta_gist=meta_gist)
    assert isinstance(reader.model, GistQwen2ForCausalLM)
    assert not reader.model.training and reader.model.device.type == "cpu"
    assert reader.model.dtype == torch.bfloat16
    assert reader.window == 1024
    assert reader.gist_ids == reader.tokenizer.convert_tokens_to_ids(GIST_TOKENS[:len(chunk_size)])
    history = "x" * 48
    sample = QuestionInput("q", history + "?", 2)
    doc, = reader.prepare_contexts([(history, [sample])])
    assert doc.statistics["attn_impl"] == "ref"
    assert doc.statistics["prefill_kernel"] == "dense"
    assert doc.statistics["chunk_size"] == chunk_size
    assert doc.statistics["meta_gist"] == meta_gist
    assert isinstance(doc.state.cache, DynamicCache)
    assert doc.state.ids.shape == (1, doc.state.cache.get_seq_length())
    assert set(reader.gist_ids) <= set(doc.state.ids[0].tolist())
    raw = [i for i in doc.state.ids[0].tolist() if i not in reader.gist_ids]
    assert raw == reader.tokenizer.encode("system|S<eos>user|" + history)
    assert raw + doc.questions[0].inputs == reader.prompt.encode(sample.prompt)


def test_longbench_pro_without_implicit_system_message(checkpoint):
    reader = load_reader(checkpoint, system_prompt=LONG_BENCH_PRO_SYSTEM)
    assert reader.prompt.system_prompt is None
    history = "The capital of Norway is Oslo."
    sample = QuestionInput("pro", history + "\n\n\n\nCity?", 1)
    doc, = reader.prepare_contexts([(history, [sample])])
    raw = [i for i in doc.state.ids[0].tolist() if i not in reader.gist_ids]
    assert raw == reader.tokenizer.encode("user|" + history)
    assert raw + doc.questions[0].inputs == reader.tokenizer.encode(
        "user|" + sample.prompt + "<eos>assistant|"
    )


def test_window_planning_and_mixed_batch(checkpoint):
    reader = load_reader(checkpoint, max_positions=78)
    assert reader.window == 78
    history = "x" * 40
    long_history = "z" * 1024
    long_sample = QuestionInput("long", long_history + "?", 1)
    overflow = QuestionInput("over", history + "?", reader.window)
    calls = []

    def observe(module, args):
        assert not torch.is_autocast_enabled("cpu")
        calls.append(module)

    with reader.model.register_forward_pre_hook(observe):
        skipped = reader.prepare_contexts([(long_history, [long_sample]), (history, [overflow])])
        assert all(doc.state is None for doc in skipped)
        assert not calls
        expected = {}
        for doc, sample, text in zip(
            skipped, [long_sample, overflow], [long_history, history], strict=True,
        ):
            answer = doc.questions[0].inputs
            gist = answer["gist_tokens"]
            assert gist > 0
            expected[sample.id] = skipped_answer(
                "model_window_exceeded",
                prompt_tokens=len(reader.prompt.encode(sample.prompt)) + gist,
                context_tokens=len(text), gist_tokens=gist, model_window=reader.window,
                max_new_tokens=sample.max_new_tokens,
            )
            assert answer == expected[sample.id]

        # 相同正文和问题，生成预算恰好用完窗口与超出一个位置。
        budget = reader.window - expected["over"]["prompt_tokens"]
        assert budget > 0
        exact = QuestionInput("fit", overflow.prompt, budget)
        above = QuestionInput("above", overflow.prompt, budget + 1)
        rows = {}
        contexts = {}

        def collect(sample, answer, stats):
            rows[sample.id] = answer
            contexts[sample.id] = stats

        with torch.autocast("cpu", dtype=torch.bfloat16):
            evaluate_documents(
                [(long_history, [long_sample]), (history, [overflow, exact, above])],
                reader, 4, collect,
            )
    # 模拟同一文档的可答题已完成，续评只剩超窗题。公共汇总要求前后布局一致。
    assert contexts["over"] == skipped[1].statistics == contexts["fit"]
    report = {}
    add_method_metrics(
        report, [{**rows[name], "context": contexts[name]} for name in ("long", "fit", "over")],
        ["long", "short", "short"], summarize_metrics,
    )
    stored = report["method_metrics"]["mean_total_stored_kv_tokens"]
    assert stored == contexts["fit"]["total_stored_kv_tokens"] < reader.window
    fit = rows.pop("fit")
    assert isinstance(fit["prediction"], str)
    assert fit["prompt_tokens"] + budget == reader.window
    assert 1 <= fit["generated_tokens"] <= budget
    assert rows == {**expected, "above": {**expected["over"], "max_new_tokens": budget + 1}}
    assert calls


@pytest.mark.parametrize("task", TASKS)
def test_benchmark_entrypoint(checkpoint, task, monkeypatch):
    entry = import_module(f"reproductions.ssa.evaluation.eval_{task}")
    assert entry.run_evaluation is import_module(f"benchmarks.{task}.evaluate").run_evaluation
    launch = Mock()
    monkeypatch.setattr(entry, "run_evaluation", launch)
    options = ["--checkpoint", str(checkpoint)]
    if task == "longbench_pro":
        options += ["--chunk-size", "4", "4", "--meta-gist", "1", "--decode-select", "group",
                    "--no-selective", "--top-k", "2", "--max-positions", "256"]
        chunks, select, label = [4, 4], "group", "chunk4-4_group"
    else:
        chunks, select, label = [8], "head", "chunk8_head"
    entry.main(options)
    launch.assert_called_once()
    args, method, settings, factory = launch.call_args.args
    assert args.output_root == ROOT / "artifacts/reproductions/ssa"
    assert method == "ssa" and factory is model.load_adapter
    system = (QA_SYSTEM_PROMPT if task in ("locomo", "longmemeval")
              else import_module(f"benchmarks.{task}.data").SYSTEM_PROMPT)
    assert settings["system_prompt"] == system
    assert settings["chunk_size"] == chunks and settings["decode_select"] == select
    assert settings["meta_gist"] == len(chunks) - 1
    assert settings["selective"] is (task != "longbench_pro")
    assert settings["top_k"] == (2 if task == "longbench_pro" else None)
    assert launch.call_args.kwargs == {
        "output_name": label, "checkpoint_name": checkpoint.name,
        "summarize_method": summarize_metrics,
    }
    assert run_identity({"method": method, "settings": settings}) == (
        str(checkpoint.resolve()), checkpoint.name, (tuple(chunks), select), label,
    )
    json.dumps(settings, allow_nan=False)


def test_executable_scripts():
    scripts = sorted((METHOD / "scripts").glob("*.sh"))
    names = {f"eval_{task}" for task in TASKS} | {"prepare_data", "train_pt", "train_ft"}
    assert {script.stem for script in scripts} == names
    for script in scripts:
        text = script.read_text()
        if script.stem == "prepare_data":
            assert 'exec python -u -m reproductions.ssa.prepare_data "$@"' in text
        elif script.stem.startswith("train_"):
            stage = script.stem.removeprefix("train_")
            assert 'CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"' in text
            assert "exec torchrun --standalone" in text
            assert f'-m reproductions.ssa.training --stage {stage} "$@"' in text
        else:
            assert f'exec python -u -m reproductions.ssa.evaluation.{script.stem} "$@"' in text
            assert 'CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"' in text
    for script in [*scripts, METHOD.parent / "setup_eval_env.sh"]:
        assert os.access(script, os.X_OK)
        subprocess.run(["bash", "-n", script], check=True)


@torch.inference_mode()
def full_prefill(reader, prefix, question):
    """每题从空缓存开始，用原版完整 gist mask 预填，随后逐 token 生成。"""
    ids = torch.cat((prefix, torch.tensor([question.inputs])), dim=1)
    make_mask = (gist.make_gist_mask if len(reader.gist_ids) == 1
                 else gist.make_hierarchical_gist_mask_greedy)
    mask = make_mask(ids, reader.gist_ids, reader.chunks[0], attention_sink_size=3,
                     num_previous_chunks=1, pad_token=reader.tokenizer.pad_token_id)
    cache = None
    generated, logits = [], []
    with reader._runtime():
        for _ in range(question.sample.max_new_tokens):
            output = reader.model(
                input_ids=ids, attention_mask=torch.ones((1, mask.size(-1))),
                attention_mask_gist=mask, past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
            cache = output.past_key_values
            logits.append(output.logits[0, -1].clone())
            scores = logits[-1].clone()
            scores[reader.tokenizer.convert_tokens_to_ids(GIST_TOKENS)] = -torch.inf
            ids = scores.argmax().view(1, 1)
            generated.append(ids.item())
            if generated[-1] in reader.eos:
                break
            mask = torch.nn.functional.pad(mask[:, :, -1:, :], (0, 1), value=True)
    return generated, logits


@pytest.mark.parametrize(("weights", "chunks", "meta", "mode"), [
    ("checkpoint", [8], 0, "head"), ("checkpoint", [4, 4], 1, "head"),
    ("checkpoint", [4, 4], 1, "group"),
    ("qwen3_checkpoint", [4], 0, "head"), ("qwen3_checkpoint", [2, 2], 1, "head"),
])
def test_fork_matches_independent_full_prefill(request, weights, chunks, meta, mode):
    checkpoint = request.getfixturevalue(weights)
    reader = load_reader(checkpoint, chunk_size=chunks, meta_gist=meta, decode_select=mode)
    text = "A short line. " * 7 + "a"
    samples = [QuestionInput(str(i), text + suffix, 4)
               for i, suffix in enumerate(["b?", " longer?", "b?"])]
    calls, observed = [], []

    def trace(module, args, kwargs, output):
        calls.append(kwargs["input_ids"].size(1))
        observed.append(output.logits[0, -1].clone())

    with reader.model.register_forward_hook(trace, with_kwargs=True):
        doc, = reader.prepare_contexts([(text, samples)])
        state = doc.state
        assert calls == [state.ids.size(1)]
        assert doc.questions[0].inputs[0] == reader.tokenizer.convert_tokens_to_ids("ab")
        snapshot = [(k.clone(), v.clone()) for k, v in state.cache]
        assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in snapshot)
        results = []
        reader.answer_batch([state] * 3, doc.questions, lambda q, a: results.append(a))
    assert calls.count(state.ids.size(1)) == 1
    assert state.cache.get_seq_length() == state.ids.size(1)
    for (k, v), (key, value) in zip(state.cache, snapshot, strict=True):
        assert torch.equal(k, key) and torch.equal(v, value)
    assert reader.model.tmp_ids is Global_data.last_pos is Global_data.gist_token_id is None
    assert _DecodeKernelStepCache.input_ids_ref is None
    assert all(getattr(layer.self_attn, "_gist_decode_cache", None) is None
               for layer in reader.model.model.layers)
    cursor = 1
    for question, answer in zip(doc.questions, results, strict=True):
        tokens, expected = full_prefill(reader, state.ids, question)
        assert tokens == answer["generated_token_ids"]
        assert answer["generated_tokens"] == len(tokens)
        assert answer["prompt_tokens"] == state.ids.size(1) + len(question.inputs)
        assert answer["generation_seconds"] >= 0 and answer["decode_batch_size"] == 1
        for logits in expected:
            torch.testing.assert_close(observed[cursor], logits, atol=0, rtol=0)
            cursor += 1
    assert cursor == len(observed)
    assert results[0]["generated_token_ids"] == results[-1]["generated_token_ids"]
    assert results[0]["accessed_raw_kv_tokens"] == results[-1]["accessed_raw_kv_tokens"]


@torch.inference_mode()
def test_greedy_suppresses_all_gist_ids(checkpoint):
    reader = load_reader(checkpoint)
    # 让三个控制 token 在每步都排在正常答案和 EOS 之前。
    model = reader.model
    model.model.embed_tokens.weight.fill_(1)
    for layer in model.model.layers:
        layer.self_attn.o_proj.weight.zero_()
        layer.mlp.down_proj.weight.zero_()
    model.lm_head.weight.zero_()
    model.lm_head.weight[reader.tokenizer.additional_special_tokens_ids] = 2
    answer_id = reader.tokenizer.convert_tokens_to_ids("X")
    model.lm_head.weight[answer_id] = 1
    text = "xyz" * 20
    doc, = reader.prepare_contexts([(text, [QuestionInput("q", text + "?", 3)])])
    results = []
    reader.answer_batch([doc.state], doc.questions, lambda q, a: results.append(a))
    model.lm_head.weight[reader.tokenizer.eos_token_id] = 1.5
    reader.answer_batch([doc.state], doc.questions, lambda q, a: results.append(a))
    assert results[0]["generated_token_ids"] == [answer_id] * 3
    assert results[0]["prediction"] == "XXX" and results[0]["stop_reason"] == "max_new_tokens"
    assert results[1]["generated_token_ids"] == [reader.tokenizer.eos_token_id]
    assert results[1]["stop_reason"] == "eos"


class AttentionRows(TorchFunctionMode):
    """旁观真实 SDPA 调用，保留每层实际用于预测的最后一行。"""

    def __init__(self):
        self.rows = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.scaled_dot_product_attention:
            mask = kwargs["attn_mask"]
            row = mask[0, :, -1]
            self.rows.append(row if row.dtype == torch.bool else row == 0)
        return func(*args, **kwargs)


@pytest.mark.parametrize(("weights", "head_dim", "chunks", "meta", "selective", "mode"), [
    ("checkpoint", 8, [8], 0, True, "head"), ("checkpoint", 8, [4, 4], 1, True, "head"),
    ("checkpoint", 8, [4, 4], 1, True, "group"), ("checkpoint", 8, [4, 4], 1, False, "head"),
    ("qwen3_checkpoint", 32, [4], 0, True, "head"),
    ("qwen3_checkpoint", 32, [2, 2], 1, True, "head"),
])
def test_exact_kv_positions(request, weights, head_dim, chunks, meta, selective, mode):
    checkpoint = request.getfixturevalue(weights)
    reader = load_reader(checkpoint, chunk_size=chunks, meta_gist=meta, selective=selective,
                         top_k=2, decode_select=mode)
    text = "New York and London. " * 6
    doc, = reader.prepare_contexts([(text, [QuestionInput("q", text + " Where?", 3)])])
    state = doc.state
    ids = state.ids[0]
    is_gist = torch.isin(ids, torch.tensor(reader.gist_ids))
    n = len(ids)
    assert doc.statistics["context_tokens"] == len(reader.tokenizer.encode(text))
    assert doc.statistics["gist_tokens"] == is_gist.sum()
    assert doc.statistics["raw_kv_tokens"] == (~is_gist).sum()
    assert doc.statistics["total_stored_kv_tokens"] == n == state.cache.get_seq_length()
    for key, value in state.cache:
        assert key.shape == value.shape == (1, 2, n, head_dim)
    # 从官方完整 mask 独立取出基础可见集。
    make_mask = gist.make_hierarchical_gist_mask_greedy if meta else gist.make_gist_mask
    full = torch.cat((ids, torch.tensor(doc.questions[0].inputs)))
    base = make_mask(full[None], reader.gist_ids, chunks[0], attention_sink_size=3,
                     num_previous_chunks=1, pad_token=reader.tokenizer.pad_token_id)[0, 0, -1, :n]
    assert torch.equal(base, state.suffix_mask)
    results = []
    with AttentionRows() as calls:
        reader.answer_batch([state], doc.questions, lambda q, a: results.append(a))
    answer, = results
    steps = answer["generated_tokens"]
    assert steps > 1
    assert len(calls.rows) == (2 if selective else 0) * steps
    # 第 0 层为 eager，其余层直接读取 SDPA 的 mask，排除问题和答案位置。
    base_layers = 1 if selective else 3
    raw = (base & ~is_gist).sum().item() * steps * base_layers
    scored = (base & is_gist).sum().item() * steps * base_layers
    for row in calls.rows:
        assert torch.equal(row[0::2], row[1::2])
        raw += (row[::2, :n] & ~is_gist).sum().item() / 2
        scored += is_gist.sum().item()
    assert answer["accessed_raw_kv_tokens"] == pytest.approx(raw / (3 * steps))
    assert answer["accessed_gist_kv_tokens"] == pytest.approx(scored / (3 * steps))
    assert answer["total_accessed_kv_tokens"] == pytest.approx((raw + scored) / (3 * steps))

    # 直接按 CUDA compaction 的逐位置谓词核对同一组选择的加权计数，含首尾重叠。
    chunk = (ids == reader.gist_ids[0]).long().cumsum(0)
    selected = torch.zeros(2, int(chunk[-1]) + 1, dtype=torch.uint8)
    selected[0, [0, 1, -2]] = 1
    selected[1, [2, 3]] = 1
    access = KVAccess(state)
    access.record_chunks(selected)
    unfolded = (selected[:, chunk].bool() | base) & ~is_gist
    assert access.raw_counts[0].item() == unfolded.sum().item() / 2


def test_method_metrics():
    skipped = skipped_answer("model_window_exceeded", generated_tokens=20, stop_reason="eos")
    assert summarize_metrics([], {}) == {}
    empty = {"context_tokens": 200, "total_stored_kv_tokens": 0}
    assert summarize_metrics([skipped], {"long": empty}) == {}
    contexts = {
        "a": {"gist_tokens": 4, "raw_kv_tokens": 32, "total_stored_kv_tokens": 36},
        "b": {"gist_tokens": 6, "raw_kv_tokens": 48, "total_stored_kv_tokens": 54},
        "long": empty,
    }
    first = {"accessed_gist_kv_tokens": 4, "accessed_raw_kv_tokens": 10.5,
             "total_accessed_kv_tokens": 14.5, "generated_tokens": 4,
             "stop_reason": "max_new_tokens"}
    second = {"accessed_gist_kv_tokens": 6, "accessed_raw_kv_tokens": 15,
              "total_accessed_kv_tokens": 21, "generated_tokens": 1, "stop_reason": "eos"}
    assert summarize_metrics([first, first, skipped, second], contexts) == {
        "mean_gist_tokens": 5, "mean_raw_kv_tokens": 40, "mean_total_stored_kv_tokens": 45,
        "mean_accessed_gist_kv_tokens": 14 / 3, "mean_accessed_raw_kv_tokens": 12,
        "mean_total_accessed_kv_tokens": 50 / 3, "mean_generated_tokens": 3,
        "max_new_tokens_samples": 2, "max_new_tokens_rate": 2 / 3,
    }

    first = {**first, "dataset": "qasper", "context": {"document_id": "a", "context_tokens": 29}}
    other = {**first, "accessed_raw_kv_tokens": 3.25, "total_accessed_kv_tokens": 7.25}
    second = {**second, "dataset": "musique", "context": {"document_id": "b", "context_tokens": 42}}
    metrics = summarize_metrics([first, other, second, {**second, **skipped}], contexts)
    assert metrics["mean_ecr"] == pytest.approx((2 + 4 + 2) / 3)
    assert metrics["ecr_by_dataset"] == {"qasper": 3, "musique": 2}


@pytest.mark.parametrize(("mode", "top_k", "expected"), [
    ("head", None, [0, 2]), ("group", None, [2]), ("group", 2, [0, 2]),
])
def test_selection_and_top_k_override(checkpoint, mode, top_k, expected):
    reader = load_reader(checkpoint, decode_select=mode, top_k=top_k)
    module = reader.model.model.layers[1].self_attn
    ids = torch.tensor([[11, reader.gist_ids[0]] * 4 + [23]])
    # 每组两个查询头依次最偏好块 0、1，组内分数之和在块 1 达到最大。
    q = torch.zeros(1, 4, 1, 8)
    q[0, ::2, 0, 0] = 1
    q[0, 1::2, 0, 1] = 1
    k = torch.zeros(1, 2, 9, 8)
    k[:, :, 1, 0] = 2
    k[:, :, 3, 1] = 3
    mask = torch.full((1, 1, 1, 9), -torch.inf)
    mask[..., -1] = 0
    with reader._runtime(), AttentionRows() as calls:
        eager_attention_forward_decoding(
            module, q, k, k, mask, module.scaling, tmp_ids=ids, causal_mask=torch.zeros_like(mask),
        )
    row, = calls.rows
    for head in row:
        assert [i for i in range(0, 8, 2) if head[i]] == expected


@pytest.mark.parametrize(("weights", "chunks", "meta"), [
    ("checkpoint", [8], 0), ("checkpoint", [4, 4], 1),
    ("qwen3_checkpoint", [4], 0), ("qwen3_checkpoint", [2, 2], 1),
])
def test_sparse_dispatcher_dense_prefill_on_cpu(request, weights, chunks, meta):
    # 优化版 prefill 的 dense 分支只依赖 PyTorch。生成首个 token 无需运行 CUDA decode。
    checkpoint = request.getfixturevalue(weights)
    reader = load_reader(checkpoint, chunk_size=chunks, meta_gist=meta)
    text = "Notes from Berlin. " * 6
    sample = QuestionInput("q", text + " Where?", 1)
    reader.runtime["attn_impl"] = "sparse"
    doc, = reader.prepare_contexts([(text, [sample])])
    actual = []
    reader.answer_batch([doc.state], doc.questions, lambda q, a: actual.append(a))
    reader.runtime["attn_impl"] = "ref"
    tokens, _ = full_prefill(reader, doc.state.ids, doc.questions[0])
    assert actual[0]["generated_token_ids"] == tokens
    assert _DecodeKernelStepCache.input_ids_ref is None


@pytest.mark.parametrize(("spare", "tied"), [(13, True), (0, True), (13, False), (0, False)])
@torch.no_grad()
def test_qwen3_gist_token_rows(qwen3_base, spare, tied):
    tokenizer = AutoTokenizer.from_pretrained(qwen3_base)
    original = list(tokenizer.additional_special_tokens)
    size = len(tokenizer) + spare
    config = Qwen3Config.from_pretrained(qwen3_base, vocab_size=size, tie_word_embeddings=tied)
    network = GistQwen3ForCausalLM(config)
    if not spare:
        tokenizer.pad_token = None
    before = [layer.weight.clone() for layer in (network.model.embed_tokens, network.lm_head)]
    ids = ensure_gist_tokens(network, tokenizer)
    assert tokenizer.padding_side == "left"
    assert tokenizer.pad_token == ("<|endoftext|>" if spare else tokenizer.eos_token)
    assert tokenizer.additional_special_tokens == original + GIST_TOKENS
    assert ids == tokenizer.convert_tokens_to_ids(GIST_TOKENS)
    assert network.config.vocab_size == max(len(tokenizer), size)
    assert (network.model.embed_tokens.weight is network.lm_head.weight) is tied
    layers = (network.model.embed_tokens, network.lm_head)
    keep = [i for i in range(size) if i not in ids]
    for old, layer in zip(before, layers, strict=True):
        assert layer.weight.size(0) == max(len(tokenizer), size)
        assert torch.equal(layer.weight[keep], old[keep])
        torch.testing.assert_close(layer.weight[ids], old[keep].mean(0).expand(3, -1))
    # FT 从 PT checkpoint 恢复时应保留训练好的行。
    for layer in layers:
        layer.weight[ids] = 0.5
    assert ensure_gist_tokens(network, tokenizer) == ids
    assert all((layer.weight[ids] == 0.5).all() for layer in layers)


@torch.inference_mode()
def test_qwen3_causal_logits_match_hf(qwen3_checkpoint):
    reader = load_reader(qwen3_checkpoint)
    network = reader.model.float()
    reference = Qwen3ForCausalLM(network.config).float().eval()
    reference.load_state_dict(network.state_dict())
    ids = torch.arange(3, 49).reshape(2, 23)
    mask = torch.ones(2, 1, 23, 23, dtype=torch.bool).tril()
    with reader._runtime():
        actual = network(input_ids=ids, attention_mask_gist=mask, selective_inference=False)
        torch.testing.assert_close(actual.logits, reference(input_ids=ids).logits)

        # 唯一的 gist 块必定被选中，选择层应与显式平移 RoPE 的普通注意力一致。
        ids[:, 11] = reader.gist_ids[0]
        pos = torch.arange(23) - (ids == reader.gist_ids[0]).cumsum(1)
        actual = network(input_ids=ids, attention_mask_gist=mask, use_cache=True)
        torch.testing.assert_close(actual.logits, reference(input_ids=ids, position_ids=pos).logits)
        assert torch.equal(Global_data.last_pos, pos[:, -1:])


def test_qwen3_checkpointed_suffix_loss_and_gradients(qwen3_checkpoint):
    reader = load_reader(qwen3_checkpoint, chunk_size=[4], top_k=2)
    network = reader.model.float().requires_grad_(True).train()
    prefix = reader._insert_gists(reader.tokenizer.encode("New York and London. " * 2))
    ids = torch.tensor([prefix + [7] * 550, prefix + [11] * 550])
    mask = gist.make_gist_mask(ids, reader.gist_ids, 4, attention_sink_size=3,
                               num_previous_chunks=1, pad_token=reader.tokenizer.pad_token_id)
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    labels[1, -40:-5] = -100
    projected = []

    def count_rows(module, args):
        projected.append(args[0].numel() // network.config.hidden_size)

    with reader._runtime():
        inputs = dict(input_ids=ids, attention_mask_gist=mask, use_cache=False)
        logits = network(**inputs).logits
        expected = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:])
        expected.backward()
        gradients = {name: p.grad.clone() for name, p in network.named_parameters()}
        network.zero_grad(set_to_none=True)
        network.gradient_checkpointing_enable({"use_reentrant": False})
        assert network.is_gradient_checkpointing
        with network.lm_head.register_forward_pre_hook(count_rows):
            result = network(**inputs, labels=labels)
        assert result.past_key_values is None
        assert sum(projected) == (labels[:, 1:] != -100).sum().item()
        torch.testing.assert_close(result.loss, expected)
        result.loss.backward()
        for name, parameter in network.named_parameters():
            torch.testing.assert_close(parameter.grad, gradients[name])


@pytest.mark.parametrize("optimizer", ["adamw", "adafactor"])
def test_ssa_weight_decay(optimizer):
    network = torch.nn.Module()
    network.embed = torch.nn.Embedding(5, 4)
    network.proj = torch.nn.Linear(4, 3)
    network.scale = torch.nn.Parameter(torch.ones(3))
    network.output = torch.nn.LayerNorm((3, 4))
    network.q_norm = torch.nn.Linear(4, 4, bias=False)
    args = SimpleNamespace(optimizer=optimizer, lr=0.1, weight_decay=0.2)
    opt, _ = training._optimizer(network, args)
    groups = {group["weight_decay"]: set(group["params"]) for group in opt.param_groups}
    assert groups[0.2] == {network.embed.weight, network.proj.weight}
    assert groups[0.0] == set(network.parameters()) - groups[0.2]
    # 零梯度时只有衰减组发生更新，覆盖多维 norm 和不含 norm 字样的一维参数。
    for param in network.parameters():
        torch.nn.init.ones_(param)
        param.grad = torch.zeros_like(param)
    opt.step()
    for name, param in network.named_parameters():
        expected = 0.98 if name in {"embed.weight", "proj.weight"} else 1.0
        torch.testing.assert_close(param, torch.full_like(param, expected))


@pytest.mark.parametrize(("device", "dtype"), [("cuda", torch.bfloat16), ("cpu", torch.float32)])
def test_ssa_checkpoint_precision(qwen3_checkpoint, tmp_path, device, dtype):
    network = GistQwen3ForCausalLM.from_pretrained(qwen3_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(qwen3_checkpoint)
    args = SimpleNamespace(output_dir=tmp_path, save_total_limit=1)
    saved = []
    training._save(network, tokenizer, args, 0, 1, saved, torch.device(device))
    path, = saved
    weights = load_file(path / "model.safetensors")
    assert Qwen3Config.from_pretrained(path).dtype == dtype
    assert "lm_head.weight" not in weights
    for name, param in network.named_parameters():
        assert param.dtype == torch.float32
        assert weights[name].dtype == dtype
        assert torch.equal(weights[name], param.to(dtype))
    restored = GistQwen3ForCausalLM.from_pretrained(path, dtype="auto")
    assert restored.lm_head.weight is restored.model.embed_tokens.weight
    assert restored.lm_head.weight.dtype == dtype


@pytest.mark.parametrize(("rank", "world_size", "cpu_offload"), [(0, 2, False), (1, 2, False), (0, 1, True)])
def test_ssa_fsdp_master_weights(qwen3_base, tmp_path, rank, world_size, cpu_offload, monkeypatch):
    Qwen3ForCausalLM.from_pretrained(qwen3_base, dtype=torch.bfloat16).save_pretrained(tmp_path)
    AutoTokenizer.from_pretrained(qwen3_base).save_pretrained(tmp_path)
    device = torch.device("cuda", rank)
    # 只替换 GPU 上的 RoPE 分配和 FSDP 封装，检查交给 FSDP 的真实模型。
    rotary_cls = training.Qwen3RotaryEmbedding
    rotary = Mock(side_effect=lambda config, device: rotary_cls(config, device="cpu"))
    wrap = Mock(side_effect=lambda model, **kwargs: model)
    monkeypatch.setattr(training, "Qwen3RotaryEmbedding", rotary)
    monkeypatch.setattr(training, "FSDP", wrap)
    monkeypatch.setattr(training.dist, "is_initialized", lambda: True)
    args = SimpleNamespace(
        stage="pt", model_path=tmp_path, gradient_checkpointing=True, cpu_offload=cpu_offload,
    )
    network, tokenizer, ids = training._load_model(args, device, rank, world_size)
    assert ids == tokenizer.convert_tokens_to_ids(GIST_TOKENS)
    assert network.lm_head.weight is network.model.embed_tokens.weight
    for param in network.parameters():
        assert param.dtype == torch.float32
        assert param.device.type == ("meta" if rank else "cpu")
    rotary.assert_called_once_with(network.config, device=device)
    assert network.model.rotary_emb.inv_freq.dtype == torch.float32
    options = wrap.call_args.kwargs
    assert options["device_id"] == device and options["sync_module_states"]
    assert options["cpu_offload"] == training.CPUOffload(offload_params=cpu_offload)
    assert options["ignored_modules"] == [network.model.rotary_emb]
    precision = options["mixed_precision"]
    assert precision.param_dtype == precision.buffer_dtype == torch.bfloat16
    assert precision.reduce_dtype == torch.float32


def test_ssa_parse_args_defaults():
    base = ["--stage", "ft", "--checkpoint", "c", "--train-file", "t.jsonl", "--output-dir", "o"]
    default_args = training.parse_args(base)
    assert default_args.optimizer == "adamw" and default_args.cpu_offload is False
    assert default_args.swanlab_project == "ssa-reproduction"
    assert default_args.swanlab_mode == "online"
    offload_args = training.parse_args([*base, "--cpu-offload"])
    assert offload_args.cpu_offload is True


def test_qwen3_prepare_defaults():
    assert prepare_data.RAW == Path("data/raw/long-llm")
    for mode in ("pt", "ft"):
        args = prepare_data.parse_args(["--mode", mode, "--model-path", "m", "--output-dir", "o"])
        assert args.train_file
        assert all(path.startswith("data/raw/long-llm/") for path in args.train_file)


@pytest.mark.parametrize("marker", GIST_TOKENS)
def test_qwen3_rejects_reserved_input(qwen3_base, tmp_path, marker):
    raw = tmp_path / "train.jsonl"
    raw.write_text(json.dumps({"text": "x" * 40 + marker}) + "\n")
    with pytest.raises(ValueError, match="reserved gist"):
        prepare_data.main([
            "--mode", "pt", "--model-path", str(qwen3_base), "--train-file", str(raw),
            "--output-dir", str(tmp_path / "pt"), "--min-length", "10",
        ])


@pytest.mark.parametrize("chunks", [[4], [2, 2]])
def test_qwen3_prepare_train_and_load(qwen3_base, tmp_path, chunks):
    text = tmp_path / "text.json"
    texts = ("short", "w" * 257, "x" * 40, "y" * 42, "z" * 44)
    text.write_text(json.dumps([{"text": value} for value in texts]))
    turns = [("user", "Where?"), ("assistant", "Oslo"), ("user", "When?"), ("assistant", "May")]
    roles = {"user": "human", "assistant": "gpt"}
    messages = [{"role": r, "content": s} for r, s in turns]
    sharegpt = [{"from": roles[r], "value": s} for r, s in turns]
    chat = tmp_path / "chat.jsonl"
    chat.write_text("".join(json.dumps({"conversations": m}) + "\n" for m in (messages, sharegpt)))
    meta = len(chunks) - 1
    options = ["--chunk-size", *map(str, chunks), "--meta-gist", str(meta)]
    common = [
        "--model-path", str(qwen3_base), "--min-length", "12", "--max-length", "256",
        "--prefix-ratio-min", "0.5", "--prefix-ratio-max", "0.5", *options,
    ]
    pt = tmp_path / "pt"
    ft = tmp_path / "ft"
    prepare_data.main([
        "--mode", "pt", "--train-file", str(text), "--max-samples", "2",
        "--output-dir", str(pt), *common,
    ])
    prepare_data.main([
        "--mode", "ft", "--train-file", str(chat), f"{text}[1]", "--output-dir", str(ft), *common,
    ])
    tokenizer = AutoTokenizer.from_pretrained(qwen3_base)
    tokenizer.add_special_tokens({"additional_special_tokens": GIST_TOKENS},
                                 replace_additional_special_tokens=False)
    reserved = tokenizer.convert_tokens_to_ids(GIST_TOKENS)
    previous = load_file(qwen3_base / "model.safetensors")
    source = ["--model-path", str(qwen3_base)]
    for path, optimizer, count in [(pt, "adamw", 2), (ft, "adafactor", 3)]:
        prepared = path / "train.jsonl"
        metadata = json.loads((path / "preparation.json").read_text())
        rows = [json.loads(row) for row in prepared.read_text().splitlines()]
        assert metadata["mode"] == path.name and metadata["num_samples"] == len(rows) == count
        assert metadata["gist_token_ids"] == reserved
        if path == ft:
            assert rows[0] == rows[1]
        for index, row in enumerate(rows):
            ids, labels = row["input_ids"], row["labels"]
            assert len(ids) == len(labels) == row["length"]
            assert set(ids).intersection(reserved) == set(reserved[:len(chunks)])
            assert all(y == -100 or (x == y and x not in reserved)
                       for x, y in zip(ids, labels, strict=True))
            raw = [x for x in ids if x not in reserved]
            targets = [y for y in labels if y != -100]
            if path == ft and index < 2:
                assert raw == tokenizer.apply_chat_template(messages, tokenize=True)
                assert targets == tokenizer.encode("Oslo<|im_end|>May<|im_end|>")
                assert set(ids[labels.index(targets[0]):]).isdisjoint(reserved)
            else:
                assert 12 <= len(raw) - 1 <= 256
                assert ids[:3] == raw[:3] and raw[-1] == tokenizer.eos_token_id
                assert targets == raw[(len(raw) - 1) // 2:]
                assert labels == [-100] * (len(ids) - len(targets)) + targets

        output = path / "train"
        training.main([
            "--stage", path.name, *source, "--train-file", str(prepared),
            "--output-dir", str(output), "--steps", "2", "--save-steps", "1",
            "--grad-accum", "1", "--batch-size", "2", "--lr", "0.001",
            "--optimizer", optimizer, "--swanlab-mode", "disabled", *options,
        ])
        assert Global_data.gist_token_id is Global_data.last_pos is None
        metrics = [json.loads(row) for row in (output / "metrics.jsonl").read_text().splitlines()]
        assert [m["step"] for m in metrics] == [1, 2]
        assert all(math.isfinite(m["loss"]) and 0 < m["grad_norm"] < math.inf for m in metrics)
        summary = json.loads((output / "training_summary.json").read_text())
        assert summary["stage"] == path.name and summary["optimizer"] == optimizer
        assert summary["gradient_checkpointing"] and summary["selective"] == (path == ft)
        saved = output / "checkpoint-2"
        assert list(output.glob("checkpoint-*")) == [saved]
        weights = load_file(saved / "model.safetensors")
        assert all(w.dtype == torch.float32 and w.isfinite().all() for w in weights.values())
        for key in ("model.layers.1.self_attn.q_norm.weight", "model.embed_tokens.weight"):
            assert not torch.equal(weights[key], previous[key])
        previous = weights
        source = ["--checkpoint", str(saved)]

    reader = load_reader(saved, chunk_size=chunks, meta_gist=meta)
    assert isinstance(reader.model, GistQwen3ForCausalLM)
    assert reader.model.lm_head.weight is reader.model.model.embed_tokens.weight
    assert torch.equal(reader.model.lm_head.weight, weights["model.embed_tokens.weight"].bfloat16())
    assert reader.gist_ids == reserved[:len(chunks)]


def _ssa_resume_args(tmp_path, stage, source, chunks):
    # 两个微批累积一步。第 2 步分别停在 PT 的短尾批之后和 FT 的 epoch 中间。
    if stage == "pt":
        rows = [{"text": (c + " ") * (15 + i)} for i, c in enumerate("xyz")]
    else:
        rows = [{"conversations": [
            {"role": "user", "content": f"Repeat the word {word}."},
            {"role": "assistant", "content": word},
        ]} for word in ("one", "two", "three", "four", "five")]
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(rows))
    data = tmp_path / "prepared"
    options = ["--chunk-size", *map(str, chunks), "--meta-gist", str(len(chunks) - 1)]
    prepare_data.main([
        "--mode", stage, "--model-path", str(source), "--train-file", str(raw),
        "--output-dir", str(data), "--min-length", "12", *options,
    ])
    return [
        "--stage", stage, "--model-path" if stage == "pt" else "--checkpoint", str(source),
        "--train-file", str(data / "train.jsonl"), "--grad-accum", "2", "--steps", "4",
        "--save-steps", "2", "--save-total-limit", "3", *options,
    ]


@pytest.mark.parametrize("optimizer", ["adamw", "adafactor"])
@pytest.mark.parametrize("stage", ["pt", "ft"])
@pytest.mark.parametrize("chunks", [[4], [2, 2]])
def test_ssa_exact_resume(qwen3_base, qwen3_checkpoint, tmp_path, stage, optimizer, chunks):
    source = qwen3_base if stage == "pt" else qwen3_checkpoint
    args = _ssa_resume_args(tmp_path, stage, source, chunks)
    args += ["--optimizer", optimizer, "--swanlab-mode", "disabled"]
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    training.main([*args, "--output-dir", str(full)])
    intermediate = full / "checkpoint-2"
    meta = json.loads((intermediate / "trainer_state.json").read_text())
    assert meta["format_version"] == 1 and not meta["sharded"]
    assert (meta["epoch"], meta["batch_offset"]) == ((1, 0) if stage == "pt" else (0, 4))
    shutil.copytree(intermediate, resumed / intermediate.name)
    metrics = resumed / "metrics.jsonl"
    shutil.copyfile(full / metrics.name, metrics)
    with metrics.open("a") as stream:
        stream.write('{"step": 3, "loss": -1}\n{"step":')
    (resumed / "checkpoint-10").mkdir()
    training.main([*args, "--output-dir", str(resumed), "--resume"])

    expected = [json.loads(line) for line in (full / metrics.name).read_text().splitlines()]
    actual = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [row["step"] for row in actual] == [1, 2, 3, 4]
    assert actual[:2] == expected[:2]
    for row, reference in zip(actual[2:], expected[2:], strict=True):
        for key in ("loss", "grad_norm", "lr"):
            assert row[key] == reference[key]
    summary = json.loads((resumed / "training_summary.json").read_text())
    assert meta["elapsed_seconds"] <= actual[2]["elapsed_seconds"] <= summary["elapsed_seconds"]
    for output in (full, resumed):
        final = output / "checkpoint-4"
        assert not (final / "trainer_state.json").exists()
        assert not list(final.glob("training_state*.pt*"))
    torch.testing.assert_close(
        load_file(resumed / "checkpoint-4/model.safetensors"),
        load_file(full / "checkpoint-4/model.safetensors"), atol=0, rtol=0,
    )


def test_ssa_swanlab_resume(qwen3_checkpoint, tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    args = _ssa_resume_args(tmp_path, "ft", qwen3_checkpoint, [4])
    args += ["--optimizer", "adafactor"]
    full, tracked = tmp_path / "full", tmp_path / "trial" / "ft"
    training.main([*args, "--output-dir", str(full), "--swanlab-mode", "disabled"])
    init.assert_not_called()

    # 第 3 步发布失败后，保留第 2 步的完整断点供续训。
    log = init.return_value.log
    original = log.side_effect

    def interrupt(values, *, step):
        original(values, step=step)
        if step == 3:
            raise ConnectionError("interrupted")

    log.side_effect = interrupt
    args += ["--output-dir", str(tracked), "--swanlab-tags", "study:resume"]
    with pytest.raises(ConnectionError, match="interrupted"):
        training.main(args)
    log.side_effect = original
    first = init.call_args.kwargs
    assert first["project"] == "ssa-reproduction" and first["name"] == "trial_ft"
    assert first["group"] == "ssa_ft" and first["job_type"] == "train"
    assert first["tags"] == [
        "method:ssa", "optimizer:adafactor", "scope:reproduction", "stage:ft", "study:resume",
    ]
    config = first["config"]
    assert config["checkpoint"] == str(qwen3_checkpoint) and config["selective"]
    assert config["effective_batch_size"] == 2 and config["num_samples"] == 5
    assert config["steps_per_epoch"] == 3 and config["steps"] == 4
    assert config["world_size"] == 1 and not config["sharded"]
    assert len(config["gist_token_ids"]) == len(GIST_TOKENS)
    meta = json.loads((tracked / "checkpoint-2/trainer_state.json").read_text())["run_meta"]
    assert not any(key.startswith("swanlab_") for key in meta)

    with pytest.raises(ValueError, match="run_meta mismatch: seed"):
        training.main([*args, "--resume", "--seed", "9"])
    init.assert_called_once()
    training.main([*args, "--resume"])
    assert init.call_count == 2
    resumed = init.call_args.kwargs
    assert resumed["id"] == init.return_value.id and resumed["resume"] == "must"
    assert resumed["config"] is None and resumed["name"] is None
    rows = [json.loads(line) for line in (tracked / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4]
    calls = log.call_args_list
    assert [call.kwargs["step"] for call in calls] == [1, 2, 3, 3, 4]
    for call, row in zip(calls[:2] + calls[3:], rows, strict=True):
        assert "peak_memory_gib" not in row and row["step_seconds"] > 0
        assert call.args[0] == {
            "train/loss": row["loss"], "train/grad_norm": row["grad_norm"], "train/lr": row["lr"],
            "resources/elapsed_seconds": row["elapsed_seconds"],
            "resources/step_seconds": row["step_seconds"],
        }
    torch.testing.assert_close(
        load_file(tracked / "checkpoint-4/model.safetensors"),
        load_file(full / "checkpoint-4/model.safetensors"), atol=0, rtol=0,
    )


def test_ssa_sharded_resume(qwen3_checkpoint, tmp_path, monkeypatch):
    # 两个 rank 各持有同一张 Q 投影矩阵的半数行。完整权重和分片共享存储。
    class ShardedModel(torch.nn.Module):
        def __init__(self, module, rank):
            super().__init__()
            self.module = module
            weight = module.model.layers[0].self_attn.q_proj.weight
            self.shard = torch.nn.Parameter(weight.detach().flatten().chunk(2)[rank])

        def named_parameters(self):
            yield "module.model.layers.0.self_attn.q_proj.weight", self.shard

        @staticmethod
        def state_dict_type(model, kind, options):
            assert kind == training.StateDictType.FULL_STATE_DICT
            assert options.offload_to_cpu and options.rank0_only
            return nullcontext()

        def state_dict(self):
            return self.module.state_dict()

    monkeypatch.setattr(training, "FSDP", ShardedModel)
    monkeypatch.setattr(training, "dist", SimpleNamespace(
        is_initialized=lambda: True, barrier=Barrier(2, timeout=10).wait,
    ))
    base = GistQwen3ForCausalLM.from_pretrained(qwen3_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(qwen3_checkpoint)
    args = SimpleNamespace(output_dir=tmp_path, save_total_limit=3, optimizer="adafactor",
                           lr=0.001, weight_decay=0.1)
    device = torch.device("cpu")
    run_meta = {"world_size": 2, "sharded": True, "steps": 3}
    saved, ranks = [], []
    for rank in range(2):
        network = ShardedModel(base, rank)
        optimizer, matrices = training._optimizer(network, args)
        view = matrices[network.shard]
        view.grad = torch.full_like(view, rank + 1)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ranks.append((network, optimizer, matrices))

    def save(step):
        def write(rank):
            network, optimizer, _ = ranks[rank]
            state = None if step == 3 else {
                "optimizer": optimizer, "epoch": 0, "batch_offset": step,
                "elapsed_seconds": 1.0, "run_meta": run_meta,
            }
            training._save(network, tokenizer, args, rank, step, saved, device, state)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(write, range(2)))
        return saved[-1]

    rng = torch.get_rng_state()
    first = save(1)
    marker = json.loads((first / "trainer_state.json").read_text())
    assert marker["sharded"] and marker["world_size"] == 2 and marker["format_version"] == 1
    assert training._find_resume_checkpoint(tmp_path) == first.resolve()
    with pytest.raises(ValueError, match="world_size"):
        training._load_checkpoint(first, *ranks[0], device, 0, {**run_meta, "world_size": 3})
    for rank, (network, optimizer, matrices) in enumerate(ranks):
        assert (first / f"training_state_rank{rank}.pt").is_file()
        shard = network.shard
        expected = shard.detach().clone()
        view = matrices[shard]
        expected_state = optimizer.state.pop(view)
        shard.detach().zero_()
        view.set_(torch.empty_like(view))
        torch.manual_seed(rank + 100)
        training._load_checkpoint(first, network, optimizer, matrices, device, rank, run_meta)
        assert torch.equal(torch.get_rng_state(), rng)
        assert network.shard is shard and view.data_ptr() == shard.data_ptr()
        torch.testing.assert_close(shard, expected, atol=0, rtol=0)
        torch.testing.assert_close(optimizer.state[view], expected_state, atol=0, rtol=0)

    shard_path = first / "training_state_rank1.pt"
    temporary = shard_path.rename(first / "training_state_rank1.pt.tmp")
    with pytest.raises(FileNotFoundError, match="training_state_rank1.pt"):
        training._find_resume_checkpoint(tmp_path, first)
    temporary.rename(shard_path)
    temporary.touch()
    (first / "trainer_state.json.tmp").touch()
    second = save(2)
    assert not list(first.glob("training_state*")) and not list(first.glob("trainer_state*"))
    assert training._find_resume_checkpoint(tmp_path) == second.resolve()
    final = save(3)
    for path in (first, second, final):
        assert not list(path.glob("training_state*"))
        assert not list(path.glob("trainer_state*"))
        for name in ("model.safetensors", "config.json", "tokenizer.json"):
            assert (path / name).is_file()


def test_ssa_resume_from_and_validation(qwen3_base, tmp_path):
    args = _ssa_resume_args(tmp_path, "pt", qwen3_base, [4]) + ["--swanlab-mode", "disabled"]
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    checkpoint = full / "checkpoint-2"
    target = [*args, "--output-dir", str(resumed)]
    explicit = [*target, "--resume-from", str(checkpoint)]
    with pytest.raises(SystemExit) as error:
        training.parse_args([*explicit, "--resume"])
    assert error.value.code == 2
    resumed.mkdir()
    metrics = resumed / "metrics.jsonl"
    metrics.write_text('{"step": 3}\n')
    for command in ([*target, "--resume"], explicit):
        with pytest.raises(FileNotFoundError, match="checkpoint"):
            training.main(command)
    training.main([*args, "--output-dir", str(full)])
    with pytest.raises(FileNotFoundError, match="trainer_state.json"):
        training.main([*target, "--resume-from", str(full / "checkpoint-4")])
    with pytest.raises(ValueError, match="optimizer"):
        training.main([*explicit, "--optimizer", "adafactor"])
    with pytest.raises(ValueError, match="seed"):
        training.main([*explicit, "--seed", "9"])
    terminal = tmp_path / "checkpoint-4"
    shutil.copytree(checkpoint, terminal)
    marker = terminal / "trainer_state.json"
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "step": 4}))
    with pytest.raises(ValueError, match="step"):
        training.main([*target, "--resume-from", str(terminal)])
    assert metrics.read_text() == '{"step": 3}\n'
    training.main(explicit)
    assert [json.loads(line)["step"] for line in metrics.read_text().splitlines()] == [3, 4]
    torch.testing.assert_close(
        load_file(resumed / "checkpoint-4/model.safetensors"),
        load_file(full / "checkpoint-4/model.safetensors"), atol=0, rtol=0,
    )


def test_ssa_cpu_offload_rejects_gradient_accumulation(capsys):
    base = [
        "--stage", "ft", "--checkpoint", "c", "--train-file", "t.jsonl",
        "--output-dir", "o", "--cpu-offload",
    ]
    with pytest.raises(SystemExit) as error:
        training.parse_args([*base, "--grad-accum", "2"])
    assert error.value.code == 2
    assert "--cpu-offload is unsupported with --grad-accum > 1 under FSDP" in capsys.readouterr().err
    assert training.parse_args([*base, "--grad-accum", "1"]).grad_accum == 1

    args = training.parse_args([*base, "--swanlab-mode", "disabled"])
    with pytest.raises(ValueError, match="--cpu-offload is unsupported with grad_accum > 1"):
        training._train(args, torch.device("cpu"), rank=0, world_size=2)
    assert args.grad_accum == 4


@pytest.mark.parametrize(("cuda", "cpu_offload"), [(True, False), (True, True), (False, False)])
def test_ssa_adamw_backend(cuda, cpu_offload, monkeypatch):
    network = torch.nn.Linear(4, 3)
    if cuda:
        # CPU 离线运行时仅模拟设备属性，实际构造 AdamW 并检查各参数组。
        monkeypatch.setattr(torch.nn.Parameter, "is_cuda", True)
    args = SimpleNamespace(optimizer="adamw", lr=0.01, weight_decay=0.1, cpu_offload=cpu_offload)
    optimizer, _ = training._optimizer(network, args)
    assert isinstance(optimizer, torch.optim.AdamW)
    for group in optimizer.param_groups:
        if cuda and not cpu_offload:
            assert group["fused"] is True
        else:
            assert group["foreach"] is False and not group["fused"]


def _legacy_ssa_mask(ids, valid, gist_ids, chunk_size, pad, sink=3, previous=1):
    make_mask = gist.make_gist_mask if len(gist_ids) == 1 else gist.make_hierarchical_gist_mask_greedy
    mask = make_mask(ids, gist_ids, chunk_size, attention_sink_size=sink,
                     num_previous_chunks=previous, pad_token=pad)
    if ids.size(0) > 1:
        mask |= (valid & (valid.cumsum(1) <= sink))[:, None, None, :]
    return mask


@pytest.mark.parametrize("chunks", [[4], [4, 2]])
@pytest.mark.parametrize("top_p", [0.0, 0.8])
def test_ssa_hoisted_ref_matches_per_head_expansion(qwen3_checkpoint, chunks, top_p):
    reader = load_reader(qwen3_checkpoint, chunk_size=chunks, meta_gist=len(chunks) - 1, top_k=1)
    network = reader.model.float().requires_grad_(True)
    pad = reader.tokenizer.pad_token_id
    rows = [reader._insert_gists(reader.tokenizer.encode("New York and London. " * n)) + suffix
            for n, suffix in [(2, list(range(7, 14))), (1, [11, 13, 17, 19])]]
    ids = torch.tensor([rows[0], [pad] * (len(rows[0]) - len(rows[1])) + rows[1]])
    valid = ids != pad
    mask = _legacy_ssa_mask(ids, valid, reader.gist_ids, chunks[0], pad)

    def forward_backward():
        with reader._runtime():
            logits = network(input_ids=ids, attention_mask=valid, attention_mask_gist=mask,
                             use_cache=False, chunk_q=3).logits
            loss = torch.nn.functional.cross_entropy(logits[:, -4:-1].transpose(1, 2), ids[:, -3:])
            gradients = torch.autograd.grad(loss, network.parameters())
        return logits.detach(), gradients

    # 候选实现的 dense prefill 仍逐头展开到 token，再在每个 KV 组内取并集。
    reader.runtime.update(attn_impl="sparse", top_p=top_p)
    expected, expected_grads = forward_backward()
    reader.runtime["attn_impl"] = "ref"
    network.train().gradient_checkpointing_enable({"use_reentrant": False})
    seen = []

    def observe(module, args, kwargs):
        seen.append(kwargs["ssa_ref_meta"])

    with (
        network.model.layers[1].register_forward_pre_hook(observe, with_kwargs=True),
        network.model.layers[2].register_forward_pre_hook(observe, with_kwargs=True),
        AttentionRows() as grouped,
    ):
        actual, actual_grads = forward_backward()
    assert len(seen) >= 2 and all(meta is seen[0] for meta in seen)
    assert seen[0].qs_max == 7 and len(seen[0].scatter_indices) == 3
    assert grouped.rows and all(row.size(0) == 1 for row in grouped.rows)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def _word_aware_batch(batch, length, sink, previous):
    tokenizer = tiny_bpe()
    raw = tokenizer.encode("x" * sink + "longerword another   word " * (length // 26 + 1)).ids
    augmented = gist.insert_gist_tokens_word_aware(raw, [101], 8, tokenizer, sink)
    assert augmented.index(101) == sink + 10  # 在第 8 个字符之后向词尾移动了两位。
    ids = torch.zeros(batch, length, dtype=torch.long)
    for b, start in enumerate((0, length // 2, length // 5)[:batch]):
        tokens = raw if b == 2 else augmented
        ids[b, start:] = torch.tensor(tokens[:length - start])
    valid = ids != 0
    plan = build_compact_plan(ids, valid, 101, sink, previous, selective=True)
    mask = _legacy_ssa_mask(ids, valid, [101], 8, 0, sink, previous)[:, 0]
    return plan, (mask & valid[:, None, :]).tril()


def _materialize_flex_mask(plan):
    mask = plan.block_mask
    b = torch.arange(plan.perm.size(0))[:, None, None]
    q = torch.arange(plan.q_len)[None, :, None]
    k = torch.arange(plan.kv_len)[None, None, :]

    def tiles(count, index):
        present = torch.arange(index.size(-1)) < count[..., None]
        grid = torch.zeros_like(present).scatter(3, index.long(), present)
        return grid[b, 0, q // mask.BLOCK_SIZE[0], k // mask.BLOCK_SIZE[1]]

    # 重建真实块布局。full tile 无条件放行，只有 partial tile 调用逐位置谓词。
    partial = tiles(mask.kv_num_blocks, mask.kv_indices)
    full = tiles(mask.full_kv_num_blocks, mask.full_kv_indices)
    assert not (partial & full).any()
    predicate = mask.mask_mod(b, 0, q, k)
    visible = full | (partial & predicate)
    assert torch.equal(visible, predicate)
    return torch.zeros_like(visible).scatter(2, plan.perm[:, None].expand_as(visible), visible)


@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("length", [40, 200, 310])
@pytest.mark.parametrize("sink", [0, 3])
@pytest.mark.parametrize("previous", [0, 1, 2])
def test_ssa_static_flex_mask(batch, length, sink, previous):
    plan, expected = _word_aware_batch(batch, length, sink, previous)
    assert plan.chunk_ids.dtype == torch.int32
    assert plan.full_flex.block_mask.shape == (batch, 1, length, length)
    # 参考掩码的无效查询行全为 False。紧凑路径只在这些行开放自身。
    expected |= ~plan.valid_k[:, :, None] & torch.eye(length, dtype=torch.bool)
    for flex in (plan.full_flex, plan.prefix_flex):
        n = flex.q_len
        assert torch.equal(_materialize_flex_mask(flex), expected[:, :n, :n])


@pytest.mark.parametrize("chunk_size", [4, 8])
def test_ssa_static_flex_block_sparsity(chunk_size):
    ids = torch.arange(1024)[None] % (chunk_size + 1)
    plan = build_compact_plan(ids, None, chunk_size, 3, 1)
    mask = plan.full_flex.block_mask
    occupied = mask.kv_num_blocks + mask.full_kv_num_blocks
    expected = _legacy_ssa_mask(ids, plan.valid_k, [chunk_size], chunk_size, None)[:, 0].tril()
    tiles = expected[:, :, plan.full_flex.perm[0]].reshape(8, 128, 8, 128)
    assert occupied.sum() == tiles.any((1, 3)).sum()
    assert mask.full_kv_num_blocks.sum() == tiles.all((1, 3)).sum()
    if chunk_size == 8:
        assert occupied.sum() < 0.4 * mask.kv_indices.numel()
    else:
        assert mask.full_kv_num_blocks.sum() > 0
    assert torch.equal(_materialize_flex_mask(plan.full_flex), expected)


@pytest.mark.parametrize("batch", [1, 2])
def test_ssa_static_flex_forward_backward(batch):
    plan, dense = _word_aware_batch(batch, 310, 3, 1)
    rng = torch.Generator().manual_seed(19)
    q, k, v = [torch.randn(batch, h, 310, 16, generator=rng, requires_grad=True)
               for h in (4, 2, 2)]
    actual = run_static_flex_attention(q, k, v, plan.full_flex, 0.25)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=dense[:, None],
        scale=0.25,
    )
    visible = plan.valid_k[:, None, :, None]
    assert actual.isfinite().all()
    torch.testing.assert_close(actual * visible, expected * visible)
    upstream = torch.randn(actual.shape, generator=rng) * visible
    actual_grads = torch.autograd.grad(actual, (q, k, v), upstream)
    expected_grads = torch.autograd.grad(expected, (q, k, v), upstream)
    for grad, reference in zip(actual_grads, expected_grads, strict=True):
        assert grad.isfinite().all()
        torch.testing.assert_close(grad, reference)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(("selective", "top_p"), [(False, 0.0), (True, 0.0), (True, 0.8)])
def test_ssa_compact_checkpointed_loss_and_gradients(qwen3_checkpoint, batch, selective, top_p):
    reader = load_reader(qwen3_checkpoint, chunk_size=[8], selective=selective)
    reader.runtime["top_p"] = top_p
    network = reader.model.float().requires_grad_(True).train()
    network.gradient_checkpointing_enable({"use_reentrant": False})
    rows = []
    for n, suffix in [(5, [7, 8, 9] * 173), (2, [11, 12, 13, 14, 15])][:batch]:
        prefix = reader._insert_gists(reader.tokenizer.encode("A longerword here. " * n))
        rows.append({"input_ids": prefix + suffix, "labels": [-100] * len(prefix) + suffix,
                     "length": len(prefix) + len(suffix)})

    def forward_backward(inputs):
        loss = network(**inputs, use_cache=False).loss
        return loss.detach(), torch.autograd.grad(loss, network.parameters())

    with reader._runtime():
        compact = training._collate(rows, torch.device("cpu"), meta_gist=0)
        assert set(compact) == {"input_ids", "labels", "attention_mask", "compact_gist_mask"}
        assert compact["compact_gist_mask"] is True
        ids, valid = compact["input_ids"], compact["attention_mask"]
        assert valid.dtype == torch.bool and torch.equal(valid, ids != reader.tokenizer.pad_token_id)
        assert (compact["labels"][~valid] == -100).all()
        legacy = dict(compact)
        del legacy["compact_gist_mask"]
        legacy["attention_mask_gist"] = _legacy_ssa_mask(
            ids, valid, reader.gist_ids, 8, reader.tokenizer.pad_token_id,
        )
        expected, expected_grads = forward_backward(legacy)
        last_pos = Global_data.last_pos
        actual, actual_grads = forward_backward(compact)
        assert torch.equal(Global_data.last_pos, last_pos)
    torch.testing.assert_close(actual, expected)
    for grad, reference in zip(actual_grads, expected_grads, strict=True):
        assert grad.isfinite().all()
        torch.testing.assert_close(grad, reference)
