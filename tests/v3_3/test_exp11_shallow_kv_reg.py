"""在真实的小型 Qwen3、Mistral 和原生 ICAE 上验证训练图及持久化边界。"""

from contextlib import ExitStack
import math

import pytest
import torch
from peft import LoraConfig
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForCausalLM,
    MistralConfig,
    PreTrainedTokenizerFast,
    Qwen3Config,
)

from benchmarks.io import write_jsonl
from latent_working_memory.v3_3.exploration.exp5_antibias_projector.data import (
    AntiBiasCollator,
    AntiBiasQADataset,
)
from latent_working_memory.v3_3.exploration.exp5_antibias_projector.model import load_icae_adapters
from latent_working_memory.v3_3.exploration.exp11_shallow_kv_reg.model import ShallowKVRegICAE
from latent_working_memory.v3_3.exploration.exp11_shallow_kv_reg.regularizer import (
    ShallowKVRegularizer,
)
from latent_working_memory.v3_3.exploration.exp11_shallow_kv_reg.target_stats import (
    compute_target_stats,
)
from reproductions.icae.source.icae.code.icae_v2.modeling_icae_multi_span import (
    ICAE,
    ModelArguments,
    TrainingArguments,
)


def _base(path, kind, depth):
    torch.manual_seed(42)
    config = Qwen3Config if kind == "qwen3" else MistralConfig
    model = AutoModelForCausalLM.from_config(config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=depth,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
        attention_dropout=0.0, sliding_window=None,
    )).bfloat16().eval()
    model.save_pretrained(path)
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, **{str(i): i for i in range(3, 64)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
        chat_template="{% for m in messages %}3 {{ m.content }} {% endfor %}4 ",
    ).save_pretrained(path)
    return model


@pytest.fixture
def native(tmp_path, monkeypatch):
    """只在外部加载边界把 CUDA FA2 换成 CPU SDPA，保留原生 ICAE 初始化与 LoRA。"""
    load = AutoModelForCausalLM.from_pretrained

    def cpu_load(path, **options):
        assert options.pop("attn_implementation") == "flash_attention_2"
        return load(path, attn_implementation="sdpa", **options)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", cpu_load)

    def build(kind="qwen3", depth=3):
        path = tmp_path / kind
        if not path.exists():
            _base(path, kind, depth)
        return ICAE(
            ModelArguments(str(path), lora_r=2, train=False),
            TrainingArguments(
                output_dir=str(tmp_path), use_cpu=True, bf16=True, fixed_mem_size=16,
                mean_compression_rate=4, report_to=[],
            ),
            LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM"),
            mean_resizing=False,
        )

    return build


def _targets(kind="qwen3", layers=2):
    shape = (layers, 2)
    return {
        "model_type": kind, "layers": list(range(layers)), "num_docs": 2, "token_count": 30,
        "k_mean_target": torch.zeros(*shape, 8), "v_mean_target": torch.zeros(*shape, 8),
        "k_rms_target": torch.full(shape, math.sqrt(8) if kind == "qwen3" else 0.32),
        "v_rms_target": torch.full(shape, 0.32), "k_top4_floor": torch.full(shape, 0.1),
    }


def _batch(icae, tmp_path):
    path = tmp_path / "qa.jsonl"
    write_jsonl(path, [
        {"input": " ".join(str(i % 60 + 3) for i in range(n)), "prompt": "6 7", "answer": "9"}
        for n in (67, 12)
    ])
    data = AntiBiasQADataset(
        path, icae.tokenizer, icae.vocab_size, icae.ft_token_id, mem_size=icae.mem_size,
        system_prompt="none",
    )
    batch = AntiBiasCollator(icae.pad_token_id)([data[0], data[1]])
    del batch["document_tokens"]
    del batch["segment_doc_ids"]
    return data, batch


@pytest.mark.parametrize("kind,depth,last", [("qwen3", 8, 6), ("mistral", 4, 1)])
def test_only_deep_layers_recompute_and_regularization_reaches_writer(
    native, tmp_path, kind, depth, last
):
    icae = native(kind, depth)
    reg = ShallowKVRegularizer(_targets(kind, last + 1))
    model = ShallowKVRegICAE(icae, reg, lambda_mean=0.4, lambda_top4=0.8)
    layers = icae.icae.get_base_model().model.layers
    assert hasattr(layers[0].self_attn, "k_norm") == (kind == "qwen3")
    data, batch = _batch(icae, tmp_path)
    model.eval().warmup_ema(
        [data.encode_document(i) for i in range(2)], 1, data.template["reader_prefix_ids"]
    )
    model.train()
    calls = [[] for _ in layers]
    captured = []

    def record(layer, inputs):
        calls[layer.self_attn.layer_idx].append(tuple(layer.self_attn.v_proj.active_adapters))

    with ExitStack() as hooks:
        for i, layer in enumerate(layers):
            assert layer.gradient_checkpointing == (i > last)
            if i > last:
                fn = layer._gradient_checkpointing_func
                assert fn.func is checkpoint and fn.keywords["use_reentrant"] is False
            hooks.enter_context(layer.register_forward_pre_hook(record))
        hooks.enter_context(reg.register_forward_pre_hook(lambda _, inputs: captured.append(inputs)))
        out = model(**batch)
        keys, values = captured.pop()
        assert len(keys) == len(values) == last + 1
        assert all(x.shape == (48, 2, 8) and x.requires_grad for x in (*keys, *values))
        assert out["kv_mean_loss"] > 0 and out["k_top4_loss"] > 0
        (0.4 * out["kv_mean_loss"] + 0.8 * out["k_top4_loss"]).backward()
        # 正则项不依赖深层 Reader，因此只有深层 Writer 需要重算。
        for i, seen in enumerate(calls):
            assert seen == [("default",), ()] + ([("default",)] if i > last else [])
            seen.clear()
        assert model._capture_soft_mask is None
        grad = icae.memory_token_embed.weight.grad
        assert grad.isfinite().all() and grad[:icae.mem_size].count_nonzero()
        for layer in layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.v_proj):
                grad = proj.lora_B["default"].weight.grad
                assert grad.isfinite().all() and grad.count_nonzero()
        assert not any(
            p.requires_grad for name, p in icae.icae.named_parameters() if "lora_" not in name
        )
        model.zero_grad(set_to_none=True)
        model(**batch)["loss"].backward()
        for i, seen in enumerate(calls):
            assert seen == [("default",), ()] + ([(), ("default",)] if i > last else [])


def test_ten_regularization_steps_keep_l0_slots(native, tmp_path):
    icae = native()
    reg = ShallowKVRegularizer(_targets(), ema_decay=0.0, basis_update_steps=1)
    model = ShallowKVRegICAE(icae, reg)
    _, batch = _batch(icae, tmp_path)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)

    @torch.no_grad()
    def slot_norm():
        slots = model.encode_segments(batch["input_ids"], batch["document_lengths"])
        return slots.float().norm(dim=-1).mean().item()

    initial_norm = slot_norm()
    losses = []
    for step in range(1, 12):
        out = model(**batch, step=step)
        mean, top4 = out["kv_mean_loss"], out["k_top4_loss"]
        losses.append((mean.item(), top4.item()))
        if step <= 10:
            optimizer.zero_grad(set_to_none=True)
            (mean + top4).backward()
            optimizer.step()
    for before, after in zip(losses, losses[1:]):
        assert after[0] < before[0] and after[1] < before[1], losses
    assert slot_norm() > 0.8 * initial_norm > 0


def test_straight_through_gradient_survives_basis_updates():
    torch.manual_seed(7)
    reg = ShallowKVRegularizer(_targets(), ema_decay=0.75, basis_update_steps=2)
    warm = torch.randn(2, 32, 2, 8)
    reg.warmup_ema(warm, warm + 1)
    torch.testing.assert_close(reg.k_mean_ema, warm.mean(1))
    assert reg.k_top4_basis.shape == (2, 2, 8, 4)
    pending = []
    for step in range(1, 6):
        k = torch.randn_like(warm, requires_grad=True)
        v = torch.randn_like(warm, requires_grad=True)
        previous = reg.k_mean_ema.clone()
        basis = reg.k_top4_basis.clone()
        out = reg(k, v, step=step)
        torch.testing.assert_close(reg.k_mean_ema, previous.lerp(k.detach().mean(1), 0.25))
        assert torch.equal(basis, reg.k_top4_basis) == bool(step % 2)
        u = reg.k_top4_basis
        torch.testing.assert_close(u.mT @ u, torch.eye(4).expand(2, 2, 4, 4))
        assert not any(t.requires_grad for t in reg.buffers())
        # V 只出现在均值项。直通梯度不应额外乘 1 - ema_decay。
        expected = 2 * reg.v_mean_ema / (reg.v_rms_target.square()[..., None] + reg.eps)
        expected = expected[:, None].expand_as(v) / (4 * v.size(1))
        pending.append((out["kv_mean_loss"] + out["k_top4_loss"], k, v, expected))
    # 延迟反传，显式暴露在旧图存活时原地更新基的错误。
    sum(row[0] for row in pending).backward()
    for _, k, v, expected in pending:
        torch.testing.assert_close(v.grad, expected)
        assert k.grad.isfinite().all() and k.grad.count_nonzero()
    old = {key: value.clone() for key, value in reg.named_buffers()}
    reg.eval()(warm, warm)
    for key, value in reg.named_buffers():
        torch.testing.assert_close(old[key], value)


@pytest.mark.parametrize("mode", ["encoder_only", "joint_unfreeze"])
def test_checkpoint_matches_native_icae(native, tmp_path, mode):
    icae = native()
    writer_keys = set(icae.adapter_parameters())
    model = ShallowKVRegICAE(icae, ShallowKVRegularizer(_targets()), train_mode=mode)
    _, batch = _batch(icae, tmp_path)
    model(**batch)["loss"].backward()
    if mode == "joint_unfreeze":
        reader = icae.icae.get_base_model().model.layers[-1].self_attn.v_proj.lora_B["reader"]
        assert reader.weight.grad.isfinite().all() and reader.weight.grad.count_nonzero()
    torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.2).step()
    path = tmp_path / "checkpoint"
    model.save_checkpoint(path)
    files = {"writer_adapter.safetensors"}
    assert set(load_file(path / "writer_adapter.safetensors")) == writer_keys
    if mode == "joint_unfreeze":
        files.add("reader_adapter.safetensors")
        reader_keys = {key.replace(".default.", ".reader.") for key in writer_keys if "lora_" in key}
        assert set(load_file(path / "reader_adapter.safetensors")) == reader_keys
    assert {p.name for p in path.iterdir()} == files
    restored = native()
    restored.load_adapter_weights(path / "writer_adapter.safetensors")
    load_icae_adapters(restored, path)
    assert restored.state_dict().keys() == icae.state_dict().keys()
    assert not any(m._forward_hooks for m in restored.modules())
    for key, value in icae.state_dict().items():
        if "lora_" in key or key in writer_keys:
            torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["qwen3", "mistral"])
def test_plain_text_targets_exclude_padding_and_special_tokens(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = _base(tmp_path, kind, 2)
    path, output = tmp_path / "train.jsonl", tmp_path / "stats.pt"
    docs = ["3 4 5", "6 7 8 9 10 11 12 13 14 15 16", "3 4 5"]
    write_jsonl(path, [{"input": s, "prompt": "30", "answer": "31"} for s in docs])
    compute_target_stats(tmp_path, path, output, num_docs=2, max_doc_tokens=9, reg_layers="0-1",
                         batch_size=2)
    stats = torch.load(output, weights_only=True)
    assert stats["model_type"] == kind and stats["layers"] == [0, 1]
    assert stats["num_docs"] == 2 and stats["token_count"] == 12
    layer = base.model.layers[0]
    x = layer.input_layernorm(base.model.embed_tokens(torch.arange(3, 15)))
    k = layer.self_attn.k_proj(x).view(-1, 2, 8)
    if kind == "qwen3":
        k = layer.self_attn.k_norm(k)
    v = layer.self_attn.v_proj(x).view(-1, 2, 8)
    for name, values in (("k", k.double()), ("v", v.double())):
        torch.testing.assert_close(stats[f"{name}_mean_target"][0], values.mean(0).float())
        rms = values.square().sum(-1).mean(0).sqrt()
        torch.testing.assert_close(stats[f"{name}_rms_target"][0], rms.float())
    centered = k.double() - k.double().mean(dim=0)
    energy = torch.linalg.svdvals(centered.transpose(0, 1)).square()
    floor = energy[:, :4].sum(-1) / energy.sum(-1)
    torch.testing.assert_close(stats["k_top4_floor"][0], floor.float())
    with pytest.raises(ValueError, match="distinct"):
        compute_target_stats(tmp_path, path, output, num_docs=3)


@pytest.mark.parametrize("mode", ["none", "kv_mean_only", "k_only", "v_only", "kv_mean_top4"])
def test_ablation_formulas(mode):
    torch.manual_seed(10)
    targets = _targets()
    targets["k_top4_floor"][1, 0] = 1.0
    reg = ShallowKVRegularizer(targets, reg_mode=mode, reg_layers=[1])
    k, v = torch.randn(1, 16, 2, 8), torch.randn(1, 16, 2, 8)
    out = reg(k, v)
    k_err = (k.mean(1).square().sum(-1) / (targets["k_rms_target"][1].square() + reg.eps)).mean()
    v_err = (v.mean(1).square().sum(-1) / (targets["v_rms_target"][1].square() + reg.eps)).mean()
    kv = {"none": torch.zeros(()), "kv_mean_only": k_err + v_err, "k_only": k_err,
          "v_only": v_err, "kv_mean_top4": k_err + v_err}[mode]
    torch.testing.assert_close(out["kv_mean_loss"], kv)
    energy = torch.linalg.svdvals((k - k.mean(1)).transpose(1, 2)).square()
    share = energy[..., :4].sum(-1) / (energy.sum(-1) + reg.eps)
    top4 = (share[0, 1] - 0.1) / 2 if mode in ("kv_mean_top4", "k_only") else torch.zeros(())
    torch.testing.assert_close(out["k_top4_loss"], top4)
    for name, expected in (("k_mean_rel_err", k_err), ("v_mean_rel_err", v_err),
                           ("k_top4_share", share.mean())):
        assert isinstance(out[name], float) and out[name] == pytest.approx(expected.item())
