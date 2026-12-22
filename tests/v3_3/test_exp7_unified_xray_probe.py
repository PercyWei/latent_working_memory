"""用小模型的整段前向和显式 KV 矩阵核验统一探针。"""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import blake2s
import json
from math import exp, log
from pathlib import Path
import signal
from statistics import fmean
from subprocess import Popen
import sys

from peft import LoraConfig, get_peft_model
import pytest
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval
from latent_working_memory.v3_3.exploration.backends import FullContextBackend, LCLMBackend, load_backend
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
    mean_cosine,
)
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe import probe, run, summarize
from latent_working_memory.v3_3.exploration.soft_inputs import SoftHistory, assemble_input
from test_exp2_shallow_norm_decomp import make_decoder
from test_exp3_soft_token_geometry import TinyGeometryBackend, assert_close, strict_json
from test_lclm_exploration import tiny_adapter, tiny_tokenizer
from test_subset import row, write_question_pool, write_rows


DI = "distractor_soft"
OOS_FIELDS = (
    "v_r_bias_debias_mean", "head_lse_bias_only", "head_mean_logit_bias_only", "top10_bias_logit",
)


@pytest.mark.parametrize("mask,devices", [
    ("0", ["0"]), (" 3, 1, GPU-abc ", ["3", "1", "GPU-abc"]), ("", []), ("   ", []),
])
def test_resolve_devices_from_mask(monkeypatch, mask, devices):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    assert run.resolve_devices() == devices


def test_resolve_devices_without_mask(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert run.resolve_devices() == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert run.resolve_devices() == ["0", "1", "2"]


@pytest.mark.parametrize("mask", ["1, 1", "0,,2", "0, ", ",1"])
def test_resolve_devices_rejects_invalid_mask(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError):
        run.resolve_devices()


@pytest.mark.parametrize("key,value", [("WORLD_SIZE", "2"), ("LOCAL_RANK", "0")])
def test_resolve_devices_rejects_torchrun(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    message = "launch directly with CUDA_VISIBLE_DEVICES, without torchrun"
    with pytest.raises(ValueError, match=message):
        run.resolve_devices()


@pytest.mark.parametrize("workers,shards", [
    (1, ["abcdefg"]), (2, ["aceg", "bdf"]), (3, ["adg", "be", "cf"]),
    (4, ["ae", "bf", "cg", "d"]), (8, list("abcdefg")),
])
def test_shard_questions_round_robin(workers, shards):
    assert run.shard_questions(list("abcdefg"), workers) == [list(ids) for ids in shards]


def test_shard_questions_requires_workers():
    with pytest.raises(ValueError):
        run.shard_questions(["q"], 0)


def test_split_folds_keeps_twins_and_balances_the_two_cohorts_separately():
    answerable = ["b", "k", "c", "a", "j", "w"]
    guards = ["d_abs", "b_abs", "a_abs", "c_abs", "g_abs"]
    hashes = {qid: {qid.removesuffix("_abs")} for qid in answerable + guards}
    hashes["k"].add("shared")
    hashes["g_abs"].add("shared")
    folds, overlap = run.split_folds(answerable, guards, hashes)
    assert set(folds[0]) == {"a", "a_abs", "c", "c_abs", "j", "g_abs"}
    assert set(folds[1]) == {"b", "b_abs", "k", "w", "d_abs"}
    assert overlap == {"shared"}


def _inputs(lm):
    x = torch.randn(30, lm.config.hidden_size)
    spans = {0: (0, 10), 1: (10, 13), 2: (13, 25)}
    history = SoftHistory(x[2:27], {1: spans[1]}, [], {"session_slot_spans": spans})
    prefix, suffix, regions = assemble_input(history, x[:2], x[27:], None)
    return prefix, suffix, regions, assign_disjoint_session_spans(history, spans, {1}, regions)


def _native(lm, prefix, suffix):
    """整段前向保留原生权重与 KV，另从层输入直算 RoPE 前 K 和末位 Q。"""
    x = torch.cat((prefix, suffix))
    output = lm(inputs_embeds=x[None], past_key_values=DynamicCache(), use_cache=True,
                output_attentions=True, output_hidden_states=True)
    rotary = lm.model.rotary_emb(x, torch.arange(len(x))[None])
    for i, layer in enumerate(lm.model.layers):
        attn = layer.self_attn
        hidden = output.hidden_states[i][0]
        y = layer.input_layernorm(hidden)
        q = attn.q_proj(y).view(len(x), -1, attn.head_dim)
        k = attn.k_proj(y).view(len(x), -1, attn.head_dim)
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        rotated, _ = apply_rotary_pos_emb(q[None], k[None], *rotary, unsqueeze_dim=2)
        keys, values = output.past_key_values[i]
        yield (attn, hidden, rotated[0, -1], k.transpose(0, 1), keys[0], values[0],
               output.attentions[i][0, :, -1])


@pytest.mark.parametrize("kind,adapter,window", [
    ("mistral", None, 22), ("mistral", None, 8), ("mistral", None, 3),
    ("qwen3", "active", None), ("qwen3", "disabled", None),
    ("lclm", "compressed", None), ("lclm", "full_context", None),
])
@torch.inference_mode()
def test_probe_matches_native_and_direct_attention(kind, adapter, window):
    if kind == "lclm":
        backend = LCLMBackend(tiny_adapter(adapter))
        decoder = lm = backend.decoder
        sessions = {0: "a" * 72, 1: "b" * 23, 2: "c" * 100}
        history = backend.encode(sessions, list(sessions), {1}, {})
        prefix, suffix, regions = backend.prepare(history, "\n\nWhy?", 0)
        spans = assign_disjoint_session_spans(history, sessions, {1}, regions)
    else:
        decoder = lm = make_decoder(kind, window=window)
        if kind == "qwen3":
            decoder = get_peft_model(lm, LoraConfig(
                r=3, lora_alpha=7, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM", init_lora_weights=False,
            )).eval()
        prefix, suffix, regions, spans = _inputs(lm)
    positions = {
        name: torch.tensor([p for a, b in intervals for p in range(a, b)])
        for name, intervals in regions.items()
    }
    di = positions[DI]
    acc = probe.GeometryAccumulator(None, None)
    with decoder.disable_adapter() if adapter == "disabled" else nullcontext():
        result = probe.analyze_single_step(
            decoder, prefix, suffix, regions, spans, accumulator=acc, chunk_size=7,
        )
        _, vocab = probe.vocab_baseline(lm.get_input_embeddings().weight, None)
        geometry = acc.summary(vocab)
        assert not any(layer._forward_pre_hooks for layer in lm.model.layers)
        assert len(result["layers"]) == len(lm.model.layers)
        for i, (attn, h, q, k, keys, v, weights) in enumerate(_native(lm, prefix, suffix)):
            layer = result["layers"][i]
            assert geometry["k_pre_rope_mean_cos_vs_text"][str(i)] is None
            assert_close(result["q_hidden_states"][i], h[len(prefix):])
            assert_close(layer["q_norm"], h[len(prefix):].norm(dim=-1).mean())
            groups = attn.num_key_value_groups
            logits = torch.einsum("hd,htd->ht", q, keys.repeat_interleave(groups, 0)) * attn.scaling
            if window:
                logits[:, :-window] = -torch.inf
            last = len(h) - 1
            boundaries = {int(span.positions[j]) for span in spans.values() for j in (0, -1)}
            metrics = summarize._layer_metrics(layer, boundaries, last)
            for name, pos in positions.items():
                region = layer["regions"][name]
                vis = pos[logits[0, pos].isfinite()]
                assert (region["tokens"], region["eligible_tokens"]) == (len(pos), len(vis))
                assert_close(metrics[f"mass_{name}"], weights[:, pos].sum(-1).mean())
                if len(vis):
                    lse = logits[:, vis].logsumexp(-1)
                    assert_close(region["head_lse"], lse)
                    assert_close(metrics[f"eff_{name}"], lse.mean() - log(len(pos)))
                else:
                    assert region["head_lse"] is metrics[f"eff_{name}"] is None
                if name in ("evidence_soft", DI):
                    x = k[:, pos].double()
                    expected = x.mean(1).square().sum() * len(pos) / x.square().sum()
                    assert_close(geometry["k_pre_rope_p_global"][str(i)][name], expected)
                    centered = x - x.mean(1, keepdim=True)
                    cov = centered.mT @ centered / len(pos)
                    eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0)
                    valid = centered.square().sum((1, 2)) > x.square().sum((1, 2)) * 1e-12
                    rank = geometry["k_pre_rope_erank_centered"][str(i)][name]
                    if valid.any():
                        spectrum = eigenvalues[valid]
                        probs = spectrum / spectrum.sum(-1, keepdim=True)
                        assert_close(rank, torch.special.entr(probs).sum(-1).exp().mean())
                    else:
                        assert rank is None
            d = layer["regions"][DI]
            assert_close(d["cos_to_l0"], F.cosine_similarity(h[di], prefix[di]).mean())
            raw = v[:, di]
            ratio = raw.mean(1).norm(dim=-1) / raw.norm(dim=-1).mean(1)
            assert_close(d["v_r_bias_raw"], ratio.mean())
            pre = torch.einsum("ht,htd->hd", weights[:, di],
                               raw.repeat_interleave(groups, 0)).flatten()
            post = attn.o_proj(pre) - attn.o_proj(torch.zeros_like(pre))
            assert_close(d["post_o_norm"], post.norm())
            visible = di[logits[0, di].isfinite()]
            if not len(visible):
                assert window == 3
                fields = ("head_mean_logit", "top10_position", "top10_logit",
                          "head_c10", "head_r_eff")
                assert all(d[field] is None for field in fields)
                continue
            scores = logits[:, visible]
            prob = scores.softmax(-1)
            top = torch.tensor(d["top10_position"])
            best = scores.topk(min(10, len(visible))).values
            assert_close(d["top10_logit"], best)
            assert_close(logits.gather(1, top), best)
            assert_close(d["head_mean_logit"], scores.mean(-1))
            assert_close(d["head_c10"], prob.topk(top.size(1)).values.sum(-1))
            assert_close(d["head_r_eff"], (-(prob * prob.log()).sum(-1)).exp() / len(visible))
            a = weights[:, di].sum(-1)
            w = a / a.sum()
            for n in (1, 5, 10):
                assert_close(metrics[f"c{n}"], w @ prob.topk(min(n, len(visible))).values.sum(-1))
            gap = scores.logsumexp(-1).mean() - log(len(visible)) - scores.mean()
            assert_close(metrics["jensen_gap"], gap)
            assert_close(metrics["top10_mean_rel_distance"], w @ (last - top).float().mean(-1))


def test_key_energy_empty_single_and_constant_keys():
    acc = probe._KeyEnergy()
    keys = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
    acc.update(keys[:, :0])
    assert acc.count == 0
    assert acc.mean() is acc.p_global() is acc.erank_centered() is None
    acc.update(keys)
    acc.update(keys[:, :0])
    assert acc.count == 1 and acc.erank_centered() is None
    acc.update(keys)
    assert acc.erank_centered() is None and acc.p_global() == 1.0
    assert_close(acc.mean(), keys[:, 0])
    reference = probe._KeyEnergy()
    reference.update(keys[:1].expand_as(keys))
    assert mean_cosine(acc.mean(), reference.mean()) == 0.5


@pytest.mark.parametrize("disabled", [False, True])
@torch.inference_mode()
def test_bf16_lora_post_o_uses_fp32_without_changing_parameters(disabled):
    lm = make_decoder("qwen3", layers=1)
    decoder = get_peft_model(lm, LoraConfig(
        r=3, lora_alpha=7, target_modules=["o_proj"],
        task_type="CAUSAL_LM", init_lora_weights=False,
    )).eval()
    projection = lm.model.layers[0].self_attn.o_proj
    projection.base_layer.bfloat16()
    pre = torch.randn(4, 8)
    with decoder.disable_adapter() if disabled else nullcontext():
        reference = deepcopy(projection).float()
        expected = reference(pre.flatten()) - reference(torch.zeros_like(pre.flatten()))
        assert_close(probe._post_o_norm(projection, pre), expected.norm())
        assert projection.base_layer.weight.dtype == torch.bfloat16


@torch.inference_mode()
def test_offline_both_folds_match_explicit_debias_and_bias_scores():
    lm = make_decoder("mistral", window=22)
    inputs = [_inputs(lm), _inputs(lm)]
    native = [list(_native(lm, prefix, suffix)) for prefix, suffix, _, _ in inputs]
    fits, observations = [], []
    for fold, (prefix, suffix, regions, spans) in enumerate(inputs):
        fit = probe.OOSAccumulator()
        d0 = torch.cat([prefix[:2], prefix[spans[1].positions], suffix])
        states = lm(inputs_embeds=d0[None], output_hidden_states=True).hidden_states
        baseline = torch.stack([h[0, -len(suffix):] for h in states[:-1]])
        result = probe.analyze_single_step(
            lm, prefix, suffix, regions, spans, oos_accumulator=fit, excluded_sessions={0},
            chunk_size=5, baseline_q_hidden=baseline,
        )
        assert result["q_hidden_states"] is None
        for i, layer in enumerate(result["layers"]):
            current = native[fold][i][1][-len(suffix):]
            drift = F.cosine_similarity(current, baseline[i]).mean()
            assert_close(layer["q_cosine_vs_d0"], drift)
            assert_close(layer["q_norm_ratio_vs_d0"],
                         current.norm(dim=-1).mean() / baseline[i].norm(dim=-1).mean())
        fits.append(fit.means())
        for layer in result["oos_cache"]:
            assert layer.q_last.dtype == torch.bfloat16
            assert all(x.device.type == "cpu" for x in layer)
            assert layer.v_mean.shape == (2, 8) and layer.v_raw_norm.shape == (2,)
        observations.append(({"regions": regions, "layers": result["layers"]}, result["oos_cache"]))
    for fold, (record, cache) in enumerate(observations):
        other = 1 - fold
        probe.backfill_oos(lm, record, cache, fits[other], chunk_size=3)
        prefix, suffix, _, spans = inputs[fold]
        di = torch.cat([spans[0].positions, spans[2].positions])
        train = spans[2].positions
        vis = di[di >= len(prefix) + len(suffix) - 22]
        cos, sin = lm.model.rotary_emb(prefix, torch.arange(len(prefix))[None])
        for i, (attn, _, q, _, _, v, _) in enumerate(native[fold]):
            d = record["layers"][i]["regions"][DI]
            mu_k, mu_v = [native[other][i][j][:, train].double().mean(1) for j in (3, 5)]
            assert_close(fits[other][i][0], mu_k)
            assert_close(fits[other][i][1], mu_v)
            raw = v[:, di].double()
            axis = F.normalize(mu_v, dim=-1).unsqueeze(-1)
            residual = raw - (raw @ axis) @ axis.mT
            ratio = residual.mean(1).norm(dim=-1) / raw.norm(dim=-1).mean(1)
            assert_close(d["v_r_bias_debias_mean"], ratio.mean())
            matrix = mu_k.float()[None, :, None, :].expand(1, -1, len(prefix), -1)
            rotated = apply_rotary_pos_emb(matrix, matrix, cos, sin)[0][0]
            keys = rotated.repeat_interleave(attn.num_key_value_groups, 0)
            scores = torch.einsum("hd,htd->ht", q.bfloat16().float(), keys) * attn.scaling
            assert_close(d["head_lse_bias_only"], scores[:, vis].logsumexp(-1))
            assert_close(d["head_mean_logit_bias_only"], scores[:, vis].mean(-1))
            assert_close(d["top10_bias_logit"], scores.gather(1, torch.tensor(d["top10_position"])))


@torch.inference_mode()
def test_backfill_oos_with_cpu_loaded_means(tmp_path):
    lm = make_decoder("mistral", layers=1)
    prefix, suffix, regions, spans = _inputs(lm)
    fit = probe.OOSAccumulator()
    result = probe.analyze_single_step(lm, prefix, suffix, regions, spans, oos_accumulator=fit)
    row = {"regions": regions, "layers": result["layers"]}
    reference = deepcopy(row)
    probe.backfill_oos(lm, reference, result["oos_cache"], fit.means())
    path = tmp_path / "oos_means.pt"
    torch.save(fit.means(), path)
    means = torch.load(path, map_location="cpu", weights_only=True)
    assert all(t.device.type == "cpu" for t in means[0])
    if torch.cuda.is_available():
        lm.cuda()
    devices = []
    with lm.model.rotary_emb.register_forward_pre_hook(
        lambda _, args: devices.append(args[0].device)
    ):
        probe.backfill_oos(lm, row, result["oos_cache"], means)
    assert devices == [lm.device]
    for field in OOS_FIELDS:
        assert_close(row["layers"][0]["regions"][DI][field],
                     reference["layers"][0]["regions"][DI][field])


def test_phase_indices_reset_per_icae_session_but_follow_global_lclm_windows():
    ranges = {0: (0, 260), 1: (260, 269), 2: (269, 273)}
    history = SoftHistory(torch.zeros(273, 4), {1: ranges[1]}, [], {
        "session_slot_spans": ranges, "session_encoder_tokens": {0: 1030, 1: 35, 2: 11},
    })
    _, _, regions = assemble_input(history, torch.zeros(3, 4), torch.zeros(1, 4), None)
    spans = assign_disjoint_session_spans(history, ranges, {1}, regions)
    kind, period, phase = probe.distractor_phase_indices(history, spans, regions)
    assert (kind, period) == ("icae_segment", 128)
    assert phase[spans[0].positions].tolist() == [*range(128), *range(128), 0, 1, 2, 3]
    assert phase[spans[2].positions].tolist() == [0, 1, 2, 3]
    del history.metadata["session_encoder_tokens"]
    assert probe.distractor_phase_indices(history, spans, regions) == (None, None, None)
    for ratio, period in ((4, 256), (8, 128), (16, 64)):
        history.metadata.update(mode="compressed", encoder_window_size=1024,
                                compression_ratio=ratio)
        kind, size, phase = probe.distractor_phase_indices(history, spans, regions)
        assert (kind, size) == ("lclm_window", period)
        for idx in (0, 2):
            pos = spans[idx].positions
            assert torch.equal(phase[pos], (pos - 3) % period)
    history.metadata["mode"] = "full_context"
    assert probe.distractor_phase_indices(history, spans, regions) == (None, None, None)


@torch.inference_mode()
def test_uniform_visible_phase_lift_and_l0_centered_subspace():
    lm = make_decoder("mistral", layers=1, window=12)
    lm.model.layers[0].self_attn.q_proj.weight.zero_()
    prefix, suffix, regions, spans = _inputs(lm)
    phase = (torch.arange(len(prefix)) - 2) % 8
    acc = probe.GeometryAccumulator("lclm_window", 8)
    probe.analyze_single_step(lm, prefix, suffix, regions, spans, accumulator=acc,
                              chunk_size=4, phase_by_pos=phase)
    weight = lm.get_input_embeddings().weight
    baseline, vocab = probe.vocab_baseline(weight, 29)
    geometry = acc.summary(vocab)
    layer = geometry["distractor_phase_lift"]["layers"]["0"]
    exposure = torch.bincount(phase[-9:], minlength=8) / 9
    assert_close(layer["phase_exposure"], exposure)
    assert_close(layer["phase_mass"], exposure)
    assert_close(layer["phase_lift"], torch.ones(8))
    x = prefix[torch.cat([spans[0].positions, spans[2].positions])].double()
    y = weight[:29].double()
    assert baseline.keys() == {"tokens", "mean_norm", "mean_vector_norm"}
    assert baseline["tokens"] == 29
    assert_close(baseline["mean_vector_norm"], y.mean(0).norm())
    l0 = geometry["l0_hidden"][DI]
    assert_close(l0["mean_norm"], x.norm(dim=-1).mean())
    assert_close(l0["norm_ratio_vs_vocab"], x.norm(dim=-1).mean() / y.norm(dim=-1).mean())
    a, b = [torch.linalg.svd(z - z.mean(0), full_matrices=False).Vh[:16] for z in (x, y)]
    angles = torch.linalg.svdvals(a @ b.T).clamp(0, 1).acos().rad2deg()
    assert_close(l0["subspace_angle_mean_vs_vocab"], angles.mean())


def test_three_heads_weighted_by_distractor_mass_and_pairwise_products():
    # 干扰质量依次为 0.2、0.4、0.6。每头前十位置均分 C10，另十个可见位置均分剩余质量。
    c10 = [0.8, 0.75, 0.9]
    low, high = [0.4, 1.0, 0.6], [1.6, 3.0, 5.4]
    mean = [log(a * b) / 2 for a, b in zip(low, high, strict=True)]
    bias = [(0.4, -0.2), (-0.2, 0.2), (0.9, -0.5)]
    lse_bias = [log(10 * (exp(a) + exp(b))) for a, b in bias]
    di = {
        "tokens": 22, "eligible_tokens": 20, "head_lse": [log(x) for x in (20, 40, 60)],
        "head_mean_logit": mean, "head_c10": c10,
        "head_r_eff": [0.5 * p ** -p * (1 - p) ** (p - 1) for p in c10],
        "top10_position": [list(range(i, i + 10)) for i in (5, 10, 15)],
        "top10_logit": [[log(v)] * 10 for v in high],
        "head_lse_bias_only": lse_bias, "head_mean_logit_bias_only": [0.1, 0, 0.2],
        "top10_bias_logit": [[v] * 10 for v, _ in bias],
        "post_o_norm": 1, "cos_to_l0": 1, "v_r_bias_raw": 1, "v_r_bias_debias_mean": 0,
    }
    layer = {
        "q_norm": 1, "q_cosine_vs_d0": 1, "q_norm_ratio_vs_d0": 1,
        "regions": {
            "sink_or_system": {"tokens": 1, "eligible_tokens": 0, "head_lse": None},
            "evidence_soft": {"tokens": 2, "eligible_tokens": 0, "head_lse": None}, DI: di,
            "question_suffix": {"tokens": 1, "eligible_tokens": 1,
                                "head_lse": [log(x) for x in (80, 60, 40)]},
        },
    }
    stats = summarize._layer_metrics(layer, {3, 9, 10, 24}, 25)
    assert_close(stats["mass_distractor_soft"], 0.4)
    assert_close(stats["eff_distractor_soft"], fmean(di["head_lse"]) - log(22))
    assert_close(stats["di_eff_bias_only"], fmean(lse_bias) - log(22))
    assert_close(stats["jensen_gap"], fmean(di["head_lse"]) - log(20) - fmean(mean))
    assert_close(stats["c10"], (0.8 + 2 * 0.75 + 3 * 0.9) / 6)
    assert_close(stats["delta_lse_drop10"], -(log(0.2) + 2 * log(0.25) + 3 * log(0.1)) / 6)
    assert_close(stats["top10_head_jaccard"], (2 + 6) / (3 * (2 + 3 + 6)))
    assert_close(stats["top10_mean_rel_distance"], (15.5 + 2 * 10.5 + 3 * 5.5) / 6)
    assert_close(stats["top10_session_boundary_rate"], 7 / 60)
    assert_close(stats["top10_bias_lift"], (0.3 - 2 * 0.2 + 3 * 0.7) / 6)
    assert_close(stats["top10_bias_lift"] + stats["top10_residual_lift"],
                 (log(4) + 2 * log(3) + 3 * log(9)) / 12)


class TinyBackend(TinyGeometryBackend):
    def encode(self, texts, order, core, cache, ratio):
        history = super().encode(texts, order, core, cache, ratio)
        counts = history.metadata["session_encoder_tokens"]
        history.metadata["encoder_tokens"] = sum(counts.values())
        return history


def _pool(path, name="tiny", pool_kind="independent"):
    answerable = [f"q{i:02d}" for i in range(80)]
    guards = [f"{qid}_abs" for qid in answerable[:20]]
    entries, oracle, full = {}, [], []
    for qid in answerable + guards:
        sessions = [(str(i), f"2023/04/{i + 1:02d}", f"{qid} session {i}") for i in range(9)]
        # 一条干扰只与对侧折证据重合，日期不同。另一条干扰跨折共享。
        if qid == "q00":
            sessions[1] = ("1", "2023/04/02", "q01 session 0")
        sessions[2] = ("2", "2023/04/03", "common")
        kind = "single-session-user"
        entries[qid] = {"core": [0], "distractors": list(range(1, 9)), "question_type": kind}
        answer = ["0"] if qid in answerable else []
        oracle.append(row(qid, kind, sessions[:1], answer))
        full.append(row(qid, kind, sessions, answer))
    write_rows(path / "longmemeval_oracle.json", oracle)
    write_rows(path / "longmemeval_s_cleaned.json", full)
    alignment, pools = write_question_pool(path, name, answerable, entries, guards, pool_kind=pool_kind)
    return ["--alignment", str(alignment), "--pools-dir", str(pools),
            "--benchmark-data", str(path), "--output-root", str(path / "output")]


def _records(directory, name):
    lines = (directory / name / "records.jsonl").read_text().splitlines()
    return {item["question_id"]: item for item in map(strict_json, lines)}


@pytest.fixture
def full_context_backend():
    tokenizer = tiny_tokenizer()
    decoder = make_decoder("qwen3")
    decoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    return FullContextBackend(decoder, tokenizer)


@torch.inference_mode()
def test_full_context_backend(full_context_backend):
    backend = full_context_backend
    tokenizer, decoder = backend.tokenizer, backend.decoder
    assert backend.eos_id == tokenizer.eos_token_id and backend.vocab_size is None
    assert backend.special_ids == set(tokenizer.all_special_ids)
    sessions = {0: "CDE", 1: "XY", 2: "A<eos>B"}
    order = [2, 0, 1]
    question = "\n\nWhy?"
    body = "A<eos>B\n\nCDE\n\nXY"
    history = backend.encode(sessions, order, {0}, {})
    spans = {2: (0, 3), 0: (4, 7), 1: (8, 10)}
    assert history.metadata == {
        "mode": "full_context", "compression_ratio": 1, "memory_tokens": 10, "encoder_tokens": 10,
        "session_token_spans": spans, "session_slot_spans": spans,
    }
    assert history.evidence_spans == {0: spans[0]}
    assert history.distractor_ids == tokenizer.encode("ABXY", add_special_tokens=False)
    embed = decoder.get_input_embeddings()
    expected = embed(torch.tensor(backend.prompt.encode(body + question)))
    decoder.config.max_position_embeddings = len(expected) + 1
    with backend.read_mode():
        prefix, suffix, regions = backend.prepare(history, question, 1)
    torch.testing.assert_close(torch.cat((prefix, suffix)), expected)
    offset = len(prefix) - len(history.slots)
    assert regions == {
        "sink_or_system": [(0, offset)], "evidence_soft": [(offset + 4, offset + 8)],
        DI: [(offset, offset + 4), (offset + 8, len(prefix))],
        "question_suffix": [(len(prefix), len(expected))],
    }
    with pytest.raises(ValueError, match="ratio"):
        backend.encode(sessions, order, {0}, {}, ratio=0.5)
    with pytest.raises(ValueError, match="control"):
        backend.prepare(history, question, 1, control=True)
    with pytest.raises(ValueError, match="window"):
        backend.prepare(history, question, 2)
    decoder.config.max_position_embeddings = len(history.slots)
    with pytest.raises(ValueError, match="window"):
        backend.encode(sessions, order, {0}, {})


def test_full_context_requires_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA and FlashAttention 2"):
        load_backend("full_context", tmp_path, None)


@torch.inference_mode()
def test_full_context_run(tmp_path, monkeypatch, full_context_backend):
    model = tmp_path / "tiny-qwen3"
    backend = full_context_backend
    backend.tokenizer.save_pretrained(model)
    backend.decoder.save_pretrained(model)
    # 子进程用 CPU eager 加载本地小模型，保留真实的任务传递、分片和归并。
    worker = f"""
import torch
from transformers import AutoModelForCausalLM
from {run.__package__} import run
load = AutoModelForCausalLM.from_pretrained
def cpu_load(path, **kwargs):
    assert kwargs == dict(local_files_only=True, dtype=torch.bfloat16,
                          attn_implementation="flash_attention_2", device_map={{"": 0}})
    return load(path, local_files_only=True, attn_implementation="eager")
torch.cuda.is_available = lambda: True
AutoModelForCausalLM.from_pretrained = cpu_load
run.main()
"""
    def launch(command, env):
        job = strict_json((Path(command[-3]) / ".shards/job.json").read_text())
        assert job["checkpoint"] is None
        return Popen([sys.executable, "-u", "-c", worker, *command[4:]], env=env)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(run.subprocess, "Popen", launch)
    run.main(["--method", "full_context", "--model-path", str(model), "--pool", "tiny",
              "--max-questions", "2", "--max-guards", "1", *_pool(tmp_path)])
    directory = tmp_path / "output/longmemeval/independent/full_context/tiny-qwen3/full_context_s__pool-tiny"
    plan = strict_json((directory / "plan.json").read_text())
    assert plan["workers"] == 2 and plan["args"]["checkpoint"] is None
    assert plan["checkpoint"] == plan["model"] == model.name
    assert plan["pool"] == "tiny" and plan["pool_kind"] == "independent"
    geometry = strict_json((directory / "geometry.json").read_text())["conditions"]
    assert geometry.keys() == plan["conditions"].keys() == {"s_d0_full", "s_dall_full"}
    for name, split in (("s_d0_full", "longmemeval_oracle"), ("s_dall_full", "longmemeval_s_cleaned")):
        condition = strict_json((directory / name / "condition.json").read_text())
        assert condition == plan["conditions"][name]
        assert condition["pool"] == plan["pool"] and condition["pool_kind"] == plan["pool_kind"]
        records = _records(directory, name)
        assert records.keys() == {"q00", "q01", "q00_abs"}
        assert all(row["context"]["soft_tokens"] == 0 for row in records.values())
        group = geometry[name]["all"]
        assert group["distractor_phase_lift"] == {"phase_kind": None, "phase_period": None, "layers": {}}
        assert group["k_pre_rope_mean_cos_vs_text"] == {"0": None, "1": None}
        for region in ("evidence_soft", DI):
            count = sum(row["region_tokens"][region] for row in records.values())
            stats = group["l0_hidden"][region]
            if count:
                assert stats["tokens"] == count
            else:
                assert stats is None

        # 用同题整段前向的各层问题后缀直接计算余弦。
        item = next(sample.input for sample in load_longmemeval(split, tmp_path) if sample.id == "q00")
        ids = backend.prompt.encode(format_history(item) + format_question(item))
        states = backend.decoder.model(torch.tensor([ids]), output_hidden_states=True).hidden_states
        start, end = records["q00"]["regions"]["question_suffix"][0]
        hidden = torch.stack([h[0, start:end] for h in states[:-1]])
        if name == "s_d0_full":
            baseline = hidden
            assert all(
                layer["q_cosine_vs_d0"] is None and layer["q_norm_ratio_vs_d0"] is None
                for layer in records["q00"]["layers"]
            )
        else:
            expected = F.cosine_similarity(hidden, baseline, dim=-1).mean(-1)
            assert_close([layer["q_cosine_vs_d0"] for layer in records["q00"]["layers"]], expected)


class _SessionTokenizer:
    def encode(self, text, add_special_tokens=False, truncation=False):
        # 每场仅有三个槽。按整场内容给出三个词表 ID，避免只编码固定的 "Ses"，
        # 使 text 干扰区的 Top-16 主子空间可以唯一确定。
        return [4 + b % 25 for b in blake2s(text.encode(), digest_size=3).digest()]


def _load_tiny_backend(method, *_):
    backend = TinyBackend(method)
    backend.decoder.bfloat16()
    backend.tokenizer = _SessionTokenizer()
    return backend


def _run_tiny(path, questions=3, guards=2):
    path.mkdir()
    run.main(["--method", "icae", "--model-path", "model", "--checkpoint", "tiny",
              "--max-questions", str(questions), "--max-guards", str(guards), *_pool(path)])
    return path / "output/longmemeval/independent/icae/tiny/cr4_s"


def _assert_json_close(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_json_close(actual[key], value)
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            _assert_json_close(a, b)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-8, abs=1e-8)
    else:
        assert actual == expected


def test_parallel_workers_match_single_process(tmp_path, monkeypatch):
    # 只替换子进程中的模型加载，沿用真实的 worker CLI、进程通信和两阶段归并。
    worker = f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_exp7_unified_xray_probe import _load_tiny_backend, run
run.load_backend = _load_tiny_backend
run.main()
"""
    launched = []

    def launch(command, env):
        assert command[:4] == [sys.executable, "-u", "-m", run.__name__]
        assert command[4::2] == ["--worker-dir", "--worker-rank"]
        assert int(command[-1]) == len(launched)
        launched.append(env["CUDA_VISIBLE_DEVICES"])
        return Popen([sys.executable, "-u", "-c", worker, *command[4:]], env=env)

    def snapshot(workers):
        devices = [str(i) for i in range(workers)]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(devices))
        launched.clear()
        path = tmp_path / str(workers)
        directory = _run_tiny(path)
        assert launched == (devices if workers > 1 else [])
        assert not (directory / ".shards").exists()
        plan = strict_json((directory / "plan.json").read_text())
        assert plan["question_ids"] == ["q00", "q01", "q02", "q00_abs", "q01_abs"]
        assert plan["conditions"].keys() == {"s_d0_full", "s_dall_full", "s_dall_text"}
        assert plan["dtype"] == "bfloat16" and plan["prefix_attention"] == "eager"
        if workers > 1:
            assert plan["devices"] == devices and plan["workers"] == workers
        else:
            assert "devices" not in plan and "workers" not in plan
        done = strict_json((directory / "done.json").read_text())
        assert (done["questions"], done["conditions"], done["records"]) == (5, 3, 15)
        assert done["elapsed_seconds"] > 0
        records = {}
        for name in plan["conditions"]:
            lines = (directory / name / "records.jsonl").read_text().splitlines()
            rows = records[name] = [strict_json(line) for line in lines]
            assert [row["question_id"] for row in rows] == plan["question_ids"]
            if name != "s_d0_full":
                assert all(layer["regions"][DI][field] is not None
                           for row in rows for layer in row["layers"] for field in OOS_FIELDS)
        return {
            "folds": plan["folds"], "overlap_hashes": plan["overlap_hashes"],
            "records": records, "geometry": strict_json((directory / "geometry.json").read_text()),
            "summary": summarize.collect(path / "output"),
        }

    monkeypatch.setattr(run.subprocess, "Popen", launch)
    monkeypatch.setattr(run, "load_backend", _load_tiny_backend)
    reference = snapshot(1)
    assert all("all" in groups for groups in reference["geometry"]["conditions"].values())
    assert all(c["cohorts"]["all"]["samples"] == 5
               for c in reference["summary"]["conditions"].values())
    monkeypatch.setattr(run, "load_backend", lambda *_: pytest.fail("coordinator loaded a model"))
    for workers in (2, 3):
        _assert_json_close(snapshot(workers), reference)


def test_one_question_with_multiple_devices_runs_locally(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(run, "load_backend", _load_tiny_backend)
    monkeypatch.setattr(run.subprocess, "Popen", lambda *a, **kw: pytest.fail("worker launched"))
    directory = _run_tiny(tmp_path / "single", questions=1, guards=0)
    assert not (directory / ".shards").exists()
    assert strict_json((directory / "done.json").read_text())["records"] == 3


def test_summary_pairs_only_within_each_pool(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(run, "load_backend", _load_tiny_backend)
    for name, kind in (("tiny", "independent"), ("common-a", "common")):
        run.main(["--method", "icae", "--model-path", "model", "--checkpoint", "tiny", "--pool", name,
                  "--max-questions", "2", "--max-guards", "1", *_pool(tmp_path, name, kind)])
    root = tmp_path / "output"
    summary = summarize.summarize(root)
    assert set(summary["geometry"]) == {
        "longmemeval/independent/icae/tiny/cr4_s", "longmemeval/common-a/icae/tiny/cr4_s",
    }
    assert len(summary["paired"]) == 4
    for pair in summary["paired"]:
        assert Path(pair["target"]).parent == Path(pair["baseline"]).parent
    report = (root / "report/report.md").read_text().split("## 同题配对")[1]
    assert "题池 `tiny`" in report and "题池 `common-a`" in report


@pytest.mark.parametrize("exit_code", [7, 0])
def test_worker_exit_without_partial_aborts_and_terminates_sibling(tmp_path, monkeypatch, exit_code):
    children = []

    def launch(command, env):
        script = ("import time; time.sleep(20)" if command[-1] == "0"
                  else f"raise SystemExit({exit_code})")
        child = Popen([sys.executable, "-c", script], env=env)
        children.append(child)
        return child

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(run.subprocess, "Popen", launch)
    with pytest.raises(RuntimeError):
        _run_tiny(tmp_path / "failed")
    sibling, failed = children
    assert failed.returncode == exit_code
    assert sibling.returncode in (-signal.SIGTERM, -signal.SIGKILL)
    shards = next(tmp_path.rglob(".shards"))
    plan = strict_json((shards.parent / "plan.json").read_text())
    assert plan["devices"] == ["0", "1"] and plan["workers"] == 2
    assert plan["dtype"] is plan["prefix_attention"] is None
    assert (shards / "abort").is_file()
    assert not (shards.parent / "done.json").exists()


@torch.inference_mode()
def test_run_and_summary_keep_80_20_separate(tmp_path, monkeypatch, capsys):
    backend = TinyBackend("icae")
    monkeypatch.setattr(run, "load_backend", lambda *_: backend)
    prefills = []

    def capture(_module, _args, kwargs):
        prefills.append(kwargs["inputs_embeds"][0])

    with backend.decoder.model.register_forward_pre_hook(capture, with_kwargs=True):
        run.main(["--method", "icae", "--model-path", "model", "--checkpoint", "tiny",
                  *_pool(tmp_path)])
    root = tmp_path / "output"
    directory = root / "longmemeval/independent/icae/tiny/cr4_s"
    assert len(backend.encoded) == 200
    assert len(prefills) == strict_json((directory / "done.json").read_text())["records"] == 300
    plan = strict_json((directory / "plan.json").read_text())
    assert len(plan["overlap_hashes"]) == 2 and [len(f) for f in plan["folds"]] == [50, 50]
    assert plan["conditions"].keys() == {"s_d0_full", "s_dall_full", "s_dall_text"}
    geometry = strict_json((directory / "geometry.json").read_text())
    counts = {"all": 100, "answerable": 80, "guard": 20}
    for name in plan["conditions"]:
        assert list(geometry["conditions"][name]) == list(counts)
    observations = {name: _records(directory, name) for name in plan["conditions"]}
    full = observations["s_dall_full"]
    assert full["q00"]["oos_excluded_sessions"] == [1, 2]
    assert full["q01"]["oos_excluded_sessions"] == [2]
    assert full["q01"]["fold"] == full["q01_abs"]["fold"] != full["q00"]["fold"]
    assert full["q00"]["session_spans"]["1"] == [[5, 8]]
    assert full["q00"]["region_tokens"][DI] == 24
    assert full["q00"]["context"]["soft_tokens"] == 27
    assert observations["s_dall_text"]["q00"]["context"]["soft_tokens"] == 3
    assert torch.equal(prefills[1][:5], prefills[2][:5])
    assert not torch.equal(prefills[1][5:], prefills[2][5:])
    # 按实际送入解码器的两套前缀直算 L0，K 几何按题群聚合，V 偏置按对侧折拟合。
    first = backend.decoder.model.layers[0]
    keys = {}
    for index, name in enumerate(("s_dall_full", "s_dall_text"), 1):
        x = torch.stack(prefills[index::3])[:, 5:]
        y = first.input_layernorm(x)
        keys[name] = first.self_attn.k_proj(y).view(100, 24, 2, 8).double()
        v = first.self_attn.v_proj(y).view(100, 8, 3, 2, 8).double()
        for i, qid in enumerate(("q00", "q01")):
            train = torch.tensor([q in plan["folds"][1 - i] for q in plan["question_ids"]])
            keep = train[:, None].repeat(1, 8)
            keep[:, 1] = False
            keep[0, 0] = False
            axis = F.normalize(v[keep].mean((0, 1)), dim=-1)
            raw = v[i].flatten(0, 1)
            residual = raw - (raw * axis).sum(-1, keepdim=True) * axis
            ratio = residual.mean(0).norm(dim=-1) / raw.norm(dim=-1).mean(0)
            d = observations[name][qid]["layers"][0]["regions"][DI]
            assert_close(d["v_r_bias_debias_mean"], ratio.mean())
    for name, records in observations.items():
        assert records.keys() == plan["cohorts"].keys()
        for qid, record in records.items():
            assert record["cohort"] == plan["cohorts"][qid]
            for layer in record["layers"]:
                if name == "s_d0_full":
                    assert layer["q_cosine_vs_d0"] is None and layer["q_norm_ratio_vs_d0"] is None
                    assert layer["regions"][DI] is None
                else:
                    assert all(layer["regions"][DI][field] is not None for field in OOS_FIELDS)
    stale = root / "unfinished"
    stale.mkdir()
    write_rows(stale / "plan.json", {})
    summarize.main(["--input-root", str(root)])
    assert "300 条记录" in capsys.readouterr().out
    result = strict_json((root / "report/summary.json").read_text())
    json.dumps(result, allow_nan=False)
    assert result["incomplete_runs"] == ["unfinished"]
    assert "exp1_behavior" not in result
    assert {p["contrast"] for p in result["paired"]} == {"full_minus_text", "dall_minus_d0"}
    conditions = result["conditions"]
    for item in (*conditions.values(), *result["paired"]):
        assert {k: v["samples"] for k, v in item["cohorts"].items()} == counts
    d0 = conditions[str(directory.relative_to(root) / "s_d0_full")]["cohorts"]["all"]
    assert d0["max_q_norm_rel_step"] is None
    assert all(
        layer["q_cosine_vs_d0"] is None and layer["q_norm_ratio_vs_d0"] is None
        and layer["q_norm_rel_step_ratio"] is None
        for layer in d0["layers"]
    )
    assert all(layer["q_norm_step_ratio"] is not None for layer in d0["layers"][1:])
    stats = conditions[str(directory.relative_to(root) / "s_dall_full")]["cohorts"]
    for cohort, count in counts.items():
        group = stats[cohort]
        assert group["slices"].keys() == {"L0", "L1", "L2", "L4–L6", "L7", "L8+"}
        g = geometry["conditions"]["s_dall_full"][cohort]
        assert g["l0_hidden"][DI]["tokens"] == 24 * count
        layers = {qid: r["layers"] for qid, r in full.items()
                  if cohort == "all" or r["cohort"] == cohort}
        mask = torch.tensor([qid in layers for qid in plan["question_ids"]])
        full_keys = keys["s_dall_full"][mask]
        full_mean = full_keys.mean((0, 1))
        text_mean = keys["s_dall_text"][mask].mean((0, 1))
        expected_cos = F.cosine_similarity(full_mean, text_mean, dim=-1).mean()
        assert_close(g["k_pre_rope_mean_cos_vs_text"]["0"], expected_cos)
        centered = (full_keys - full_mean).flatten(0, 1).transpose(0, 1)
        spectrum = torch.linalg.eigvalsh(centered.mT @ centered / centered.size(1)).clamp_min(0)
        probs = spectrum / spectrum.sum(-1, keepdim=True)
        assert_close(g["k_pre_rope_erank_centered"]["0"][DI],
                     torch.special.entr(probs).sum(-1).exp().mean())
        for name in ("s_d0_full", "s_dall_text"):
            cosines = geometry["conditions"][name][cohort]["k_pre_rope_mean_cos_vs_text"]
            assert all(cosines[str(i)] is None for i in range(len(group["layers"])))
        for i, layer in enumerate(group["layers"]):
            ranks = g["k_pre_rope_erank_centered"][str(i)]
            for region in ("evidence_soft", DI):
                assert layer[f"k_pre_rope_erank_centered_{region}"] == ranks[region]
            assert layer["k_pre_rope_mean_cos_vs_text"] == g["k_pre_rope_mean_cos_vs_text"][str(i)]
        for field in ("k_pre_rope_erank_centered_evidence_soft",
                      "k_pre_rope_erank_centered_distractor_soft", "k_pre_rope_mean_cos_vs_text"):
            expected = fmean(layer[field] for layer in group["layers"][4:7])
            assert group["slices"]["L4–L6"][field] == pytest.approx(expected)
        assert "l7_over_l6_q_norm" not in group and "l7_over_l6_q_norm_by_id" not in group
        assert group["layers"][0]["q_norm_step_ratio"] is None
        assert group["layers"][0]["q_norm_rel_step_ratio"] is None
        for idx in range(1, len(group["layers"])):
            assert group["layers"][idx]["q_norm"] == pytest.approx(
                fmean(x[idx]["q_norm"] for x in layers.values())
            )
            step_expected = fmean(x[idx]["q_norm"] / x[idx - 1]["q_norm"] for x in layers.values())
            rel_expected = fmean(
                x[idx]["q_norm_ratio_vs_d0"] / x[idx - 1]["q_norm_ratio_vs_d0"]
                for x in layers.values()
            )
            assert group["layers"][idx]["q_norm_step_ratio"] == pytest.approx(step_expected)
            assert group["layers"][idx]["q_norm_rel_step_ratio"] == pytest.approx(rel_expected)
        peak_layer = max(group["layers"][1:], key=lambda row: row["q_norm_rel_step_ratio"])
        assert group["max_q_norm_rel_step"] == {
            "layer": peak_layer["layer"],
            "value": pytest.approx(peak_layer["q_norm_rel_step_ratio"]),
        }
        for pair in result["paired"]:
            ref = observations[pair["baseline"].split("/")[-1]]
            delta = fmean(x[i]["q_norm"] - ref[qid]["layers"][i]["q_norm"]
                          for qid, x in layers.items() for i in (4, 5, 6))
            assert pair["cohorts"][cohort]["slices"]["L4–L6"]["q_norm"] == pytest.approx(delta)
    report = root / "report/report.md"
    body = report.read_text()
    for label, n in (("全部", 100), ("可答题", 80), ("不可答题", 20)):
        assert f"### {label} · {n} 题" in body
    assert "四区依次为系统区、证据区、干扰区和问题区。" in body
    assert "距离为问题区末位 T 与位置 j 的 token 差 T−j。" in body
    assert "相对 D=0 的最大相邻层 Q 相对模长比为 —。" in body
    peak = stats["all"]["max_q_norm_rel_step"]
    assert (f"相对 D=0 的最大相邻层 Q 相对模长比为 {peak['value']:.4g}，"
            f"位于 L{peak['layer'] - 1}→L{peak['layer']}。") in body
    assert "| Q 邻层比 / 相对比 |" in body
    assert "| 偏置增量 | 残差增量 |" in body
    assert "Asia/Shanghai" in body
    modified = report.stat().st_mtime_ns
    assert summarize.summarize(root) == result
    assert report.stat().st_mtime_ns == modified


@pytest.mark.parametrize("mode", ["compressed", "full_context"])
def test_only_nonzero_levels_and_empty_opposite_fold(tmp_path, monkeypatch, mode):
    backend = LCLMBackend(tiny_adapter(mode))
    monkeypatch.setattr(run, "load_backend", lambda *_: backend)
    checkpoint = tmp_path / "tiny"
    checkpoint.mkdir()
    write_rows(checkpoint / "model_config.json", {"compression_ratio": 8})
    prefills = []
    with backend.decoder.model.register_forward_pre_hook(lambda *_: prefills.append(1)):
        run.main([
            "--method", "lclm", "--checkpoint", str(checkpoint), "--lclm-mode", mode,
            "--max-questions", "1", "--max-guards", "0", "--levels", "8", "all",
            "--source", "oracle", *_pool(tmp_path),
        ])
    root = tmp_path / "output"
    directory = next(root.rglob("done.json")).parent
    variants = ["full"] if mode == "full_context" else ["full", "text"]
    names = {f"oracle_d{d}_{v}" for d in ("8", "all") for v in variants}
    assert len(prefills) == 1 + len(names)
    assert {p.parent.name for p in directory.glob("*/records.jsonl")} == names
    geometry = strict_json((directory / "geometry.json").read_text())["conditions"]
    for name in names:
        assert list(geometry[name]) == ["all", "answerable"]
        assert geometry[name]["all"] == geometry[name]["answerable"]
        cosine = geometry[name]["answerable"]["k_pre_rope_mean_cos_vs_text"]["0"]
        if mode == "compressed" and name.endswith("_full"):
            assert isinstance(cosine, float) and -1 <= cosine <= 1
        else:
            assert cosine is None
        record = _records(directory, name)["q00"]
        assert record["cohort"] == "answerable"
        assert (record["context"]["soft_tokens"] == 0) == (mode == "full_context")
        first = record["layers"][0]
        assert first["q_cosine_vs_d0"] == pytest.approx(1)
        assert all(first["regions"][DI][field] is None for field in OOS_FIELDS)
    result = summarize.summarize(root)
    assert "exp1_behavior" not in result
    assert len(result["paired"]) == int(mode == "compressed")


@pytest.mark.parametrize("extra", [
    ["--levels", "0", "0"], ["--max-guards", "-1"], ["--max-questions", "0"], ["--chunk-size", "0"],
])
def test_invalid_cli_arguments(extra):
    with pytest.raises(SystemExit) as failure:
        run.main(["--method", "lclm", "--checkpoint", "tiny", *extra])
    assert failure.value.code == 2
