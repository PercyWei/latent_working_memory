"""用原生 eager 前向逐项核验探针，用小题池贯通双折回填、汇总和看板。"""

import ast
from contextlib import ExitStack
from itertools import pairwise
import json
from math import log
from pathlib import Path

from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import DynamicCache
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from latent_working_memory.v3_3.exploration import REGIONS, dashboard_pools
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe import (
    dashboard, probe, run, summarize, vector_decomp_view,
)
from test_exp2_shallow_norm_decomp import _hls, make_decoder
from test_exp3_soft_token_geometry import TinyGeometryBackend, assert_close, strict_json
from test_subset import row, write_question_pool, write_rows


DI = "distractor_soft"
PHASE = torch.tensor([-1] * 8 + [0, 1, 2, 0] + [-1, -1] + [0, 1, 2, 0, 1, 2])
DEPRECATED_DI_FIELDS = (
    "di_v_r_bias_debias_mean", "di_c10", "di_r_eff", "top10_position",
    "top10_logit", "top10_bias_logit", "head_c10", "head_r_eff",
)


def _native(lm, x):
    """整段 eager 前向截取残差、原生注意力和 V，另从层输入直算 RoPE 前 K。"""
    mid, last = [], []
    with ExitStack() as hooks:
        for layer in lm.model.layers:
            hooks.enter_context(layer.post_attention_layernorm.register_forward_pre_hook(
                lambda _, args: mid.append(args[0][0])
            ))
        # hidden_states 的末项已经过最终 norm，另取 norm 前残差。
        hooks.enter_context(lm.model.norm.register_forward_pre_hook(
            lambda _, args: last.append(args[0][0])
        ))
        out = lm.model(inputs_embeds=x[None], past_key_values=DynamicCache(), use_cache=True,
                       output_hidden_states=True, output_attentions=True)
    inputs = torch.stack([state[0] for state in out.hidden_states[:-1]] + last)
    data = {"inputs": inputs.double(), "mid": torch.stack(mid).double(), "raw": x.double()}
    for i, layer in enumerate(lm.model.layers):
        attn = layer.self_attn
        y = layer.input_layernorm(inputs[i])
        k = attn.k_proj(y).view(len(x), -1, attn.head_dim)
        if lm.config.model_type == "qwen3":
            k = attn.k_norm(k)
        keys, values = out.past_key_values[i]
        data[i, "k"] = k.double()
        data[i, "v"] = values[0].transpose(0, 1).double()
        data[i, "weights"] = out.attentions[i][0, :, -1].double()
        if i == 0:
            data["normed"] = y.double()
            q = attn.q_proj(y).view(len(x), -1, attn.head_dim)
            if lm.config.model_type == "qwen3":
                q = attn.q_norm(q)
            rotary = lm.model.rotary_emb(x, torch.arange(len(x))[None])
            q, _ = apply_rotary_pos_emb(q[None], k[None], *rotary, unsqueeze_dim=2)
            data["q_last"] = q[0, -1]
            keys = keys[0].repeat_interleave(attn.num_key_value_groups, 0)
            data["logits"] = torch.einsum("hd,htd->ht", q[0, -1], keys) * attn.scaling
    return data


def _samples(lm):
    # 各区跨题都有至少 17 个位置，使前 16 个主方向可辨。变长问题覆盖不同的滑窗边界。
    for length in (3, 4, 5, 6, 7):
        x = torch.randn(len(PHASE) + length, lm.config.hidden_size)
        regions = {
            "sink_or_system": [(0, 5)], "evidence_soft": [(5, 8), (12, 14)],
            DI: [(8, 12), (14, len(PHASE))], "question_suffix": [(len(PHASE), len(x))],
        }
        text = x.clone()
        for a, b in regions[DI]:
            text[a:b] = torch.randn_like(text[a:b])
        d0 = torch.cat((x[:8], x[12:14], x[len(PHASE):]))
        yield x, text, d0, regions


def _collect(lm, samples):
    full, text = probe.GeometryAccumulator("icae_segment", 3), probe.GeometryAccumulator()
    fit = probe.OOSAccumulator()
    records = []
    for x, control, d0, regions in samples:
        suffix = x[len(PHASE):]
        d0_regions = {"sink_or_system": [(0, 5)], "evidence_soft": [(5, 10)],
                      DI: [], "question_suffix": [(10, len(d0))]}
        base = probe.analyze_single_step(lm, d0[:10], suffix, d0_regions, {}, chunk_size=3)
        result = probe.analyze_single_step(
            lm, x[:len(PHASE)], suffix, regions, {}, **base, accumulator=full, chunk_size=3,
            oos_accumulator=fit, phase_by_pos=PHASE, capture_mlp_writes=True,
        )
        probe.analyze_single_step(
            lm, control[:len(PHASE)], suffix, regions, {}, **base, accumulator=text,
            chunk_size=3, paired_full=(full, result["mlp_writes"]),
        )
        records.append({"regions": regions, **result})
    return full, text, fit, records


def _positions(regions):
    return {
        name: torch.cat([torch.arange(a, b) for a, b in spans])
        for name, spans in regions.items()
    }


def _bias_lse(lm, q, mu, visible):
    """直接展开对侧均值 K，以原题绝对位置逐个旋转并打分。"""
    attn = lm.model.layers[0].self_attn
    cos, sin = lm.model.rotary_emb(mu.float(), visible[None])
    a, b = mu.double().chunk(2, dim=-1)
    rotated = mu.double()[:, None] * cos + torch.cat((-b, a), -1)[:, None] * sin
    keys = rotated.repeat_interleave(attn.num_key_value_groups, 0)
    scores = torch.einsum("hd,htd->ht", q.double(), keys) * attn.scaling
    return scores.logsumexp(-1)


def _check_l0_head_mass(rows, stats, weights):
    """从原生全序列权重截取的可见干扰位置直接求和，先逐题取 Top-10，再跨题平均。"""
    di_mass = weights.sum(-1)
    top10 = weights.sort(descending=True).values[..., :10].sum(-1)
    c10 = [row["l0_di_head_c10"] for row in rows]
    assert_close(c10, top10 / di_mass, atol=1e-6)
    if weights.size(-1) <= 10:
        assert c10 == torch.ones_like(di_mass).tolist()
    mass = stats["l0_head_mass"]
    assert set(mass) == {"di_mass", "top10_full"}
    assert_close(mass["di_mass"], di_mass.mean(0), atol=1e-6)
    assert_close(mass["top10_full"], top10.mean(0), atol=1e-6)


def _check_l0_scores(lm, record, native, pos, mu, window):
    logits = native["logits"]
    weights = native[0, "weights"]
    left = logits.size(1) - window if window else 0
    lse_all = logits[:, left:].logsumexp(-1)
    for region, indices in pos.items():
        assert record["l0_region_tokens"][region] == len(indices)
        visible = indices[indices >= left]
        if len(visible):
            lse = torch.tensor(record["l0_head_lse"][region])
            assert_close(lse, logits[:, visible].logsumexp(-1))
            assert_close((lse - lse_all).exp(), weights[:, indices].sum(-1))
        else:
            assert record["l0_head_lse"][region] is None
            assert not weights[:, indices].any()

    probe.backfill_oos(lm, record, record["l0_q_last"], mu, chunk_size=2)
    stats = summarize._cohort([(record["layers"], *summarize._l0_metrics(record))])
    di = pos[DI]
    visible = di[di >= left]
    if not len(visible):
        assert record["l0_q_last"] is record["l0_di_head_lse_bias_only"] is None
        assert stats["l0_di_eff_bias_only"] is stats["l0_di_eff"] is None
        assert record["l0_di_head_c10"] is stats["l0_head_mass"] is None
        return
    _check_l0_head_mass([record], stats, weights[None, :, visible])
    q = native["q_last"].bfloat16()
    assert torch.equal(record["l0_q_last"], q)
    expected = _bias_lse(lm, q, mu, visible)
    assert_close(record["l0_di_head_lse_bias_only"], expected)
    assert_close(stats["l0_di_eff_bias_only"], expected.mean() - log(len(di)))
    assert_close(stats["l0_di_eff"], logits[:, visible].logsumexp(-1).mean() - log(len(di)))


def _check_writes(lm, record, native, base, pos):
    inputs, mids = native["inputs"], native["mid"]
    ref_in, ref_mid = base["inputs"], base["mid"]
    n, di = len(pos["question_suffix"]), pos[DI]
    for i, (block, layer) in enumerate(zip(lm.model.layers, record["layers"], strict=True)):
        for region, indices in pos.items():
            cosine = F.cosine_similarity(inputs[i, indices], inputs[0, indices]).mean()
            assert_close(layer[f"{summarize.REGION_PREFIX[region]}_h_cos_vs_l0"], cosine)
        v = native[i, "v"][di].transpose(0, 1)
        bias = v.mean(1).norm(dim=-1) / v.norm(dim=-1).mean(1)
        assert_close(layer["di_v_r_bias_raw"], bias.mean())
        attn = block.self_attn
        weights = native[i, "weights"][:, di]
        pre = torch.einsum("ht,htd->hd", weights, v.repeat_interleave(attn.num_key_value_groups, 0))
        post = F.linear(pre.flatten(), attn.o_proj.weight.double())
        assert_close(layer["di_post_o_norm"], post.norm())
        for name, delta, ref in (
            ("attn", mids[i] - inputs[i], ref_mid[i] - ref_in[i]),
            ("mlp", inputs[i + 1] - mids[i], ref_in[i + 1] - ref_mid[i]),
        ):
            delta, ref = delta[-n:], ref[-n:]
            cosine = F.cosine_similarity(delta, ref).mean()
            ratio = delta.norm(dim=-1).mean() / ref.norm(dim=-1).mean()
            assert_close(layer[f"ques_h_{name}_delta_cos_vs_d0"], cosine)
            assert_close(layer[f"ques_h_{name}_delta_norm_ratio_vs_d0"], ratio)


def _p_global(x):
    return x.mean(0).square().sum() * len(x) / x.square().sum()


def _rank(centered):
    energies = torch.linalg.svdvals(centered.movedim(0, -2)).square()
    probs = energies / energies.sum(-1, keepdim=True)
    return torch.special.entr(probs).sum(-1).exp().mean()


def _perp(x, ref):
    mean = x.mean(0)
    axis = F.normalize(ref.mean(0), dim=-1)
    orthogonal = mean - (mean * axis).sum(-1, keepdim=True) * axis
    return orthogonal.norm(dim=-1) / (x - mean).square().sum(-1).mean(0).sqrt()


def _check_geometry(row, x, ref):
    mu = x.mean(0)
    assert row["tokens"] == len(x)
    assert_close(row["mean_energy"], mu.square().sum())
    assert_close(row["total_energy"], x.square().sum() / len(x))
    assert_close(row["centered_energy"], (x - mu).square().sum() / len(x))
    assert_close(row["p_global"], _p_global(x))
    assert_close(row["erank_centered"], _rank(x - mu))
    cosine = F.cosine_similarity(mu, ref.mean(0), dim=-1)
    assert_close(row["mean_cos_vs_text"], cosine.mean())
    if x.ndim == 2:
        assert_close(row["mean_norm"], x.norm(dim=-1).mean())
        assert_close(row["r_perp"], _perp(x, ref))
    else:
        concat = F.cosine_similarity(mu.flatten(), ref.mean(0).flatten(), dim=0)
        assert_close(row["mean_cos_vs_text_concat"], concat)
        assert_close(row["r_perp_head_mean"], _perp(x, ref).mean())
        assert_close(row["r_perp_concat"], _perp(x.flatten(1), ref.flatten(1)))


def _check_slots(row, x, ref, phases):
    assert (row["phase_kind"], row["phase_period"]) == ("icae_segment", 3)
    mu = x.mean(0)
    total = (x - mu).square().sum()
    residual = torch.empty_like(x)
    for slot in range(3):
        selected = phases == slot
        points = x[selected]
        mean = points.mean(0)
        residual[selected] = points - mean
        shift = (mean - mu).square().sum()
        assert_close(row["exposure"][slot], len(points) / len(x))
        assert_close(row["per_slot_shift_energy"][slot], shift)
        assert_close(row["per_slot_variance_share"][slot], len(points) * shift / total)
        assert_close(row["per_slot_mean_norm"][slot], mean.norm())
        assert_close(row["per_slot_rms_norm"][slot], (points.square().sum() / len(points)).sqrt())
        cos = F.cosine_similarity(mean, mu, dim=-1)
        assert_close(row["per_slot_cos_vs_mean"][slot], cos.mean())
        cos = F.cosine_similarity(mean, ref.mean(0), dim=-1)
        assert_close(row["per_slot_cos_vs_text_mean"][slot], cos.mean())
    assert_close(row["between_share"], 1 - residual.square().sum() / total)
    assert_close(row["erank_within_slot"], _rank(residual))


def _check_mlp(row, pairs, i):
    stats, writes, ranked, energies = [], [], [], []
    for full, text, _ in pairs:
        mid = full["mid"][i, len(PHASE):]
        out = full["inputs"][i + 1, len(PHASE):]
        m = out - mid
        control = (text["inputs"][i + 1] - text["mid"][i])[len(PHASE):]
        writes.append(m)
        energies.append(control.square().sum(-1).mean())
        norms = m.norm(dim=-1)
        ranked.append(norms.sort(descending=True).values)
        cos = F.cosine_similarity(m, control)
        stats.append(dict(
            m_energy=norms.square().mean(), cross_term=2 * (mid * m).sum(-1).mean(),
            delta_energy=(out.square() - mid.square()).sum(-1).mean(),
            m_within_q_p_global=_p_global(m), m_norm_max_to_mean=norms.max() / norms.mean(),
            m_all_pos_cos_vs_text_mean=cos.mean(), m_last_pos_cos_vs_text_mean=cos[-1],
        ))
    for field in stats[0]:
        assert_close(row[field], torch.stack([s[field] for s in stats]).mean())
    energy = torch.stack([s["m_energy"] for s in stats])
    assert_close(row["m_question_energies_sorted"], energy.sort(descending=True).values)
    ranks = torch.nn.utils.rnn.pad_sequence(ranked, padding_value=torch.nan)
    assert_close(row["m_within_q_ranked_norm_mean"], ranks.nanmean(1))
    assert row["m_within_q_ranked_norm_counts"] == ranks.isfinite().sum(1).tolist()
    assert_close(row["m_qmean_p_global"], _p_global(torch.stack([m.mean(0) for m in writes])))
    last = torch.stack([m[-1] for m in writes])
    assert_close(row["m_last_p_global"], _p_global(last))
    channels = last.square().sum(0)
    share = channels.topk(10).values.sum() / channels.sum()
    assert_close(row["m_last_top10_channel_energy_share"], share)
    assert_close(row["m_energy_ratio_vs_text"], energy.mean() / torch.stack(energies).mean())


@pytest.mark.parametrize("kind,window", [("qwen3", None), ("mistral", 7)])
@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_all_metrics_match_native_eager(kind, window):
    lm = make_decoder(kind, layers=3, window=window)
    for block in lm.model.layers:
        block.input_layernorm.weight.copy_(torch.linspace(0.2, 1.7, lm.config.hidden_size))
        block.mlp.down_proj.weight.mul_(10)
    samples = list(_samples(lm))
    full, text, fit, records = _collect(lm, samples)
    weight = lm.get_input_embeddings().weight.double()
    baseline, vocab = probe.vocab_baseline(weight)
    assert_close(baseline["mean_norm"], weight.norm(dim=-1).mean())
    result = full.summary(vocab, text)
    pairs = [(_native(lm, x), _native(lm, control), _positions(regions))
             for x, control, _, regions in samples]
    keys = [native[0, "k"][pos[DI]] for native, _, pos in pairs]
    assert_close(fit.mean(), torch.cat(keys).mean(0))
    for j, ((native, _, pos), record) in enumerate(zip(pairs, records, strict=True)):
        # 只用另一题的干扰区拟合均值，不使用当前题的位置。
        _check_l0_scores(lm, record, native, pos, keys[j - 1].mean(0), window)
        _check_writes(lm, record, native, _native(lm, samples[j][2]), pos)

    def check_space(space, name, key):
        for region in REGIONS:
            x = torch.cat([a[key][pos[region]] for a, _, pos in pairs])
            ref = torch.cat([b[key][pos[region]] for _, b, pos in pairs])
            row = space[name][region]
            _check_geometry(row, x, ref)
            if name == "raw":
                ratio = x.norm(dim=-1).mean() / baseline["mean_norm"]
                assert_close(row["norm_ratio_vs_vocab"], ratio)
                basis = torch.linalg.svd(x - x.mean(0), full_matrices=False).Vh[:16]
                cosines = torch.linalg.svdvals(basis @ vocab_basis.T)
                assert_close(row["subspace_cos_vs_vocab"], cosines.mean())
            elif name == "normed":
                # 词表嵌入只与 RMSNorm 之前的表示比较。
                assert {"norm_ratio_vs_vocab", "subspace_cos_vs_vocab"}.isdisjoint(row)
            if region == DI:
                _check_slots(space[f"{name}_slots"], x, ref, PHASE[PHASE >= 0].repeat(len(pairs)))

    vocab_basis = torch.linalg.svd(weight - weight.mean(0), full_matrices=False).Vh[:16]
    for name in ("raw", "normed"):
        check_space(result["l0_hidden"], name, name)
    assert [row["layer"] for row in result["layers"]] == list(range(len(lm.model.layers)))
    for i, layer in enumerate(result["layers"]):
        for name in ("k", "v"):
            check_space(layer, name, (i, name))
        for region in REGIONS:
            h = torch.cat([a["inputs"][i, pos[region]] for a, _, pos in pairs])
            assert_close(layer["h_norm"][region], h.norm(dim=-1).mean())
        shares = []
        for native, _, pos in pairs:
            mass = native[i, "weights"][:, pos[DI]].sum(0)
            if mass.sum() > 0:
                slots = torch.bincount(PHASE[pos[DI]], weights=mass)
                shares.append(slots / mass.sum())
        assert_close(result["phase_attn_share"][str(i)], torch.stack(shares).mean(0))
        _check_mlp(layer["ques_mlp"], pairs, i)


def _assert_merged(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_merged(actual[key], expected[key])
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            _assert_merged(a, b)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-8, rel=1e-9)
    else:
        assert actual == expected


@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_merge_geometry_and_oos_matches_single_shard():
    lm = make_decoder("mistral", window=7)
    samples = list(_samples(lm))
    _, vocab = probe.vocab_baseline(lm.get_input_embeddings().weight)
    full, text, fit, _ = _collect(lm, samples)
    merged, reference = probe.GeometryAccumulator(), probe.GeometryAccumulator()
    oos = probe.OOSAccumulator()
    for shard in (samples[:2], samples[2:]):
        a, b, c, _ = _collect(lm, shard)
        merged.merge_state_(a.state_dict())
        reference.merge_state_(b.state_dict())
        oos.merge_state_(c.state_dict())
    torch.testing.assert_close(oos.state_dict(), fit.state_dict())
    assert_close(oos.mean(), fit.mean(), atol=1e-12)
    for field in ("k", "v"):
        torch.testing.assert_close(merged.state_dict()[field], full.state_dict()[field])
    _assert_merged(merged.summary(vocab, reference), full.summary(vocab, text))
    _assert_merged(reference.summary(vocab), text.summary(vocab))


def test_zero_phase_omitted():
    acc = probe.GeometryAccumulator("icae_segment", 2)
    probs = torch.full((2, 2), 0.5, dtype=torch.float64)
    acc.update_phase(0, torch.arange(2), probs, torch.zeros(2))
    assert acc.summary(None)["phase_attn_share"] == {}


@pytest.mark.parametrize("kind,window", [("qwen3", None), ("mistral", 7)])
@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_chunked_d0_matches_eager_without_full_kv(kind, window):
    lm = make_decoder(kind, window=window)
    x = torch.randn(9 + 67, lm.config.hidden_size)
    regions = {"sink_or_system": [(0, 2)], "evidence_soft": [(2, 9)],
               DI: [], "question_suffix": [(9, len(x))]}
    native = _native(lm, x)

    class NoFullKV(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.cat.default:
                assert out.shape[-3:] != (lm.config.num_key_value_heads, len(x), lm.config.head_dim)
            return out

    with NoFullKV():
        result = probe.analyze_single_step(lm, x[:9], x[9:], regions, {}, chunk_size=3)
    assert set(result) == {"baseline_in", "baseline_mid"}
    assert_close(result["baseline_in"], native["inputs"][:, 9:])
    assert_close(result["baseline_mid"], native["mid"][:, 9:])


def test_channel_moments_match_retained_vectors():
    vectors = (torch.arange(6 * 17).reshape(6, 17) % 19 - 7).double()
    vectors[::3] = 0
    moments = probe._ChannelMoments()
    moments.update(vectors[0])
    assert moments.p_global() is moments.top10_channel_energy_share() is None
    for vec in vectors[1:]:
        moments.update(vec)
    assert (moments.count, moments.zero_count) == (4, 2)
    assert_close(moments.p_global(), _p_global(vectors), atol=1e-15)
    channels = vectors.square().sum(0)
    assert torch.equal(moments.sum, vectors.sum(0))
    assert torch.equal(moments.sq_sum, channels)
    share = channels.topk(10).values.sum() / channels.sum()
    assert moments.top10_channel_energy_share() == float(share)


def test_degenerate_l0_has_no_subspace_cos():
    _, vocab = probe.vocab_baseline(torch.eye(5))
    acc = probe.L0HiddenAccumulator(5, "cpu")
    for _ in range(2):
        acc.update(torch.ones(1, 5))
        assert acc.summary(vocab=vocab)["subspace_cos_vs_vocab"] is None
    acc.update(torch.eye(5))
    assert_close(acc.summary(vocab=vocab)["subspace_cos_vs_vocab"], 1.0)
    _, constant = probe.vocab_baseline(torch.ones(5, 5))
    assert acc.summary(vocab=constant)["subspace_cos_vs_vocab"] is None


class TinyBackend(TinyGeometryBackend):
    def __init__(self, method):
        super().__init__(method)
        self.full_inputs = []

    def encode(self, texts, order, core, cache, ratio):
        history = super().encode(texts, order, core, cache, ratio)
        if self.method == "icae":
            history.metadata["encoder_tokens"] = sum(history.metadata["session_encoder_tokens"].values())
        else:
            history.metadata.update(mode="full_context", encoder_tokens=len(history.slots))
        return history

    def prepare(self, history, question, budget, control=False):
        prefix, suffix, regions = super().prepare(history, question, budget, control)
        if regions[DI]:
            self.full_inputs.append(torch.cat((prefix, suffix)))
        return prefix, suffix, regions


def _write_benchmark(path):
    ids = ["a", "b", "a_abs"]
    kind = "single-session-user"
    entries, oracle, full = {}, [], []
    for q in ids:
        sessions = [(str(j), f"2023/04/0{j + 1}", "shared" if j == 1 else f"session {q} {j}")
                    for j in range(6)]
        answer = [] if q.endswith("_abs") else ["0"]
        oracle.append(row(q, kind, sessions[:1], answer))
        full.append(row(q, kind, sessions, answer))
        entries[q] = {"core": [0], "distractors": list(range(1, 6)), "question_type": kind}
    write_rows(path / "longmemeval_oracle.json", oracle)
    write_rows(path / "longmemeval_s_cleaned.json", full)
    return ids, entries


@pytest.fixture(scope="module")
@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def artifacts(tmp_path_factory):
    path = tmp_path_factory.mktemp("exp7p")
    ids, entries = _write_benchmark(path)
    alignment, pools = write_question_pool(path, "tiny", ids[:2], entries, ids[2:])
    root = path / "output"
    backends = {method: TinyBackend(method) for method in ("icae", "full_context")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "0")
        patch.setattr(run, "load_backend", lambda method, *_: backends[method])
        for method, options in (
            ("icae", ["--checkpoint", "tiny"]),
            ("full_context", ["--pool", "tiny"]),
        ):
            run.main(["--method", method, "--model-path", "model", *options,
                      "--alignment", str(alignment), "--pools-dir", str(pools),
                      "--benchmark-data", str(path), "--output-root", str(root)])
    summarize.main(["--input-root", str(root)])
    return root, backends


@torch.inference_mode()
def test_run_and_summarize_with_session_exclusion(artifacts):
    root, backends = artifacts
    assert not list(root.rglob("s_d0_full"))
    report = (root / "report/report.md").read_text()
    assert "独立题池 `tiny`" in report
    assert "L0 干扰区有效打分" in report and "问题区 MLP 写入能量" in report
    assert "干扰区平均注意力占比" in report and "Top-10 平均注意力占比" in report
    assert "| L0 输入 H | token 数 | 平均模长 | 相对词表模长比 | 与词表的子空间平均主夹角余弦 |" in report.splitlines()
    summary = strict_json((root / "report/summary.json").read_text())
    assert not summary["incomplete_runs"]
    assert set(summary["geometry"]) == {
        "longmemeval/independent/icae/tiny/cr4_s",
        "longmemeval/independent/full_context/model/full_context_s__pool-tiny",
    }
    assert len(summary["geometry"]) == 2 and len(summary["conditions"]) == 3
    payload = [summary]
    for key, geometry in summary["geometry"].items():
        directory = root / key
        assert strict_json((directory / "geometry.json").read_text()) == geometry
        plan = strict_json((directory / "plan.json").read_text())
        assert plan["pool"] == "tiny" and plan["pool_kind"] == "independent"
        done = strict_json((directory / "done.json").read_text())
        assert plan["folds"] == [["a", "a_abs"], ["b"]]
        assert len(plan["overlap_hashes"]) == 1
        assert plan["method"] in report
        periodic = plan["method"] == "icae"
        names = {"s_dall_full", "s_dall_text"} if periodic else {"s_dall_full"}
        assert set(plan["conditions"]) == set(geometry["conditions"]) == names
        assert done["records"] == 3 * len(names)
        payload.extend((plan, done))
        backend = backends[plan["method"]]
        native = {q: _native(backend.decoder, x)
                  for q, x in zip(plan["question_ids"], backend.full_inputs, strict=True)}
        for name in names:
            path = directory / name
            item = summary["conditions"][f"{key}/{name}"]
            assert strict_json((path / "condition.json").read_text()) == item["condition"] == plan["conditions"][name]
            assert item["condition"]["pool"] == "tiny" and item["condition"]["pool_kind"] == "independent"
            rows = list(map(strict_json, (path / "records.jsonl").read_text().splitlines()))
            payload.extend(rows)
            assert [r["question_id"] for r in rows] == plan["question_ids"]
            assert all("l0_di_head_c10" not in layer for r in rows for layer in r["layers"])
            assert {k: v["samples"] for k, v in item["cohorts"].items()} == {
                "all": 3, "answerable": 2, "guard": 1,
            }
            stats = item["cohorts"]["all"]
            geo = geometry["conditions"][name]["all"]
            assert geo["questions"] == 3
            assert len(stats["layers"]) == len(geo["layers"]) == len(backend.decoder.model.layers)
            lse = torch.tensor([[r["l0_head_lse"][region] for region in REGIONS] for r in rows])
            other = lse.softmax(dim=1)[:, [region != DI for region in REGIONS]].sum(1).mean(0)
            assert_close(other + torch.tensor(stats["l0_head_mass"]["di_mass"]), torch.ones(4))
            if name == "s_dall_text":
                assert stats["l0_di_eff_bias_only"] is None
                assert all(r["l0_di_head_lse_bias_only"] is None and not r["oos_excluded_sessions"]
                           for r in rows)
                continue
            assert geo["phase_period"] == (128 if periodic else None)
            assert bool(geo["phase_attn_share"]) == periodic
            # 每题 2 个系统位置、3 个证据位置、5 个各占 3 个位置的干扰会话。
            # 对侧折拟合时排除首个共享干扰会话，回填时保留本题全部 15 个干扰位置。
            weights = torch.stack([native[r["question_id"]][0, "weights"][:, 5:20] for r in rows])
            _check_l0_head_mass(rows, stats, weights)
            expected = []
            for record in rows:
                assert record["oos_excluded_sessions"] == [1]
                others = plan["folds"][1 - record["fold"]]
                keys = torch.cat([native[q][0, "k"][8:20] for q in others])
                q = native[record["question_id"]]["q_last"].bfloat16()
                lse = _bias_lse(backend.decoder, q, keys.mean(0), torch.arange(5, 20))
                assert_close(record["l0_di_head_lse_bias_only"], lse)
                expected.append(lse.mean() - log(15))
            assert_close(stats["l0_di_eff_bias_only"], torch.stack(expected).mean())

    serialized = json.dumps(payload, allow_nan=False)
    for key in (
        *DEPRECATED_DI_FIELDS, "post_o_norm_all",
        "ques_last_ln_h_pair_cos", "final_last_ln_h_pair_cos", "paired", "slices",
        "max_ques_h_norm_ratio", "l0_q_last", "mlp_writes", "v_r_bias_debias_mean",
        "di_top10_bias_lift", "di_top10_residual_lift", "top10_head_jaccard", "c10", "r_eff",
        "core_minus_di_eff", "mean_logit_bias_only", "k_pre_rope_mean_cos_vs_text",
        "top10_bias_lift", "top10_residual_lift", "top10_session_boundary_rate",
        "top10_mean_rel_distance", "final_hidden_pairs", "final_last_ln_h_erank_centered",
        "ques_last_ln_h_erank_centered", *(f"cos_to_l0_{r}" for r in REGIONS),
        *(f"{summarize.REGION_PREFIX[r]}_cos_to_l0" for r in REGIONS),
        "c1", "c5", "delta_lse_drop10", "n_eff", "q_norm_step_ratio",
        "q_mid_norm_ratio_vs_d0", "q_out_norm_ratio_vs_d0",
        "q_attn_rel_step_ratio", "q_mlp_rel_step_ratio", "q_norm_rel_step_ratio",
        "max_q_norm_rel_step", "_attn_delta_norm", "_mlp_delta_norm",
        "q_norm", "q_cosine_vs_d0", "q_norm_ratio_vs_d0",
        "q_attn_delta_cos_vs_d0", "q_mlp_delta_cos_vs_d0",
        "q_attn_delta_norm_ratio_vs_d0", "q_mlp_delta_norm_ratio_vs_d0",
        "q_last_pair_cosine", "max_q_norm_ratio", "subspace_angle_mean_vs_vocab",
        "subspace_cos_mean_vs_vocab", "ques_h_last_pair_cosine", "final_hidden_pair_cosine",
    ):
        assert f'"{key}":' not in serialized


@pytest.mark.parametrize("module", [dashboard, vector_decomp_view, dashboard_pools])
def test_dashboard_has_no_magic_expressions_or_nested_expanders(module):
    source = Path(module.__file__).read_text()
    assert all(name not in source for name in (
        "exploration.tmp", "prepare.py", "collect_vector_decomp.py", "dashboard_data.json",
    ))
    tree = ast.parse(source)
    docs = {n.body[0] for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and ast.get_docstring(n) is not None}
    assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Expr) and n not in docs
                and not isinstance(n.value, (ast.Call, ast.Yield, ast.YieldFrom))]

    def is_expander(node):
        return isinstance(node, ast.Call) and ast.unparse(node.func) == "st.expander"

    for block in ast.walk(tree):
        if isinstance(block, ast.With) and any(is_expander(item.context_expr) for item in block.items):
            assert sum(is_expander(node) for node in ast.walk(block)) == 1


def test_dashboard_colors_and_labels():
    base = {"source": "s", "distractors": "all", "variant": "full"}
    full = dict(base, method="full_context", checkpoint="Qwen3-4B-Instruct-2507",
                compression="full_context")
    assert dashboard._series_color(full) == "#86ab21"
    sdcc = dict(base, method="sdcc", checkpoint="sdcc", compression="ratio0.25")
    assert "(4×)" in dashboard._run_labels([{"run": "run", "condition": sdcc}])["run"]
    for method, compressions in (
        ("lclm", ("cr4", "cr8", "cr16")),
        ("icae", ("cr4", "cr8", "cr16")),
        ("sdcc", ("dynamic", "ratio0.25", "ratio0.125", "ratio0.0625")),
    ):
        colors = []
        for comp in compressions:
            checkpoint = (
                f"0.6b-4b-LCLM-{comp[2:]}x" if method == "lclm"
                else f"qwen3-4b-icae-{comp}" if method == "icae"
                else "sdcc"
            )
            c = dict(base, method=method, checkpoint=checkpoint, compression=comp)
            colors.append(_hls(dashboard._series_color(c)))
        hues, lightness, _ = zip(*colors, strict=True)
        assert max(hues) - min(hues) < 0.005
        assert all(a < b for a, b in pairwise(lightness))


def test_legend_run_titles_disambiguate_same_factor():
    entries = [
        {"run": comp, "label": comp, "condition": {
            "method": "lclm", "compression": comp, "source": "s",
        }}
        for comp in ("cr4", "cr8_w512", "cr8_w0")
    ]
    assert dashboard._legend_run_titles(entries) == {
        "cr4": "LCLM 4×", "cr8_w512": "LCLM cr8_w512", "cr8_w0": "LCLM cr8_w0",
    }
    runs = [
        {"run": name, "condition": {**entries[0]["condition"], "pool": name}}
        for name in ("tiny", "common-a")
    ]
    assert dashboard._legend_run_titles(runs) == {
        "tiny": "LCLM 4× · tiny", "common-a": "LCLM 4× · common-a",
    }


def test_dashboard_run_order():
    runs = [
        ("longmemeval/independent/sdcc/s1/dynamic_s", "sdcc", "dynamic"),
        ("longmemeval/independent/sdcc/s1/ratio0.0625_s", "sdcc", "ratio0.0625"),
        ("longmemeval/independent/sdcc/s1/ratio0.25_s", "sdcc", "ratio0.25"),
        ("longmemeval/independent/sdcc/s1/ratio0.125_s", "sdcc", "ratio0.125"),
        ("longmemeval/independent/icae/i1/cr4_s", "icae", "cr4"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-8x/full_context_s", "lclm", "full_context"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-16x/cr16_s", "lclm", "cr16"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-4x/cr4_s", "lclm", "cr4"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-8x/cr8_s", "lclm", "cr8"),
        ("longmemeval/independent/latentpress/lp1/cr8_s", "latentpress", "cr8"),
        ("longmemeval/independent/full_context/q3/full_context_s__pool-i1", "full_context", "full_context"),
    ]
    data = {"conditions": {}, "geometry": {}}
    for run_dir, method, comp in runs:
        data["geometry"][run_dir] = {
            "vocab_baseline": {"mean_norm": 1.0}, "conditions": {"s_dall_full": {"answerable": {}}},
        }
        data["conditions"][f"{run_dir}/s_dall_full"] = {
            "condition": {"method": method, "compression": comp, "source": "s",
                          "distractors": "all", "variant": "full"},
            "cohorts": {"answerable": {"samples": 1, "layers": []}},
        }
    entries = dashboard._entries(data, "answerable")
    assert [(e["condition"]["method"], e["condition"]["compression"]) for e in entries] == [
        ("full_context", "full_context"),
        ("lclm", "cr4"), ("lclm", "cr8"), ("lclm", "cr16"), ("lclm", "full_context"),
        ("icae", "cr4"),
        ("sdcc", "ratio0.25"), ("sdcc", "ratio0.125"), ("sdcc", "ratio0.0625"), ("sdcc", "dynamic"),
        ("latentpress", "cr8"),
    ]


def test_dashboard_loads_summary_and_detects_unfinished_or_stale_runs(artifacts, tmp_path):
    root, _ = artifacts
    assert dashboard.parse_args([]).input_root == dashboard.EXPERIMENT_ARTIFACT_ROOT
    data = dashboard.load_dashboard_data(root)
    assert data["summary_exists"] and not data["stale_runs"] and not data["incomplete_runs"]
    standalone = tmp_path / "summary.json"
    standalone.write_bytes((root / "report/summary.json").read_bytes())
    assert dashboard.load_dashboard_data(standalone) == {**data, "summary_path": str(standalone)}

    pending = tmp_path / "pending"
    pending.mkdir()
    (pending / "plan.json").write_text("{}")
    missing = dashboard.load_dashboard_data(tmp_path)
    assert not missing["summary_exists"] and missing["incomplete_runs"] == ["pending"]
    (tmp_path / "report").mkdir()
    standalone.rename(tmp_path / "report/summary.json")
    stale = dashboard.load_dashboard_data(tmp_path)
    assert stale["stale_runs"] == sorted(data["geometry"]) and stale["incomplete_runs"] == ["pending"]


def test_cohort_view_data(artifacts):
    root, _ = artifacts
    data = dashboard.load_dashboard_data(root / "report/summary.json")
    settings, group = dashboard._cohort_view_data(data, "answerable", reversed(data["geometry"]))
    baseline, compressed = settings
    assert [s["short_label"] for s in settings.values()] == ["Full-context", "ICAE 4×"]
    assert group["samples"] == {baseline: 2, compressed: 2}
    orig = data["conditions"][f"{compressed}/s_dall_full"]["cohorts"]["answerable"]
    text = data["conditions"][f"{compressed}/s_dall_text"]["cohorts"]["answerable"]
    assert group["exp7p_layers"][compressed] == orig["layers"]
    assert group["exp7p_layers_text"] == {compressed: text["layers"]}
    assert group["exp7p_l0_scores"][compressed] == {
        "di_eff": orig["l0_di_eff"], "di_eff_bias_only": orig["l0_di_eff_bias_only"],
    }
    assert group["exp7p_l0_head_mass"][compressed] == orig["l0_head_mass"]
    assert group["exp7p_l0_text_di_eff"] == {compressed: text["l0_di_eff"]}
    geometry = data["geometry"][compressed]
    full = geometry["conditions"]["s_dall_full"]["answerable"]
    control = geometry["conditions"]["s_dall_text"]["answerable"]
    entry = group["l0_entry"][compressed]
    assert entry["vocab_mean_norm"] == geometry["vocab_baseline"]["mean_norm"]
    for r in REGIONS:
        assert entry["regions"][r] == {field: full["l0_hidden"]["raw"][r][field]
                                       for field in ("tokens", "mean_norm", "norm_ratio_vs_vocab",
                                                     "subspace_cos_vs_vocab")}
    assert group["exp7p_phase_l0"] == {compressed: {
        "phase_kind": "icae_segment", "phase_period": 128, "layers_attn_share": full["phase_attn_share"],
    }}
    vector = group["vector_decomp"][compressed]
    assert vector["has_text"] and vector["l0_hidden"] == full["l0_hidden"]
    for layer, ref in zip(vector["layers"], control["layers"], strict=True):
        assert layer["h_norm_text"] == ref["h_norm"]
        for proj in ("k", "v"):
            assert layer[f"{proj}_text"] == {
                r: {f: ref[proj][r][f] for f in ("p_global", "erank_centered")} for r in REGIONS
            }
    unpaired = group["vector_decomp"][baseline]
    assert not unpaired["has_text"]
    assert all(layer["h_norm_text"] is None and "k_text" not in layer and "v_text" not in layer
               for layer in unpaired["layers"])
    assert all("h_norm_text" not in layer for layer in full["layers"])
    text["l0_di_eff"] = None
    orig["l0_head_mass"] = None
    _, single = dashboard._cohort_view_data(data, "answerable", [compressed])
    assert not single["exp7p_l0_text_di_eff"]
    assert not single["exp7p_l0_head_mass"]
    assert list(single["vector_decomp"]) == [compressed]
    assert single["vector_decomp"][compressed]["has_text"]


def _specs(app):
    assert not app.exception
    assert any(e.type == "flex_container" and e.proto.flex_container.border for e in app.main)
    specs = [json.loads(chart.proto.spec) for chart in app.main.get("vega_lite_chart")]
    assert specs
    for spec in specs:
        assert spec["description"] and spec["config"]["view"]["stroke"] is None
        assert spec.get("background", "transparent") == "transparent"
        assert " vs " not in spec["description"] and "）（" not in spec["description"]
    return specs


def _assert_series(encoding, paired):
    scale = encoding["color"]["scale"]
    if paired:
        assert scale["domain"] == [
            "Full-context · di=orig", "ICAE 4× · di=orig", "ICAE 4× · di=text",
        ]
        colors = scale["range"]
        assert colors[0] != colors[1] == colors[2]
        assert encoding["strokeDash"]["scale"]["range"] == [[], [], [6, 4]]
    else:
        assert scale["domain"] == ["Full-context"]
        assert "strokeDash" not in encoding


def test_full_context_pool_selection_and_labels(tmp_path, monkeypatch):
    ids, entries = _write_benchmark(tmp_path)
    root = tmp_path / "output"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(run, "load_backend", lambda method, *_: TinyBackend(method))
    names = ("tiny", "other", "common-b", "common-a")
    for name in names:
        kind = "common" if name.startswith("common-") else "independent"
        alignment, pools = write_question_pool(tmp_path, name, ids[:2], entries, ids[2:], pool_kind=kind)
        run.main([
            "--method", "full_context", "--model-path", "model", "--pool", name,
            "--alignment", str(alignment), "--pools-dir", str(pools),
            "--benchmark-data", str(tmp_path), "--output-root", str(root),
            "--max-guards", "0" if name == "common-a" else "1",
        ])
    summary = summarize.summarize(root)
    report = (root / "report/report.md").read_text()
    assert "共同题池 `common-a`" in report and "独立题池 `other`" in report
    assert len(summary["geometry"]) == len(names)
    for name in ("common-a", "common-b"):
        key = f"longmemeval/{name}/full_context/model/full_context_s"
        plan = strict_json((root / key / "plan.json").read_text())
        assert (plan["pool"], plan["pool_kind"]) == (name, "common")
        assert plan["question_ids"] == (ids[:2] if name == "common-a" else ids)
        condition = strict_json((root / key / "s_dall_full/condition.json").read_text())
        assert condition == plan["conditions"]["s_dall_full"]
        assert condition == summary["conditions"][f"{key}/s_dall_full"]["condition"]
        assert (condition["pool"], condition["pool_kind"]) == (name, "common")

    app = AppTest.from_string(
        f"from {dashboard.__name__} import main\nmain(['--input-root', {str(root)!r}])",
        default_timeout=15,
    ).run()
    assert not app.exception
    pools, cohorts = app.sidebar.radio
    assert pools.label == "题池" and pools.value == "common-a"
    assert pools.options == ["共同题池 · common-a", "共同题池 · common-b", "独立题池", "全部题池"]
    assert cohorts.options == ["可答题", "全部"]
    assert [box.key for box in app.sidebar.checkbox] == [
        "run:longmemeval/common-a/full_context/model/full_context_s",
    ]
    app.sidebar.radio[0].set_value("independent").run()
    assert not app.exception and app.sidebar.radio[1].options == ["可答题", "不可答题", "全部"]
    app.sidebar.button(key="exp7p-run-toggle:full_context").click().run()
    assert {box.label for box in app.sidebar.checkbox if box.key.startswith("run:")} == {
        "model full_context · s · tiny", "model full_context · s · other",
    }
    app.sidebar.radio[0].set_value("all").run()
    assert {box.label for box in app.sidebar.checkbox if box.key.startswith("run:")} == {
        f"model full_context · s · {name}" for name in names
    }
    charts = json.dumps(_specs(app), ensure_ascii=False)
    assert all(f"Full-context · {name}" in charts for name in names)


@pytest.mark.parametrize("paired", [True, False], ids=["mixed", "full_context"])
def test_dashboard_views(artifacts, paired):
    root, _ = artifacts
    path = root if paired else root / "report/summary.json"
    app = AppTest.from_string(
        f"from {dashboard.__name__} import main\nmain(['--input-root', {str(path)!r}])",
        default_timeout=15,
    ).run()
    assert not app.exception
    assert dashboard.VIEWS == (
        "入口表示 · L0 输入 H", "浅层触发 · Attn 注入与 MLP 写入", "全层演化 · K / V 几何与对齐",
    )
    assert app.sidebar.radio[0].value == "answerable"
    assert app.sidebar.radio[0].options == ["可答题", "不可答题", "全部"]
    assert all(radio.label != "题池" for radio in app.sidebar.radio)
    assert any("独立题池" in caption.value for caption in app.sidebar.caption)
    cards = [e for e in app.sidebar if e.type == "flex_container" and e.proto.flex_container.border]
    assert len(cards) == 5
    assert len(app.sidebar.checkbox) == 2
    if not paired:
        app.sidebar.checkbox[1].uncheck().run()
        assert [box.value for box in app.sidebar.checkbox] == [True, False]
    specs = _specs(app)
    assert [h.value for h in app.subheader] == ["词表基准对比", "均值与方差分解"]
    assert any("[词表基准对比](#section-1)" in c.value for c in app.sidebar.caption)
    assert len(specs) == (6 if paired else 4)
    assert any("主夹角" in c.value and "**解读**" in c.value for c in app.caption)
    assert any("协方差矩阵" in c.value and "**解读**" in c.value for c in app.caption)
    app.main.radio(key="vd_l0_space").set_value("normed").run()
    assert any("l0_hidden.normed" in s["description"] for s in _specs(app))

    app.sidebar.button(key="view-option:1").click().run()
    specs = _specs(app)
    assert len(app.subheader) == 5
    assert any(m.value == "**L0 干扰区注意力占比**" for m in app.main.markdown)
    serialized = json.dumps(specs)
    assert all(f'"{key}"' not in serialized for key in DEPRECATED_DI_FIELDS)
    mass = [s for s in specs if "l0_head_mass" in s["description"]]
    assert len(mass) == (3 if paired else 2)
    divider, dots, _, median, labels = mass[0]["layer"][0]["layer"]
    assert divider["encoding"]["x"]["datum"] == 0.5 and divider["mark"]["strokeDash"]
    axis = dots["encoding"]["x"]["axis"]["labelExpr"]
    assert "干扰区总占比" in axis and "干扰区 Top-10 占比" in axis
    assert median["encoding"]["y"]["field"] == labels["encoding"]["text"]["field"] == "p50"
    detail = next(e for e in app.main.expander if e.label == "各设置 32 头注意力占比堆叠明细")
    assert detail.radio[0].options == ["按 Top-10 占比", "按干扰区总占比", "按原始头号（H0–H31）"]
    for chart, stack in zip(detail.get("vega_lite_chart"), mass[1:], strict=True):
        assert stack["encoding"]["y"]["field"] == "y0" and stack["encoding"]["y2"]["field"] == "y1"
        dark, light = stack["layer"]
        assert dark["mark"]["color"] == light["mark"]["color"] == light["mark"]["stroke"]
        assert dark["mark"]["fillOpacity"] > light["mark"]["fillOpacity"]
        dataset = next(d for d in chart.proto.datasets if d.name == stack["data"]["name"])
        rows = open_stream(dataset.data.data).read_all().to_pylist()
        assert {r["原始头号"] for r in rows} == {"H0", "H1", "H2", "H3"}
        top10 = [r["Top-10 占比"] for r in rows[::2]]
        assert top10 == sorted(top10, reverse=True)
        for base, rest in zip(rows[::2], rows[1::2], strict=True):
            assert (base["分段"], rest["分段"]) == ("Top-10 干扰 token", "其余干扰 token")
            assert base["y0"] == 0 and base["y1"] == rest["y0"] == base["Top-10 占比"]
            assert rest["y1"] == base["干扰区总占比"]
    score = next(s for s in specs if "原始有效打分" in s["description"])
    assert ("hconcat" in score["vconcat"][1]) == paired
    heatmaps = [s["encoding"]["color"]["field"] for s in specs if s.get("mark") == {"type": "rect"}]
    assert heatmaps == (["方差贡献占比", "注意力占比"] if paired else [])
    grids = [s["vconcat"][1] for s in specs if "vconcat" in s and "facet" in s["vconcat"][1]]
    assert len(grids) == 4
    for grid in grids:
        _assert_series(grid["spec"]["layer"][-2]["encoding"], paired)
    assert app.slider(key="vo_write_layer_range").value == (0, 7)
    for layer in (0, 1):
        app.slider(key="vo_write_layer_range").set_range(layer, layer)
        app.slider(key="vd_mlp_layer_range").set_range(layer, layer).run()
        specs = _specs(app)
        bias = next(s for s in specs if "di_v_r_bias_raw" in s["description"])
        line = bias["layer"][0]["layer"][-2]["encoding"]
        _assert_series(line, paired)
        if paired:
            marks = bias["layer"][0]["layer"][-1]["encoding"]
            assert marks["shape"]["scale"]["range"] == ["circle", "circle", "triangle-up"]
            legend = bias["layer"][1]["data"]["values"]
            assert [item["序列"] for item in legend] == line["color"]["scale"]["domain"]
        assert line["y"]["scale"] == {"zero": True}
        assert line["x"]["scale"]["domain"] == [layer - 0.5, layer + 0.5]
        drill = next(s for s in specs if "跨题写入能量排序" in s["description"])
        _, overview, detail = drill["vconcat"]
        click = overview["layer"][0]["params"][0]
        assert click["name"] == "selected_layer" and click["value"] == [{"层号": layer}]
        assert "click" in click["select"]["on"]
        assert [s["data"]["name"] for s in detail["hconcat"]] == ["mlp_q_energy_rank", "mlp_t_norm_rank"]
        assert all({"filter": {"param": "selected_layer"}} in s["transform"] for s in detail["hconcat"])

    app.sidebar.button(key="view-option:2").click().run()
    assert len(_specs(app)) == (4 if paired else 2)
    for layer, proj in enumerate(("k", "v")):
        app.radio(key="vd_kv_proj").set_value(proj)
        app.slider(key="vd_kv_layer_range").set_range(layer, layer).run()
        specs = _specs(app)
        for spec in specs[:2]:
            assert f".{proj}.{DI}." in spec["description"]
            line = spec["layer"][0]["layer"][-2]["encoding"]
            _assert_series(line, paired)
            assert line["x"]["scale"]["domain"] == [layer - 0.5, layer + 0.5]
    if paired:
        app.checkbox(key="vd_kv_concat").check().run()
        assert any("r_perp_concat" in s["description"] for s in _specs(app))
        app.sidebar.button(key="sidebar-glossary-toggle").click().run()
        assert not any("干扰表示" in c.value for c in app.sidebar.caption)
        app.sidebar.radio[0].set_value("guard").run()
        assert any("不可答题 · 2 个运行 · 每运行 1 题" in c.value for c in app.sidebar.caption)
        assert len(_specs(app)) == 4
    else:
        app.sidebar.button(key="exp7p-run-invert").click().run()
        assert [box.value for box in app.sidebar.checkbox] == [False, True]
        app.sidebar.button(key="exp7p-run-select-all").click().run()
        assert [box.value for box in app.sidebar.checkbox] == [True, True]
        assert len(_specs(app)) == 4
