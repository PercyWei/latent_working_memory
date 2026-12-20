"""用整段原生前向核验四区分解，用小题池贯通双折回填、汇总和看板。"""

import ast
from contextlib import ExitStack
from copy import deepcopy
from itertools import pairwise
import json
from math import log
from pathlib import Path
from statistics import fmean

import pytest
from streamlit.testing.v1 import AppTest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import DynamicCache
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe import probe as exp7
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe import (
    dashboard, probe, run, summarize,
)
from test_exp2_shallow_norm_decomp import _hls, make_decoder
from test_exp3_soft_token_geometry import TinyGeometryBackend, assert_close, strict_json
from test_probe import REGION_SPANS
from test_subset import row, write_question_pool, write_rows


DI = "distractor_soft"
REGIONAL = (
    "mass", "eff", "mean_logit", "jensen_gap", "h_cos_vs_l0", "v_r_bias_raw", "post_o_norm",
    "k_pre_rope_p_global", "k_pre_rope_erank_centered",
)


def _native(lm, x):
    # Transformers 最后一项 hidden_states 已经经过末层 norm，额外取归一化之前的残差。
    mid, last = [], []
    with ExitStack() as hooks:
        for layer in lm.model.layers:
            hooks.enter_context(layer.post_attention_layernorm.register_forward_pre_hook(
                lambda _, args: mid.append(args[0][0])
            ))
        hooks.enter_context(lm.model.norm.register_forward_pre_hook(
            lambda _, args: last.append(args[0][0])
        ))
        out = lm.model(inputs_embeds=x[None], past_key_values=DynamicCache(), use_cache=True,
                       output_hidden_states=True, output_attentions=True)
    inputs = [state[0] for state in out.hidden_states[:-1]] + last
    return out, torch.stack(inputs), torch.stack(mid)


@pytest.mark.parametrize("kind,window", [("qwen3", None), ("mistral", 7)])
@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_four_regions_match_native_and_ques_h_deltas(kind, window):
    lm = make_decoder(kind, layers=3, window=window)
    # 缺省单位增益会让归一化前后的余弦相同。
    lm.model.norm.weight.copy_(torch.linspace(0.2, 1.7, lm.config.hidden_size))
    for block in lm.model.layers:
        block.input_layernorm.weight.copy_(lm.model.norm.weight.flip(0))
    x = torch.randn(12, lm.config.hidden_size)
    d0 = x[[0, 1, 2, 3, 6, 9, 10, 11]]
    d0_regions = {"sink_or_system": [(0, 2)], "evidence_soft": [(2, 5)],
                  DI: [], "question_suffix": [(5, 8)]}
    base = probe.analyze_single_step(lm, d0[:5], d0[5:], d0_regions, {})
    _, ref_in, ref_mid = _native(lm, d0)
    assert_close(base["baseline_in"], ref_in[:, -3:])
    assert_close(base["baseline_mid"], ref_mid[:, -3:])
    for layer in base["layers"]:
        assert all(layer[k] is None for k in (
            "ques_h_cosine_vs_d0", "ques_h_norm_ratio_vs_d0",
            "ques_h_attn_delta_cos_vs_d0", "ques_h_mlp_delta_cos_vs_d0",
            "ques_h_attn_delta_norm_ratio_vs_d0", "ques_h_mlp_delta_norm_ratio_vs_d0",
        ))
        empty = layer["regions"][DI]
        assert empty["tokens"] == empty["post_o_norm"] == 0
        assert empty["v_r_bias_raw"] is empty["cos_to_l0"] is None

    acc = probe.GeometryAccumulator(None, None)
    result = probe.analyze_single_step(
        lm, x[:9], x[9:], REGION_SPANS, {}, accumulator=acc, chunk_size=3,
        baseline_in=base["baseline_in"], baseline_mid=base["baseline_mid"],
    )
    _, vocab = probe.vocab_baseline(lm.get_input_embeddings().weight)
    geometry = acc.summary(vocab)
    native, inputs, mid = _native(lm, x)
    rotary = lm.model.rotary_emb(x, torch.arange(len(x))[None])
    layers = zip(lm.model.layers, result["layers"], strict=True)
    for i, (block, layer) in enumerate(layers):
        metrics = summarize._layer_metrics(layer, set(), len(x) - 1)
        h, attn = inputs[i], block.self_attn
        norm = h[-3:].norm(dim=-1).mean()
        assert_close(metrics["ques_h_norm"], norm)
        assert_close(metrics["ques_h_cosine_vs_d0"],
                     F.cosine_similarity(h[-3:], ref_in[i, -3:]).mean())
        assert_close(metrics["ques_h_norm_ratio_vs_d0"], norm / ref_in[i, -3:].norm(dim=-1).mean())
        for name, delta, ref in (
            ("attn", mid[i] - h, ref_mid[i] - ref_in[i]),
            ("mlp", inputs[i + 1] - mid[i], ref_in[i + 1] - ref_mid[i]),
        ):
            delta, ref = delta[-3:], ref[-3:]
            cosine = F.cosine_similarity(delta, ref, dim=-1).clamp(-1, 1).mean()
            ratio = delta.norm(dim=-1).mean() / ref.norm(dim=-1).mean()
            assert_close(metrics[f"ques_h_{name}_delta_cos_vs_d0"], cosine)
            assert_close(metrics[f"ques_h_{name}_delta_norm_ratio_vs_d0"], ratio)

        y = block.input_layernorm(h)
        q = attn.q_proj(y).view(len(x), -1, attn.head_dim)
        k = attn.k_proj(y).view(len(x), -1, attn.head_dim)
        if kind == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, _ = apply_rotary_pos_emb(q[None], k[None], *rotary, unsqueeze_dim=2)
        keys, values = native.past_key_values[i]
        groups = attn.num_key_value_groups
        keys = keys[0].repeat_interleave(groups, 0)
        scores = torch.einsum("hd,htd->ht", q[0, -1], keys) * attn.scaling
        weights = native.attentions[i][0, :, -1]
        contributions = []
        for region, spans in REGION_SPANS.items():
            prefix = summarize.REGION_PREFIX[region]
            pos = torch.cat([torch.arange(a, b) for a, b in spans])
            l0 = geometry["l0_hidden"][region]
            assert l0["tokens"] == len(pos)
            assert_close(l0["mean_norm"], x[pos].norm(dim=-1).mean())
            assert_close(metrics[f"{prefix}_h_cos_vs_l0"], F.cosine_similarity(h[pos], x[pos]).mean())
            assert_close(metrics[f"{prefix}_mass"], weights[:, pos].sum(-1).mean())
            visible = pos[pos >= len(x) - window] if window else pos
            raw = layer["regions"][region]
            assert (raw["tokens"], raw["eligible_tokens"]) == (len(pos), len(visible))
            if len(visible):
                logits = scores[:, visible]
                lse = logits.logsumexp(-1)
                assert_close(raw["head_mean_logit"], logits.mean(-1))
                assert_close(raw["head_lse"], lse)
                assert_close(metrics[f"{prefix}_eff"], lse.mean() - log(len(pos)))
                assert_close(metrics[f"{prefix}_mean_logit"], logits.mean())
                gap = lse.mean() - log(len(visible)) - logits.mean()
                assert_close(metrics[f"{prefix}_jensen_gap"], gap)
            else:
                assert raw["head_mean_logit"] is raw["head_lse"] is None
                for key in ("eff", "mean_logit", "jensen_gap"):
                    assert metrics[f"{prefix}_{key}"] is None
                assert metrics[f"{prefix}_post_o_norm"] == 0.0

            z = k[pos].double().transpose(0, 1)
            energy = len(pos) * z.mean(1).square().sum() / z.square().sum()
            spectrum = torch.linalg.svdvals(z - z.mean(1, keepdim=True)).square()
            rank = torch.special.entr(spectrum / spectrum.sum(1, keepdim=True)).sum(1).exp().mean()
            assert_close(geometry["k_pre_rope_p_global"][str(i)][region], energy)
            assert_close(geometry["k_pre_rope_erank_centered"][str(i)][region], rank)
            v = values[0, :, pos]
            bias = v.mean(1).norm(dim=-1) / v.norm(dim=-1).mean(1)
            assert_close(metrics[f"{prefix}_v_r_bias_raw"], bias.mean())
            pre = torch.einsum("ht,htd->hd", weights[:, pos], v.repeat_interleave(groups, 0))
            post = F.linear(pre.flatten(), attn.o_proj.weight)
            contributions.append(post)
            assert_close(metrics[f"{prefix}_post_o_norm"], post.norm())
        assert_close(metrics["post_o_norm_all"], torch.stack(contributions).sum(0).norm())

    assert geometry["final_hidden_pairs"] == 0 and geometry["final_last_ln_h_pair_cos"] is None
    assert geometry["final_last_ln_h_erank_centered"] is None
    for key in ("ques_last_ln_h_pair_cos", "ques_last_ln_h_erank_centered"):
        assert geometry[key] == {str(i): None for i in range(len(lm.model.layers))}
    other = torch.randn_like(x)
    shard = probe.GeometryAccumulator(None, None)
    probe.analyze_single_step(lm, other[:9], other[9:], REGION_SPANS, {}, accumulator=shard)
    acc.merge_state_(shard.state_dict())
    other_native, other_inputs, _ = _native(lm, other)
    second = other_native.last_hidden_state[0, -1]
    geometry = acc.summary(vocab)
    for i, block in enumerate(lm.model.layers):
        a = block.input_layernorm(inputs[i, -1])
        b = block.input_layernorm(other_inputs[i, -1])
        assert_close(geometry["ques_last_ln_h_pair_cos"][str(i)], F.cosine_similarity(a, b, dim=0))
        assert_close(geometry["ques_last_ln_h_erank_centered"][str(i)], 1.0)
    assert geometry["final_hidden_pairs"] == 1 and geometry["zero_final_hidden_states"] == 0
    assert_close(geometry["final_last_ln_h_pair_cos"],
                 F.cosine_similarity(native.last_hidden_state[0, -1], second, dim=0))
    assert_close(geometry["final_last_ln_h_erank_centered"], 1.0)
    acc.update_ques_h_last_hidden(torch.zeros_like(inputs[:-1, -1]))
    acc.update_final_hidden(torch.zeros_like(second))
    extra = acc.summary(vocab)
    assert extra["zero_final_hidden_states"] == extra["final_hidden_pairs"] == 1
    for key in (
        "ques_last_ln_h_pair_cos", "ques_last_ln_h_erank_centered",
        "final_last_ln_h_pair_cos", "final_last_ln_h_erank_centered",
    ):
        assert extra[key] == geometry[key]


@pytest.mark.parametrize("kind,window", [("qwen3", None), ("mistral", 7)])
@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_backfill_and_key_energy_match_exp7(kind, window):
    lm = make_decoder(kind, layers=3, window=window)
    keys = torch.randn(2, 11, 8)
    ref, energy, shard = exp7._KeyEnergy(), probe._KeyEnergy(), probe._KeyEnergy()
    ref.update(keys)
    for block in keys[:, :9].split(3, dim=1):
        energy.update(block)
    shard.update(keys[:, 9:])
    energy.merge_state_(shard.state_dict())
    torch.testing.assert_close(energy.state_dict(), ref.state_dict())
    assert_close(energy.p_global(), ref.p_global())
    assert_close(energy.erank_centered(device="cpu"), ref.erank_centered())

    # Mistral 中间层的滑窗只覆盖问题，另外两层共用分块回填。
    if window:
        lm.model.layers[1].self_attn.sliding_window = 3
    regions = {**REGION_SPANS, DI: [(4, 6), (7, 18)], "question_suffix": [(18, 21)]}
    train, x = torch.randn(2, 21, lm.config.hidden_size)
    fit = probe.OOSAccumulator()
    exp7.analyze_single_step(lm, train[:18], train[18:], regions, {}, oos_accumulator=fit,
                             chunk_size=3)
    result = probe.analyze_single_step(lm, x[:18], x[18:], regions, {},
                                       oos_accumulator=probe.OOSAccumulator(), chunk_size=3)
    cache, means = result["oos_cache"], fit.means()
    assert [s.q_last is None for s in cache] == [False, window is not None, False]
    record = {"regions": regions, "layers": result["layers"]}
    expected = deepcopy(record)
    exp7.backfill_oos(lm, expected, cache, means, chunk_size=3)
    probe.backfill_oos(lm, record, cache, means, chunk_size=3)
    torch.testing.assert_close(record, expected, rtol=0, atol=1e-5)


@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_zero_phase_omitted_and_chunked_advance_matches_eager():
    acc = probe.GeometryAccumulator("icae_segment", 2)
    probs = torch.full((2, 2), 0.5, dtype=torch.float64)
    acc.update_phase(0, torch.arange(2), probs, torch.zeros(2))
    assert acc.summary(None)["distractor_phase_lift"]["layers"] == {}

    lm = make_decoder("mistral", window=7)
    x = torch.randn(9 + 67, lm.config.hidden_size)
    regions = {**REGION_SPANS, "question_suffix": [(9, len(x))]}
    _, inputs, mids = _native(lm, x)

    class NoFullKV(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.cat.default:
                assert out.shape[-3:] != (lm.config.num_key_value_heads, len(x), lm.config.head_dim)
            return out

    with NoFullKV():
        result = probe.analyze_single_step(lm, x[:9], x[9:], regions, {}, chunk_size=3)
    assert_close(result["baseline_in"], inputs[:, 9:])
    assert_close(result["baseline_mid"], mids[:, 9:])


def test_degenerate_l0_has_no_subspace_cos():
    _, vocab = probe.vocab_baseline(torch.eye(5))
    acc = probe.L0HiddenAccumulator(5, "cpu")
    for _ in range(2):
        acc.update(torch.ones(1, 5))
        assert acc.summary(vocab)["subspace_cos_vs_vocab"] is None
    acc.update(torch.eye(5))
    assert_close(acc.summary(vocab)["subspace_cos_vs_vocab"], 1.0)


def test_last_hidden_centered_erank():
    vectors = torch.eye(4)[:3]
    identical = probe._LastHiddenAccumulator()
    identical.update(vectors[0])
    identical.update(vectors[0])
    assert identical.erank_centered() is None
    assert identical.cosine() == 1.0

    orthogonal = probe._LastHiddenAccumulator()
    for vector in vectors:
        orthogonal.update(vector)
    assert_close(orthogonal.erank_centered(), 2.0)


class TinyBackend(TinyGeometryBackend):
    def encode(self, texts, order, core, cache, ratio):
        history = super().encode(texts, order, core, cache, ratio)
        counts = history.metadata["session_encoder_tokens"]
        history.metadata["encoder_tokens"] = sum(counts.values())
        return history


@pytest.fixture(scope="module")
@torch.inference_mode()
def artifacts(tmp_path_factory):
    path = tmp_path_factory.mktemp("exp7p")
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
    alignment, pools = write_question_pool(path, "tiny", ids[:2], entries, ids[2:])
    root = path / "output"
    backend = TinyBackend("icae")
    projection = backend.decoder.model.layers[0].self_attn.v_proj
    prefills = []

    def capture(_, args, output):
        if output.ndim == 3:
            prefills.append(output[0].view(output.size(1), 2, 8).double())

    with pytest.MonkeyPatch.context() as patch, projection.register_forward_hook(capture):
        patch.setenv("CUDA_VISIBLE_DEVICES", "0")
        patch.setattr(run, "load_backend", lambda *_: backend)
        run.main(["--method", "icae", "--model-path", "model", "--checkpoint", "tiny",
                  "--alignment", str(alignment), "--pools-dir", str(pools),
                  "--benchmark-data", str(path), "--output-root", str(root)])
    # 按题依次预填 D=0、full、text。对 a 的 full 用另一折 b 拟合，跳过共有会话。
    assert len(prefills) == 9
    raw = prefills[1][5:]
    axis = F.normalize(prefills[4][8:].mean(0), dim=-1)
    residual = raw - (raw * axis).sum(-1, keepdim=True) * axis
    expected = residual.mean(0).norm(dim=-1) / raw.norm(dim=-1).mean(0)
    first = next(root.rglob("s_dall_full/records.jsonl")).read_text().splitlines()[0]
    assert_close(strict_json(first)["layers"][0]["regions"][DI]["v_r_bias_debias_mean"],
                 expected.mean())
    summarize.summarize(root)
    return root


def test_oos_and_paired_summary(artifacts):
    directory = next(artifacts.rglob("done.json")).parent
    plan = strict_json((directory / "plan.json").read_text())
    assert plan["folds"] == [["a", "a_abs"], ["b"]]
    assert strict_json((directory / "done.json").read_text())["records"] == 9
    summary = strict_json((artifacts / "report/summary.json").read_text())
    assert "同题配对" in (artifacts / "report/report.md").read_text()
    records = {}
    for key, item in summary["conditions"].items():
        path = artifacts / key
        assert strict_json((path / "condition.json").read_text()) == item["condition"]
        rows = list(map(strict_json, (path / "records.jsonl").read_text().splitlines()))
        records[key] = {r["question_id"]: r for r in rows}
        stats = item["cohorts"]["all"]
        assert stats["final_hidden_pairs"] == 3 and stats["final_last_ln_h_pair_cos"] is not None
        assert stats["final_last_ln_h_erank_centered"] is not None
        assert item["cohorts"]["guard"]["final_last_ln_h_pair_cos"] is None
        assert item["cohorts"]["guard"]["final_last_ln_h_erank_centered"] is None
        for layer in stats["layers"]:
            assert all(f"{summarize.REGION_PREFIX[r]}_{k}" in layer
                       for k in REGIONAL for r in REGIONS)
        if item["condition"]["distractors"] == "all":
            assert all(r["oos_excluded_sessions"] == [1] for r in rows)
            fields = ("v_r_bias_debias_mean", "head_lse_bias_only",
                      "head_mean_logit_bias_only", "top10_bias_logit")
            assert all(layer["regions"][DI][k] is not None
                       for r in rows for layer in r["layers"] for k in fields)
            assert stats["max_ques_h_norm_ratio"] is not None
            assert all(stats["layers"][0][name] is not None for name in summarize.CONCENTRATION)
        else:
            assert stats["max_ques_h_norm_ratio"] is None

    serialized = json.dumps([records, summary], allow_nan=False)
    for key in (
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
    flat = json.dumps([summary["conditions"], summary["paired"]], allow_nan=False)
    for key in (
        "core_minus_di_eff", "mean_logit_bias_only", "v_r_bias_debias_mean",
        "k_pre_rope_mean_cos_vs_text", "c10", "r_eff", "top10_head_jaccard", "top10_bias_lift",
        "top10_residual_lift", "top10_session_boundary_rate", "top10_mean_rel_distance",
        *(f"{summarize.REGION_PREFIX[r]}_cos_to_l0" for r in REGIONS),
        *(f"cos_to_l0_{r}" for r in REGIONS),
        *(f"{k}_{r}" for k in REGIONAL for r in REGIONS),
    ):
        assert f'"{key}":' not in flat
    assert {p["contrast"] for p in summary["paired"]} == {"full_minus_text", "dall_minus_d0"}
    for pair in summary["paired"]:
        target, ref = records[pair["target"]], records[pair["baseline"]]
        for i, layer in enumerate(pair["cohorts"]["all"]["layers"]):
            for k in ("ques_h_norm", "post_o_norm_all"):
                delta = fmean(target[q]["layers"][i][k] - ref[q]["layers"][i][k] for q in target)
                assert layer[k] == pytest.approx(delta)


def test_dashboard_has_no_magic_expressions():
    tree = ast.parse(Path(dashboard.__file__).read_text())
    docs = {n.body[0] for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and ast.get_docstring(n) is not None}
    assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Expr) and n not in docs
                and not isinstance(n.value, (ast.Call, ast.Yield, ast.YieldFrom))]


def test_dashboard_colors_and_labels():
    base = {"source": "s", "distractors": "all", "variant": "full"}
    full = dict(base, method="full_context", checkpoint="Qwen3-4B-Instruct-2507",
                compression="full_context")
    assert dashboard._series_color(full) == "#86ab21"
    sdcc = dict(base, method="sdcc", checkpoint="sdcc", compression="ratio0.25")
    assert "(4×)" in dashboard._run_labels([{"run": "run", "condition": sdcc}])["run"]
    for method, compressions in (
        ("lclm", ("cr4", "cr8", "cr16")),
        ("sdcc", ("dynamic", "ratio0.25", "ratio0.125", "ratio0.0625")),
    ):
        colors = []
        for comp in compressions:
            checkpoint = f"0.6b-4b-LCLM-{comp[2:]}x" if method == "lclm" else "sdcc"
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


def test_chart_legend_uses_only_active_conditions(monkeypatch):
    specs = []
    monkeypatch.setattr("streamlit.vega_lite_chart", lambda spec, width: specs.append(spec))
    fields = ("ques_h_attn_delta_norm_ratio_vs_d0", "ques_h_mlp_delta_norm_ratio_vs_d0")
    entries = []
    for method, comp in (("full_context", "full_context"), ("sdcc", "ratio0.25")):
        for d, variant in ((0, "full"), ("all", "full"), ("all", "text")):
            c = dict(method=method, compression=comp, model="Qwen3", checkpoint="Qwen3-4B-Instruct-2507",
                     source="s", distractors=d, variant=variant)
            run_label = dashboard._run_labels([{"run": method, "condition": c}])[method]
            entries.append({
                "run": method, "condition": c, "option": (d, variant), "run_label": run_label,
                "label": f"{run_label} · D={d} · {variant}",
                "layers": [{"layer": 0, "ques_h_norm": 1, **dict.fromkeys(fields, 1 if d else None)}],
            })

    def legend(selected, *metrics):
        labels = ("Attn", "MLP") if len(metrics) > 1 else None
        dashboard._chart(selected, *metrics, legend_labels=labels)
        group = specs.pop()["layer"][1]
        headers = [row["_legend_tiers"][-1] for layer in group["layer"]
                   if layer["mark"].get("fontWeight") == "bold" for row in layer["data"]["values"]]
        items = [row["_legend_tiers"][-1] for row in group["data"]["values"]]
        if not headers:
            assert len({item["y0"] for item in items}) == 1
        return ["".join(h["lines"]) for h in headers], ["".join(i["lines"]) for i in items]

    titles = ["Full-context", "SDCC 4×"]
    assert legend(entries, *fields) == (
        titles, ["full · Attn", "full · MLP", "text · Attn", "text · MLP"] * 2,
    )
    assert legend(entries, "ques_h_norm") == (titles, ["D=0", "D=all · full", "D=all · text"] * 2)
    # 第二个运行只有 D=0 入选，两个增量均无数据。
    assert legend(entries[:4], *fields) == (["full", "text"], ["Attn", "MLP"] * 2)
    assert legend(entries[::3], "ques_h_norm") == ([], titles)
    paired = [
        dict(run=e["run"], label=e["run_label"], condition=e["condition"], layers=e["layers"])
        for e in entries[1::3]
    ]
    for factor in (2, 4, 8, 16, 32):
        comp = f"cr{factor}"
        condition = dict(paired[0]["condition"], method="lclm", compression=comp)
        paired.append(dict(paired[0], run=comp, label=f"LCLM {comp}", condition=condition))
        titles.append(f"LCLM {factor}×")
    assert legend(paired, "ques_h_norm") == ([], titles)
    assert legend(paired, *fields) == (titles, ["Attn", "MLP"] * 7)


def test_dashboard_run_order():
    runs = [
        ("longmemeval/sdcc/s1/dynamic_s", "sdcc", "dynamic"),
        ("longmemeval/sdcc/s1/ratio0.0625_s", "sdcc", "ratio0.0625"),
        ("longmemeval/sdcc/s1/ratio0.25_s", "sdcc", "ratio0.25"),
        ("longmemeval/sdcc/s1/ratio0.125_s", "sdcc", "ratio0.125"),
        ("longmemeval/icae/i1/cr4_s", "icae", "cr4"),
        ("longmemeval/lclm/0.6b-4b-LCLM-8x/full_context_s", "lclm", "full_context"),
        ("longmemeval/lclm/0.6b-4b-LCLM-16x/cr16_s", "lclm", "cr16"),
        ("longmemeval/lclm/0.6b-4b-LCLM-4x/cr4_s", "lclm", "cr4"),
        ("longmemeval/lclm/0.6b-4b-LCLM-8x/cr8_s", "lclm", "cr8"),
        ("longmemeval/latentpress/lp1/cr8_s", "latentpress", "cr8"),
        ("longmemeval/full_context/q3/full_context_s", "full_context", "full_context"),
    ]
    data = {"conditions": {}, "geometry": {}}
    for run_dir, method, comp in runs:
        data["geometry"][run_dir] = {"vocab_baseline": {"mean_norm": 1.0}, "conditions": {"s_dall_full": {"answerable": {}}}}
        data["conditions"][f"{run_dir}/s_dall_full"] = {
            "condition": {"method": method, "compression": comp, "source": "s", "distractors": "all", "variant": "full"},
            "cohorts": {"answerable": {"samples": 1, "max_ques_h_norm_ratio": None, "layers": [], "slices": {}}},
        }
    entries = dashboard._entries(data, "answerable")
    assert [(e["condition"]["method"], e["condition"]["compression"]) for e in entries] == [
        ("full_context", "full_context"),
        ("lclm", "cr4"), ("lclm", "cr8"), ("lclm", "cr16"), ("lclm", "full_context"),
        ("icae", "cr4"),
        ("sdcc", "ratio0.25"), ("sdcc", "ratio0.125"), ("sdcc", "ratio0.0625"), ("sdcc", "dynamic"),
        ("latentpress", "cr8"),
    ]


def test_dashboard_views(artifacts):
    app = AppTest.from_string(
        f"from {dashboard.__name__} import main\nmain(['--input-root', {str(artifacts)!r}])"
    ).run()
    assert not app.exception and len(dashboard.VIEWS) == 5
    cards = [e for e in app.sidebar if e.type == "flex_container" and e.proto.flex_container.border]
    assert len(cards) == 6
    for view in dashboard.VIEWS:
        app.sidebar.radio[0].set_value(view).run()
        assert not app.exception
        assert app.expander[0].label == "实验摘要"
        if view == dashboard.VIEWS[0]:
            captions = [c.value for c in app.caption]
            assert any("**定义**　中心化前 16" in text and "**解读**" in text for text in captions)
            assert any("**定义**　中心化协方差谱熵" in text and "**解读**" in text for text in captions)
        assert any(e.type == "flex_container" and e.proto.flex_container.border for e in app.main)
        specs = [json.loads(e.proto.spec) for e in app.main if e.type == "vega_lite_chart"]
        assert specs
        for spec in specs:
            assert spec["description"] and spec["config"]["view"]["stroke"] is None
            assert " vs " not in spec["description"]
            assert "）（" not in spec["description"]
            if "di_r_eff" in spec["description"] or "di_v_r_bias_raw" in spec["description"]:
                scale = spec["layer"][0]["layer"][-2]["encoding"]["y"]["scale"]
                assert scale == {"zero": True}
            if "Attn / MLP" in spec["description"]:
                plot_layers = spec["layer"][0]["layer"]
                line_enc = plot_layers[-2]["encoding"]
                point_enc = plot_layers[-1]["encoding"]
                color_range = line_enc["color"]["scale"]["range"]
                dash_range = [tuple(item) for item in line_enc["strokeDash"]["scale"]["range"]]
                shape_range = point_enc["shape"]["scale"]["range"]
                assert len(color_range) == 4 and len(set(color_range)) == 2
                assert len(dash_range) == 4 and len(set(dash_range)) == 4
                assert shape_range == ["circle", "square", "circle", "square"]
