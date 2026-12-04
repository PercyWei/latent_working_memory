from contextlib import nullcontext
from copy import deepcopy
import json
from unittest.mock import Mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import DynamicCache, MistralConfig, MistralForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp import run, summarize
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp.probe import (
    _project,
    _region_factors,
    analyze_single_step,
    prefill_with_residual_norms,
)
from latent_working_memory.v3_3.exploration.probe import _region_map, value_bias_ratio
from test_experiment import TinyBackend, write_fixture
from test_probe import REGION_SPANS


TOL = 1e-5


def make_decoder(kind, layers=2, window=None):
    config_type, model_type = (
        (MistralConfig, MistralForCausalLM) if kind == "mistral"
        else (Qwen3Config, Qwen3ForCausalLM)
    )
    config = config_type(
        hidden_size=24, intermediate_size=48, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=32,
        sliding_window=window, attn_implementation="eager", attention_bias=kind == "qwen3",
    )
    torch.manual_seed(729)
    model = model_type(config).eval()
    if kind == "qwen3":
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.o_proj.bias.copy_(torch.linspace(-0.1, 0.1, config.hidden_size))
    return model


def assert_close(actual, expected):
    torch.testing.assert_close(torch.as_tensor(actual), torch.as_tensor(expected), atol=TOL, rtol=0)


def check_layer_geometry(layer, attn, scores, values, weights, native_pre, native_post, labels):
    lse_all = scores.logsumexp(dim=-1)
    assert_close(layer["lse_all"], lse_all.mean())
    assert_close(layer["total_pre_o_norm"], native_pre.norm(dim=-1).mean())
    assert_close(layer["total_post_o_norm"], native_post.norm())
    all_pre, all_post = [], []
    for label, region in enumerate(REGIONS):
        row = layer["regions"][region]
        selected = labels == label
        region_scores = scores[:, selected]
        region_values = values[:, selected]
        groups = attn.num_key_value_groups
        mass, scale, alignment, pre = _region_factors(region_scores, lse_all, region_values, groups)
        post, head_post, _ = _project(attn, pre)
        native_mass = weights[:, selected].sum(dim=-1)
        native_values = region_values.repeat_interleave(groups, dim=0)
        native_region_pre = torch.einsum("ht,htd->hd", weights[:, selected], native_values)
        region_lse = region_scores.logsumexp(dim=-1)
        assert_close(mass, native_mass)
        assert_close((region_lse - lse_all).exp(), mass)
        assert_close(pre, native_region_pre)
        assert_close(pre.norm(dim=-1), mass * scale * alignment)
        assert_close(post, head_post.sum(dim=0))
        assert_close(row["post_o_norm"], post.norm())
        assert_close(post.norm(), row["b"] * row["g"] * row["c"])
        assert_close(row["mass"], native_mass.mean())
        assert_close(row["s_attn"], scale.mean())
        assert_close(row["r_attn"], alignment.mean())
        pre_norm, head_post_norm = pre.norm(dim=-1), head_post.norm(dim=-1)
        b, total_heads = pre_norm.sum().item(), head_post_norm.sum().item()
        assert_close(row["pre_o_norm"], pre_norm.mean())
        assert_close(row["b"], b)
        assert_close(row["g"], total_heads / b if b else 0.0)
        assert_close(row["c"], post.norm().item() / total_heads if total_heads else 0.0)
        assert_close(row["top1_head_share"], head_post_norm.max().item() / total_heads
                     if total_heads else 0.0)
        assert_close(row["top4_head_share"], float(total_heads > 0))
        if torch.isfinite(region_scores).any():
            assert_close(row["lse"], region_lse.mean())
            assert_close(row["eff_per_token_logit"], (region_lse - selected.sum().float().log()).mean())
            assert_close(row["mean_logit"], region_scores[region_scores.isfinite()].mean())
            assert_close(row["max_logit"], region_scores.amax(dim=-1).mean())
        else:
            logit_fields = ("lse", "eff_per_token_logit", "mean_logit", "max_logit")
            assert all(row[key] is None for key in logit_fields)
        assert_close(row["unweighted_v_norm"], region_values.norm(dim=-1).mean())
        assert_close(row["unweighted_r_bias"], value_bias_ratio(region_values))
        if region == "distractor_soft":
            assert_close(row["head_pre_norm"], pre_norm)
            assert_close(row["head_post_norm"], head_post_norm)
            assert_close(row["head_mass"], mass)
            assert_close(row["head_s_attn"], scale)
            assert_close(row["head_r_attn"], alignment)
        all_pre.append(pre)
        all_post.append(post)

    bias = attn.o_proj(torch.zeros_like(native_pre).flatten())
    assert_close(torch.stack(all_pre).sum(dim=0), native_pre)
    assert_close(torch.stack(all_post).sum(dim=0), native_post - bias)


@pytest.mark.parametrize("kind,adapter,window", [
    ("mistral", "plain", None),
    ("mistral", "plain", 6),
    ("qwen3", "active", None),
    ("qwen3", "disabled", None),
])
@torch.inference_mode()
def test_geometry_and_chunked_residuals_match_native_decoder(kind, adapter, window):
    lm = make_decoder(kind, window=window)
    decoder = lm
    if adapter != "plain":
        decoder = get_peft_model(lm, LoraConfig(
            r=3, lora_alpha=7, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
            task_type="CAUSAL_LM", init_lora_weights=False,
        )).eval()

    embeds = torch.randn(12, lm.config.hidden_size)
    prefix, suffix = embeds[:9], embeds[9:]
    labels = _region_map(REGION_SPANS, len(prefix), len(suffix))
    captured = []

    def capture(_, inputs, output):
        captured.append((inputs[0][0, -1].view(4, 8), output[0, -1]))

    with decoder.disable_adapter() if adapter == "disabled" else nullcontext():
        hooks = [layer.self_attn.o_proj.register_forward_hook(capture) for layer in lm.model.layers]
        try:
            native = lm(inputs_embeds=embeds[None], past_key_values=DynamicCache(), use_cache=True,
                        output_hidden_states=True, output_attentions=True)
        finally:
            for handle in hooks:
                handle.remove()
        cache, residuals = prefill_with_residual_norms(decoder, prefix, labels[:9], chunk_size=3)
        assert not any(layer._forward_pre_hooks for layer in lm.model.layers)
        result = analyze_single_step(decoder, prefix, suffix, REGION_SPANS,
                                     text_control=adapter == "active", prefix_cache=cache,
                                     prefix_residual_stats=residuals)
        assert result["q_hidden_states"].device.type == "cpu"
        assert result["q_hidden_states"].dtype == torch.float32
        cos, sin = lm.model.rotary_emb(embeds[None], torch.arange(len(embeds))[None])
        for i, row in enumerate(result["layers"]):
            hidden = native.hidden_states[i][0]
            question_hidden = hidden[len(prefix):]
            assert_close(result["q_hidden_states"][i], question_hidden)
            assert_close(row["q_norm"], question_hidden.norm(dim=-1).mean())
            unit = torch.nn.functional.normalize(question_hidden, dim=-1)
            off_diagonal = ~torch.eye(len(suffix), dtype=torch.bool)
            assert_close(row["q_intra_cosine"], (unit @ unit.T)[off_diagonal].mean())
            for label, region in enumerate(REGIONS):
                expected = hidden[labels == label].norm(dim=-1).mean()
                assert_close(row["regions"][region]["residual_norm"], expected)
                if label < 3:
                    assert_close(residuals[i, label], expected)

            layer = lm.model.layers[i]
            attn = layer.self_attn
            query = attn.q_proj(layer.input_layernorm(hidden)).view(1, len(embeds), 4, 8)
            if kind == "qwen3":
                query = attn.q_norm(query)
            query = query.transpose(1, 2)
            query, _ = apply_rotary_pos_emb(query, query, cos, sin)
            keys, values = native.past_key_values[i]
            keys = keys[0].repeat_interleave(attn.num_key_value_groups, dim=0)
            scores = torch.einsum("hd,htd->ht", query[0, :, -1], keys) * attn.scaling
            if window is not None:
                scores[:, :-window] = -torch.inf
            check_layer_geometry(row, attn, scores, values[0], native.attentions[i][0, :, -1],
                                 *captured[i], labels)


@pytest.mark.parametrize("disabled", [False, True])
@torch.inference_mode()
def test_bf16_projection_matches_fp32_lora_in_current_adapter_mode(disabled):
    lm = make_decoder("qwen3", layers=1)
    decoder = get_peft_model(lm, LoraConfig(
        r=3, lora_alpha=7, target_modules=["o_proj"], task_type="CAUSAL_LM", init_lora_weights=False,
    )).eval()
    attn = lm.model.layers[0].self_attn
    attn.o_proj.base_layer.bfloat16()
    parameter_dtypes = [parameter.dtype for parameter in attn.o_proj.parameters()]
    pre = torch.randn(4, 8)
    with decoder.disable_adapter() if disabled else nullcontext():
        reference = deepcopy(attn.o_proj).float()
        expected_bias = reference(torch.zeros_like(pre.flatten()))
        expected = reference(pre.flatten()) - expected_bias
        post, head_post, bias = _project(attn, pre)
        assert_close(post, expected)
        assert_close(head_post.sum(dim=0), expected)
        assert_close(bias.flatten(), expected_bias)
        assert [parameter.dtype for parameter in attn.o_proj.parameters()] == parameter_dtypes


def test_k0_empty_distractor_and_positionwise_query_drift():
    decoder = make_decoder("qwen3")
    embeds = torch.randn(12, decoder.config.hidden_size)
    prefix, suffix = embeds[:9], embeds[9:]
    base_prefix = prefix[[0, 1, 2, 3, 6]]
    base_regions = {
        "sink_or_system": [(0, 2)], "evidence_soft": [(2, 5)],
        "distractor_soft": [], "question_suffix": [(5, 8)],
    }
    baseline = analyze_single_step(decoder, base_prefix, suffix, base_regions)["q_hidden_states"]
    k0 = analyze_single_step(decoder, base_prefix, suffix, base_regions, baseline_q_hidden=baseline)
    for layer in k0["layers"]:
        assert layer["regions"]["distractor_soft"] is None
        for field in ("q_drift_cosine_mean", "q_drift_cosine_last", "q_norm_ratio_vs_k0"):
            assert layer[field] == pytest.approx(1.0, abs=TOL)
    json.dumps(k0["layers"], allow_nan=False)

    current = analyze_single_step(decoder, prefix, suffix, REGION_SPANS)["q_hidden_states"]
    comparison = analyze_single_step(decoder, prefix, suffix, REGION_SPANS, baseline_q_hidden=baseline)
    expected = torch.nn.functional.cosine_similarity(current, baseline, dim=-1)
    assert_close([row["q_drift_cosine_mean"] for row in comparison["layers"]], expected.mean(dim=-1))
    assert_close([row["q_drift_cosine_last"] for row in comparison["layers"]], expected[:, -1])
    assert_close([row["q_norm_ratio_vs_k0"] for row in comparison["layers"]],
                 current.norm(dim=-1).mean(dim=-1) / baseline.norm(dim=-1).mean(dim=-1))
    for invalid in (baseline[:-1], baseline[:, :-1]):
        with pytest.raises(ValueError):
            analyze_single_step(decoder, prefix, suffix, REGION_SPANS, baseline_q_hidden=invalid)


def test_exp2_run_and_summarize_cli(tmp_path, monkeypatch):
    write_fixture(tmp_path)
    manifest = tmp_path / "subset.json"
    subset = json.loads(manifest.read_text())
    subset["answerable"]["tiny-sdcc"].append("q2")
    manifest.write_text(json.dumps(subset))
    backend = TinyBackend()
    backend.decoder = make_decoder("qwen3", layers=9)
    monkeypatch.setattr(run, "load_backend", lambda *_: backend)
    prefill = Mock(wraps=prefill_with_residual_norms)
    monkeypatch.setattr(run, "prefill_with_residual_norms", prefill)
    output = tmp_path / "output"
    run.main([
        "--method", "sdcc", "--model-path", "models/tiny", "--checkpoint", "checkpoints/tiny-sdcc",
        "--ratio", "0.125", "--manifest", str(manifest),
        "--benchmark-data", str(tmp_path), "--output-root", str(output),
        "--levels", "all", "--max-questions", "1",
    ])
    run_dir = output / "longmemeval/sdcc/tiny-sdcc/ratio0.125_s"
    assert (run_dir / "done.json").is_file()
    assert json.loads((run_dir / "plan.json").read_text())["question_ids"] == ["q"]
    assert prefill.call_count == 3  # k=0 基准与实际落盘的 full/text 各一次
    conditions = sorted(run_dir.glob("*/condition.json"))
    assert [path.parent.name for path in conditions] == ["s_kall_full", "s_kall_text"]
    for path in conditions:
        rows = [json.loads(line) for line in path.with_name("records.jsonl").read_text().splitlines()]
        assert [row["question_id"] for row in rows] == ["q"]
        assert all(layer["q_drift_cosine_last"] is not None for layer in rows[0]["layers"])
        json.dumps(rows, allow_nan=False)

    incomplete = run_dir.with_name("dynamic_s") / "s_kall_full"
    incomplete.mkdir(parents=True)
    for filename in ("condition.json", "records.jsonl"):
        (incomplete / filename).write_bytes(conditions[0].with_name(filename).read_bytes())

    summarize.main(["--input-root", str(output)])
    summary = json.loads((output / "report/summary.json").read_text())
    assert sorted(summary["conditions"]) == [str(path.parent.relative_to(output)) for path in conditions]
    assert summary["incomplete_conditions"] == [str(incomplete.relative_to(output))]
    assert len(summary["paired"]) == 1
    layer = next(row for row in summary["paired"][0]["layers"] if row["layer"] == 6)
    factors = layer["regions"]["distractor_soft"]
    assert_close(factors["delta_ln_post_o_norm"], sum(factors[f"delta_ln_{name}"] for name in "bgc"))
    report = (output / "report/report.md").read_text()
    assert all(label in report for label in ("tiny-sdcc", "L4", "L6", "L7", "L8"))
