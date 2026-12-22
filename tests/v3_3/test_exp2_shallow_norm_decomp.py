from colorsys import rgb_to_hls
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

from peft import LoraConfig, get_peft_model
from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest
import torch
from transformers import DynamicCache, MistralConfig, MistralForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp import (
    EXPERIMENT_ARTIFACT_ROOT,
    dashboard,
    run,
    summarize,
)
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
            kv_v_norm = region_values.norm(dim=-1).mean(dim=1)
            kv_r_bias = torch.stack([value_bias_ratio(head[None]) for head in region_values])
            for metric, expected in (("unweighted_v_norm", kv_v_norm),
                                     ("unweighted_r_bias", kv_r_bias)):
                per_head = row[f"kv_head_{metric}"]
                assert len(per_head) == region_values.size(0)
                assert_close(per_head, expected)
                assert_close(torch.tensor(per_head).mean(), row[metric])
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


def test_d0_empty_distractor_and_positionwise_query_drift():
    decoder = make_decoder("qwen3")
    embeds = torch.randn(12, decoder.config.hidden_size)
    prefix, suffix = embeds[:9], embeds[9:]
    base_prefix = prefix[[0, 1, 2, 3, 6]]
    base_regions = {
        "sink_or_system": [(0, 2)], "evidence_soft": [(2, 5)],
        "distractor_soft": [], "question_suffix": [(5, 8)],
    }
    baseline = analyze_single_step(decoder, base_prefix, suffix, base_regions)["q_hidden_states"]
    d0 = analyze_single_step(decoder, base_prefix, suffix, base_regions, baseline_q_hidden=baseline)
    for layer in d0["layers"]:
        assert layer["regions"]["distractor_soft"] is None
        for field in ("q_drift_cosine_mean", "q_drift_cosine_last", "q_norm_ratio_vs_d0"):
            assert layer[field] == pytest.approx(1.0, abs=TOL)
    json.dumps(d0["layers"], allow_nan=False)

    current = analyze_single_step(decoder, prefix, suffix, REGION_SPANS)["q_hidden_states"]
    comparison = analyze_single_step(decoder, prefix, suffix, REGION_SPANS, baseline_q_hidden=baseline)
    expected = torch.nn.functional.cosine_similarity(current, baseline, dim=-1)
    assert_close([row["q_drift_cosine_mean"] for row in comparison["layers"]], expected.mean(dim=-1))
    assert_close([row["q_drift_cosine_last"] for row in comparison["layers"]], expected[:, -1])
    assert_close([row["q_norm_ratio_vs_d0"] for row in comparison["layers"]],
                 current.norm(dim=-1).mean(dim=-1) / baseline.norm(dim=-1).mean(dim=-1))
    for invalid in (baseline[:-1], baseline[:, :-1]):
        with pytest.raises(ValueError):
            analyze_single_step(decoder, prefix, suffix, REGION_SPANS, baseline_q_hidden=invalid)


def test_exp2_run_and_summarize_cli(tmp_path, monkeypatch):
    alignment, pools_dir = write_fixture(tmp_path, sdcc_ids=["q", "q2"])
    backend = TinyBackend()
    backend.decoder = make_decoder("qwen3", layers=9)
    monkeypatch.setattr(run, "load_backend", lambda *_: backend)
    prefill = Mock(wraps=prefill_with_residual_norms)
    monkeypatch.setattr(run, "prefill_with_residual_norms", prefill)
    output = tmp_path / "output"
    run.main([
        "--method", "sdcc", "--model-path", "models/tiny", "--checkpoint", "checkpoints/tiny-sdcc",
        "--ratio", "0.125", "--alignment", str(alignment), "--pools-dir", str(pools_dir),
        "--benchmark-data", str(tmp_path), "--output-root", str(output),
        "--source", "s", "--levels", "all", "--max-questions", "1",
    ])
    run_dir = output / "longmemeval/independent/sdcc/tiny-sdcc/ratio0.125_s"
    assert (run_dir / "done.json").is_file()
    plan = json.loads((run_dir / "plan.json").read_text())
    assert plan["question_ids"] == ["q"]
    assert (plan["pool"], plan["pool_kind"]) == ("tiny-sdcc", "independent")
    assert plan["source"] == plan["args"]["source"] == "s"
    assert prefill.call_count == 3  # D=0 基准与实际落盘的 full/text 各一次
    conditions = sorted(run_dir.glob("*/condition.json"))
    assert [path.parent.name for path in conditions] == ["s_dall_full", "s_dall_text"]
    for path in conditions:
        condition = json.loads(path.read_text())
        assert condition == plan["conditions"][path.parent.name]
        assert (condition["pool"], condition["pool_kind"]) == (plan["pool"], plan["pool_kind"])
        assert (condition["source"], condition["distractors"]) == ("s", "all")
        rows = [json.loads(line) for line in path.with_name("records.jsonl").read_text().splitlines()]
        assert [row["question_id"] for row in rows] == ["q"]
        assert all(layer["q_drift_cosine_last"] is not None and layer["q_norm_ratio_vs_d0"] is not None
                   for layer in rows[0]["layers"])
        json.dumps(rows, allow_nan=False)

    incomplete = run_dir.with_name("dynamic_s") / "s_dall_full"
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
    assert all(label in report for label in ("tiny-sdcc", "D=all", "L4", "L6", "L7", "L8"))


DASHBOARD_MODELS = {
    "mistral_7b_ft_icae": "Mistral-7B-Instruct-v0.2",
    "qwen3-4b-instruct-2507_finetune-e2_mem128-cr4": "Qwen3-4B-Instruct-2507",
}
DASHBOARD_VIEWS = (
    "总览与跨模型对比",
    "单头分解与投影归因（阶段 1 & 2）",
    "L6 → L7 跳变与 Q 漂移（阶段 3）",
    "四区构成与逐题/逐头诊断",
)


def _dashboard_record(qid, distractors, variant):
    layers = []
    for layer in range(9):
        regions = dict.fromkeys(REGIONS)
        for region in REGIONS:
            if distractors == 0 and region == "distractor_soft":
                continue
            masked = region == "sink_or_system"
            mass = 0 if masked else (0.5 if distractors == 0 else 1 / 3)
            post = 0 if masked else (layer + 1) * (2 if variant == "full" else 1)
            logit = None if masked else float(layer)
            regions[region] = {
                "mass": mass, "lse": logit, "eff_per_token_logit": logit,
                "mean_logit": logit, "max_logit": logit,
                "s_attn": 2.0, "r_attn": 0.5, "unweighted_v_norm": 2.5,
                "unweighted_r_bias": 0.25, "residual_norm": float(layer + 1),
                "pre_o_norm": post, "post_o_norm": post,
                "b": post * 2, "g": float(not masked), "c": 0.0 if masked else 0.5,
                "top1_head_share": 0.0 if masked else 0.75, "top4_head_share": float(not masked),
            }
            if region == "distractor_soft":
                regions[region].update(
                    head_post_norm=[post * 1.5, post * 0.5], head_pre_norm=[post, post],
                    head_mass=[mass, mass], head_s_attn=[2.0, 2.0], head_r_attn=[0.5, 0.5],
                    kv_head_unweighted_v_norm=[2.5, 2.5], kv_head_unweighted_r_bias=[0.25, 0.25],
                )
        layers.append({
            "layer": layer, "regions": regions,
            "total_pre_o_norm": 0.25 + layer, "total_post_o_norm": 0.5 + layer,
            "lse_all": 1.0 + layer, "q_norm": 1.0 + layer,
            "q_intra_cosine": None if distractors == 0 else 0.5,
            "q_norm_ratio_vs_d0": 1.0 if distractors == 0 else 1.0 + layer / 10,
            "q_drift_cosine_mean": 1.0 if distractors == 0 else 0.75,
            "q_drift_cosine_last": 1.0 if distractors == 0 else 0.5,
        })
    return {
        "question_id": qid, "session_order": [0, 1],
        "context": {"memory_tokens": 6 if qid == "q1" else 8, "encoder_tokens": 20},
        "regions": {
            name: [] if distractors == 0 and name == "distractor_soft" else [[i, i + 1]]
            for i, name in enumerate(REGIONS)
        },
        "layers": layers,
    }


def _write_dashboard_run(root, method, checkpoint, model, compression, settings, complete=True):
    run_dir = root / "longmemeval/independent" / method / checkpoint / f"{compression}_s"
    conditions = {
        f"s_d{distractors}_{variant}": {
            "benchmark": "longmemeval", "method": method, "checkpoint": checkpoint,
            "pool": checkpoint, "pool_kind": "independent",
            "model": model, "compression": compression, "ratio": None, "source": "s",
            "distractors": distractors, "variant": variant,
        }
        for distractors, variant in settings
    }
    run_dir.mkdir(parents=True)
    (run_dir / "plan.json").write_text(json.dumps({
        "question_ids": ["q1", "q2"], "conditions": conditions,
    }), encoding="utf-8")
    names = list(conditions)
    for name in names if complete else names[:1]:
        condition = conditions[name]
        directory = run_dir / name
        directory.mkdir()
        (directory / "condition.json").write_text(json.dumps(condition), encoding="utf-8")
        qids = ("q1", "q2") if complete else ("q1",)
        lines = "".join(
            json.dumps(_dashboard_record(qid, condition["distractors"], condition["variant"])) + "\n"
            for qid in qids
        ).encode("utf-8")
        if not complete:
            lines += b'{"question_id":"q2","context":"' + "未".encode("utf-8")[:1]
        (directory / "records.jsonl").write_bytes(lines)
    if complete:
        (run_dir / "done.json").write_text("{}", encoding="utf-8")
    return run_dir


@pytest.fixture
def dashboard_artifacts(tmp_path):
    raw_root = tmp_path / "raw"
    for checkpoint, model in DASHBOARD_MODELS.items():
        _write_dashboard_run(raw_root, "icae", checkpoint, model, "cr4",
                             ((0, "full"), ("all", "full"), ("all", "text")))
    live_run = _write_dashboard_run(raw_root, "sdcc", dashboard.SDCC_CHECKPOINT,
                                    "Qwen3-4B-Instruct-2507", "dynamic",
                                    ((8, "full"), (8, "text")), complete=False)
    report = summarize.summarize(raw_root)
    summary_root = tmp_path / "summary_only"
    summary_path = summary_root / "report" / "summary.json"
    summary_path.parent.mkdir(parents=True)
    summary_path.write_bytes((raw_root / "report" / "summary.json").read_bytes())
    return raw_root, live_run, summary_path, report


def test_dashboard_cli_and_palette():
    assert dashboard.parse_args([]).input_root == EXPERIMENT_ARTIFACT_ROOT
    assert dashboard.parse_args(["--input-root", "report/summary.json"]).input_root == Path(
        "report/summary.json"
    )
    assert dashboard.distractor_label({"source": "s", "distractors": "all"}) == "all"
    assert dashboard.REGION_LABELS == {
        "sink_or_system": "系统头",
        "evidence_soft": "证据区",
        "distractor_soft": "干扰区",
        "question_suffix": "问题后缀 Q",
    }
    mistral, qwen = DASHBOARD_MODELS
    full = dashboard.series_color("icae", mistral, "cr4", "full")
    text_color = dashboard.series_color("icae", mistral, "cr4", "text")
    full_hls, text_hls = _hls(full), _hls(text_color)
    assert full_hls[0] == pytest.approx(text_hls[0], abs=0.005)
    assert (full_hls[1], text_hls[1]) == pytest.approx((0.40, 0.66), abs=0.005)
    colors = {
        full, text_color, dashboard.series_color("icae", qwen, "cr4"),
        dashboard.series_color("sdcc", dashboard.SDCC_CHECKPOINT, "dynamic"),
        dashboard.series_color("sdcc", dashboard.SDCC_CHECKPOINT, "ratio0.125"),
        dashboard.series_color("icae", "other-a", "cr4"),
        dashboard.series_color("icae", "other-b", "cr4"),
    }
    assert len(colors) == 7


def test_dashboard_stamps_same_shape_datasets_separately():
    spec = {"mark": "bar", "usermeta": {"view": "mass"}}
    first = dashboard.stamp_vega_spec([{"layer": 4, "mass": 0.3}], spec)
    second = dashboard.stamp_vega_spec([{"layer": 4, "mass": 0.6}], spec)
    first_name = first["data"]["name"]
    assert first_name != second["data"]["name"]
    assert first["usermeta"]["data_hash"] != second["usermeta"]["data_hash"]
    assert first["usermeta"]["view"] == "mass"
    assert first["datasets"][first_name] == [{"layer": 4, "mass": 0.3}]
    assert spec == {"mark": "bar", "usermeta": {"view": "mass"}}


def test_dashboard_loads_completed_and_live_records(dashboard_artifacts):
    raw_root, live_run, _, report = dashboard_artifacts
    done = dashboard.load_dashboard_data(raw_root, include_incomplete=False)
    assert done["source"] == "records" and done["has_records"]
    assert all(entry["complete"] for entry in done["entries"])
    assert {key: done[key] for key in report} == report

    full_dir = live_run / "s_d8_full"
    live_id = str(full_dir.relative_to(raw_root))
    live = dashboard.load_dashboard_data(raw_root)
    assert live["paired"] == report["paired"]
    assert live["incomplete_conditions"] == report["incomplete_conditions"]
    assert set(live["conditions"]) == set(done["conditions"]) | {live_id}
    entry = next(entry for entry in live["entries"] if entry["id"] == live_id)
    assert not entry["complete"]
    assert (entry["samples"], entry["expected_count"]) == (1, 2)
    assert live["records_by_condition"][live_id] == {"q1": _dashboard_record("q1", 8, "full")}

    records_path = full_dir / "records.jsonl"
    first = records_path.read_bytes().splitlines()[0].decode("utf-8")
    second = json.dumps(_dashboard_record("q2", 8, "full"))
    records_path.write_text(f"{first}\n{second}\n", encoding="utf-8")
    updated = dashboard.load_dashboard_data(raw_root)
    assert updated["conditions"][live_id]["samples"] == 2
    assert set(updated["records_by_condition"][live_id]) == {"q1", "q2"}


def test_dashboard_loads_summary_from_directory_or_file(dashboard_artifacts):
    _, _, summary_path, report = dashboard_artifacts
    from_dir = dashboard.load_dashboard_data(summary_path.parent.parent)
    from_file = dashboard.load_dashboard_data(summary_path)
    assert from_dir == from_file
    assert from_dir["source"] == "summary" and not from_dir["has_records"]
    assert not from_dir["records_by_condition"]
    assert {key: from_dir[key] for key in report} == report
    report["incomplete_conditions"].append("new-condition")
    summary_path.write_text(json.dumps(report), encoding="utf-8")
    assert dashboard.load_dashboard_data(summary_path)["incomplete_conditions"] == (
        report["incomplete_conditions"]
    )


@pytest.mark.parametrize("field,invalid_value", [
    ("kv_head_unweighted_v_norm", None),
    ("kv_head_unweighted_r_bias", None),
    ("head_mass", 0.5),
    ("distractor_soft", []),
])
def test_dashboard_rejects_invalid_head_schema(tmp_path, field, invalid_value):
    checkpoint, model = next(iter(DASHBOARD_MODELS.items()))
    run_dir = _write_dashboard_run(tmp_path, "icae", checkpoint, model, "cr4", (("all", "full"),))
    path = run_dir / "s_dall_full/records.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    regions = rows[-1]["layers"][-1]["regions"]
    if field == "distractor_soft":
        regions[field] = invalid_value
    elif invalid_value is None:
        del regions["distractor_soft"][field]
    else:
        regions["distractor_soft"][field] = invalid_value
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=field) as error:
        dashboard.load_dashboard_data(tmp_path)
    assert str(error.value).startswith(f"{path.resolve()}: ")


def _hls(color):
    return rgb_to_hls(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))


def _chart_by_title(app, *fragments):
    charts = [
        chart for column in app.columns
        if any(all(fragment in block.value for fragment in fragments) for block in column.markdown)
        for chart in column.get("vega_lite_chart")
    ]
    assert len(charts) == 1, fragments
    return charts[0]


def _assert_metric_palette(spec):
    plot_group, legend_group = spec["layer"]
    encoding = next(
        layer["encoding"] for layer in plot_group["layer"] if layer["mark"]["type"] == "line"
    )
    colors = encoding["color"]["scale"]
    labels = colors["domain"]
    assert len(labels) == 4
    assert encoding["color"]["legend"] is None
    assert [row["序列"] for row in legend_group["data"]["values"]] == labels
    metrics = [label.removesuffix(" · full") for label in labels[::2]]
    assert labels == [f"{metric} · {variant}" for metric in metrics for variant in ("full", "text")]
    assert len(set(metrics)) == 2
    assert encoding["strokeDash"]["scale"] == {"domain": labels, "range": [[1, 0], [6, 4]] * 2}
    hues = []
    for dark, light in zip(colors["range"][::2], colors["range"][1::2], strict=True):
        full_hue, full_lightness, _ = _hls(dark)
        text_hue, text_lightness, _ = _hls(light)
        assert full_hue == pytest.approx(text_hue, abs=0.005)
        assert (full_lightness, text_lightness) == pytest.approx((0.40, 0.66), abs=0.005)
        hues.append(full_hue)
    assert hues[0] != pytest.approx(hues[1], abs=0.05)
    return labels


def _has_reference(spec, axis, value):
    layers = spec.get("layer", ())
    if layers and "layer" in layers[0]:
        layers = layers[0]["layer"]
    return any(
        isinstance(mark := layer["mark"], dict)
        and mark["type"] == "rule"
        and layer["encoding"].get(axis, {}).get("datum") == value
        for layer in layers
    )


def _assert_stage_one(app):
    _chart_by_title(app, "pre_o_norm")
    for weighted, unweighted in (("s_attn", "unweighted_v_norm"), ("r_attn", "unweighted_r_bias")):
        chart = _chart_by_title(app, f"({weighted})", "vs", f"({unweighted})")
        _assert_metric_palette(json.loads(chart.proto.spec))
    for field, reference, value in (
        ("s_attn / unweighted_v_norm", 1, 0.8),
        ("r_attn − unweighted_r_bias", 0, 0.25),
    ):
        chart = _chart_by_title(app, field)
        spec = json.loads(chart.proto.spec)
        assert _has_reference(spec, "y", reference)
        data = open_stream(chart.proto.datasets[0].data.data).read_all()
        assert set(data.column("值").to_pylist()) == {value}
    bar = _chart_by_title(app, "四区三因子对数差对照")
    assert _has_reference(json.loads(bar.proto.spec), "y", 0)
    table = next(block for block in app.expander if block.label == "展开：阶段 1 逐层数值对照表（full vs text）")
    assert len(table.dataframe) == 1
    stage_one = table.dataframe[0].value
    assert {
        "mass", "pre_o_norm", "s_attn", "unweighted_v_norm", "r_attn", "unweighted_r_bias",
        "模长加权/无权比", "同向性加权−无权差",
    } <= set(stage_one.columns)
    assert set(stage_one["条件"]) == {"full", "text"}


def _rendered_text(app, specs):
    text = [json.dumps(spec, ensure_ascii=False) for spec in specs]
    for element in app:
        if element.type in {"caption", "info", "markdown", "subheader", "title", "warning"}:
            text.append(element.value)
        if element.type == "dataframe":
            text.append(element.value.to_string(index=False))
        if label := getattr(element, "label", None):
            text.append(label)
        text.extend(getattr(element, "options", ()))
    return "\n".join(text)


def _dashboard_app(input_root):
    return AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp.dashboard import main\n"
        f"main(['--input-root', {str(input_root)!r}])"
    ).run()


def test_null_head_metrics_are_excluded_from_summary_and_heatmap(tmp_path):
    checkpoint, model = next(iter(DASHBOARD_MODELS.items()))
    run_dir = _write_dashboard_run(tmp_path, "icae", checkpoint, model, "cr4", (("all", "full"),))
    directory = run_dir / "s_dall_full"
    path = directory / "records.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    mixed_rows = [rows[0], deepcopy(rows[1])]
    for row in rows:
        for layer in row["layers"]:
            layer["regions"]["distractor_soft"].update(
                head_mass=None, kv_head_unweighted_v_norm=None, kv_head_unweighted_r_bias=None,
            )
    condition = json.loads((directory / "condition.json").read_text(encoding="utf-8"))
    summary = summarize._condition_summary(condition, {
        row["question_id"]: {layer["layer"]: layer for layer in row["layers"]} for row in mixed_rows
    })
    for layer in (*summary["layers"], summary["l8_plus"], summary["l6_to_l7"]):
        assert not any(key.startswith(("head_", "kv_head_"))
                       for key in layer["regions"]["distractor_soft"])

    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    app = _dashboard_app(tmp_path)
    app.sidebar.radio[0].set_value(DASHBOARD_VIEWS[3]).run()
    next(radio for radio in app.radio if radio.label == "热力图模式").set_value("full").run()
    for metric in ("kv_head_unweighted_v_norm", "kv_head_unweighted_r_bias"):
        next(box for box in app.selectbox if box.label == "干扰区逐头指标").select(metric).run()
        assert not app.exception
        assert any(block.value == "当前条件暂无干扰区逐头记录。" for block in app.info)
        specs = [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]
        assert not any(spec["mark"] == "rect" for spec in specs if "mark" in spec)


@pytest.mark.parametrize("raw", [True, False], ids=["records", "summary"])
def test_dashboard_app_renders_all_views(dashboard_artifacts, raw):
    raw_root, _, summary_path, _ = dashboard_artifacts
    input_root = raw_root if raw else summary_path.parent.parent
    app = _dashboard_app(input_root)
    assert not app.exception
    assert bool(app.sidebar.checkbox) == raw
    assert tuple(app.sidebar.radio[0].options) == DASHBOARD_VIEWS
    for view, min_charts in zip(DASHBOARD_VIEWS, (8, 10, 6, 12 if raw else 4), strict=True):
        app.sidebar.radio[0].set_value(view).run()
        assert not app.exception
        charts = app.get("vega_lite_chart")
        assert len(charts) >= min_charts
        specs = [json.loads(chart.proto.spec) for chart in charts]
        line_specs = []
        for chart, spec in zip(charts, specs, strict=True):
            name = spec["data"]["name"]
            assert name == f"ds_{spec['usermeta']['data_hash']}"
            assert name in {dataset.name for dataset in chart.proto.datasets}
            if any("layer" in group for group in spec.get("layer", ())):
                line_specs.append(spec)
                plot_group, legend_group = spec["layer"]
                assert spec["autosize"] == {"type": "fit-x", "contains": "padding", "resize": True}
                main, pin = legend_group["layer"][-2:]
                assert [p["name"] for p in main["params"]] == ["legend_hover", "legend_hidden"]
                assert [p["name"] for p in pin["params"]] == ["legend_pin_hover", "legend_pinned"]
                assert plot_group["layer"][-2]["mark"]["type"] == "line"
                assert plot_group["layer"][-1]["mark"]["type"] == "point"
                assert chart.proto.datasets[0].name == name
        assert line_specs
        text = _rendered_text(app, specs)
        assert "槽" not in text and "词元" not in text
        if view == DASHBOARD_VIEWS[1]:
            _assert_stage_one(app)
        elif view == DASHBOARD_VIEWS[2]:
            assert "末位 token T" in text and "逐 token 有效 logit" in text
            jump_columns = app.dataframe[0].value.columns
            assert "末位 token T 漂移余弦" in jump_columns
            assert "干扰区 逐 token 有效 logit" in jump_columns
            assert len(line_specs) == len(specs)
            assert all(_has_reference(spec, "x", 6.5) for spec in line_specs)

    marks = [spec.get("mark") for spec in specs]
    assert any(mark == "rect" or isinstance(mark, dict) and mark["type"] == "rect"
               for mark in marks) == raw
    if raw:
        assert all(spec["encoding"]["y"]["field"] == "Query Head"
                   for spec in specs if spec.get("mark") == "rect")
        for metric, expected in (("kv_head_unweighted_v_norm", 2.5),
                                 ("kv_head_unweighted_r_bias", 0.25)):
            next(box for box in app.selectbox if box.label == "干扰区逐头指标").select(metric).run()
            assert not app.exception
            charts = app.get("vega_lite_chart")
            specs = [json.loads(chart.proto.spec) for chart in charts]
            heatmaps = [(chart, spec["encoding"]) for chart, spec in zip(charts, specs, strict=True)
                        if spec.get("mark") == "rect"]
            assert len(heatmaps) == 2
            for chart, encoding in heatmaps:
                assert encoding["y"]["field"] == "KV Head"
                assert "KV Head" in {item["field"] for item in encoding["tooltip"]}
                data = open_stream(chart.proto.datasets[0].data.data).read_all()
                assert set(data.column("KV Head").to_pylist()) == {0, 1}
                assert set(data.column("均值").to_pylist()) == {expected}
            text = _rendered_text(app, specs)
            assert "按层和 KV 头" in text
            assert "槽" not in text and "词元" not in text
        next(box for box in app.selectbox if box.label == "题目 question_id").select("q2").run()
        assert not app.exception
        assert sum("memory_tokens = 8" in caption.value for caption in app.caption) == 2
    else:
        assert any("records.jsonl" in block.value for block in app.info)
    app.sidebar.radio[0].set_value(DASHBOARD_VIEWS[2]).run()
    app.multiselect[0].set_value([("icae", next(iter(DASHBOARD_MODELS)), "cr4")]).run()
    assert not app.exception
    chart = _chart_by_title(app, "q_drift_cosine_mean", "q_drift_cosine_last")
    spec = json.loads(chart.proto.spec)
    assert "末位 token T · full" in _assert_metric_palette(spec)
    assert _has_reference(spec, "y", 1)
    for view in (DASHBOARD_VIEWS[3], DASHBOARD_VIEWS[2], DASHBOARD_VIEWS[0]):
        app.sidebar.radio[0].set_value(view).run()
        next(box for box in app.selectbox if "0" in box.options).select("0").run()
        assert not app.exception
    if raw:
        app.sidebar.radio[0].set_value(DASHBOARD_VIEWS[1]).run()
        next(box for box in app.selectbox if box.label == "Checkpoint").set_value(
            ("sdcc", dashboard.SDCC_CHECKPOINT, "dynamic")
        ).run()
        assert not app.exception
        assert any(block.value == "当前条件缺少 full/text 同题配对。" for block in app.info)
        _chart_by_title(app, "pre_o_norm")
