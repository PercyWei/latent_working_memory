"""从本地 exp7 和 exp7p 汇总到上游机理看板与静态图。"""

import ast
from bisect import bisect_right
from contextlib import nullcontext
from importlib.resources import files
import json
from math import exp, log
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
from types import SimpleNamespace
from xml.etree import ElementTree

import jsonschema
import matplotlib as mpl
from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest
import torch
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval.data import LongMemEvalInput, Session, Turn
from latent_working_memory.dashboard_charts import PIN_ICON_PATH
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.run import _session_hash
from latent_working_memory.v3_3.exploration.soft_inputs import SoftHistory
from latent_working_memory.v3_3.exploration.tmp.downstream_dynamics import spec as downstream
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms import (
    DEFAULT_DASHBOARD_DATA_PATH,
    DEFAULT_EXP7P_SUMMARY_PATH,
    DEFAULT_FIGURES_DIR,
    DEFAULT_L0_HIST_ROOT,
    DEFAULT_SUMMARY_PATH,
    DEFAULT_VECTOR_DECOMP_ROOT,
    TOPIC_ARTIFACT_ROOT,
    collect_l0_hist,
    dashboard,
    figures,
    prepare,
    spec,
    vector_decomp_view,
)
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.collect_l0_hist import (
    compute_l0_attention_hist,
    compute_l0_attention_stats,
    finalize_l0_attention_attr,
)
from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.spec import DEFAULT_SETTINGS
from test_experiment import TinyBackend
from test_probe import REGION_SPANS, tiny_model


SCHEMA = json.loads(
    files("altair.vegalite.v6.schema").joinpath("vega-lite-schema.json").read_text(encoding="utf-8")
)
VEGA_LITE = jsonschema.validators.validator_for(SCHEMA)(SCHEMA)
FIGURE_KEYS = [
    "fig1_entry_geometry", "fig2a_shallow_k_scoring", "fig2b_shallow_vo_injection",
    "fig3_key_geometry_across_layers", "fig4_counterfactual_closure",
]
FIGURE_SECTIONS = [
    "1. H 端入口几何", "2. 浅层触发机制", "2. 浅层触发机制",
    "3. 全层 Key 分布几何", "4. 同题反事实对照",
]
SAMPLES = {"answerable": 8, "guard": 2, "all": 10}
PERIODS = {"icae_cr4": 128, "lclm_cr4": 256, "lclm_cr8": 128, "lclm_cr16": 64}


def _layer(i, score):
    return {
        "layer": i, "post_o_norm": 2 + i / 2, "mass_distractor_soft": 0.7,
        "eff_distractor_soft": score + i, "di_eff_bias_only": score - 0.5,
        "top10_bias_lift": score + 1, "top10_residual_lift": 4 - score,
        "c10": (score + 5) / 20, "jensen_gap": 2.5,
        "v_r_bias_raw": 0.5 + (score + i) / 100,
        "v_r_bias_debias_mean": 0.05 + i / 1000, "cos_to_l0": 1 - i / 100,
        "q_cosine_vs_d0": 1 - (score + i) / 100, "q_norm_ratio_vs_d0": 1 + (score + i) / 10,
    }


def _geometry(setting, depth, has_cosine):
    period = PERIODS.get(setting.key)
    phase = {"phase_kind": None, "phase_period": None, "layers": {}}
    if period:
        phase = {
            "phase_kind": "icae_segment" if setting.method == "icae" else "lclm_window",
            "phase_period": period,
            "layers": {
                str(i): {"phase_lift": [0.5, 2 + i, *([1.0] * (period - 2))]}
                for i in range(depth)
            },
        }
    return {
        "l0_hidden": {
            "evidence_soft": {"mean_norm": 6, "norm_ratio_vs_vocab": 3},
            "distractor_soft": {
                "mean_norm": 10, "norm_ratio_vs_vocab": 5, "subspace_angle_mean_vs_vocab": 84,
            },
        },
        "k_pre_rope_p_global": {
            str(i): {"evidence_soft": 0.4 + i / 100, "distractor_soft": 0.5 + i / 100}
            for i in range(depth)
        },
        "k_pre_rope_erank_centered": {
            str(i): {"evidence_soft": 20 + i, "distractor_soft": 10 + i} for i in range(depth)
        },
        "k_pre_rope_mean_cos_vs_text": {
            str(i): 0.9 - i / 100 if has_cosine else None for i in range(depth)
        },
        "distractor_phase_lift": phase,
    }


def _summary(settings=DEFAULT_SETTINGS, depth=31, cohorts=SAMPLES):
    conditions, geometry = {}, {}
    for setting in settings:
        run = setting.run_relpath
        has_text = setting.method != "full_context"
        conditions[f"{run}/s_d0_full"] = {"cohorts": {}}
        names = ("s_dall_full", "s_dall_text") if has_text else ("s_dall_full",)
        for cond in names:
            score = setting.spectrum_order - 3 if cond == "s_dall_full" else 0
            conditions[f"{run}/{cond}"] = {"cohorts": {
                c: {"samples": SAMPLES[c], "layers": [_layer(i, score) for i in range(depth)]}
                for c in cohorts
            }}
        geometry[run] = {
            "vocab_baseline": {"mean_norm": 2},
            "conditions": {"s_dall_full": {
                c: _geometry(setting, depth, has_text and c != "all") for c in cohorts
            }},
        }
    return {"conditions": conditions, "geometry": geometry}


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    root = tmp_path_factory.mktemp("upstream")
    source = root / "summary.json"
    write_json(source, _summary())
    path = root / "tmp/dashboard_data.json"
    data = prepare.build_dashboard_data(
        source, path, settings=DEFAULT_SETTINGS[::-1], l0_hist_root=root,
    )
    assert data == json.loads(path.read_text())
    json.dumps(data, allow_nan=False)
    return path


def test_paths_and_shared_settings():
    root = Path("artifacts/v3-3/exploration")
    assert TOPIC_ARTIFACT_ROOT == root / "tmp/upstream_mechanisms"
    assert DEFAULT_SUMMARY_PATH == root / "exp7_unified_xray_probe/report/summary.json"
    assert DEFAULT_EXP7P_SUMMARY_PATH == root / "exp7p_unified_xray_probe/report/summary.json"
    assert DEFAULT_DASHBOARD_DATA_PATH == TOPIC_ARTIFACT_ROOT / "dashboard_data.json"
    assert DEFAULT_FIGURES_DIR == TOPIC_ARTIFACT_ROOT / "figures"
    assert DEFAULT_L0_HIST_ROOT == TOPIC_ARTIFACT_ROOT / "l0_hist"
    for name in ("COHORTS", "SettingSpec", "setting_color"):
        assert getattr(spec, name) is getattr(downstream, name)
    assert [s.key for s in spec.DEFAULT_SETTINGS] == list(spec.SETTING_ORDER) == [
        "native_full",
        "lclm_cr4", "lclm_cr8", "lclm_cr16",
        "sdcc_dynamic", "sdcc_r025", "sdcc_r0125", "sdcc_r00625",
        "icae_cr4",
    ]
    assert {s.key for s in spec.DEFAULT_SETTINGS} == {s.key for s in downstream.DEFAULT_SETTINGS}
    for index, setting in enumerate(spec.DEFAULT_SETTINGS, 1):
        assert (setting.sidebar_order, setting.spectrum_order) == (index, index)
        assert spec.setting_color(setting) == downstream.setting_color(setting)
    assert [(m["key"], m["short_title"], m["group_role"]) for m in spec.COUNTERFACTUAL_SPECS] == [
        ("l0_di_eff", "L0 di_eff", "上游"), ("l06_di_v_raw", "L0–L6 di_v_raw", "上游"),
        ("l1_q_cos", "L1 q_cos", "下游"), ("l7_q_norm_ratio", "L7 q_norm_ratio", "下游"),
    ]


def test_precomputed_metrics_and_phase(report):
    data = json.loads(report.read_text())
    keys = [s.key for s in DEFAULT_SETTINGS]
    assert [s["key"] for s in data["settings"]] == keys
    for item, setting in zip(data["settings"], DEFAULT_SETTINGS, strict=True):
        assert item["sidebar_order"] == setting.sidebar_order
        assert item["spectrum_order"] == setting.spectrum_order
        assert item["color"] == spec.setting_color(setting)
        assert item["has_text"] == (setting.key != "native_full")
        assert item["phase_period"] == PERIODS.get(setting.key)
    for name, count in SAMPLES.items():
        group = data["cohorts"][name]
        assert group["samples"] == dict.fromkeys(keys, count)
        assert group["l0_entry"] == {}
        assert list(group["overview"]) == keys
        assert set(group["phase_l0"]) == set(PERIODS)
    group = data["cohorts"]["answerable"]
    key = "icae_cr4"
    expected = {
        "samples": 8, "vocab_mean_norm": 2, "l0_ev_norm": 6, "l0_ev_norm_ratio": 3,
        "l0_di_norm": 10, "l0_di_norm_ratio": 5, "l0_di_vocab_angle": 84,
        "l0_di_eff": 6, "l0_di_beff": 5.5, "l0_di_top10_bias_lift": 7, "l0_di_top10_res_lift": -2,
        "l0_di_c10": 0.55, "l0_di_jensen_gap": 2.5, "l0_di_mass": 0.7, "l06_di_v_raw": 0.59,
        "l06_di_v_debias": 0.053, "l0_di_o_norm": 2, "l6_di_o_norm": 5, "l06_di_cos_to_l0": 0.97,
        "l16_di_k_erank": 13.5, "l2229_di_k_erank": 35.5, "l16_ev_k_erank": 23.5,
        "l2229_ev_k_erank": 45.5, "l16_di_k_cos": 0.865, "l2229_di_k_cos": 0.645,
        "l16_di_k_p_global": 0.535, "l2229_di_k_p_global": 0.755,
        "l16_ev_k_p_global": 0.435, "l2229_ev_k_p_global": 0.655,
        "l1_q_cos": 0.93, "l7_q_norm_ratio": 2.3,
    }
    assert group["overview"][key] == pytest.approx(expected)
    assert group["layers_full"][key][22] == pytest.approx({
        "layer": 22, "di_o_norm": 13, "di_mass": 0.7, "di_eff": 28, "di_beff": 5.5,
        "di_top10_bias_lift": 7, "di_top10_res_lift": -2, "di_c10": 0.55, "di_jensen_gap": 2.5,
        "di_v_raw": 0.78, "di_v_debias": 0.072, "di_cos_to_l0": 0.78,
        "di_k_erank": 32, "ev_k_erank": 42, "di_k_p_global": 0.72, "ev_k_p_global": 0.62,
        "di_k_cos": 0.68,
    })
    phase = group["phase_l0"][key]
    assert phase["phase_kind"] == "icae_segment" and phase["phase_period"] == 128
    assert phase["di_phase_lift"] == [0.5, 2, *([1.0] * 126)]
    assert (phase["l0_min_lift"], phase["l0_max_lift"]) == (0.5, 2)
    assert phase["layer_max_lifts"] == {str(i): 2 + i for i in range(31)}
    pair = group["counterfactual"][key]
    assert pair["has_text"]
    for metric, text in (("l0_di_eff", 0), ("l06_di_v_raw", 0.53), ("l1_q_cos", 0.99),
                         ("l7_q_norm_ratio", 1.7)):
        assert pair[metric] == pytest.approx({"full": expected[metric], "text": text})
    baseline = group["counterfactual"]["native_full"]
    assert not baseline["has_text"] and baseline["l0_di_eff"]["full"] == -2
    assert all(baseline[m["key"]]["text"] is None for m in spec.COUNTERFACTUAL_SPECS)
    assert group["overview"]["native_full"]["l16_di_k_cos"] is None


def test_partial_windows_missing_settings_and_nonfinite_values(tmp_path):
    native, lclm = DEFAULT_SETTINGS[:2]
    raw = _summary((native, lclm), depth=24, cohorts=["guard"])
    del raw["conditions"][f"{native.run_relpath}/s_dall_full"]
    layers = raw["conditions"][f"{lclm.run_relpath}/s_dall_full"]["cohorts"]["guard"]["layers"]
    layers[0]["c10"] = float("nan")
    layers[0]["v_r_bias_raw"] = float("inf")
    layers[1]["v_r_bias_raw"] = None
    geometry = raw["geometry"][lclm.run_relpath]["conditions"]["s_dall_full"]["guard"]
    geometry["distractor_phase_lift"]["layers"] = {}
    source, path = tmp_path / "summary.json", tmp_path / "dashboard.json"
    source.write_text(json.dumps(raw))
    prepare.main([
        "--summary-path", str(source), "--output-path", str(path), "--l0-hist-root", str(tmp_path),
        "--exp7p-summary-path", str(tmp_path / "missing_exp7p.json"),
        "--vector-decomp-root", str(tmp_path),
    ])
    data = json.loads(path.read_text())
    json.dumps(data, allow_nan=False)
    assert [s["key"] for s in data["settings"]] == [lclm.key]
    assert list(data["cohorts"]) == ["guard"]
    group = data["cohorts"]["guard"]
    assert group["l0_entry"] == {}
    assert group["phase_l0"] == {}
    row = group["overview"][lclm.key]
    assert row["l0_di_c10"] is None and row["l06_di_v_raw"] == pytest.approx(0.53)
    assert row["l2229_di_k_erank"] == 32.5
    del raw["conditions"][f"{lclm.run_relpath}/s_dall_full"]
    write_json(source, raw)
    with pytest.raises((FileNotFoundError, ValueError)):
        prepare.build_dashboard_data(source, path, l0_hist_root=tmp_path)


def test_cohort_specific_settings_and_text(tmp_path):
    native, lclm = DEFAULT_SETTINGS[:2]
    raw = _summary((native, lclm), depth=3)
    del raw["conditions"][f"{native.run_relpath}/s_dall_full"]["cohorts"]["guard"]
    del raw["conditions"][f"{lclm.run_relpath}/s_dall_text"]["cohorts"]["guard"]
    geometry = raw["geometry"][lclm.run_relpath]["conditions"]["s_dall_full"]["guard"]
    phase = geometry["distractor_phase_lift"]["layers"]
    phase["0"]["phase_lift"][0] = None
    phase["1"]["phase_lift"] = [None] * 256
    source, path = tmp_path / "summary.json", tmp_path / "dashboard_data.json"
    write_json(source, raw)
    exp7p = tmp_path / "exp7p.json"
    write_json(exp7p, {"geometry": {lclm.run_relpath: {"conditions": {"s_dall_full": {
        "guard": {"distractor_phase_lift": geometry["distractor_phase_lift"]},
    }}}}})
    data = prepare.build_dashboard_data(source, path, l0_hist_root=tmp_path, exp7p_summary_path=exp7p)
    assert data["cohorts"]["answerable"]["counterfactual"][lclm.key]["has_text"]
    guard = data["cohorts"]["guard"]
    assert list(guard["overview"]) == [lclm.key]
    pair = guard["counterfactual"][lclm.key]
    assert not pair["has_text"] and pair["l0_di_eff"] == {"full": -1, "text": None}
    phase = guard["phase_l0"][lclm.key]
    assert phase["di_phase_lift"][:2] == [None, 2] and phase["l0_min_lift"] == 1
    assert phase["layer_max_lifts"] == {"0": 2, "1": None, "2": 4}
    app = _app(path)
    _select_view(app, 3)
    app.sidebar.radio[0].set_value("guard").run()
    assert not app.exception and app.dataframe[0].value["设置"].tolist() == ["LCLM 4×"]
    _select_view(app, 1).run()
    assert not app.exception
    chart, = app.get("vega_lite_chart")
    _, rows = _chart(chart, {"x": "相位槽位"})
    assert min(r["槽位"] for r in rows) == 1


def _app(path):
    app = AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.dashboard "
        f"import main\nmain(['--input-path', {str(path)!r}])"
    ).run()
    assert not app.exception
    return app


def _select_view(app, index):
    return app.sidebar.button(key=f"view-option:{index}").click()


def _sidebar_cards(app):
    return [
        el for el in app.sidebar if el.type == "flex_container" and el.proto.flex_container.border
    ]


def test_missing_file_read_only_and_cache_invalidation(report, tmp_path):
    path = tmp_path / "dashboard_data.json"
    app = _app(path)
    command = (
        ".venv/bin/python -m "
        "latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.prepare"
    )
    assert app.info and app.code[0].value.startswith(command)
    assert shlex.split(app.code[0].value)[-2:] == ["--output-path", str(path)]
    assert not path.exists()
    data = json.loads(report.read_text())
    row = data["cohorts"]["answerable"]["counterfactual"]["native_full"]["l0_di_eff"]
    # 标记值有别于逐层记录。分别只改变时间戳和文件大小，验证缓存键。
    for score, time in ((0.12345, 1), (0.54321, 2), (0.5, 2)):
        row["full"] = score
        write_json(path, data)
        os.utime(path, (time, time))
        app.run()
        if time == 1:
            _select_view(app, 3).run()
        assert not app.exception and app.dataframe[0].value["L0 di_eff · full"].iloc[0] == score
        assert json.loads(path.read_text()) == data


def test_sidebar_selection_and_cohorts(report):
    app = _app(report)
    cards = _sidebar_cards(app)
    assert [card.markdown[0].value for card in cards] == [
        "**数据概览**", "**看板视图**", "**题群**", "**设置**",
    ]
    assert [button.key for button in cards[1].button] == [
        f"view-option:{i}" for i in range(len(dashboard.VIEWS))
    ]
    assert [button.label for button in cards[1].button] == [
        "**L0 输入残差流（H）**",
        "浅层触发与双路径分叉（K · V · O）",
        "全层 RoPE 前 Key 分布几何",
        "同题反事实闭环（D=all full → D=all text）",
        "静态展示图预览（论文 / 报告用图）",
    ]
    assert not cards[1].caption
    _select_view(app, 3).run()
    assert app.sidebar.radio[0].options == ["可答题", "不可答题", "全部"]
    assert app.sidebar.radio[0].value == "answerable"
    assert [cb.label for cb in app.sidebar.checkbox] == [
        "Full-context", "**LCLM**（3/3）", "**SDCC**（4/4）", "ICAE 4×",
    ]
    assert app.dataframe[0].value["设置"].tolist() == [s.short_label for s in DEFAULT_SETTINGS]
    for method in ("lclm", "sdcc"):
        app.sidebar.button(key=f"setting-toggle:{method}").click().run()
    assert [
        cb.label for cb in app.sidebar.checkbox
        if cb.key and cb.key.startswith("setting:sdcc_")
    ] == ["dynamic", "ratio0.25", "ratio0.125", "ratio0.0625"]
    app.sidebar.checkbox(key="setting-group:lclm").uncheck().run()
    assert all(not app.sidebar.checkbox(key=f"setting:lclm_cr{r}").value for r in (4, 8, 16))
    assert app.dataframe[0].value["题数"].tolist() == [8] * 6
    app.sidebar.checkbox(key="setting:sdcc_r025").uncheck()
    app.sidebar.radio[0].set_value("guard").run()
    assert not app.exception and app.dataframe[0].value["题数"].tolist() == [2] * 5
    app.sidebar.button(key="setting-clear-all").click().run()
    assert not app.exception and app.main.info and not app.get("vega_lite_chart")
    assert not _sidebar_cards(app)[1].caption


def _assert_view_outline(app, index, titles):
    assert not app.exception
    card = _sidebar_cards(app)[1]
    assert card.button(key=f"view-option:{index}").label == f"**{dashboard.VIEWS[index]}**"
    assert card.button(key=f"view-toggle:{index}").label == "▾"
    order = [f"view-option:{i}" for i in range(len(dashboard.VIEWS))]
    order[index + 1:index + 1] = [f"view-toggle:{index}", "caption"]
    assert [
        el.key if el.type == "button" else el.type for el in card if el.type in ("button", "caption")
    ] == order
    sections = [(title, f"section-{i}") for i, title in enumerate(titles, 1)]
    assert [(h.value, h.anchor) for h in app.main.subheader] == sections
    assert card.caption[0].value == "  \n".join(f"[{title}](#{anchor})" for title, anchor in sections)


def test_sidebar_view_outline_expand_collapse(report):
    app = _app(report)
    _select_view(app, 1).run()
    titles = ["层残差流（H）演化", "L0 干扰区打分与注意力分布", "L0–L7 V / O 注入与问题区写入"]
    _assert_view_outline(app, 1, titles)
    app.sidebar.button(key="view-toggle:1").click().run()
    assert app.sidebar.button(key="view-toggle:1").label == "▸"
    assert not _sidebar_cards(app)[1].caption

    _select_view(app, 3).run()
    _assert_view_outline(app, 3, [dashboard.VIEWS[3], "反事实前后数值对照表"])
    _select_view(app, 1).run()
    assert app.sidebar.button(key="view-toggle:1").label == "▸"
    assert not _sidebar_cards(app)[1].caption
    app.sidebar.button(key="view-toggle:1").click().run()
    _assert_view_outline(app, 1, titles)


def _check_axes(group, axis_titles=None):
    titles = axis_titles or {}
    for layer in group["layer"]:
        if "layer" in layer:
            _check_axes(layer, axis_titles)
        for axis in ("x", "y"):
            channel = layer.get("encoding", {}).get(axis, {})
            if "field" in channel or "datum" in channel:
                assert channel["title"] == titles.get(axis)


def _chart(chart, axis_titles=None):
    config = json.loads(chart.proto.spec)
    VEGA_LITE.validate(config)
    assert config["config"]["view"]["stroke"] is None
    assert "横轴" in config["description"] and "纵轴" in config["description"]
    plot, legend = config["layer"]
    _check_axes(plot, axis_titles)
    _check_axes(legend)
    icon, main, pin = legend["layer"][-3:]
    assert icon["mark"]["type"] == "point" and icon["mark"]["shape"] == PIN_ICON_PATH
    assert (main["name"], pin["name"]) == ("series_hit", "pin_hit")
    assert pin["encoding"]["tooltip"]["value"] == "单击锁定 / 取消凸显"
    events = {
        p["name"]: p["select"]["on"] for layer in legend["layer"] for p in layer.get("params", [])
    }
    assert events == {
        "legend_hover": "@series_hit_marks:pointerover", "legend_hidden": "@series_hit_marks:click",
        "legend_pin_hover": "@pin_hit_marks:pointerover", "legend_pinned": "@pin_hit_marks:click",
    }
    assert plot["transform"][0]["as"] == "_visible_pin"
    assert "_has_visible_pin" in str(plot["transform"])
    assert any(layer.get("encoding", {}).get("tooltip") for layer in plot["layer"])
    for layer in plot["layer"]:
        enc = layer.get("encoding", {})
        if "color" in enc or "stroke" in enc:
            assert "legend_hidden" in str(layer["transform"])
            opacity = enc["opacity"]["condition"]["test"]
            assert "datum._has_visible_pin" in opacity and all(name in opacity for name in events)
    return plot["layer"], _chart_rows(chart, config)


def _chart_rows(chart, config):
    dataset = next(d for d in chart.proto.datasets if d.name == config["data"]["name"])
    return open_stream(dataset.data.data).read_all().to_pylist()


def _bar(layers):
    bar = next(layer for layer in layers if layer["mark"]["type"] == "bar")
    assert bar["encoding"]["x"]["axis"]["gridDash"]
    assert bar["encoding"]["xOffset"]["field"] == "指标"
    return bar["encoding"]


def _chart_captions(app, extra_captions=1):
    captions = []
    for card in app.main:
        if card.type not in ("column", "flex_container"):
            continue
        elements = list(card.children.values())
        for i, element in enumerate(elements):
            if element.type not in ("vega_lite_chart", "image"):
                continue
            assert elements[i + 1].type == "caption"
            captions.append(elements[i + 1].value)
            if element.type == "image":
                assert elements[i + 2].type == "caption" and "DPI" in elements[i + 2].value
    # extra_captions 对应模块级联合说明、表格或筛选卡的顶部说明，静态图另有尺寸说明。
    assert len(app.main.caption) == extra_captions + len(captions) + len(app.get("image"))
    return captions


def test_l0_entry_exp7p_prepare_and_dashboard(tmp_path, capsys):
    native, lclm, missing = DEFAULT_SETTINGS[:3]
    source, exp7p, path = tmp_path / "summary.json", tmp_path / "exp7p.json", tmp_path / "data.json"
    write_json(source, _summary((native, lclm, missing), depth=2))

    def row(tokens, ratio, cosine):
        return {
            "tokens": tokens, "mean_norm": 4 * ratio, "norm_ratio_vs_vocab": ratio,
            "subspace_cos_vs_vocab": cosine,
        }

    full = {
        "sink_or_system": row(3, 0.5, 0.1), "evidence_soft": row(8, 1, 0.2),
        "distractor_soft": row(21, 1.5, 0.3), "question_suffix": row(5, 2, 0.4),
    }
    partial = {**full, "evidence_soft": None, "distractor_soft": row(6, 8, None)}
    exp7p.write_text(json.dumps({"geometry": {
        native.run_relpath: {
            "vocab_baseline": {"mean_norm": 4},
            "conditions": {"s_dall_full": {
                "answerable": {"l0_hidden": full},
                "guard": {"l0_hidden": dict.fromkeys(full)},
                "all": {"l0_hidden": {"distractor_soft": row(1, 0, float("nan"))}},
            }},
        },
        lclm.run_relpath: {
            "vocab_baseline": {"mean_norm": 4},
            "conditions": {"s_dall_full": {"answerable": {"l0_hidden": partial}}},
        },
    }}))
    prepare.main([
        "--summary-path", str(source), "--output-path", str(path), "--l0-hist-root", str(tmp_path),
        "--exp7p-summary-path", str(exp7p), "--vector-decomp-root", str(tmp_path),
    ])
    assert " / l0_entry 2 个设置" in capsys.readouterr().out
    groups = json.loads(path.read_text())["cohorts"]
    assert groups["answerable"]["l0_entry"] == {
        native.key: {"vocab_mean_norm": 4, "regions": full},
        lclm.key: {"vocab_mean_norm": 4, "regions": partial},
    }
    assert groups["guard"]["l0_entry"] == {}
    old = groups["answerable"]["overview"][lclm.key]
    assert (old["vocab_mean_norm"], old["l0_di_norm_ratio"], old["l0_di_vocab_angle"]) == (2, 5, 84)

    app = _app(path)
    assert app.sidebar.button(key="view-option:0").label == f"**{dashboard.VIEWS[0]}**"
    section = app.main.container[0]
    assert section.subheader[0].value == "词表基准对比"
    assert section.caption[0].value == "本节展示 exp7p 在 D=all full 下的四区 L0 输入 H，按 sys / ev / di / ques 排列。"
    assert not section.info
    assert [m.value for m in section.markdown] == [
        "**L0 输入 H 的模长比**",
        "**L0 输入 H 的子空间主夹角余弦**",
    ]
    assert _chart_captions(app) == [
        "**定义**　各区 L0 输入 H 平均 L2 模长除以等权词表嵌入平均模长。  \n"
        "**解读**　`= 1`（虚线）与词表嵌入平均模长一致；`> 1` 高于词表基准；`< 1` 低于词表基准。",
        "**定义**　分别对各区输入 H 与等权词表嵌入中心化，取前 16 主成分子空间的主夹角余弦均值。  \n"
        "**解读**　`→ 1` 主子空间重合；`→ 0` 近似正交（无负值）。",
    ]
    regions = ["系统区", "证据区", "干扰区", "问题区"]
    left, right = section.columns
    for card, metric, formats in (
        (left, "模长比", {"模长比": ".4g", "平均模长": ".4g", "词表均值": ".4g"}),
        (right, "主夹角余弦", {"主夹角余弦": ".4f"}),
    ):
        assert card.proto.show_border
        chart, = card.get("vega_lite_chart")
        assert json.loads(chart.proto.spec)["height"] == 300
        layers, rows = _chart(chart)
        enc = next(layer["encoding"] for layer in layers if layer["mark"]["type"] == "bar")
        assert enc["x"]["field"] == "区域" and enc["x"]["axis"]["gridDash"]
        assert enc["x"]["sort"] == enc["x"]["scale"]["domain"] == regions
        assert enc["xOffset"]["field"] == enc["color"]["field"] == "设置"
        assert enc["xOffset"]["sort"] == [native.short_label, lclm.short_label]
        assert enc["y"]["field"] == metric and enc["y"]["scale"]["zero"]
        assert {t["field"]: t.get("format") for t in enc["tooltip"]} == {
            "设置": None, "区域": None, **formats, "token 数": ",d",
        }
        rules = [layer for layer in layers if layer["mark"]["type"] == "rule"]
        values = {(r["设置"], r["区域"]): r[metric] for r in rows}
        assert (lclm.short_label, "证据区") not in values
        if metric == "模长比":
            assert len(rows) == 7 and values[lclm.short_label, "干扰区"] == 8
            assert len(rules) == 1 and rules[0]["encoding"]["y"]["datum"] == 1
            assert rules[0]["mark"]["strokeDash"]
        else:
            assert len(rows) == 6 and values[native.short_label, "干扰区"] == 0.3
            assert not rules and (lclm.short_label, "干扰区") not in values

    detail, = section.expander
    assert detail.label == "四区明细（sys / ev / di / ques）" and not detail.proto.expanded
    table = detail.dataframe[0].value
    assert table.columns.tolist() == [
        "设置", "词表均值", "sys 模长比", "ev 模长比", "di 模长比", "ques 模长比",
        "sys 余弦", "ev 余弦", "di 余弦", "ques 余弦",
    ]
    columns = json.loads(detail.dataframe[0].proto.columns)
    assert columns["设置"]["pinned"]
    for label in table.columns[1:]:
        assert columns[label]["type_config"]["type"] == "number" and columns[label]["help"]
    assert table["设置"].tolist() == [native.short_label, lclm.short_label, missing.short_label]
    assert table.iloc[0, 1:].tolist() == [4, 0.5, 1, 1.5, 2, 0.1, 0.2, 0.3, 0.4]
    assert table.loc[1, ["ev 模长比", "ev 余弦", "di 余弦"]].isna().all()
    assert table.iloc[2, 1:].isna().all()

    toggle = app.main.checkbox(key="l0_entry_norm_log")
    assert toggle.label == "对数纵轴" and not toggle.value
    toggle.check().run()
    assert not app.exception and len(_chart_captions(app)) == 2
    (rule, bar), _ = _chart(app.get("vega_lite_chart")[0])
    assert rule["encoding"]["y"]["datum"] == 1 and bar["mark"]["type"] == "bar"
    assert bar["encoding"]["y"]["scale"] == {"type": "log", "zero": False, "domainMin": 0.25}
    assert bar["encoding"]["y2"] == {"datum": 0.25}

    app.sidebar.radio[0].set_value("all").run()
    assert not app.exception and not app.get("vega_lite_chart") and not _chart_captions(app)
    assert [card.info[0].value for card in app.main.container[0].columns] == [dashboard.NO_POINTS] * 2
    app.main.checkbox(key="l0_entry_norm_log").uncheck().run()
    assert not app.exception and len(_chart_captions(app)) == 1
    chart, = app.get("vega_lite_chart")
    _, rows = _chart(chart)
    assert len(rows) == 1 and rows[0]["模长比"] == 0
    app.sidebar.radio[0].set_value("guard").run()
    assert not app.exception and not app.dataframe and not app.get("vega_lite_chart")
    assert not _chart_captions(app)
    assert app.main.info[0].value == (
        "当前选中设置尚未接入 exp7p 的 L0 输入残差流（H）数据；"
        "运行 exp7p 并重跑 prepare.py 后自动展示，不与 exp7 旧指标混算。"
    )


def _vector_cohort(paired=False, period=None):
    cos = 0.6 if paired else None
    energy = 2 if paired else 1
    region = {
        "tokens": 256, "total_energy": 4, "mean_energy": energy, "p_global": energy / 4,
        "centered_energy": 4 - energy, "erank_centered": 5, "mean_cos_vs_text": cos,
        "mean_shift_energy_vs_text": 1 if paired else None,
        "total_mse_vs_text_mean": 3 if paired else None,
    }

    def hidden(norm):
        return {r: {**region, "mean_norm": norm, "r_perp": 0.8 if paired else None} for r in REGIONS}

    def projection(rank):
        kv = {
            **region, "erank_centered": rank, "mean_cos_vs_text_concat": 0.9 if paired else None,
            "r_perp_concat": 0.4 if paired else None, "r_perp_head_mean": 0.7 if paired else None,
        }
        rows = {r: kv.copy() for r in REGIONS}
        rows["distractor_soft"].update(
            per_head_p_global=[0.4, 0.6], per_head_erank_centered=[rank, rank],
            per_head_mean_cos_vs_text=[cos, cos], per_head_r_perp=[kv["r_perp_head_mean"]] * 2,
        )
        return rows

    def slots(offset):
        if not period:
            return None
        shares = [((i + offset) % period + 1) / (period * (period + 1)) for i in range(period)]
        return {
            "phase_kind": "icae_segment", "phase_period": period, "tokens": 256,
            "counts": [2] * period, "exposure": [1 / period] * period,
            "between_energy": 1, "within_energy": 1, "between_share": 0.5,
            "mean_shift_energy_vs_text": 1, "total_mse_vs_text_mean": 3,
            "erank_centered": 5, "erank_within_slot": 3,
            "per_slot_variance_share": shares, "per_slot_shift_energy": [2 * period * s for s in shares],
            "per_slot_within_energy": [1] * period, "per_slot_cos_vs_mean": [0.5] * period,
            "per_slot_cos_vs_mean_concat": [0.7] * period,
            "per_slot_cos_vs_text_mean": [None] + [cos] * (period - 1),
        }

    def mlp(i):
        return {
            "m_within_q_p_global": 0.2, "m_norm_max_to_mean": 2,
            "m_last_top10_channel_energy_share": 0.3, "m_all_pos_cos_vs_text_mean": cos,
            "m_last_pos_cos_vs_text_mean": cos, "m_energy_ratio_vs_text": 1 if paired else None,
            "delta_energy_diff_vs_text": 0 if paired else None,
            "x_energy": 10, "m_energy": i + 1, "cross_term": -2, "delta_energy": i - 1,
            "m_norm_mean": 1, "m_norm_max": 2, "m_last_energy": 2,
            "m_last_cross_term": -1, "m_last_delta_energy": 1,
            "m_qmean_pair_cos": 0.3, "m_qmean_erank_centered": 4, "m_qmean_p_global": 0.4,
            "m_qmean_cos_vs_text": cos, "m_last_pair_cos": 0.5, "m_last_erank_centered": 3,
            "m_last_p_global": 0.7, "m_last_cos_vs_text": cos,
        }

    return {
        "questions": 8,
        "l0_hidden": {
            "raw": hidden(1.5), "normed": hidden(2), "raw_slots": slots(1), "normed_slots": slots(2),
        },
        "layers": [
            {"layer": i, "k": projection(i + 2), "v": projection(i + 3),
             "k_slots": slots(i), "v_slots": slots(i + 1), "ques_mlp": mlp(i)}
            for i in range(7)
        ],
    }


def test_vector_decomp_prepare_and_dashboard(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    native, missing, periodic = DEFAULT_SETTINGS[0], DEFAULT_SETTINGS[1], DEFAULT_SETTINGS[-1]
    source, path = tmp_path / "summary.json", tmp_path / "dashboard_data.json"
    write_json(source, _summary((native, missing, periodic), depth=7))
    root = tmp_path / DEFAULT_VECTOR_DECOMP_ROOT
    period = PERIODS[periodic.key]
    full, text = _vector_cohort(paired=True, period=period), _vector_cohort()
    full["layers"].reverse()
    for setting, cohort in ((native, _vector_cohort()), (periodic, full)):
        directory = root / setting.run_relpath
        directory.mkdir(parents=True)
        conditions = {"s_dall_full": {"answerable": cohort}}
        if setting == periodic:
            conditions["s_dall_text"] = {"answerable": text}
        else:
            cohort["l0_hidden"]["raw"]["distractor_soft"]["r_perp"] = float("nan")
        (directory / "vector_decomp.json").write_text(json.dumps({"conditions": conditions}))

    default = prepare.build_dashboard_data(source, path)
    assert all(not group["vector_decomp"] for group in default["cohorts"].values())
    data = prepare.build_dashboard_data(source, path, vector_decomp_root=root)
    assert not data["cohorts"]["guard"]["vector_decomp"]
    records = data["cohorts"]["answerable"]["vector_decomp"]
    assert set(records) == {native.key, periodic.key}
    base, record = records[native.key], records[periodic.key]
    assert not base["has_text"] and base["phase_period"] is base["slot_exposure"] is None
    assert "raw_text" not in base["l0_hidden"] and "v_text" not in base["layers"][0]
    assert base["l0_hidden"]["raw"]["distractor_soft"]["r_perp"] is None
    assert base["l0_hidden"]["normed_slots"] is base["layers"][0]["k_slots"] is None
    assert record["questions"] == 8 and record["has_text"]
    assert (record["phase_kind"], record["phase_period"]) == ("icae_segment", period)
    assert record["slot_exposure"] == [1 / period] * period
    hidden, layers = record["l0_hidden"], record["layers"]
    slot_fields = {
        "between_energy", "within_energy", "between_share", "mean_shift_energy_vs_text",
        "total_mse_vs_text_mean", "erank_centered", "erank_within_slot",
        "per_slot_variance_share", "per_slot_shift_energy", "per_slot_cos_vs_mean",
        "per_slot_cos_vs_text_mean",
    }
    text_fields = (
        "tokens", "total_energy", "mean_energy", "p_global", "centered_energy",
        "erank_centered", "mean_norm",
    )
    for space in ("raw", "normed"):
        assert hidden[space] == full["l0_hidden"][space]
        assert set(hidden[f"{space}_slots"]) == slot_fields
        assert hidden[f"{space}_text"] == {
            region: {f: values[f] for f in text_fields}
            for region, values in text["l0_hidden"][space].items()
        }
    assert [row["layer"] for row in layers] == list(range(7))
    for row, original in zip(layers, reversed(full["layers"]), strict=True):
        assert row["ques_mlp"] == original["ques_mlp"]
        for proj in ("k", "v"):
            assert row[proj] == original[proj]
            assert set(row[f"{proj}_slots"]) == slot_fields
            assert row[f"{proj}_text"] == {
                region: {"p_global": values["p_global"], "erank_centered": values["erank_centered"]}
                for region, values in text["layers"][row["layer"]][proj].items()
            }
    prepare.main(["--summary-path", str(source), "--output-path", str(path)])
    assert "vector_decomp 2 个设置" in capsys.readouterr().out
    assert json.loads(path.read_text()) == data

    app = _app(path)

    def vector_sections():
        return [
            card for card in app.main.container
            if card.subheader and card.subheader[0].value.endswith(" · 纯向量分解")
        ]

    _assert_view_outline(app, 0, [
        "词表基准对比", "均值与方差分解",
    ])
    assert not data["cohorts"]["answerable"]["l0_entry"]
    captions = _chart_captions(app, extra_captions=2)
    l0_section = next(
        card for card in app.main.container
        if card.subheader and card.subheader[0].value == "均值与方差分解"
    )
    assert l0_section.expander[0].label == "干扰区（di）L0 明细表"
    assert not l0_section.expander[0].proto.expanded
    l0, = l0_section.dataframe
    assert l0.value["设置"].tolist() == [native.short_label, periodic.short_label]
    assert l0.value["between_share"].isna().tolist() == [True, False]
    assert l0.value["mean_norm"].tolist() == [1.5, 1.5]
    l0_cols = json.loads(l0.proto.columns)
    assert l0_cols["设置"]["pinned"]
    assert "l0_hidden.raw.distractor_soft.mean_cos_vs_text" in l0_cols["mean_cos_vs_text"]["help"]
    assert [m.value for m in l0_section.markdown] == [
        "**L0 输入 H 的全局均值能量比**",
        "**L0 输入 H 的中心化有效秩**",
        "**L0 干扰区输入 H 均值与 text 的余弦相似度**",
        "**L0 干扰区输入 H 的正交偏置信噪比**",
    ]
    charts = l0_section.get("vega_lite_chart")
    assert len(charts) == 4
    assert "l0_hidden.raw.<region>.p_global" in json.loads(charts[0].proto.spec)["description"]
    bars, _ = _chart(charts[0])
    bar = next(layer["encoding"] for layer in bars if layer["mark"]["type"] == "bar")
    assert bar["y"]["scale"]["zero"]
    assert {"mean_energy", "centered_energy", "total_energy", "tokens"} <= {
        item["field"] for item in bar["tooltip"]
    }
    for chart, ref, field in ((charts[2], 0.0, "mean_cos_vs_text"), (charts[3], 1.0, "r_perp")):
        assert f"l0_hidden.raw.distractor_soft.{field}" in json.loads(chart.proto.spec)["description"]
        di_layers, rows = _chart(chart)
        assert len(rows) == 1 and {row["设置"] for row in rows} == {periodic.short_label}
        assert di_layers[0]["encoding"]["y"]["datum"] == ref
        di_bar = next(layer["encoding"] for layer in di_layers if layer["mark"]["type"] == "bar")
        assert di_bar["x"]["field"] == "设置" and "xOffset" not in di_bar
        assert "区域" not in {item["field"] for item in di_bar["tooltip"]}
    app.main.radio(key="vd_l0_space").set_value("normed")
    app.main.checkbox(key="vd_l0_erank_log").check().run()
    normed_section = next(
        card for card in app.main.container
        if card.subheader and card.subheader[0].value == "均值与方差分解"
    )
    assert not app.exception and app.dataframe[0].value["mean_norm"].tolist() == [2, 2]
    assert [m.value for m in normed_section.markdown] == [
        "**L0 归一化输入 H 的全局均值能量比**",
        "**L0 归一化输入 H 的中心化有效秩**",
        "**L0 干扰区归一化输入 H 均值与 text 的余弦相似度**",
        "**L0 干扰区归一化输入 H 的正交偏置信噪比**",
    ]
    assert "l0_hidden.normed.distractor_soft.mean_cos_vs_text" in (
        json.loads(normed_section.dataframe[0].proto.columns)["mean_cos_vs_text"]["help"]
    )

    _select_view(app, 1).run()
    shallow_titles = [
        "层残差流（H）演化", "L0 干扰区打分与注意力分布", "周期槽位方差分解（ANOVA） · 纯向量分解",
        "L0–L7 V / O 注入与问题区写入", "问题区 MLP 写入分解（ques_mlp） · 纯向量分解",
    ]
    _assert_view_outline(app, 1, shallow_titles)
    assert not data["cohorts"]["answerable"]["exp7p_layers"]
    captions += _chart_captions(app, extra_captions=5)
    slots_section, mlp_section = vector_sections()
    assert slots_section.expander[0].label == "Top-10 槽位明细"
    assert not slots_section.expander[0].proto.expanded
    assert mlp_section.expander[0].label == "单层 MLP 写入明细表"
    assert not mlp_section.expander[0].proto.expanded
    top, = slots_section.dataframe
    mlp, = mlp_section.dataframe
    assert top.value["槽位"].tolist() == list(range(period - 1, period - 11, -1))
    assert top.value["占槽间方差比"].tolist() == pytest.approx((top.value["方差贡献占比"] / 0.5).tolist())
    assert mlp.value["m_energy"].tolist() == [7, 7]
    mlp_cols = json.loads(mlp.proto.columns)
    assert mlp_cols["设置"]["pinned"]
    assert "layers[6].ques_mlp.m_energy" in mlp_cols["m_energy"]["help"]
    assert "layers[0].k_slots.per_slot_variance_share" in json.loads(top.proto.columns)["方差贡献占比"]["help"]
    charts = slots_section.get("vega_lite_chart")
    assert len(charts) == 4 and len(mlp_section.get("vega_lite_chart")) == 6
    assert "layers[i].k_slots.between_share" in json.loads(charts[0].proto.spec)["description"]
    assert "layers[0].k_slots.per_slot_variance_share" in json.loads(charts[2].proto.spec)["description"]
    lines, _ = _chart(charts[2], {"x": "相位槽位"})
    assert {"槽位", "方差贡献占比", "曝光比例"} <= {
        item["field"] for item in lines[-1]["encoding"]["tooltip"]
    }
    _, rows = _chart(charts[3], {"x": "相位槽位"})
    assert len(rows) == 2 * period - 1
    assert "layers[i].ques_mlp.m_energy" in json.loads(
        mlp_section.get("vega_lite_chart")[0].proto.spec
    )["description"]
    lines, _ = _chart(mlp_section.get("vega_lite_chart")[0])
    energy = lines[-1]["encoding"]
    assert energy["y"]["scale"]["type"] == "log"
    assert {"m_energy", "cross_term", "delta_energy", "x_energy"} <= {
        item["field"] for item in energy["tooltip"]
    }
    assert app.main.selectbox(key="vd_slot_setting").options == [periodic.short_label]
    assert app.main.selectbox(key="vd_slot_target").value == "k"
    assert app.main.checkbox(key="vd_mlp_energy_log").value
    app.main.checkbox(key="vd_mlp_maxratio_log").check()
    app.main.radio(key="vd_slot_proj").set_value("v")
    app.main.selectbox(key="vd_slot_target").select("v")
    app.main.slider(key="vd_slot_layer").set_value(3)
    app.main.radio(key="vd_mlp_energy_field").set_value("m_energy_ratio_vs_text")
    app.main.radio(key="vd_mlp_cross_metric").set_value("pair_cos")
    app.main.selectbox(key="vd_mlp_table_layer").select(2).run()
    assert not app.exception
    slots_section, mlp_section = vector_sections()
    assert slots_section.dataframe[0].value["槽位"].iloc[0] == period - 5
    assert mlp_section.dataframe[0].value["m_energy"].tolist() == [3, 3]
    lines, rows = _chart(mlp_section.get("vega_lite_chart")[0])
    assert lines[0]["encoding"]["y"]["datum"] == 1.0
    assert {row["设置"] for row in rows} == {periodic.short_label}
    for target, field in (("raw", "delta_energy"), ("normed", "cross_term")):
        app.main.selectbox(key="vd_slot_target").select(target)
        app.main.radio(key="vd_mlp_energy_field").set_value(field)
        app.main.radio(key="vd_mlp_cross_metric").set_value("erank_centered").run()
        assert not app.exception and not app.main.slider
        assert "vd_mlp_energy_log" not in {cb.key for cb in app.main.checkbox}
        lines, _ = _chart(vector_sections()[1].get("vega_lite_chart")[0])
        assert lines[0]["encoding"]["y"]["datum"] == 0.0

    app.sidebar.checkbox(key=f"setting:{missing.key}").uncheck()
    app.sidebar.checkbox(key=f"setting:{periodic.key}").uncheck().run()
    _assert_view_outline(app, 1, shallow_titles)
    assert [info.value for info in vector_sections()[0].info] == ["当前选中设置均无周期槽位结构。"]

    app.sidebar.checkbox(key=f"setting:{periodic.key}").check()
    app.sidebar.checkbox(key=f"setting:{missing.key}").check()
    _select_view(app, 2).run()
    _assert_view_outline(app, 2, [
        "Key 分布几何 · 区域与层号", "干扰区 RoPE 前 Key 有效秩",
        "干扰区 RoPE 前 Key 均值与 text 余弦", "干扰区 RoPE 前 Key 均值能量比",
        "全层 K / V 均值与方差分解 · 纯向量分解",
    ])
    captions += _chart_captions(app, extra_captions=2)[3:]
    assert len(captions) == 18 and all(c.startswith("**定义**") and "**解读**" in c for c in captions)
    app.main.radio(key="vd_kv_proj").set_value("v")
    app.main.selectbox(key="vd_kv_region").select("evidence_soft")
    for key in ("vd_kv_p_text", "vd_kv_erank_text", "vd_kv_concat", "vd_kv_rperp_log"):
        app.main.checkbox(key=key).check()
    app.run()
    assert not app.exception
    kv_section, = vector_sections()
    charts = kv_section.get("vega_lite_chart")
    assert len(charts) == 4
    for chart in charts[:2]:
        layers, rows = _chart(chart)
        assert len(rows) == 3 * 7
        assert layers[-2]["encoding"]["strokeDash"]["scale"]["range"] == [[], [], [6, 4]]
    for chart, value, field in zip(charts[2:], (0.9, 0.4), ("mean_cos_vs_text_concat", "r_perp_concat"), strict=True):
        assert f"layers[i].v.evidence_soft.{field}" in json.loads(chart.proto.spec)["description"]
        _, rows = _chart(chart)
        assert {r["值"] for r in rows} == {value}

    app.sidebar.checkbox(key=f"setting:{native.key}").uncheck()
    app.sidebar.checkbox(key=f"setting:{periodic.key}").uncheck()
    for index in range(3):
        _select_view(app, index).run()
        assert not app.exception and not app.dataframe
        assert all(
            "· 纯向量分解" not in h.value and h.value != "均值与方差分解"
            for h in app.main.subheader
        )
        assert len(app.get("vega_lite_chart")) == (3 if index == 2 else 0)
        assert all("纯向量" not in info.value for info in app.main.info)


def _exp7p_layer(i, score):
    return {
        "layer": i, "sys_h_cos_vs_l0": 1 - i / 10, "ev_h_cos_vs_l0": 1 - i / 20,
        "di_h_cos_vs_l0": 1 - i / 30, "ques_h_cos_vs_l0": 1 - i / 40,
        "ques_h_norm": score + i, "di_eff": score * 10 + i, "di_eff_bias_only": score - 3,
        "di_v_r_bias_raw": 0.8 - i / 100, "di_v_r_bias_debias_mean": 0.3 - i / 100,
        "di_post_o_norm": 10 + i + score,
        "ques_h_attn_delta_cos_vs_d0": 0.9 - i / 100, "ques_h_mlp_delta_cos_vs_d0": 0.7 - i / 100,
        "ques_h_attn_delta_norm_ratio_vs_d0": 2 + i / 10, "ques_h_mlp_delta_norm_ratio_vs_d0": 1 - i / 10,
    }


def test_shallow_charts_and_phase(tmp_path, capsys):
    native, missing, cr8, cr16 = DEFAULT_SETTINGS[:4]
    shown = (cr8, cr16, DEFAULT_SETTINGS[-1])
    source, exp7p, path = tmp_path / "summary.json", tmp_path / "exp7p.json", tmp_path / "data.json"
    write_json(source, _summary((native, missing, *shown)))
    conditions = {
        f"{native.run_relpath}/s_dall_full": {"cohorts": {"answerable": {"layers": []}}},
        f"{missing.run_relpath}/s_dall_text": {"cohorts": {"answerable": {"layers": [_exp7p_layer(0, 9)]}}},
    }
    geometry = {}
    for score, setting in enumerate(shown):
        run = setting.run_relpath
        conditions[f"{run}/s_dall_full"] = {"cohorts": {"answerable": {
            "layers": [{**_exp7p_layer(i, score), "di_mass": 0.6} for i in reversed(range(10))],
        }}}
        phase = _geometry(setting, 2, True)["distractor_phase_lift"]
        phase["layers"]["0"]["phase_lift"][1] = 5 + score
        geometry[run] = {"conditions": {"s_dall_full": {
            "answerable": {"distractor_phase_lift": phase},
        }}}
    conditions[f"{cr8.run_relpath}/s_dall_text"] = {"cohorts": {"answerable": {
        "layers": [{"layer": 0, "di_eff": 2}],
    }}}
    conditions[f"{cr16.run_relpath}/s_dall_text"] = {"cohorts": {"answerable": {
        "layers": [{"layer": 0, "di_eff": 8}],
    }}}
    conditions[f"{cr8.run_relpath}/s_dall_full"]["cohorts"]["guard"] = {
        "layers": [{"layer": 8, "ques_h_norm": 0}],
    }
    geometry[cr8.run_relpath]["conditions"]["s_dall_full"]["guard"] = {
        "distractor_phase_lift": {"phase_kind": "lclm_window", "layers": {}},
    }
    write_json(exp7p, {"conditions": conditions, "geometry": geometry})
    prepare.main([
        "--summary-path", str(source), "--exp7p-summary-path", str(exp7p),
        "--output-path", str(path), "--l0-hist-root", str(tmp_path),
        "--vector-decomp-root", str(tmp_path),
    ])
    assert " / l0_entry 0 个设置 / exp7p_layers 3 个设置 / exp7p_phase_l0 3 个设置" in capsys.readouterr().out
    groups = json.loads(path.read_text())["cohorts"]
    group = groups["answerable"]
    assert group["spike_l0"] == {}
    assert group["exp7p_layers"] == {
        s.key: [_exp7p_layer(i, score) for i in range(10)] for score, s in enumerate(shown)
    }
    assert group["exp7p_l0_text_di_eff"] == {cr8.key: 2, cr16.key: 8}
    assert group["phase_l0"][missing.key]["phase_period"] == 256
    assert group["phase_l0"][cr8.key]["l0_max_lift"] == 2
    assert set(group["exp7p_phase_l0"]) == {s.key for s in shown}
    assert group["exp7p_phase_l0"][cr8.key] == {
        "phase_kind": "lclm_window", "phase_period": 128, "l0_min_lift": 0.5, "l0_max_lift": 5,
        "di_phase_lift": [0.5, 5, *([1.0] * 126)], "layer_max_lifts": {"0": 5, "1": 3},
    }
    sparse = {**dict.fromkeys(_exp7p_layer(0, 0)), "layer": 8, "ques_h_norm": 0}
    assert groups["guard"]["exp7p_layers"] == {cr8.key: [sparse]}
    assert not groups["guard"]["exp7p_phase_l0"]
    assert groups["all"]["exp7p_layers"] == groups["all"]["exp7p_phase_l0"] == {}

    app = _app(path)
    _select_view(app, 1).run()
    assert not app.exception and not app.dataframe
    assert [item.value for item in app.main.subheader] == [
        "层残差流（H）演化", "L0 干扰区打分与注意力分布", "L0–L7 V / O 注入与问题区写入",
    ]
    assert [item.value for item in app.main.markdown] == [
        "**各层输入 H 的余弦相似度**",
        "**问题区输入 H 的平均模长**",
        "**L0 干扰区有效打分**",
        "**全量偏置与残差增量拆解（注意力加权）**",
        "**L0 干扰区周期槽位相位比**",
        "**干扰区 V 偏置比**",
        "**干扰区 O 投影模长**",
        "**问题区 Attn / MLP 写入方向余弦（相对 D=0）**",
        "**问题区 Attn / MLP 写入模长比（相对 D=0）**",
    ]
    assert [item.value for item in app.main.info] == [
        "尚未补采全量偏置与残差拆解（l0_attn_attr.jsonl），运行 collect_l0_hist.py 并重跑 prepare.py 后自动展示。",
    ]
    sections = [c for c in app.main.container if c.subheader]
    first, second, third = sections
    assert all(c.proto.flex_container.border for c in first.container)
    assert len(first.container) == 2 and not first.info
    assert len(second.columns) == 2 and not second.columns[1].radio and not second.columns[1].caption
    assert len(third.columns) == 4 and all(c.proto.show_border for c in third.columns)
    captions = _chart_captions(app, extra_captions=3)
    assert all(c.startswith("**定义**　") and "  \n**解读**　" in c for c in captions)
    for caption, term in zip(captions, (
        "不去均值", "H_in", "ln(N_di)", "按编码周期 P=128", "逐 KV 头", "o_proj", "ΔH_attn = H_mid", "逐位置平均 L2 模长之比",
    ), strict=True):
        assert term in caption
    for item in [*app.main.subheader, *app.main.markdown, *app.main.caption]:
        assert not any(word in item.value for word in ("排除", "说明", "证明", "驱动", "SDCC", "ICAE", "分叉"))

    grid, norm = first.get("vega_lite_chart")
    config = json.loads(grid.proto.spec)
    VEGA_LITE.validate(config)
    legend, facet = config["vconcat"]
    assert config["background"] == "transparent" and facet["columns"] == 2
    panels = ["系统区", "证据区", "干扰区", "问题区"]
    assert facet["facet"]["field"] == "区域" and facet["facet"]["sort"] == panels
    band, rule, line, point = facet["spec"]["layer"]
    assert band["params"][0]["select"]["fields"] == point["params"][0]["select"]["fields"] == ["层号"]
    assert rule["encoding"]["y"]["datum"] == 0 and rule["mark"]["strokeDash"]
    labels = [s.short_label for s in shown]
    colors = [spec.setting_color(s) for s in shown]
    assert [row["设置"] for row in legend["data"]["values"]] == labels
    enc = line["encoding"]
    assert enc["color"]["field"] == "设置" and enc["color"]["scale"] == {"domain": labels, "range": colors}
    assert enc["x"]["scale"] == {"zero": False, "nice": False}
    assert enc["x"]["axis"] == {"format": "d", "tickMinStep": 1, "labelExpr": "'L' + datum.label"}
    assert enc["y"]["scale"] == {"zero": False}
    assert {t["field"]: t.get("format") for t in point["encoding"]["tooltip"]} == {
        "区域": None, "设置": None, "层号": None, "值": ".4g",
    }
    assert {(r["区域"], r["设置"], r["层号"]): r["值"] for r in _chart_rows(grid, config)} == {
        (panel, label, i): 1 - i / divisor
        for panel, divisor in zip(panels, (10, 20, 30, 40), strict=True)
        for label in labels for i in range(10)
    }
    (line,), rows = _chart(norm)
    assert line["encoding"]["y"]["scale"] == {"zero": False}
    assert line["encoding"]["color"] == enc["color"]
    assert {(r["设置"], r["层号"]): r["值"] for r in rows} == {
        (label, i): score + i for score, label in enumerate(labels) for i in range(10)
    }

    scores, phase = second.get("vega_lite_chart")
    layers, rows = _chart(scores)
    assert _bar(layers)["y"]["field"] == "值" and _bar(layers)["x"]["sort"] == labels
    assert layers[0]["encoding"]["y"]["datum"] == 0 and layers[0]["data"] == {"values": [{}]}
    assert any(layer["mark"].get("text") == "0" for layer in layers)
    assert {(r["设置"], r["指标"]): r["值"] for r in rows} == {
        (label, field): value for score, label in enumerate(labels)
        for field, value in (("di_eff", score * 10), ("di_eff_bias_only", score - 3))
    }
    assert app.main.selectbox[0].options == ["P=64", "P=128"] and app.main.selectbox[0].value == 128
    (rule, line), rows = _chart(phase, {"x": "相位槽位"})
    assert rule["encoding"]["y"]["datum"] == 1 and rule["data"] == {"values": [{}]}
    assert line["encoding"]["y"]["field"] == "di_phase_lift"
    assert len(rows) == 256 and {r["设置"] for r in rows} == {"ICAE 4×", "LCLM 8×"}
    assert {r["di_phase_lift"] for r in rows if r["槽位"] == 1} == {5, 7}

    bias, output, cosine, ratio = third.get("vega_lite_chart")
    (line,), rows = _chart(output)
    assert line["encoding"]["y"]["scale"] == {"zero": True}
    assert line["encoding"]["color"] == enc["color"]
    assert {(r["设置"], r["层号"]): r["值"] for r in rows} == {
        (label, i): 10 + score + i for score, label in enumerate(labels) for i in range(8)
    }
    for chart, suffixes, fields in (
        (bias, ("raw", "debias"), ("di_v_r_bias_raw", "di_v_r_bias_debias_mean")),
        (cosine, ("Attn", "MLP"), ("ques_h_attn_delta_cos_vs_d0", "ques_h_mlp_delta_cos_vs_d0")),
        (ratio, ("Attn", "MLP"), ("ques_h_attn_delta_norm_ratio_vs_d0", "ques_h_mlp_delta_norm_ratio_vs_d0")),
    ):
        layers, rows = _chart(chart)
        *references, line, point = layers
        assert line["mark"]["type"] == "line" and point["mark"]["type"] == "point"
        encoding = line["encoding"]
        assert encoding["x"]["axis"] == enc["x"]["axis"]
        assert encoding["y"]["scale"] == {"zero": chart is bias}
        if chart is bias:
            assert not references and encoding["y"]["axis"]["format"] == ".1~%"
        else:
            rule, = references
            assert rule["mark"]["type"] == "rule" and rule["mark"]["strokeDash"]
            assert rule["encoding"]["y"]["datum"] == 1.0 and rule["data"] == {"values": [{}]}
        domain = [f"{label} · {suffix}" for label in labels for suffix in suffixes]
        assert encoding["color"]["field"] == "序列"
        for channel, styles in (
            (encoding["color"], [color for color in colors for _ in suffixes]),
            (encoding["strokeDash"], [[], [6, 4]] * len(labels)),
            (point["encoding"]["shape"], ["circle", "triangle-up"] * len(labels)),
        ):
            assert channel["scale"] == {"domain": domain, "range": styles}
        legend = json.loads(chart.proto.spec)["layer"][1]
        headers = next(layer["data"]["values"] for layer in legend["layer"] if "data" in layer)
        assert ["".join(h["_legend_tiers"][-1]["lines"]) for h in headers] == labels
        assert ["".join(r["_legend_tiers"][-1]["lines"]) for r in legend["data"]["values"]] == (
            list(suffixes) * len(labels)
        )
        assert {(r["序列"], r["层号"]): r["值"] for r in rows} == {
            (f"{label} · {suffix}", i): _exp7p_layer(i, score)[field]
            for score, label in enumerate(labels) for suffix, field in zip(suffixes, fields, strict=True)
            for i in range(8)
        }

    app.main.selectbox[0].select(64).run()
    assert not app.exception and "按编码周期 P=64" in _chart_captions(app, extra_captions=3)[3]
    _, rows = _chart(app.get("vega_lite_chart")[3], {"x": "相位槽位"})
    assert len(rows) == 64 and {r["设置"] for r in rows} == {"LCLM 16×"}
    assert rows[1]["di_phase_lift"] == 6
    toggle = app.main.checkbox(key="shallow_ques_h_norm_log")
    assert toggle.label == "对数纵轴" and not toggle.value
    toggle.check().run()
    assert not app.exception and "对数纵轴仅显示正值。" in [c.value for c in app.main.caption]
    (line,), rows = _chart(app.get("vega_lite_chart")[1])
    assert line["encoding"]["y"]["scale"] == {"type": "log"}
    assert len(rows) == 29 and min(r["值"] for r in rows) == 1
    eff_mode = second.columns[0].radio(key="l0_eff_mode")
    assert eff_mode.value == "原始有效打分（logit）"
    eff_mode.set_value("相对 di_eff(text) 倍率").run()
    assert not app.exception
    eff_card = [c for c in app.main.container if c.subheader][1].columns[0]
    layers, rows = _chart(eff_card.get("vega_lite_chart")[0])
    assert layers[0]["encoding"]["y"]["datum"] == 1 and layers[0]["data"] == {"values": [{}]}
    assert {(r["设置"], r["指标"]): r["值"] for r in rows} == {
        (cr8.short_label, "di_eff"): pytest.approx(exp(0 - 2)),
        (cr8.short_label, "di_eff_bias_only"): pytest.approx(exp(-3 - 2)),
        (cr16.short_label, "di_eff"): pytest.approx(exp(10 - 8)),
        (cr16.short_label, "di_eff_bias_only"): pytest.approx(exp(-2 - 8)),
    }
    eff_caption = eff_card.caption[0].value
    assert "di_eff_text" in eff_caption and "几何平均" in eff_caption
    ratio_log = eff_card.checkbox(key="l0_eff_ratio_log")
    assert ratio_log.label == "对数纵轴" and not ratio_log.value
    ratio_log.check().run()
    assert not app.exception
    log_layers, _ = _chart([c for c in app.main.container if c.subheader][1].columns[0].get("vega_lite_chart")[0])
    assert log_layers[1]["encoding"]["y"]["scale"]["type"] == "log"
    app.main.checkbox(key="l0_eff_ratio_log").uncheck()
    app.main.radio(key="l0_eff_mode").set_value("原始有效打分（logit）").run()
    app.sidebar.radio[0].set_value("guard").run()
    assert not app.exception and not app.main.selectbox
    assert "当前范围没有正值，使用线性纵轴。" in [c.value for c in app.main.caption]
    norm, = app.get("vega_lite_chart")
    (line,), rows = _chart(norm)
    assert line["encoding"]["y"]["scale"] == {"zero": False}
    assert rows == [{"设置": cr8.short_label, "层号": 8, "值": 0}]
    assert [item.value for item in app.main.info].count(dashboard.NO_POINTS) == 5

    app.sidebar.radio[0].set_value("all").run()
    assert not app.exception and not app.get("vega_lite_chart")
    assert not app.main.checkbox and not app.main.selectbox and not _chart_captions(app, extra_captions=3)
    missing_layers = "当前选中设置尚未接入 exp7p 的逐层数据；运行 exp7p 并重跑 prepare.py 后自动展示。"
    assert [item.value for item in app.main.info if "exp7p" in item.value] == [
        missing_layers,
        "当前选中设置尚未接入 exp7p 的 L0 逐层数据；运行 exp7p 并重跑 prepare.py 后自动展示。",
        missing_layers,
    ]
    app.sidebar.radio[0].set_value("answerable").run()
    app.main.radio(key="l0_eff_mode").set_value("相对 di_eff(text) 倍率")
    app.sidebar.checkbox(key="setting-group:lclm").uncheck().run()
    assert not app.exception
    empty_card = [c for c in app.main.container if c.subheader][1].columns[0]
    assert empty_card.info[0].value == "当前选中设置没有对应的 exp7p `D=all text` 对照，无法计算相对 `di_eff(text)` 倍率。"


def test_l0_spike_distributions_from_records(tmp_path):
    native, lclm = DEFAULT_SETTINGS[:2]
    source, path = tmp_path / "report/summary.json", tmp_path / "dashboard_data.json"
    source.parent.mkdir()
    summary = _summary((native, lclm), depth=2)
    for condition in summary["conditions"].values():
        for name, cohort in condition["cohorts"].items():
            cohort["samples"] = {"answerable": 2, "guard": 1, "all": 3}[name]
    write_json(source, summary)
    cohorts = {"a": "answerable", "b": "answerable", "g": "guard"}

    def record(qid, spans, positions, shares):
        # 两头干扰注意力质量为 3/8 和 1/8，归一化后为 3/4 和 1/4。
        # 末位 T=64010，位置 10 和 63010 恰在分箱边界。
        di = {
            "head_lse": [log(3), log(2)], "eligible_tokens": sum(b - s for s, b in spans),
            "top10_position": positions,
            "top10_logit": [[log(3 * p) for p in shares[0]], [log(2 * p) for p in shares[1]]],
        }
        return {
            "question_id": qid, "cohort": cohorts[qid],
            "regions": {"distractor_soft": spans, "question_suffix": [[64000, 64011]]},
            "layers": [{"layer": 0, "regions": {
                "distractor_soft": di, "question_suffix": {"head_lse": [log(5), log(14)]},
                "evidence_soft": {"head_lse": None},
            }}],
        }

    for setting, peaks in ((native, (0.14, 0.10)), (lclm, (0.08, 0.08))):
        run = tmp_path / setting.run_relpath
        (run / "s_dall_full").mkdir(parents=True)
        write_json(run / "plan.json", {"cohorts": cohorts})
        records = [
            record(
                qid, [[10, 20], [63010, 63020]], [list(range(10, 20)), list(range(63010, 63020))],
                [[peak] + [0.05] * 9, [0.08] + [0.05] * 9],
            )
            for qid, peak in zip(("a", "b"), peaks, strict=True)
        ]
        records.append(record(
            "g", [[11, 12], [63011, 63012]], [[11, 63011], [63011, 11]], [[0.8, 0.2], [0.6, 0.4]],
        ))
        write_jsonl(run / "s_dall_full/records.jsonl", records)

    groups = prepare.build_dashboard_data(source, path, l0_hist_root=tmp_path)["cohorts"]
    answer, guard, combined = (
        groups[c]["spike_l0"][native.key] for c in ("answerable", "guard", "all")
    )
    assert answer["rank_share"] == pytest.approx([0.11] + [0.05] * 9)
    assert answer["rank_cum_share"] == pytest.approx([0.11 + 0.05 * i for i in range(10)])
    assert guard["rank_share"] == pytest.approx([0.75, 0.25] + [None] * 8)
    assert guard["rank_cum_share"] == pytest.approx([0.75, 1.0] + [None] * 8)
    # 第三秩起只有两道可答题贡献，两个直方图始终按三题等权。
    assert combined["rank_share"] == pytest.approx([0.97 / 3, 0.35 / 3] + [0.05] * 8)
    assert combined["rank_cum_share"] == pytest.approx(
        [0.97 / 3] + [0.44 + 0.05 * i for i in range(9)]
    )
    for field, full, short in (
        ("pos_bins", [0.075] * 10 + [0.025] * 10, ([0.5] + [0.0] * 9) * 2),
        ("dist_bins", [0.225, 0.025] + [0.0] * 9 + [0.675, 0.075], [0.5] + [0.0] * 10 + [0.5, 0.0]),
    ):
        assert answer[field] == pytest.approx(full)
        assert guard[field] == pytest.approx(short)
        expected = [(2 * a + b) / 3 for a, b in zip(full, short, strict=True)]
        assert combined[field] == pytest.approx(expected)
        for spike in (answer, guard, combined):
            assert sum(spike[field]) == pytest.approx(1.0)

    app = _app(path)
    _select_view(app, 1).run()
    assert not app.exception and not app.main.radio and not app.get("vega_lite_chart")
    assert all("Top-10" not in item.value for item in [*app.main.markdown, *app.main.subheader])
    assert not _chart_captions(app, extra_captions=3)

    plan = tmp_path / native.run_relpath / "plan.json"
    write_json(plan, {"cohorts": {**cohorts, "g": "answerable"}})
    with pytest.raises(ValueError, match="cohort"):
        prepare.build_dashboard_data(source, path, l0_hist_root=tmp_path)


def test_l0_attn_hist_prepare_and_dashboard(tmp_path):
    native, lclm, missing = DEFAULT_SETTINGS[:3]
    source, path = tmp_path / "report/summary.json", tmp_path / "dashboard_data.json"
    source.parent.mkdir()
    hist_root = tmp_path / "l0_hist"
    write_json(source, _summary((native, lclm, missing), depth=2))
    cohorts = {"a": "answerable", "b": "answerable", "g": "guard"}
    # a 的三个 token 分别占 22%、23%、55%，b 的八个 token 等权。
    a = {
        "question_id": "a", "cohort": "answerable", "distractor_tokens": 3,
        "prob_counts": [0] * 14 + [2, 1], "prob_masses": [0] * 14 + [0.45, 0.55],
        "ratio_counts": [0] * 5 + [2, 1] + [0] * 7,
        "ratio_masses": [0] * 5 + [0.45, 0.55] + [0] * 7,
    }
    b = {
        "question_id": "b", "cohort": "answerable", "distractor_tokens": 8,
        "prob_counts": [0] * 13 + [8, 0, 0], "prob_masses": [0] * 13 + [1, 0, 0],
        "ratio_counts": [0] * 6 + [8] + [0] * 7, "ratio_masses": [0] * 6 + [1] + [0] * 7,
    }
    g = {**a, "question_id": "g", "cohort": "guard"}
    fields = ("prob_counts", "prob_masses", "ratio_counts", "ratio_masses")
    empty = {**g, "distractor_tokens": 0, **dict.fromkeys(fields)}
    for setting, rows in ((native, [a, b, g]), (lclm, [a, empty])):
        run, directory = tmp_path / setting.run_relpath, hist_root / setting.run_relpath
        run.mkdir(parents=True)
        directory.mkdir(parents=True)
        write_json(run / "plan.json", {"cohorts": cohorts})
        write_jsonl(directory / "l0_attn_hist.jsonl", rows)

    prepare.main([
        "--summary-path", str(source), "--output-path", str(path), "--l0-hist-root", str(hist_root),
        "--exp7p-summary-path", str(tmp_path / "missing_exp7p.json"),
        "--vector-decomp-root", str(tmp_path),
    ])
    groups = json.loads(path.read_text())["cohorts"]
    hist = groups["answerable"]["attn_hist_l0"]
    assert list(hist) == [native.key, lclm.key]
    assert hist[native.key] == {
        "question_ids": ["a", "b"], "n_di": [3, 8], **{f: [a[f], b[f]] for f in fields},
    }
    assert list(groups["guard"]["attn_hist_l0"]) == [native.key]
    assert groups["all"]["attn_hist_l0"][native.key]["question_ids"] == ["a", "b", "g"]
    assert groups["all"]["attn_hist_l0"][lclm.key]["question_ids"] == ["a"]

    app = _app(path)
    _select_view(app, 1).run()

    def hist_chart(x_title, scale, unit_bins=None):
        assert not app.exception
        assert not any(s.key == "l0_hist_focus" for s in app.main.selectbox)
        caption, = _chart_captions(app, extra_captions=4)
        assert caption.startswith("**定义**　") and "  \n**解读**　" in caption
        assert "无端帽" in caption and "p10–p90" in caption and "悬停图例" not in caption
        charts = [(c, json.loads(c.proto.spec)) for c in app.get("vega_lite_chart")]
        assert all("vconcat" not in cfg for _, cfg in charts)
        (chart, config), = [(c, cfg) for c, cfg in charts if "p10–p90" in cfg["description"]]
        layers, rows = _chart(chart, {"x": x_title})
        assert len(chart.proto.datasets) == 1
        VEGA_LITE.validate({**config, "datasets": {config["data"]["name"]: rows}})
        assert config["height"] == 320
        plot = config["layer"][0]
        for layer in [plot, *layers]:
            transforms = [json.dumps(t, sort_keys=True) for t in layer.get("transform", [])]
            assert len(transforms) == len(set(transforms))
        calcs = {t["as"] for t in plot["transform"] if "calculate" in t}
        assert {"p10–p90", "min–max", "label_y"} <= calcs
        bar = layers[0]
        assert bar["mark"]["type"] == "bar" and bar["mark"]["fillOpacity"] < 1
        enc = bar["encoding"]
        assert enc["xOffset"]["field"] == "设置"
        assert enc["y"]["field"] == "mean" and enc["y"]["scale"] == scale
        assert {t["field"] for t in enc["tooltip"]} == {
            "设置", "区间", "mean", "p50", "p10–p90", "min–max", "非零题数", "mean_mass",
        }
        assert not any(layer["mark"]["type"] == "tick" for layer in layers)
        rules = [layer for layer in layers if layer["mark"]["type"] == "rule"]
        error, = [rule for rule in rules if "y2" in rule["encoding"]]
        assert error["transform"] == [
            {"filter": {"not": {"param": "legend_hidden", "empty": False}}},
            {"filter": "datum.p90 > datum.p10"},
        ]
        interval = error["encoding"]
        assert interval["y"]["field"] == "p10" and interval["y2"]["field"] == "p90"
        for field in ("xOffset", "opacity", "tooltip"):
            assert interval[field] == enc[field]
        label, = [
            layer for layer in layers
            if layer["mark"]["type"] == "text" and "text" in layer["encoding"]
        ]
        assert label["transform"] == [
            {"filter": {"not": {"param": "legend_hidden", "empty": False}}},
            {"filter": "datum.mean > 0"},
            {"filter": {"or": [
                {"param": "legend_hover", "empty": False},
                {"param": "legend_pin_hover", "empty": False},
            ]}},
        ]
        mean_fmt = next(t["format"] for t in enc["tooltip"] if t["field"] == "mean")
        assert label["encoding"]["xOffset"] == enc["xOffset"]
        assert label["encoding"]["y"]["field"] == "label_y"
        assert label["encoding"]["text"] == {
            "field": "mean", "type": "quantitative", "format": mean_fmt,
        }
        if unit_bins is None:
            assert rules == [error]
        else:
            boundary, = [rule for rule in rules if rule["mark"].get("strokeDash")]
            left, right = unit_bins
            labels = enc["x"]["sort"]
            assert labels[labels.index(left) + 1] == right
            assert boundary["data"] == {"values": [{"区间": right}]}
            x = boundary["encoding"]["x"]
            assert x["field"] == "区间" and x["bandPosition"] == enc["x"]["axis"]["bandPosition"]
        return rows

    section = app.main.container[2]
    assert section.subheader[0].value == "L0 干扰区全量 token 分桶分布与归因"
    assert [c.markdown[0].value for c in section.container] == [
        "**注意力分布**", "**偏置与残差增量拆解**",
    ]
    assert section.info[0].value == (
        "尚未补采偏置与残差增量拆解（l0_attn_attr.jsonl），运行 collect_l0_hist.py 并重跑 prepare.py 后自动展示。"
    )
    rows = hist_chart(
        "干扰区注意力占比区间 p", {"type": "symlog", "constant": 0.1, "zero": True},
    )
    assert len(rows) == 22
    tail = next(r for r in rows if r["设置"] == native.short_label and r["区间"] == "≥20%")
    keys = ("mean", "p10", "p50", "p90", "min", "max", "nonzero", "mean_mass")
    assert [tail[k] for k in keys] == pytest.approx([1.5, 0.3, 1.5, 2.7, 0, 3, 1, 0.5])
    assert tail["非零题数"] == "1 / 2"

    ratio_title = "相对均匀倍率区间 N_di · p"
    app.main.radio(key="l0_hist_x_mode").set_value("相对均匀倍率 N·p")
    app.main.radio(key="l0_hist_y_mode").set_value("注意力贡献占比").run()
    rows = hist_chart(ratio_title, {"zero": True}, ("0.1–1×", "1–10×"))
    assert len(rows) == 20
    lclm_rows = [r for r in rows if r["设置"] == lclm.short_label]
    assert len(lclm_rows) == 10
    assert {r["区间"]: r["mean"] for r in lclm_rows if r["mean"]} == {
        "0.1–1×": 0.45, "1–10×": 0.55,
    }

    app.main.radio(key="l0_hist_y_mode").set_value("token 占比")
    app.main.radio(key="l0_hist_granularity").set_value("细桶")
    app.sidebar.radio[0].set_value("guard").run()
    rows = hist_chart(
        ratio_title, {"type": "symlog", "constant": 1e-4, "zero": True}, ("0.5–1×", "1–2×"),
    )
    assert len(rows) == 14 and {r["设置"] for r in rows} == {native.short_label}
    point = next(r for r in rows if r["区间"] == "0.5–1×")
    assert (point["mean"], point["mean_mass"]) == pytest.approx((2 / 3, 0.45))

    hist_path = hist_root / native.run_relpath / "l0_attn_hist.jsonl"
    plan_path = tmp_path / native.run_relpath / "plan.json"
    write_jsonl(hist_path, [{**a, "cohort": "guard"}])
    with pytest.raises(ValueError, match="cohort"):
        prepare.build_dashboard_data(source, path, l0_hist_root=hist_root)
    for field in fields:
        write_jsonl(hist_path, [{**a, field: a[field][:-1]}])
        with pytest.raises(ValueError, match=field):
            prepare._load_l0_attn_hist(hist_path, plan_path)
    hist_path.write_text(json.dumps({**a, "prob_counts": [float("inf")] * 16}) + "\n")
    with pytest.raises(ValueError, match="prob_counts"):
        prepare._load_l0_attn_hist(hist_path)


def test_l0_attn_attr_prepare_and_dashboard(tmp_path, capsys):
    native, lclm4, lclm8, missing = DEFAULT_SETTINGS[:4]
    source, path = tmp_path / "report/summary.json", tmp_path / "dashboard_data.json"
    source.parent.mkdir()
    summary = _summary((native, lclm4, lclm8, missing), depth=2)
    for cohort in summary["conditions"][f"{lclm4.run_relpath}/s_dall_full"]["cohorts"].values():
        cohort["layers"][0]["mass_distractor_soft"] = None
    write_json(source, summary)
    cohorts = {"a": "answerable", "b": "answerable", "g": "guard"}

    def record(qid, n_di, bins, masses, bias, total):
        row = {
            "question_id": qid, "cohort": cohorts[qid], "distractor_tokens": n_di,
            "all_bias_lift": sum(bias), "all_total_lift": sum(total),
            "all_res_lift": sum(total) - sum(bias),
        }
        for mode, (i, j) in bins.items():
            for field, values in (("masses", masses), ("bias_num", bias), ("total_num", total)):
                column = [0.0] * len(spec.ATTN_HIST_SCHEMES[mode]["fine_labels"])
                column[i], column[j] = values
                row[f"{mode}_{field}"] = column
        return row

    # a 的 25%、75% 合在同一粗桶，b 仅有 62.5% 落入该桶，另外三个 token 各占 12.5%。
    a_bins = {"prob": (14, 15), "ratio": (5, 6)}
    a = record("a", 2, a_bins, (0.25, 0.75), (-0.5, 1.5), (-0.75, 2.25))
    b = record(
        "b", 4, {"prob": (13, 15), "ratio": (5, 7)}, (0.375, 0.625), (0.375, 3.125), (-0.75, 1.25),
    )
    high = record("a", 2, a_bins, (0.25, 0.75), (-2, 6), (-3, 9))
    g = {**a, "question_id": "g", "cohort": "guard"}
    fields = [k for k in a if k.startswith(("prob_", "ratio_"))]
    lifts = ["all_bias_lift", "all_res_lift", "all_total_lift"]
    empty = {**g, "distractor_tokens": 0, **dict.fromkeys(fields + lifts)}
    for setting, rows in ((native, [a, b, empty]), (lclm4, [high, g]), (lclm8, [b])):
        run = tmp_path / setting.run_relpath
        run.mkdir(parents=True)
        write_json(run / "plan.json", {"cohorts": cohorts})
        write_jsonl(run / "l0_attn_attr.jsonl", rows)
    run = tmp_path / native.run_relpath
    write_jsonl(run / "l0_attn_hist.jsonl", [{
        "question_id": "a", "cohort": "answerable", "distractor_tokens": 2,
        "prob_counts": [0] * 14 + [1, 1], "prob_masses": a["prob_masses"],
        "ratio_counts": [0] * 5 + [1, 1] + [0] * 7, "ratio_masses": a["ratio_masses"],
    }])
    prepare.main([
        "--summary-path", str(source), "--output-path", str(path), "--l0-hist-root", str(tmp_path),
        "--exp7p-summary-path", str(tmp_path / "missing_exp7p.json"),
        "--vector-decomp-root", str(tmp_path),
    ])
    assert "attn_attr_l0 3 个设置" in capsys.readouterr().out
    groups = json.loads(path.read_text())["cohorts"]
    attrs = groups["answerable"]["attn_attr_l0"]
    assert list(attrs) == [native.key, lclm4.key, lclm8.key]
    assert attrs[native.key] == {
        "question_ids": ["a", "b"], "n_di": [2, 4], **{f: [a[f], b[f]] for f in fields + lifts},
    }
    assert list(groups["guard"]["attn_attr_l0"]) == [lclm4.key]
    assert groups["all"]["attn_attr_l0"][lclm4.key]["question_ids"] == ["a", "g"]

    app = _app(path)
    _select_view(app, 1).run()
    card = app.main.container[1].columns[1]
    assert card.proto.show_border and card.markdown[0].value == "**全量偏置与残差增量拆解（注意力加权）**"
    mode = card.radio(key="l0_all_attr_mode")
    assert mode.value == "柱状拆解" and mode.options == ["柱状拆解", "二维象限"]
    layers, rows = _chart(card.get("vega_lite_chart")[0])
    assert _bar(layers)["x"]["sort"] == [s.short_label for s in (native, lclm4, lclm8)]
    assert any(layer["encoding"]["y"].get("datum") == 0 for layer in layers)
    bars = {(r["设置"], r["指标"]): r["值"] for r in rows}
    bias_name, res_name = "偏置增量 di_all_bias_lift", "残差增量 di_all_res_lift"
    assert len(bars) == 6
    assert bars[native.short_label, bias_name] == 2.25
    assert bars[native.short_label, res_name] == -1.25
    captions = _chart_captions(app, extra_captions=4)
    assert all(c.startswith("**定义**　") and "  \n**解读**　" in c for c in captions)
    assert "di_all_bias_lift" in captions[0]
    part_mode = app.main.radio(key="l0_attr_part_mode")
    assert part_mode.options == ["堆叠（偏置+残差）", "仅偏置", "仅残差"]
    assert part_mode.value == "堆叠（偏置+残差）"

    def stacked_bins(scheme, coarse):
        assert not app.exception
        section = app.main.container[2]
        assert section.subheader[0].value == "L0 干扰区全量 token 分桶分布与归因"
        hist_card, card = section.container
        assert hist_card.proto.flex_container.border and card.proto.flex_container.border
        assert hist_card.markdown[0].value == "**注意力分布**"
        assert card.markdown[0].value == "**偏置与残差增量拆解**"
        assert len(section.get("vega_lite_chart")) == 2
        chart, = card.get("vega_lite_chart")
        title = "干扰区注意力占比区间 p" if scheme == "prob" else "相对均匀倍率区间 N_di · p"
        hist, _ = _chart(section.get("vega_lite_chart")[0], {"x": title})
        labels = hist[0]["encoding"]["x"]["sort"]
        layout = spec.ATTN_HIST_SCHEMES[scheme]
        expected = [label for label, _ in layout["coarse_groups"]] if coarse else list(layout["fine_labels"])
        assert labels == expected
        assert json.loads(chart.proto.spec)["height"] == 320
        layers, rows = _chart(chart, {"x": title, "y": "增量（logit）"})
        bias_bar, res_bar = [layer for layer in layers if layer["mark"]["type"] == "bar"]
        assert bias_bar["mark"]["fillOpacity"] == 0.88
        assert res_bar["mark"]["fillOpacity"] == 0.25
        assert res_bar["encoding"]["stroke"] == bias_bar["encoding"]["color"]
        x = bias_bar["encoding"]["x"]
        assert x["scale"]["domain"] == x["sort"] == labels
        assert x["axis"] == hist[0]["encoding"]["x"]["axis"]
        lo, hi = bias_bar["encoding"]["y"]["scale"]["domain"]
        assert lo < -3 and hi > 6
        visible = {"filter": {"not": {"param": "legend_hidden", "empty": False}}}
        for bar, part in ((bias_bar, "偏置增量"), (res_bar, "残差增量")):
            assert bar["transform"] == [visible, {"filter": f"datum['分量'] === '{part}'"}]
            enc = bar["encoding"]
            assert enc["xOffset"]["field"] == enc["color"]["field"] == "设置"
            assert enc["y"]["field"] == "y0" and enc["y2"]["field"] == "y1"
            assert enc["y"]["scale"] == {"domain": [lo, hi], "nice": False}
            assert {t["field"] for t in enc["tooltip"]} == {
                "设置", "区间", "偏置增量", "残差增量", "总增量", "mean_mass", "非零题数",
            }
        dot, = [layer for layer in layers if layer["mark"]["type"] == "circle"]
        assert dot["transform"] == [visible, {"filter": "datum['分量'] === '偏置增量' && datum['异号']"}]
        assert dot["encoding"]["y"]["field"] == "总增量"
        assert not {"color", "stroke"} & dot["encoding"].keys()
        for field in ("xOffset", "opacity", "tooltip"):
            assert dot["encoding"][field] == bias_bar["encoding"][field] == res_bar["encoding"][field]
        rules = [layer for layer in layers if layer["mark"]["type"] == "rule"]
        zero, = [rule for rule in rules if rule["encoding"].get("y", {}).get("datum") == 0]
        assert zero["data"] == {"values": [{}]}
        vertical = [rule for rule in rules if "x" in rule["encoding"]]
        if scheme == "ratio":
            boundary, = vertical
            assert boundary["mark"]["strokeDash"] and boundary["encoding"]["x"]["bandPosition"] == 0
            assert boundary["data"] == {"values": [{"区间": "1–10×" if coarse else "1–2×"}]}
        else:
            assert not vertical

        # 逐桶检查同号堆叠与异号双向展开，再以桶的跨题平均质量还原全量柱。
        bins = {}
        settings = (native, lclm4, lclm8)
        assert list(dict.fromkeys(r["设置"] for r in rows)) == [s.short_label for s in settings]
        for setting in settings:
            label = setting.short_label
            setting_rows = [r for r in rows if r["设置"] == label]
            bias = {r["区间"]: r for r in setting_rows if r["分量"] == "偏置增量"}
            res = {r["区间"]: r for r in setting_rows if r["分量"] == "残差增量"}
            assert bias.keys() == res.keys() and len(setting_rows) == 2 * len(bias)
            for bucket, r in bias.items():
                assert r["mean_mass"] > 0
                b, delta = r["增量"], res[bucket]["增量"]
                assert (b, delta) == (r["偏置增量"], r["残差增量"])
                assert b + delta == pytest.approx(r["总增量"], abs=1e-12)
                assert r["异号"] == (b * delta < 0)
                assert (r["y0"], r["y1"]) == (0, b)
                start = 0 if r["异号"] else b
                assert (res[bucket]["y0"], res[bucket]["y1"]) == (start, start + delta)
            for component, metric in ((bias, bias_name), (res, res_name)):
                weighted = sum(r["mean_mass"] * r["增量"] for r in component.values())
                assert weighted == pytest.approx(bars[label, metric], abs=1e-12)
            bins[setting.key] = bias
        _, _, caption = _chart_captions(app, extra_captions=4)
        assert "同号沿同侧堆叠" in caption and "异号从 0 双向展开" in caption
        return bins[native.key]

    bins = stacked_bins("prob", True)
    assert set(bins) == {"10–20%", "≥20%"} and bins["10–20%"]["非零题数"] == "1 / 2"
    tail = bins["≥20%"]
    assert tail["非零题数"] == "2 / 2"
    assert (tail["mean_mass"], tail["增量"], tail["总增量"]) == pytest.approx((13 / 16, 33 / 13, 22 / 13))
    mode.set_value("二维象限").run()
    assert not app.exception
    caption = _chart_captions(app, extra_captions=4)[0]
    assert caption.startswith("**定义**　") and "  \n**解读**　" in caption and "di_mass" in caption
    layers, points = _chart(app.main.container[1].columns[1].get("vega_lite_chart")[0], {
        "x": "全量偏置增量 di_all_bias_lift", "y": "全量残差增量 di_all_res_lift",
    })
    assert {axis for layer in layers for axis, enc in layer["encoding"].items()
            if axis in ("x", "y") and enc.get("datum") == 0} == {"x", "y"}
    bubble = layers[-1]["encoding"]
    assert [bubble[c]["field"] for c in ("x", "y", "size")] == [
        "di_all_bias_lift", "di_all_res_lift", "di_mass",
    ]
    assert {t["field"] for t in bubble["tooltip"]} == {"设置", "di_mass", *(f"di_{f}" for f in lifts)}
    assert {r["设置"] for r in points} == {native.short_label, lclm8.short_label}
    point = next(r for r in points if r["设置"] == native.short_label)
    assert [point[f"di_{f}"] for f in lifts] == [2.25, -1.25, 1] and point["di_mass"] == 0.7
    app.main.radio(key="l0_hist_granularity").set_value("细桶").run()
    assert set(stacked_bins("prob", False)) == {"10–20%", "20–50%", "≥50%"}
    app.main.radio(key="l0_hist_x_mode").set_value("相对均匀倍率 N·p").run()
    assert set(stacked_bins("ratio", False)) == {"0.5–1×", "1–2×", "2–5×"}
    app.main.radio(key="l0_hist_granularity").set_value("粗桶").run()
    assert set(stacked_bins("ratio", True)) == {"0.1–1×", "1–10×"}
    for choice, part, opacity in (("仅偏置", "偏置增量", 0.88), ("仅残差", "残差增量", 0.35)):
        app.main.radio(key="l0_attr_part_mode").set_value(choice).run()
        assert not app.exception
        chart, = app.main.container[2].container[1].get("vega_lite_chart")
        layers, rows = _chart(chart, {"x": "相对均匀倍率区间 N_di · p", "y": "增量（logit）"})
        bar, = [layer for layer in layers if layer["mark"]["type"] == "bar"]
        assert bar["mark"]["fillOpacity"] == opacity
        assert bar["encoding"]["xOffset"]["field"] == "设置"
        assert not any(layer["mark"]["type"] == "circle" for layer in layers)
        assert {r["分量"] for r in rows} == {part}
        assert all(r["y0"] == 0 and r["y1"] == r[part] == r["增量"] for r in rows)
    app.main.radio(key="l0_attr_part_mode").set_value("堆叠（偏置+残差）")
    app.sidebar.radio[0].set_value("guard").run()
    assert not app.exception and app.main.container[1].columns[1].info[0].value == dashboard.NO_POINTS
    section = app.main.container[2]
    assert [c.markdown[0].value for c in section.container] == ["**偏置与残差增量拆解**"]
    assert {r.key for r in section.radio} == {
        "l0_hist_x_mode", "l0_hist_granularity", "l0_attr_part_mode",
    }
    chart, = section.get("vega_lite_chart")
    _chart(chart, {"x": "相对均匀倍率区间 N_di · p", "y": "增量（logit）"})
    _chart_captions(app, extra_captions=4)

    attr_path = run / "l0_attn_attr.jsonl"
    for field, invalid in (
        ("cohort", "guard"), ("distractor_tokens", -1), ("distractor_tokens", 2.5),
        *((f, a[f][:-1]) for f in fields),
        *((f, [float("inf"), *a[f][1:]]) for f in fields),
        *((f, float("nan")) for f in lifts),
    ):
        attr_path.write_text(json.dumps({**a, field: invalid}) + "\n")
        with pytest.raises(ValueError, match=field):
            prepare._load_l0_attn_attr(attr_path, run / "plan.json")


def test_l0_dist_profile_prepare_and_dashboard(tmp_path, capsys):
    native, lclm, missing = DEFAULT_SETTINGS[:3]
    source, path = tmp_path / "report/summary.json", tmp_path / "dashboard_data.json"
    source.parent.mkdir()
    write_json(source, _summary((native, lclm, missing), depth=2))
    a = {
        "question_id": "a", "cohort": "answerable", "distractor_tokens": 3,
        "bin_size": 500, "max_dist": 999, "counts": [2, 1], "masses": [0.25, 0.75],
        "total_sum": [6, 8], "bias_sum": [2, 3],
        "total_attn_sum": [0.75, 6], "bias_attn_sum": [0.25, 2.25],
    }
    b = {
        "question_id": "b", "cohort": "answerable", "distractor_tokens": 1,
        "bin_size": 500, "max_dist": 499, "counts": [1], "masses": [1],
        "total_sum": [10], "bias_sum": None, "total_attn_sum": [10], "bias_attn_sum": None,
    }
    g = {**b, "question_id": "g", "cohort": "guard"}
    fields = ("masses", "total_sum", "bias_sum", "total_attn_sum", "bias_attn_sum")
    empty = {
        **a, "question_id": "e", "distractor_tokens": 0,
        **dict.fromkeys(("max_dist", "counts", *fields)),
    }
    # 四题中两题延伸至 61k，只有一题覆盖 67k 的两个子桶。48 号桶有曝光但质量为零。
    long_rows = []
    for last in (49, 63, 123, 135):
        counts = [int(i in (48, 49, 63, 123, 134, 135)) for i in range(last + 1)]
        tokens = sum(counts)
        masses = [c / (tokens - 1) if i != 48 else 0 for i, c in enumerate(counts)]
        long_rows.append({
            **a, "question_id": str(last), "max_dist": (last + 1) * 500 - 1,
            "distractor_tokens": tokens, "counts": counts, "masses": masses,
            "total_sum": [2 * c for c in counts], "bias_sum": counts,
            "total_attn_sum": [2 * m for m in masses], "bias_attn_sum": masses,
        })
    for setting, rows in ((native, [a, b, empty, g]), (lclm, long_rows)):
        run = tmp_path / setting.run_relpath
        run.mkdir(parents=True)
        write_json(run / "plan.json", {"cohorts": {r["question_id"]: r["cohort"] for r in rows}})
        write_jsonl(run / "l0_dist_profile.jsonl", rows)
    run = tmp_path / native.run_relpath
    dist_path, plan = run / "l0_dist_profile.jsonl", run / "plan.json"
    write_jsonl(run / "l0_attn_hist.jsonl", [{
        "question_id": "b", "cohort": "answerable", "distractor_tokens": 1,
        "prob_counts": [0] * 15 + [1], "prob_masses": [0] * 15 + [1],
        "ratio_counts": [0] * 6 + [1] + [0] * 7, "ratio_masses": [0] * 6 + [1] + [0] * 7,
    }])
    profiles = prepare._load_l0_dist_profile(dist_path, plan)
    assert profiles["answerable"] == {
        "bin_size": 500, "questions": 2, "bias_questions": 1, "total_distractor_tokens": 4,
        "max_dist_median": 749, "max_dist_p10": 549, "max_dist_p90": 949, "max_dist_max": 999,
        "coverage": [2, 1], "counts_sum": [3, 1], "masses_sum": [1.25, 0.75],
        "total_sum": [16, 8], "total_attn_sum": [10.75, 6],
        "bias_counts_sum": [2, 1], "bias_masses_sum": [0.25, 0.75],
        "bias_sum": [2, 3], "bias_attn_sum": [0.25, 2.25],
        "bias_total_sum": [6, 8], "bias_total_attn_sum": [0.75, 6],
    }
    assert profiles["all"]["questions"] == 3 and profiles["all"]["coverage"] == [3, 1]
    assert profiles["guard"]["bias_questions"] == 0 and profiles["guard"]["bias_sum"] == [0]
    prepare.main([
        "--summary-path", str(source), "--output-path", str(path), "--l0-hist-root", str(tmp_path),
        "--exp7p-summary-path", str(tmp_path / "missing_exp7p.json"),
        "--vector-decomp-root", str(tmp_path),
    ])
    assert " / dist_profile_l0 2 个设置" in capsys.readouterr().out
    groups = json.loads(path.read_text())["cohorts"]
    assert list(groups["answerable"]["dist_profile_l0"]) == [native.key, lclm.key]
    for name, profile in profiles.items():
        assert groups[name]["dist_profile_l0"][native.key] == profile

    app = _app(path)
    _select_view(app, 1).run()
    titles = [
        "层残差流（H）演化", "L0 干扰区打分与注意力分布",
        "L0 干扰区全量 token 分桶分布与归因", "L0–L7 V / O 注入与问题区写入",
    ]
    _assert_view_outline(app, 1, titles)

    def profile_cards():
        profile = app.main.container[1].container[0]
        assert profile.proto.flex_container.border
        assert profile.markdown[0].value == "**L0 干扰区全量 token 相对距离剖面**"
        return profile.container

    cards = profile_cards()
    assert [c.markdown[0].value for c in cards] == [
        "**注意力占比剖面**", "**打分波形剖面（偏置 b(Δ)，桶内均匀均值）**",
    ]
    assert all(c.proto.flex_container.border for c in cards)
    assert not cards[1].radio
    for key, default in (
        ("x_range", "0–60k"), ("bin_width", "1k"), ("mass_mode", "桶内注意力占比"),
    ):
        assert app.main.radio(key=f"l0_dist_{key}").value == default
    assert app.main.checkbox(key="l0_dist_show_cutoff").value
    captions = _chart_captions(app, extra_captions=4)
    mass_caption, score_caption, _ = captions
    assert mass_caption.startswith("**定义**　横轴为干扰位置 j 距问题末位 T 的距离 T−j")
    assert "至少半数有效题覆盖" in mass_caption and "  \n**解读**　`↑` 注意力更集中" in mass_caption
    assert score_caption.startswith("**定义**　使用原始未中心化 logit")
    assert "按可见 token 数均匀求平均" in score_caption and "  \n**解读**　`↑` 该距离段相位对齐更强" in score_caption
    assert all("悬停图例" not in c for c in captions)

    def chart(card, metric, xmax, cutoffs, reference=None):
        assert not app.exception
        item, = profile_cards()[card].get("vega_lite_chart")
        layers, rows = _chart(item, {"x": "距问题区末位距离 T−j（token）"})
        line, = [layer for layer in layers if layer["mark"]["type"] == "line"]
        enc = line["encoding"]
        assert line["mark"]["clip"] and line["mark"]["point"]["size"] <= 12
        assert enc["x"]["field"] == "距离k" and enc["x"]["type"] == "quantitative"
        assert enc["x"]["axis"]["labelExpr"] == "datum.value + 'k'"
        assert enc["x"]["scale"] == {"domain": [0, xmax], "nice": False}
        assert enc["y"]["field"] == metric
        if metric == "桶内注意力占比":
            assert enc["y"]["scale"]["zero"] and enc["y"]["axis"]["format"] == ".1%"
        extra = set() if card else {"平均暴露 token", "最远距离中位数"}
        assert {t["field"] for t in enc["tooltip"]} == {"设置", "距离区间", metric, "覆盖题数"} | extra
        rules = [layer for layer in layers if layer["mark"]["type"] == "rule"]
        horizontal = [r for r in rules if "y" in r["encoding"]]
        assert len(horizontal) == int(reference is not None)
        if horizontal:
            assert horizontal[0]["data"] == {"values": [{}]} and horizontal[0]["mark"]["strokeDash"]
            assert horizontal[0]["encoding"]["y"]["datum"] == reference
        vertical = [r for r in rules if "x" in r["encoding"]]
        assert len(vertical) == int(bool(cutoffs))
        if vertical:
            rule, = vertical
            assert "y" not in rule["encoding"] and rule["mark"]["strokeDash"] == [4, 3]
            assert rule["encoding"]["color"] == enc["color"]
            assert rule["transform"][-1] == {"filter": {"field": "距离k", "lte": xmax}}
            assert "_has_visible_pin" in str(rule["transform"][:-1])
            distances = {r["设置"]: r["距离k"] for r in rule["data"]["values"]}
            assert distances == cuts
            assert {k: v for k, v in distances.items() if v <= xmax} == cutoffs
        assert all(r["距离k"] <= xmax for r in rows)
        return {(r["设置"], r["距离k"]): r for r in rows}

    short, long = native.short_label, lclm.short_label
    cuts = {short: 0.749, long: 46.999}
    mass = chart(0, "桶内注意力占比", 60, cuts)
    scores = chart(1, "偏置", 60, cuts, 0)
    assert mass.keys() == scores.keys() == {(short, 0.5), (long, 24.5), (long, 31.5)}
    assert mass[short, 0.5] == {
        "设置": short, "距离k": 0.5, "距离区间": "0–1k", "覆盖题数": "2 / 2",
        "桶内注意力占比": 1, "平均暴露 token": 2, "最远距离中位数": "0.7k",
    }
    assert mass[long, 24.5]["距离区间"] == "24–25k" and mass[long, 24.5]["覆盖题数"] == "4 / 4"
    # 仅 a 有对侧折均值，合并两个子桶后按可见 token 数求平均。
    assert scores[short, 0.5] == {
        "设置": short, "距离k": 0.5, "距离区间": "0–1k", "覆盖题数": "2 / 2", "偏置": pytest.approx(5 / 3),
    }
    app.main.radio(key="l0_dist_x_range").set_value("0–30k").run()
    scores = chart(1, "偏置", 30, {short: 0.749}, 0)
    assert set(scores) == {(short, 0.5), (long, 24.5)}
    assert scores[short, 0.5]["偏置"] == pytest.approx(5 / 3)
    app.main.radio(key="l0_dist_x_range").set_value("全范围").run()
    mass = chart(0, "桶内注意力占比", 70, cuts)
    scores = chart(1, "偏置", 70, cuts, 0)
    assert max(x for _, x in mass) == max(x for _, x in scores) == 61.5
    assert scores[long, 61.5]["覆盖题数"] == "2 / 4" and scores[long, 61.5]["偏置"] == 1
    app.main.checkbox(key="l0_dist_show_cutoff").uncheck()
    app.main.radio(key="l0_dist_mass_mode").set_value("相对均匀倍率")
    app.main.radio(key="l0_dist_bin_width").set_value("0.5k").run()
    mass = chart(0, "相对均匀倍率", 70, {}, 1)
    scores = chart(1, "偏置", 70, {}, 0)
    assert mass[long, 24.25]["距离区间"] == "24.0–24.5k"
    assert mass[long, 24.25]["相对均匀倍率"] == 0 and scores[long, 24.25]["偏置"] == 1
    assert mass[short, 0.25]["相对均匀倍率"] == pytest.approx(1.25 / 3 * 2)
    assert mass[short, 0.75]["相对均匀倍率"] == 1.5
    assert scores[short, 0.25]["偏置"] == 1 and scores[short, 0.75]["偏置"] == 3
    assert _chart_captions(app, extra_captions=4) == captions
    app.sidebar.radio[0].set_value("guard").run()
    _assert_view_outline(app, 1, [titles[0], titles[1], titles[3]])
    assert not app.exception and profile_cards()[1].info[0].value == dashboard.NO_POINTS
    assert not profile_cards()[1].get("vega_lite_chart")
    assert _chart_captions(app, extra_captions=3) == [mass_caption]
    app.sidebar.checkbox(key=f"setting:{native.key}").uncheck().run()
    assert not app.exception and all(r.key != "l0_dist_x_range" for r in app.main.radio)
    assert not _chart_captions(app, extra_captions=3)

    for field, invalid in (
        ("cohort", "guard"), ("bin_size", 0), ("bin_size", 500.0), ("bin_size", True),
        ("distractor_tokens", -1), ("distractor_tokens", 3.0), ("max_dist", -1), ("max_dist", 999.0),
        ("counts", [3]), ("counts", [1, 1]), ("counts", [4, -1]), ("counts", [2, True]),
        ("bias_sum", None), ("bias_attn_sum", None),
        *((f, a[f][:-1]) for f in fields), *((f, [float("nan"), 0]) for f in fields),
    ):
        dist_path.write_text(json.dumps({**a, field: invalid}) + "\n")
        with pytest.raises(ValueError, match=field):
            prepare._load_l0_dist_profile(dist_path, plan)
    for field in ("max_dist", *fields):
        write_jsonl(dist_path, [{**empty, field: a[field]}])
        with pytest.raises(ValueError, match=field):
            prepare._load_l0_dist_profile(dist_path)
    write_jsonl(dist_path, [a, {**empty, "bin_size": 1000}])
    with pytest.raises(ValueError, match="bin_size"):
        prepare._load_l0_dist_profile(dist_path)


@torch.inference_mode()
def test_collect_l0_attention_hist_tiny_model():
    def forbidden(module, _inputs):
        pytest.fail(f"补采不应执行 {module}")

    for kind, window, positions in (
        ("qwen3", None, [4, 5, 7, 8]), ("mistral", 5, [7, 8]), ("mistral", 3, []),
    ):
        model = tiny_model(kind, window=window)
        x = torch.randn(12, model.config.hidden_size)
        native = model(inputs_embeds=x[None], use_cache=False, output_attentions=True)
        weights = native.attentions[0][0, :, -1].double()[:, positions]
        layer = model.model.layers[0]
        blocked = layer.self_attn.v_proj, layer.self_attn.o_proj, layer.mlp, model.model.layers[1]
        for module in blocked:
            module.register_forward_pre_hook(forbidden)
        result = compute_l0_attention_hist(model, x[:9], x[9:], REGION_SPANS, chunk_size=2)
        assert result["eligible_tokens"] == len(positions)
        if not positions:
            for scheme in spec.ATTN_HIST_SCHEMES:
                assert result[f"{scheme}_counts"] is result[f"{scheme}_masses"] is None
            continue
        # 直接从原生注意力矩阵逐头、逐 token 分箱，独立核对分块计算及头间权重。
        total = weights.sum().item()
        for name, scheme in spec.ATTN_HIST_SCHEMES.items():
            counts = [0.0] * len(scheme["fine_labels"])
            masses = [0.0] * len(counts)
            for head in weights.tolist():
                mass = sum(head)
                for attention in head:
                    p = attention / mass
                    value = p if name == "prob" else p * len(positions)
                    index = bisect_right(scheme["fine_edges"], value)
                    counts[index] += mass / total
                    masses[index] += attention / total
            assert result[f"{name}_counts"] == pytest.approx(counts, abs=1e-6)
            assert result[f"{name}_masses"] == pytest.approx(masses, abs=1e-6)

    # 均匀关注 16 个位置应全部计入 1× 右桶，覆盖超过 Top-10 的位置。
    model = tiny_model("qwen3")
    x = torch.zeros(19, model.config.hidden_size)
    regions = {
        "sink_or_system": [], "evidence_soft": [], "distractor_soft": [(0, 16)],
        "question_suffix": [(16, 19)],
    }
    uniform = compute_l0_attention_hist(model, x[:16], x[16:], regions)
    assert uniform["ratio_counts"][6] == pytest.approx(16)
    assert uniform["prob_masses"][12] == pytest.approx(1)
    with pytest.raises(ValueError):
        compute_l0_attention_hist(model.train(), x[:16], x[16:], regions)


@pytest.mark.parametrize("kind,window,positions", [
    ("qwen3", None, [4, 5, 7, 8]), ("mistral", 5, [7, 8]), ("mistral", 3, []),
])
@torch.inference_mode()
def test_collect_l0_attention_attr_matches_bruteforce(kind, window, positions):
    model = tiny_model(kind, window=window).bfloat16()
    x = torch.randn(12, model.config.hidden_size, dtype=torch.bfloat16)
    # 窗前的 4、5 参与拟合，7 只参与可见区打分。分块 [6, 8) 跨过窗口左界 7。
    fit_mask = torch.zeros(9, dtype=torch.bool)
    fit_mask[[4, 5, 8]] = True
    with pytest.raises(ValueError):
        compute_l0_attention_stats(model, x[:9], x[9:], REGION_SPANS, dist_bin_size=0)
    hist, state = compute_l0_attention_stats(
        model, x[:9], x[9:], REGION_SPANS, 2, fit_mask, dist_bin_size=2,
    )
    assert hist["eligible_tokens"] == len(positions)
    layer = model.model.layers[0]
    attn = layer.self_attn
    y = layer.input_layernorm(x)
    q = attn.q_proj(y[-1:]).view(1, -1, attn.head_dim)
    k = attn.k_proj(y).view(len(x), -1, attn.head_dim)
    if kind == "qwen3":
        q, k = attn.q_norm(q), attn.k_norm(k)
    assert state["k_count"] == 3
    torch.testing.assert_close(state["k_sum"], k[[4, 5, 8]].double().sum(0), atol=0, rtol=0)
    mu_k = torch.randn(k.shape[1:], dtype=torch.float64)
    fields = {
        f"{name}_{suffix}": None
        for name in spec.ATTN_HIST_SCHEMES for suffix in ("masses", "bias_num", "total_num")
    }
    empty = {
        "question_id": "q", "cohort": "answerable", "distractor_tokens": len(positions), **fields,
        "all_bias_lift": None, "all_res_lift": None, "all_total_lift": None,
    }
    args = ("q", "answerable", len(positions), state)
    assert finalize_l0_attention_attr(*args, None) == empty
    row = finalize_l0_attention_attr(*args, mu_k)
    profile = collect_l0_hist.finalize_l0_dist_profile(*args, mu_k, dist_bin_size=2)
    no_mu = collect_l0_hist.finalize_l0_dist_profile(*args, None, dist_bin_size=2)
    assert no_mu == {**profile, "bias_sum": None, "bias_attn_sum": None}
    metadata = {
        "question_id": "q", "cohort": "answerable", "distractor_tokens": len(positions),
        "bin_size": 2, "max_dist": len(x) - 1 - min(positions) if positions else None,
    }
    if not positions:
        assert row == empty and state["prob_u"] is state["ratio_u"] is None
        assert profile == {
            **metadata, "counts": None, "masses": None, "total_sum": None, "bias_sum": None,
            "total_attn_sum": None, "bias_attn_sum": None,
        }
        for name in ("counts", "masses", "max", "total_sum", "total_attn_sum", "u_mean", "u_attn"):
            assert state[f"dist_{name}"] is None
        return

    # 整段显式旋转 K，另将同一对侧均值在每个干扰位置直接旋转，逐头逐位置分箱。
    cos, sin = model.model.rotary_emb(x, torch.arange(len(x))[None])
    q_rot, k_rot = apply_rotary_pos_emb(q[None], k[None], cos, sin, unsqueeze_dim=2)
    q_last = q_rot[0, -1].float()
    keys = k_rot[0].float().repeat_interleave(attn.num_key_value_groups, 1)
    scores = (torch.einsum("hd,thd->ht", q_last, keys) * attn.scaling).double()
    if window:
        scores[:, :-window] = -torch.inf
    weights = scores.softmax(-1)[:, positions]
    p = weights / weights.sum(1, keepdim=True)
    weights = weights / weights.sum()
    logits = scores[:, positions]
    _, rotated_mean = apply_rotary_pos_emb(
        mu_k[None, None], mu_k[None, None], cos[:, positions].double(), sin[:, positions].double(),
        unsqueeze_dim=2,
    )
    bias = torch.einsum(
        "hd,thd->ht", q_last.double() * attn.scaling,
        rotated_mean[0].repeat_interleave(attn.num_key_value_groups, 1),
    )
    for name, scheme in spec.ATTN_HIST_SCHEMES.items():
        bins = len(scheme["fine_labels"])
        u = state[f"{name}_u"]
        assert u.shape == (bins, *mu_k.shape) and u.dtype == torch.float64 and u.device.type == "cpu"
        indices = torch.bucketize(
            p if name == "prob" else p * len(positions), p.new_tensor(scheme["fine_edges"]), right=True,
        )
        assert row[f"{name}_masses"] == hist[f"{name}_masses"]
        for field, values in (("bias", bias), ("total", logits)):
            weighted = weights * (values - values.mean(1, keepdim=True))
            expected = [weighted[indices == i].sum().item() for i in range(bins)]
            assert row[f"{name}_{field}_num"] == pytest.approx(expected, abs=1e-12)
            assert sum(expected) == pytest.approx(row[f"all_{field}_lift"], abs=1e-12)
    assert sum(row["prob_bias_num"]) == row["all_bias_lift"]
    assert sum(row["prob_total_num"]) == row["all_total_lift"]
    lifted = row["all_bias_lift"] + row["all_res_lift"]
    assert lifted == pytest.approx(row["all_total_lift"], abs=1e-15)

    # 用绝对位置计算距离，直接累加每个头的原始打分与显式旋转后的偏置。
    bins = metadata["max_dist"] // 2 + 1
    for u in (state["dist_u_mean"], state["dist_u_attn"]):
        assert u.shape == (bins, *mu_k.shape) and u.dtype == torch.float64 and u.device.type == "cpu"
    counts = [0] * bins
    expected = {key: [0.0] * bins for key in (
        "masses", "total_sum", "bias_sum", "total_attn_sum", "bias_attn_sum",
    )}
    head_weights = weights.sum(1).tolist()
    for i, j in enumerate(positions):
        b = (len(x) - 1 - j) // 2
        counts[b] += 1
        for h, w in enumerate(head_weights):
            mass = weights[h, i].item()
            expected["masses"][b] += mass
            for name, values in (("total", logits), ("bias", bias)):
                value = values[h, i].item()
                expected[f"{name}_sum"][b] += w * value
                expected[f"{name}_attn_sum"][b] += mass * value
    assert profile == {
        **metadata, "counts": counts,
        **{key: pytest.approx(values, abs=1e-12) for key, values in expected.items()},
    }
    assert sum(profile["counts"]) == len(positions)
    assert sum(profile["masses"]) == pytest.approx(1, abs=1e-12)
    lift = sum(profile["bias_attn_sum"]) - sum(profile["bias_sum"]) / len(positions)
    assert lift == pytest.approx(row["all_bias_lift"], abs=1e-12)


@pytest.fixture
def l0_run(tmp_path):
    alignment = tmp_path / "alignment.json"
    write_json(alignment, {"questions": {qid: {"core": [0]} for qid in "1234"}})

    def create(name, ratio, ids, **defaults):
        directory = tmp_path / name
        directory.mkdir()
        write_json(directory / "plan.json", {
            "benchmark": "longmemeval", "method": "sdcc", "checkpoint": "tiny", "source": "s",
            "compression": name, "ratio": ratio, "question_ids": list(ids),
            "folds": [list(ids[::2]), list(ids[1::2])], "overlap_hashes": [],
            "cohorts": {qid: "guard" if qid == "2" else "answerable" for qid in ids},
            "args": {
                "model_path": "model", "checkpoint": "weights", "alignment": str(alignment),
                "benchmark_data": str(tmp_path), "chunk_size": 2, **defaults,
            },
        })
        return str(directory)

    return create


@pytest.mark.parametrize("devices,second_ids", [("0", "312"), ("0", "243"), ("0,1", "243")])
@torch.inference_mode()
def test_collect_l0_hist_sdcc_runs(tmp_path, monkeypatch, l0_run, devices, second_ids):
    first = l0_run("auto", None, "312")
    second = l0_run("custom", 0.2, second_ids, model_path="other", checkpoint="elsewhere")
    model, checkpoint = tmp_path / "model", tmp_path / "weights"
    shards, shared, single, launched = [], [], [], []
    if second_ids == "312":
        # 只对第二个目标排除折 1 的唯一干扰会话，折 0 无法获得样本外均值。
        plan = Path(second) / "plan.json"
        digest = _session_hash(Session("today", (Turn("user", "1"),)))
        write_json(plan, {**json.loads(plan.read_text()), "overlap_hashes": [digest]})

    def assembler(data, questions, source):
        shards.append(list(questions))

        def assemble(qid, distractors):
            assert distractors == "all" and qid in questions
            sessions = tuple(Session("today", (Turn("user", text),)) for text in ("core", qid))
            return LongMemEvalInput(sessions, qid, "today"), [0, int(qid)]

        return assemble

    class Backend(TinyBackend):
        def history(self, idx, ratio):
            # 用干扰槽数区分目标，保留真实的读端拼接和 L0 直方图计算。
            size = 4 if ratio is None else 2
            slots = self.decoder.get_input_embeddings()(4 * idx + torch.arange(size))
            metadata = {"session_slot_spans": {0: (0, 1), idx: (1, size)}} if ratio else {}
            return SoftHistory(slots.double(), {0: (0, 1)}, [], metadata)

        def encode_ratios(self, texts, order, core, ratios):
            shared.append((order[1], tuple(ratios)))
            return [self.history(order[1], ratio) for ratio in ratios]

        def encode(self, texts, order, core, cache, ratio):
            single.append((order[1], ratio))
            return self.history(order[1], ratio)

    backend = Backend()

    def load(method, model_path, checkpoint_path, *_):
        assert (method, Path(model_path), Path(checkpoint_path)) == ("sdcc", model, checkpoint)
        return backend

    def launch(command, env):
        # 仅替换进程启动，按实际 worker 命令读写分片。
        launched.append(env["CUDA_VISIBLE_DEVICES"])
        assert command[3] == collect_l0_hist.__name__
        shard = collect_l0_hist.main(command[4:])
        assert shard.with_name(f"attr_{command[-1]}.pt").is_file()
        for line in shard.read_text().splitlines():
            assert json.loads(line).keys() == {"target", "record"}
        return nullcontext(SimpleNamespace(poll=lambda: 0))

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    monkeypatch.setattr(collect_l0_hist, "_session_assembler", assembler)
    monkeypatch.setattr(collect_l0_hist, "load_backend", load)
    monkeypatch.setattr(collect_l0_hist, "subprocess", SimpleNamespace(Popen=launch))
    runs = [first, second] if devices == "0" else [first, "--run-dir", second]
    paths = collect_l0_hist.main([
        "--run-dir", *runs, "--output-root", str(tmp_path), "--model-path", str(model),
        "--checkpoint", str(checkpoint),
    ])
    assert launched == ([] if devices == "0" else ["0", "1"])
    union = "312" if second_ids == "312" else "3124"
    assert shards == ([list(union)] if devices == "0" else [["3", "2"], ["1", "4"]])
    assert shared == [(int(q), (None, 0.2)) for q in "312" if q in second_ids]
    assert single == ([] if second_ids == "312" else [(1, None), (4, 0.2)])
    root = tmp_path / "longmemeval/sdcc/tiny"
    assert paths == [root / name / "l0_attn_hist.jsonl" for name in ("auto_s", "custom_s")]
    for path, ids, count in zip(paths, ("312", second_ids), (3, 1), strict=True):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [row["question_id"] for row in rows] == list(ids)
        cohorts = ["guard" if q == "2" else "answerable" for q in ids]
        assert [row["cohort"] for row in rows] == cohorts
        assert all(row["distractor_tokens"] == count for row in rows)
        attr_path = path.with_name("l0_attn_attr.jsonl")
        attrs = [json.loads(line) for line in attr_path.read_text().splitlines()]
        dist_path = path.with_name("l0_dist_profile.jsonl")
        profiles = [json.loads(line) for line in dist_path.read_text().splitlines()]
        for row, attr, profile in zip(rows, attrs, profiles, strict=True):
            metadata = {"question_id", "cohort", "distractor_tokens"}
            assert row.keys() == metadata | {"prob_counts", "prob_masses", "ratio_counts", "ratio_masses"}
            assert attr.keys() == metadata | {
                "prob_masses", "prob_bias_num", "prob_total_num", "ratio_masses", "ratio_bias_num",
                "ratio_total_num", "all_bias_lift", "all_res_lift", "all_total_lift",
            }
            for field in metadata:
                assert profile[field] == attr[field] == row[field]
            assert profile["bin_size"] == spec.DIST_PROFILE_BIN_SIZE == 500
            assert profile["counts"] == [count]
            assert profile["masses"] == pytest.approx([1.0], abs=1e-12)
            assert len(profile["total_sum"]) == len(profile["total_attn_sum"]) == 1
            qid = row["question_id"]
            if count == 1 and second_ids == "312" and qid in "32":
                assert row["prob_masses"] is not None
                assert all(v is None for k, v in attr.items()
                           if k.startswith(("prob_", "ratio_", "all_")))
                assert profile["bias_sum"] is profile["bias_attn_sum"] is None
                assert profile["total_sum"] == pytest.approx(profile["total_attn_sum"], abs=1e-12)
                continue
            lift = profile["bias_attn_sum"][0] - profile["bias_sum"][0] / count
            assert lift == pytest.approx(attr["all_bias_lift"], abs=1e-12)
            for name in spec.ATTN_HIST_SCHEMES:
                assert attr[f"{name}_masses"] == row[f"{name}_masses"]
                assert sum(attr[f"{name}_bias_num"]) == pytest.approx(attr["all_bias_lift"])
                assert sum(attr[f"{name}_total_num"]) == pytest.approx(attr["all_total_lift"])
            assert attr["all_res_lift"] == attr["all_total_lift"] - attr["all_bias_lift"]
            if count == 3:
                # 双卡时两折恰好分居不同 worker。直接用对侧题的干扰槽投影拟合 K 均值。
                lm = backend.decoder
                layer = lm.model.layers[0]
                attn = layer.self_attn
                other = "32" if qid == "1" else "1"
                slots = torch.cat([backend.history(int(q), None).slots[1:] for q in other])
                keys = attn.k_proj(layer.input_layernorm(slots.float())).view(len(slots), 1, -1)
                mu_k = attn.k_norm(keys).double().mean(0)
                history = backend.history(int(qid), None)
                history.slots = history.slots.float()
                inputs = backend.prepare(history, qid, 0)
                _, state = compute_l0_attention_stats(lm, *inputs, chunk_size=2)
                expected = finalize_l0_attention_attr(qid, row["cohort"], count, state, mu_k)
                assert attr["prob_bias_num"] == pytest.approx(expected["prob_bias_num"], abs=1e-6)


def test_collect_l0_hist_validates_all_runs_before_loading(tmp_path, monkeypatch, l0_run):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(collect_l0_hist, "load_backend", lambda *_: pytest.fail("loaded model"))
    first, second = l0_run("one", None, "12"), l0_run("two", 0.2, "12")
    args = ["--output-root", str(tmp_path), "--run-dir", first]
    with pytest.raises(SystemExit):
        collect_l0_hist.main([*args, str(tmp_path / "missing")])
    plan_path = Path(second) / "plan.json"
    plan = json.loads(plan_path.read_text())
    for field in ("folds", "overlap_hashes"):
        write_json(plan_path, {k: v for k, v in plan.items() if k != field})
        with pytest.raises(ValueError, match=field):
            collect_l0_hist.main([*args, second])
    for change, message in (
        ({"folds": [["1", "2"]]}, "folds"),
        ({"folds": [["1"], ["1", "2"]]}, "folds"),
        ({"folds": [["1"], []]}, "folds"),
        ({"folds": [["1"], ["2", "3"]]}, "folds"),
        ({"overlap_hashes": None}, "overlap_hashes"),
        ({"method": "icae"}, "(?i)sdcc"),
        ({"benchmark": "other"}, "benchmark"),
        ({"checkpoint": "other"}, "checkpoint"),
        ({"source": "oracle"}, "source"),
        ({"args": {**plan["args"], "model_path": "other"}}, "--model-path"),
        ({"args": {**plan["args"], "checkpoint": "other"}}, "--checkpoint"),
        ({"args": {**plan["args"], "alignment": "other"}}, "alignment"),
        ({"args": {**plan["args"], "benchmark_data": "other"}}, "benchmark_data"),
        ({"args": {**plan["args"], "chunk_size": 4}}, "chunk_size"),
        ({"lclm_mode": "full_context"}, "lclm_mode"),
        ({"enc_window": 512}, "enc_window"),
        ({"cohorts": {**plan["cohorts"], "1": "guard"}}, "cohort"),
        ({"compression": "one"}, "duplicate output"),
    ):
        write_json(plan_path, {**plan, **change})
        with pytest.raises(ValueError, match=message):
            collect_l0_hist.main([*args, second, "--overwrite"])

    write_json(plan_path, plan)
    root = tmp_path / "longmemeval/sdcc/tiny"
    (root / "two_s").mkdir(parents=True)
    for filename in ("l0_attn_hist.jsonl", "l0_attn_attr.jsonl", "l0_dist_profile.jsonl"):
        existing = root / "two_s" / filename
        existing.write_text("keep")
        with pytest.raises(FileExistsError, match="--overwrite"):
            collect_l0_hist.main([*args, second])
        assert existing.read_text() == "keep" and not (root / "one_s" / filename).exists()
        existing.unlink()


def test_geometry_windows_region_and_layer_range(report):
    app = _app(report)
    _select_view(app, 2).run()
    assert not app.exception
    assert app.main.caption[0].value == (
        "区域切换作用于有效秩与均值能量比两张图；层号范围作用于下方全部三张图。"
    )
    captions = _chart_captions(app)
    rank_text, cosine_text, energy_text = captions
    assert "中心化 Key 协方差奇异值谱的指数有效秩" in rank_text
    assert "仅在干扰区定义" in cosine_text and "D=all text" in cosine_text
    assert "公共均值方向所占 Key 总能量的比例" in energy_text
    assert all(text.endswith("浅橙色带标示 L1–L6，浅蓝色带标示 L22–L29。") for text in captions)
    assert app.main.radio[0].options == ["干扰区 (distractor / di)", "证据区 (evidence / ev)"]
    assert app.main.radio[0].value == "di"
    assert app.main.slider[0].value == (0, 30)
    rank, cosine, energy = map(_chart, app.get("vega_lite_chart"))
    for layers, rows in (rank, cosine, energy):
        bands = [layer["encoding"] for layer in layers if layer["mark"]["type"] == "rect"]
        assert [(b["x"]["datum"], b["x2"]["datum"]) for b in bands] == [
            (0.5, 6.5), (21.5, 29.5),
        ]
        assert {r["层号"] for r in rows} == set(range(31))
    assert rank[0][-1]["encoding"]["y"]["field"] == "di_k_erank"
    assert energy[0][-1]["encoding"]["y"]["field"] == "di_k_p_global"
    assert cosine[0][-1]["encoding"]["y"]["field"] == "di_k_cos"
    app.main.radio[0].set_value("ev")
    app.main.slider[0].set_range(21, 30).run()
    assert not app.exception
    assert _chart_captions(app) == captions
    rank, cosine, energy = map(_chart, app.get("vega_lite_chart"))
    for layers, rows in (rank, cosine, energy):
        assert sum(layer["mark"]["type"] == "rect" for layer in layers) == 1
        assert {r["层号"] for r in rows} == set(range(21, 31))
    assert rank[0][-1]["encoding"]["y"]["field"] == "ev_k_erank"
    assert energy[0][-1]["encoding"]["y"]["field"] == "ev_k_p_global"
    assert cosine[0][-1]["encoding"]["y"]["field"] == "di_k_cos"
    assert {r["ev_k_erank"] for r in rank[1] if r["层号"] == 24} == {44}
    assert {r["ev_k_p_global"] for r in energy[1] if r["层号"] == 24} == {0.64}
    app.sidebar.radio[0].set_value("all").run()
    assert not app.exception and len(app.get("vega_lite_chart")) == 2


def test_counterfactual_dumbbells_and_table(report):
    app = _app(report)
    _select_view(app, 3).run()
    assert not app.exception
    captions = _chart_captions(app, extra_captions=2)
    assert app.main.caption[0].value == (
        "固定同题证据区，仅将干扰区替换为等长纯文本；实心圆为 full，空心圈为 text，"
        "仅绘制有配对的设置。对照上排上游与下排下游的同步回落，可验证异常由软压缩干扰表示触发。"
    )
    assert captions == [metric["caption"] for metric in spec.COUNTERFACTUAL_SPECS]
    details = ("有效打分明显回落", "纯文本常规水平", "方向余弦显著回升", "模长比回落至 1×")
    for text, detail in zip(captions, details, strict=True):
        assert text.startswith("替换为纯文本后")
        assert detail in text
    assert app.main.caption[-1].value == "表中保留全部设置，Δ = text − full；缺失值留空。"
    charts = app.get("vega_lite_chart")
    values = [(6, 0), (0.59, 0.53), (0.93, 0.99), (2.3, 1.7)]
    for chart, (full, text) in zip(charts, values, strict=True):
        layers, rows = _chart(chart)
        assert len(rows) == 8 and "原生基线" not in {r["设置"] for r in rows}
        icae = next(r for r in rows if r["设置"] == "ICAE 4×")
        observed = [icae[f] for f in ("full", "text", "差值")]
        assert observed == pytest.approx([full, text, text - full])
        rule = next(layer["encoding"] for layer in layers if layer["mark"]["type"] == "rule")
        assert (rule["x"]["field"], rule["x2"]["field"]) == ("full", "text")
        points = [layer for layer in layers if layer["mark"]["type"] in ("point", "circle")]
        assert {p["encoding"]["x"]["field"]: p["mark"]["filled"] for p in points} == {
            "full": True, "text": False,
        }
        for point in points:
            assert {"full", "text", "差值"} <= {t["field"] for t in point["encoding"]["tooltip"]}
    detail, = app.main.expander
    assert detail.label == "数值对照表" and not detail.proto.expanded
    table = app.dataframe[0].value.set_index("设置")
    columns = json.loads(app.dataframe[0].proto.columns)
    for metric in spec.COUNTERFACTUAL_SPECS:
        for suffix in ("full", "text", "Δ"):
            label = f"{metric['short_title']} · {suffix}"
            assert label in table.columns
            assert columns[label]["type_config"]["type"] == "number"
            assert metric["full_name"] in columns[label]["help"]
    assert table.loc["ICAE 4×", "L0 di_eff · Δ"] == -6
    assert table.loc["原生基线", "L0 di_eff · full"] == -2
    assert table["L0 di_eff · text"].isna().sum() == 1


def _check_bundle(bundle):
    assert [item["key"] for item in bundle] == FIGURE_KEYS
    assert [item["section"] for item in bundle] == FIGURE_SECTIONS
    for item in bundle:
        assert item["title"] and item["caption"]
        png = item["png_bytes"]
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", png[16:24]) == (item["width_px"], item["height_px"])
        assert ElementTree.fromstring(item["svg_text"]).tag == "{http://www.w3.org/2000/svg}svg"


def test_figure_bundle_filtered_content_and_style(report):
    data = json.loads(report.read_text())
    style = mpl.rcParams.copy()
    keys = ["icae_cr4", "sdcc_r0125"]
    bundle = figures.render_figure_bundle(data, "guard", keys, dpi=72)
    _check_bundle(bundle)
    assert data == json.loads(report.read_text())
    assert mpl.rcParams.copy() == style
    for item in bundle:
        svg = item["svg_text"]
        assert "不可答题" in svg and "ICAE 4×" in svg and "SDCC 8×" in svg
        assert "原生基线" not in svg and "LCLM 4×" not in svg
    entry, scoring, injection, geometry, pairs = (item["svg_text"] for item in bundle)
    for name in ("di_norm_ratio", "5.00×", "di_vocab_angle", "84.0°", "di_cos_to_l0", "0.970"):
        assert name in entry
    for name in (
        "di_eff", "di_beff", "di_top10_bias_lift", "di_top10_res_lift", "di_c10",
        "di_mass", "di_jensen_gap", "P=128", "L0 di_phase_lift 峰值 2.00×", "槽位 1: 2.00×",
    ):
        assert name in scoring
    for name in ("di_v_raw", "0.590", "di_v_debias", "0.053", "di_o_norm"):
        assert name in injection
    for name in ("di_k_erank", "ev_k_erank", "L22–L29 di_k_cos", "L22–L29 di_k_p_global"):
        assert name in geometry
    assert "Δ" in pairs
    for letter, metric in zip("abcd", spec.COUNTERFACTUAL_SPECS, strict=True):
        assert f"({letter})  {metric['group_role']} · {metric['short_title']}" in pairs
    for delta in ("-6.00", "-0.060", "+0.060", "-0.60"):
        assert delta in pairs

    _, lclm = figures.render_shallow_k_scoring(data, setting_keys=["lclm_cr4"], dpi=72)
    assert "P=256" in lclm and "P=128" not in lclm and "槽位 1: 2.00×" in lclm


def test_single_layer_without_text_or_phase(tmp_path):
    native = DEFAULT_SETTINGS[0]
    source, path = tmp_path / "summary.json", tmp_path / "dashboard_data.json"
    write_json(source, _summary([native], depth=1, cohorts=["guard"]))
    exp7p = tmp_path / "exp7p.json"
    write_json(exp7p, {"conditions": {f"{native.run_relpath}/s_dall_full": {
        "cohorts": {"guard": {"layers": [_exp7p_layer(0, 1)]}},
    }}})
    data = prepare.build_dashboard_data(source, path, l0_hist_root=tmp_path, exp7p_summary_path=exp7p)
    group = data["cohorts"]["guard"]
    assert not group["phase_l0"] and not group["counterfactual"][native.key]["has_text"]
    row = group["overview"][native.key]
    assert row["l06_di_v_raw"] == pytest.approx(0.48)
    for key in ("l6_di_o_norm", "l16_di_k_erank", "l2229_ev_k_erank", "l1_q_cos",
                "l7_q_norm_ratio"):
        assert row[key] is None
    bundle = figures.render_figure_bundle(data, "guard", dpi=72)
    _check_bundle(bundle)
    assert "所选设置无固定周期相位记录" in bundle[1]["svg_text"]
    assert bundle[4]["svg_text"].count("没有同题 text 对照") == 1
    app = _app(path)
    assert app.sidebar.radio[0].options == ["不可答题"]
    _select_view(app, 1).run()
    assert not app.exception and not app.main.selectbox and len(app.get("vega_lite_chart")) == 7
    assert not group["exp7p_phase_l0"] and all("相位比" not in m.value for m in app.main.markdown)
    for chart in app.get("vega_lite_chart")[-4:]:
        _, rows = _chart(chart)
        assert {r["层号"] for r in rows} == {0}
    _select_view(app, 2).run()
    assert not app.exception and not app.main.slider
    _select_view(app, 3).run()
    assert not app.exception and not app.get("vega_lite_chart") and app.main.info


def test_save_figures_and_cli(report, tmp_path):
    output, cli = tmp_path / "bundle", tmp_path / "cli"
    paths = figures.save_figures(json.loads(report.read_text()), output, dpi=72)
    names = {f"{key}.{ext}" for key in FIGURE_KEYS for ext in ("png", "svg")}
    assert set(paths) == {output / name for name in names}
    figures.main([
        "--input-path", str(report), "--output-dir", str(cli), "--cohort", "guard", "--dpi", "72",
    ])
    for directory, cohort in ((output, "可答题"), (cli, "不可答题")):
        assert {p.name for p in directory.iterdir()} == names
        for key in FIGURE_KEYS:
            assert (directory / f"{key}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert cohort in (directory / f"{key}.svg").read_text()


def test_preview_writes_only_on_export(report, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = _app(report)
    app.sidebar.checkbox(key="setting-group:lclm").uncheck()
    _select_view(app, 4).run(timeout=60)
    assert not app.exception and len(app.get("image")) == len(FIGURE_KEYS)
    assert [item.value for item in app.main.markdown] == [
        f"### {section}" for section in dict.fromkeys(FIGURE_SECTIONS)
    ]
    assert _chart_captions(app) == [item["caption"] for item in figures.FIGURE_SPECS]
    assert app.main.radio[0].value == "180 DPI（快速预览）"
    app.main.radio[0].set_value("300 DPI（高清校验）").run(timeout=60)
    assert not app.exception and len(app.get("image")) == len(FIGURE_KEYS)
    assert _chart_captions(app) == [item["caption"] for item in figures.FIGURE_SPECS]
    assert sum("300 DPI" in item.value for item in app.caption) == len(FIGURE_KEYS)
    assert not DEFAULT_FIGURES_DIR.exists()
    app.main.button[0].click().run(timeout=60)
    assert not app.exception and str(DEFAULT_FIGURES_DIR) in app.success[0].value
    assert {p.name for p in DEFAULT_FIGURES_DIR.iterdir()} == {
        f"{key}.{ext}" for key in FIGURE_KEYS for ext in ("png", "svg")
    }
    for key in FIGURE_KEYS:
        svg = (DEFAULT_FIGURES_DIR / f"{key}.svg").read_text()
        assert "ICAE 4×" in svg and "LCLM 4×" not in svg


def test_dashboard_script():
    script = Path(dashboard.__file__).parent / "scripts/dashboard.sh"
    assert script.is_file() and os.access(script, os.X_OK)
    assert "tmp/upstream_mechanisms/dashboard.py" in script.read_text()


def test_collect_l0_hist_imports_without_dashboard_deps():
    blocked = ("dotenv", "streamlit", spec.__name__)
    code = (
        f"import sys; sys.modules.update({{k: None for k in {blocked!r}}}); "
        "import latent_working_memory.v3_3.exploration.tmp.upstream_mechanisms.collect_l0_hist"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


@pytest.mark.parametrize("module", [dashboard, vector_decomp_view, spec, figures, prepare])
def test_no_prepare_pyplot_or_streamlit_magic(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    docs = {
        node.body[0] for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for forbidden in ("prepare", "pyplot", "collect_l0_hist", "collect_vector_decomp"):
                assert forbidden not in ast.unparse(node)
        if module is not prepare and isinstance(node, ast.Call):
            assert "build_dashboard_data" not in ast.unparse(node.func)
        if isinstance(node, ast.Expr) and node not in docs:
            assert isinstance(node.value, (ast.Call, ast.Yield, ast.YieldFrom)), ast.unparse(node)
