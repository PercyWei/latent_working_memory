"""从独立的 exp7 题池到离线统计与只读看板。"""

import ast
from importlib.resources import files
import json
from math import log
import os
from pathlib import Path
import struct

import jsonschema
import matplotlib as mpl
from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest

from benchmarks.io import write_json, write_jsonl
from latent_working_memory import dashboard_charts
from latent_working_memory.dashboard_charts import PIN_ICON_PATH
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe import summarize
from latent_working_memory.v3_3.exploration.tmp.downstream_dynamics import (
    DEFAULT_DASHBOARD_DATA_PATH,
    DEFAULT_EXTRACT_PATH,
    DEFAULT_FIGURES_DIR,
    dashboard,
    figures,
    prepare,
    spec,
)
from latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.spec import (
    DEEP_VIEW_KEYS,
    DEFAULT_SETTINGS,
    OUTCOME_COLORS,
    OUTCOME_LABELS,
    classify_outcome,
    setting_color,
)


STRENGTH = {"hit": 4, "tie": 4, "low": 1, "zero": 0, "guard": 1}
COHORTS = {key: "guard" if key == "guard" else "answerable" for key in STRENGTH}
WINDOW = "L22–L29"
FIGURE_KEYS = [
    "fig1_three_stage_spectrum", "fig2_deep_retrieval_and_outcomes", "fig3_layer_retrieval_window",
]
SCHEMA = json.loads(
    files("altair.vegalite.v6.schema").joinpath("vega-lite-schema.json").read_text(encoding="utf-8")
)
VEGA_LITE = jsonschema.validators.validator_for(SCHEMA)(SCHEMA)
EMPTY_STATS = {
    "n": 0, "min": None, "p10": None, "p25": None, "p50": None, "p75": None,
    "p90": None, "max": None, "mean": None,
}


def _layer(i, strength, baseline):
    # 两头的归一化分母不同。L24 改变历史质量，使逐层 E/H 均值区别于总量之比。
    e = strength / 2 if i == 24 else strength
    h = (4 if i == 24 else 6) if strength else 0
    q = 2 if 22 <= i < 36 else 3
    if baseline:
        q, h = 3 + strength / 4, e
    sink, d = 10 - h - q, h - e
    di = {
        "tokens": 16, "eligible_tokens": 16, "head_lse": [log(d), log(2 * d)],
        "head_mean_logit": [log(d / 16), log(d / 8)], "head_c10": [0.625] * 2,
        "head_r_eff": [1.0] * 2, "top10_position": [list(range(6, 16))] * 2,
        "top10_logit": [[log(d / 16)] * 10, [log(d / 8)] * 10],
        "top10_bias_logit": None, "head_lse_bias_only": None,
        **dict.fromkeys(summarize.DI_METRICS),
    } if d else None
    return {
        "layer": i,
        "q_norm": 1.0,
        "q_cosine_vs_d0": None if baseline else 0.9 - strength / 10 - i / 100,
        "q_norm_ratio_vs_d0": None if baseline else 1 + strength / 10 + i / 100,
        "regions": {
            "sink_or_system": {"tokens": 2, "head_lse": [log(sink + 0.5), log(2 * sink - 1)]},
            "evidence_soft": {"tokens": 4, "head_lse": [log(e), log(2 * e)]} if e else None,
            "distractor_soft": di,
            "question_suffix": {"tokens": 2, "head_lse": [log(q - 0.5), log(2 * q + 1)]},
        },
    }


def _record(qid, cohort, depth, baseline=False):
    layers = [_layer(i, STRENGTH[qid], baseline) for i in range(depth)]
    tokens = {name: region["tokens"] if region else 0
              for name, region in layers[0]["regions"].items()}
    return {"question_id": qid, "cohort": cohort, "region_tokens": tokens, "layers": layers}


def _write_run(root, setting, cohorts, depth, with_d0=True):
    run = root / "exp7" / setting.run_relpath
    (run / "s_dall_full").mkdir(parents=True)
    write_json(run / "plan.json", {"cohorts": cohorts})
    write_jsonl(run / "s_dall_full/records.jsonl", (
        _record(qid, cohort, depth) for qid, cohort in cohorts.items()
    ))
    if with_d0:
        (run / "s_d0_full").mkdir()
        write_jsonl(run / "s_d0_full/records.jsonl", (
            _record(qid, cohorts[qid], depth, True) for qid in reversed(cohorts)
        ))
    if setting.details_relpath:
        details = root / setting.details_relpath
        details.parent.mkdir(parents=True)
        write_jsonl(details, (
            {"question_id": qid, "reference": 0 if qid == "zero" else "参考" * 90,
             "hypothesis": {"zero": "", "guard": "NO Information Available!"}.get(qid, "答" * 220),
             "autoeval_label": {"label": qid == "hit"}}
            for qid in reversed(cohorts)
        ))
    if setting.exp1_records_relpath:
        write_jsonl(root / setting.exp1_records_relpath, (
            {"question_id": qid, "budget_repetition": qid == "low"} for qid in cohorts
        ))


def test_settings_and_paths():
    root = Path("artifacts/v3-3/exploration/tmp/downstream_dynamics")
    assert DEFAULT_DASHBOARD_DATA_PATH == root / "dashboard_data.json"
    assert DEFAULT_EXTRACT_PATH == root / "probe_extract.json"
    assert [s.key for s in DEFAULT_SETTINGS] == [
        "native_full", "lclm_cr4", "lclm_cr8", "lclm_cr16", "sdcc_r00625",
        "sdcc_r0125", "sdcc_r025", "icae_cr4", "sdcc_dynamic",
    ]
    assert tuple(sorted(DEFAULT_SETTINGS, key=lambda s: s.spectrum_order)) == DEFAULT_SETTINGS
    assert len({setting_color(s) for s in DEFAULT_SETTINGS}) == 9


def test_extract_matches_probe_and_uses_independent_plans(tmp_path):
    native, lclm = DEFAULT_SETTINGS[:2]
    _write_run(tmp_path, native, {"hit": "answerable"}, 1)
    _write_run(tmp_path, lclm, {"hit": "guard", "zero": "guard"}, 3, with_d0=False)
    path = tmp_path / "extract.json"
    result = prepare.extract_probe_data(tmp_path / "exp7", path)
    assert result == json.loads(path.read_text())
    runs = result["settings"]
    assert set(runs) == {"native_full", "lclm_cr4"}
    assert [q["cohort"] for q in runs[native.key]["questions"]] == ["answerable"]
    questions = runs[lclm.key]["questions"]
    assert {q["question_id"]: q["cohort"] for q in questions} == {"hit": "guard", "zero": "guard"}
    fields = [*(f"mass_{name}" for name in REGIONS), "q_cosine_vs_d0", "q_norm_ratio_vs_d0"]
    for q in questions:
        raw = _record(q["question_id"], "guard", 3)
        assert q["history_tokens"] == (20 if q["question_id"] == "hit" else 0)
        assert q["d0_mass_question_suffix"] is None
        for layer in raw["layers"]:
            metrics = summarize._layer_metrics(layer, {6, 21}, 23)
            for field in fields:
                value = q[field][layer["layer"]]
                assert value == pytest.approx(metrics[field], abs=1e-6)
                assert round(value, 6) == value

    data = prepare.build_dashboard_data(path, tmp_path / "dashboard.json", repo_root=tmp_path)
    (short,) = data["cohorts"]["answerable"]["questions"]
    assert short["l1_cos"] == 0.5 and short["l7_norm"] == 1.4
    assert short["deep_dq"] == pytest.approx(-0.1)
    assert all(q["deep_dq"] is None for q in data["cohorts"]["guard"]["questions"])
    assert all(not q["deep"] for q in data["cohorts"]["all"]["questions"])
    write_json(tmp_path / "exp7" / native.run_relpath / "plan.json", {"cohorts": {"hit": "guard"}})
    with pytest.raises(ValueError, match="plan.json"):
        prepare.extract_probe_data(tmp_path / "exp7", path)


@pytest.mark.parametrize(("detail", "record", "expected"), [
    (None, {"first_eos": True}, "unlabeled"),
    ({"autoeval_label": {"label": True}}, {"budget_repetition": True}, "correct"),
    ({"hypothesis": ""}, {"budget_repetition": True, "first_eos": True}, "repeat"),
    ({"hypothesis": "  "}, None, "empty"),
    ({"hypothesis": "a"}, {"first_eos": True, "template_refusal": True}, "empty"),
    ({"hypothesis": "unknown"}, {"template_refusal": True}, "no_info"),
    ({"hypothesis": "NO Information Available!"}, None, "no_info"),
    ({"hypothesis": "x " * 39}, None, "wrong_ans"),
    ({"hypothesis": "x " * 40}, None, "repeat"),
    ({"hypothesis": "x " * 40}, {"budget_repetition": False}, "wrong_ans"),
    ({"hypothesis": "a b c d e f g h " * 5 + "a b"}, None, "wrong_ans"),
])
def test_classify_outcome_precedence_and_repetition_threshold(detail, record, expected):
    assert classify_outcome(detail, record) == expected


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    root = tmp_path_factory.mktemp("dynamics")
    for setting in DEFAULT_SETTINGS:
        _write_run(root, setting, COHORTS, 37)
    extract = root / "extract.json"
    path = root / "dashboard_data.json"
    prepare.extract_probe_data(root / "exp7", extract)
    data = prepare.build_dashboard_data(extract, path, repo_root=root)
    assert data == json.loads(path.read_text())
    json.dumps(data, allow_nan=False)
    return path


def test_question_pairing_and_offline_statistics(report):
    groups = json.loads(report.read_text())["cohorts"]
    assert {c: g["samples"] for c, g in groups.items()} == {
        "all": 45, "answerable": 36, "guard": 9,
    }
    group = groups["answerable"]
    key = "icae_cr4"
    questions = {q["question_id"]: q for q in group["questions"] if q["setting_key"] == key}
    assert {qid: q["outcome"] for qid, q in questions.items()} == {
        "hit": "correct", "tie": "wrong_ans", "low": "repeat", "zero": "empty",
    }
    hit = questions["hit"]
    assert 0 < len(hit["reference_preview"]) <= 120
    assert 0 < len(hit["hypothesis_preview"]) <= 180
    assert hit["l1_cos"] == pytest.approx(0.49)
    assert hit["l7_norm"] == pytest.approx(1.47)
    assert hit["deep_dq"] == pytest.approx(-0.2)
    assert set(hit["deep"]) == set(DEEP_VIEW_KEYS)
    assert hit["deep"]["L24"] == pytest.approx({"e": 0.2, "eh": 0.5})
    assert hit["deep"][WINDOW] == pytest.approx({"e": 0.375, "eh": 31 / 48}, abs=1e-6)
    assert questions["zero"]["deep"][WINDOW] == {"e": 0, "eh": None}
    assert questions["zero"]["reference_preview"] == "0"
    assert all(-0.24 <= q["jitter"] <= 0.24 for q in group["questions"])
    assert len({q["jitter"] for q in questions.values()}) > 1
    assert group["stage_summaries"][key]["l1_cos"]["p50"] == pytest.approx(0.64)
    assert group["stage_summaries"][key]["outcome_counts"]["repeat"] == 1
    layers = group["layer_quantiles"][key]
    assert [row["layer"] for row in layers] == list(range(37))
    assert layers[24]["eh_mean"] == pytest.approx(0.375)
    assert layers[24]["eh_p50"] == 0.5
    assert layers[24]["e_p25"] == pytest.approx(0.0375)
    assert group["deep_box_summaries"][WINDOW]["e"][key] == pytest.approx({
        "n": 4, "min": 0, "max": 0.375,
        "p10": 0.028125, "p25": 0.0703125, "p50": 0.234375, "p75": 0.375,
        "p90": 0.375, "mean": 0.2109375,
    }, abs=1e-6)
    assert group["deep_box_summaries"][WINDOW]["eh"][key]["n"] == 3
    outcome = group["outcome_summaries"][key]["correct"]
    assert outcome["count"] == 1 and outcome["share"] == 0.25
    assert outcome["deep"]["L24"]["eh_p50"] == 0.5
    assert outcome["deep"][WINDOW]["e_mean"] == 0.375
    assert set(outcome["stages"]) == {"l1_cos", "l7_norm", "deep_dq"}
    for metric, stats in outcome["stages"].items():
        assert stats["n"] == 1 and stats["min"] == stats["max"] == hit[metric]
    assert group["outcome_summaries"][key]["empty"]["deep"][WINDOW]["eh"] == EMPTY_STATS
    assert group["outcome_summaries"][key]["no_info"]["stages"]["deep_dq"] == EMPTY_STATS
    wrong = group["outcome_summaries"]["lclm_cr4"]["wrong_ans"]
    assert wrong["count"] == 2 and wrong["share"] == 0.5
    assert wrong["stages"]["l1_cos"] == pytest.approx({
        "n": 2, "min": 0.49, "p10": 0.52, "p25": 0.565, "p50": 0.64, "p75": 0.715,
        "p90": 0.76, "max": 0.79, "mean": 0.64,
    })
    deep = wrong["deep"]["L24"]
    for metric, lo, hi in (("e", 0.05, 0.2), ("eh", 0.125, 0.5)):
        stats = deep[metric]
        assert stats["n"] == 2
        assert (stats["min"], stats["max"]) == pytest.approx((lo, hi))
        for field in ("mean", "p50"):
            assert stats[field] == deep[f"{metric}_{field}"] == pytest.approx((lo + hi) / 2)
    # 答对题相对三道负例两胜一平，E/H 排除 H=0 的负例。
    assert group["setting_auc"][key] == pytest.approx(
        {"e": 5 / 6, "eh": 0.75, "l1_cos": 1 / 6, "l7_norm": 5 / 6}, abs=1e-6,
    )
    assert set(group["setting_auc"]["native_full"].values()) == {None}
    assert set(groups["guard"]["setting_auc"][key].values()) == {None}
    assert group["ccdf"][WINDOW]["e"][key] == [[0, 0.75], [0.09375, 0.5], [0.375, 0]]
    for view in group["ccdf"].values():
        for metric in view.values():
            for points in metric.values():
                for (x0, p0), (x1, p1) in zip(points, points[1:]):
                    assert x0 < x1 and 1 >= p0 >= p1 >= 0


def test_missing_detail_excluded_from_auc_and_region_token_source(tmp_path):
    setting = DEFAULT_SETTINGS[7]
    ids = {"hit": "answerable", "tie": "answerable", "low": "answerable"}
    _write_run(tmp_path, setting, ids, 25)
    run = tmp_path / "exp7" / setting.run_relpath
    rows = [_record(qid, cohort, 25) for qid, cohort in ids.items()]
    rows[0]["region_tokens"]["distractor_soft"] = 30
    del rows[1]["region_tokens"]
    write_jsonl(run / "s_dall_full/records.jsonl", rows)
    write_jsonl(tmp_path / setting.details_relpath, [
        {"question_id": "low", "hypothesis": "wrong"},
        {"question_id": "hit", "hypothesis": "right", "autoeval_label": {"label": True}},
    ])
    path = tmp_path / "probe.json"
    probe = prepare.extract_probe_data(tmp_path / "exp7", path)
    first, second, _ = probe["settings"][setting.key]["questions"]
    assert (first["history_tokens"], second["history_tokens"]) == (34, 20)
    baseline = _record("hit", "answerable", 25, baseline=True)
    for i, layer in enumerate(baseline["layers"]):
        expected = summarize._layer_metrics(layer, set(), 7)["mass_question_suffix"]
        assert first["d0_mass_question_suffix"][i] == pytest.approx(expected, abs=1e-6)
    data = prepare.build_dashboard_data(path, tmp_path / "data.json", repo_root=tmp_path)
    group = data["cohorts"]["answerable"]
    assert group["questions"][1]["outcome"] == "unlabeled"
    assert group["outcome_summaries"][setting.key]["unlabeled"]["count"] == 1
    assert group["setting_auc"][setting.key]["e"] == 1.0


def _app(path):
    app = AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.tmp.downstream_dynamics.dashboard "
        f"import main\nmain(['--input-path', {str(path)!r}])"
    ).run()
    assert not app.exception
    return app


def test_dashboard_reads_only_precomputed_data_and_tracks_file_changes(
    report, tmp_path, monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("看板调用了离线准备脚本")

    monkeypatch.setattr(prepare, "extract_probe_data", forbidden)
    monkeypatch.setattr(prepare, "build_dashboard_data", forbidden)
    path = tmp_path / "data.json"
    app = _app(path)
    assert any("extract" in m.value and "merge" in m.value for m in app.info)
    assert not path.exists()
    data = json.loads(report.read_text())
    # 使用不同于逐题中位数的标记值，检查看板直接展示离线汇总。
    stats = data["cohorts"]["answerable"]["stage_summaries"]["native_full"]["l1_cos"]
    stats["p50"] = 0.12345
    write_json(path, data)
    app.sidebar.button[0].click().run()
    assert not app.exception and app.dataframe[0].value["L1 余弦"].iloc[0] == 0.12345
    stat = path.stat()
    for value, mtime in [(0.54321, stat.st_mtime_ns + 1_000_000_000),
                         (0.5, stat.st_mtime_ns + 1_000_000_000)]:
        stats["p50"] = value
        write_json(path, data)
        os.utime(path, ns=(mtime, mtime))
        app.run()
        assert not app.exception and app.dataframe[0].value["L1 余弦"].iloc[0] == value


def test_prepare_cli_and_single_cohort(tmp_path):
    _write_run(tmp_path, DEFAULT_SETTINGS[0], {"guard": "guard"}, 23, with_d0=False)
    probe = tmp_path / "probe.json"
    report = tmp_path / "dashboard.json"
    extract_args = ["--exp7-root", str(tmp_path / "exp7")]
    merge_args = ["--output-path", str(report), "--repo-root", str(tmp_path)]
    common = ["--extract-path", str(probe)]
    prepare.main(["extract", *common, *extract_args])
    prepare.main(["merge", *common, *merge_args])
    groups = json.loads(report.read_text())["cohorts"]
    prepare.main(["all", *common, *extract_args, *merge_args])
    assert json.loads(report.read_text())["cohorts"] == groups
    app = _app(report)
    assert app.sidebar.radio[1].options == ["不可答题", "全部"]
    app.sidebar.radio[0].set_value(dashboard.VIEWS[2]).run()
    assert not app.exception and app.selectbox[0].options == [WINDOW, "L22"]


def test_no_history_keeps_zero_evidence_and_omits_undefined_ratios(tmp_path):
    setting = DEFAULT_SETTINGS[1]
    _write_run(tmp_path, setting, {"zero": "answerable"}, 30)
    extract = tmp_path / "probe.json"
    report = tmp_path / "data.json"
    prepare.extract_probe_data(tmp_path / "exp7", extract)
    group = prepare.build_dashboard_data(extract, report, tmp_path)["cohorts"]["all"]
    assert group["ccdf"][WINDOW]["e"][setting.key] == [[0, 0]]
    assert group["ccdf"][WINDOW]["eh"][setting.key] == []
    assert group["deep_box_summaries"][WINDOW]["eh"][setting.key] == EMPTY_STATS
    app = _app(report)
    app.sidebar.radio[0].set_value(dashboard.VIEWS[2]).run()
    app.main.radio[0].set_value("E/H").run()
    assert not app.exception and not app.get("vega_lite_chart")
    assert app.dataframe[-1].value["题号"].tolist() == ["zero"]


def test_sidebar_and_stage_order(report):
    app = _app(report)
    cards = [
        el for el in app.sidebar if el.type == "flex_container" and el.proto.flex_container.border
    ]
    assert [card.markdown[0].value for card in cards] == [
        "**数据概览**", "**看板视图**", "**题群**", "**设置**",
    ]
    assert cards[0].button[0].label == "刷新数据"
    assert app.sidebar.radio[0].options == [
        "三阶段关键特征分布（L1 → L7 → 深层 ΔQ）",
        "跨层证据检索演进（中位数与分位带）",
        "深层检索分布与作答结局（L22–L29 / L24）",
        "静态展示图预览（论文 / 报告用图）",
    ]
    assert app.sidebar.radio[1].options == ["可答题", "不可答题", "全部"]
    assert app.sidebar.radio[1].value == "answerable"
    assert [cb.label for cb in app.sidebar.checkbox] == [
        "Full-context", "ICAE 4×", "**LCLM**（3/3）", "**SDCC**（4/4）",
    ]
    assert app.dataframe[0].value["设置"].tolist() == [s.short_label for s in DEFAULT_SETTINGS]
    assert OUTCOME_LABELS["unlabeled"] == "参考基线"
    assert app.dataframe[0].value["参考基线"].tolist() == [4] + [0] * 8
    for method in ("lclm", "sdcc"):
        app.sidebar.button(key=f"setting-toggle:{method}").click().run()
    assert [cb.label for cb in app.sidebar.checkbox][3:] == [
        "cr4", "cr8", "cr16", "**SDCC**（4/4）",
        "ratio0.25", "ratio0.125", "ratio0.0625", "dynamic",
    ]
    app.sidebar.checkbox(key="setting-group:lclm").uncheck().run()
    assert all(not app.sidebar.checkbox(key=f"setting:lclm_cr{r}").value for r in (4, 8, 16))
    assert app.dataframe[0].value["题数"].tolist() == [4] * 6
    app.sidebar.checkbox(key="setting:sdcc_r025").uncheck()
    app.sidebar.radio[1].set_value("guard").run()
    assert not app.exception and app.dataframe[0].value["题数"].tolist() == [1] * 5
    app.sidebar.button(key="setting-clear-all").click().run()
    assert not app.exception and app.main.info and not app.get("vega_lite_chart")


def _check_axes(group):
    for layer in group["layer"]:
        if "layer" in layer:
            _check_axes(layer)
        for axis in ("x", "y"):
            channel = layer.get("encoding", {}).get(axis, {})
            if "field" in channel or "datum" in channel:
                assert channel["title"] is None


def _chart(chart, height=320):
    spec = json.loads(chart.proto.spec)
    VEGA_LITE.validate(spec)
    assert spec["height"] == height
    assert spec["config"]["view"]["stroke"] is None
    assert "横轴" in spec["description"] and "纵轴" in spec["description"]
    plot, legend = spec["layer"]
    _check_axes(plot)
    icon, main, pin = legend["layer"][-3:]
    assert icon["mark"]["type"] == "point" and icon["mark"]["shape"] == PIN_ICON_PATH
    assert icon["mark"]["size"] == 110 and icon["mark"]["xOffset"] == -11
    assert icon["encoding"]["fillOpacity"]["value"] == 0
    assert icon["encoding"]["strokeOpacity"]["value"] == 0
    assert (main["name"], pin["name"]) == ("series_hit", "pin_hit")
    assert main["mark"]["fill"] == pin["mark"]["fill"] == "transparent"
    assert main["mark"]["x2Offset"] == -22
    assert (pin["mark"]["xOffset"], pin["mark"]["x2Offset"]) == (-20, -2)
    assert pin["encoding"]["tooltip"]["value"] == "单击锁定 / 取消凸显"
    params = {
        p["name"]: p["select"]["on"] for layer in legend["layer"] for p in layer.get("params", [])
    }
    assert params == {
        "legend_hover": "@series_hit_marks:pointerover", "legend_hidden": "@series_hit_marks:click",
        "legend_pin_hover": "@pin_hit_marks:pointerover", "legend_pinned": "@pin_hit_marks:click",
    }
    calculate, aggregate = plot["transform"]
    assert calculate["as"] == "_visible_pin"
    assert "legend_pinned" in calculate["calculate"] and "legend_hidden" in calculate["calculate"]
    assert aggregate == {
        "joinaggregate": [{"op": "max", "field": "_visible_pin", "as": "_has_visible_pin"}]
    }
    for layer in plot["layer"]:
        enc = layer.get("encoding", {})
        if "color" in enc:
            color = enc["color"]
            cells = legend["data"]["values"]
            assert [cell[color["field"]] for cell in cells] == color["scale"]["domain"]
            test = enc["opacity"]["condition"]["test"]
            assert "datum._has_visible_pin" in test and all(param in test for param in params)
            assert "legend_hidden" in str(layer["transform"])
    dataset = next(d for d in chart.proto.datasets if d.name == spec["data"]["name"])
    rows = open_stream(dataset.data.data).read_all().to_pylist()
    return plot["layer"], rows


def _check_distribution_captions(app, count):
    sections = [
        el for el in app.main if el.type == "flex_container" and el.proto.flex_container.border
        and el.subheader and el.subheader[0].value.startswith(("阶段 ", "深层逐题分布"))
    ]
    assert len(sections) == count
    for section in sections:
        assert [child.type for child in section.children.values()][:2] == ["subheader", "caption"]
        (caption,) = section.caption
        assert caption.value.startswith(
            "列顶胶囊为整体中位数 (p50)，白菱形为均值，灰箱 p25–p75，竖须 p10–p90。"
            "悬停列顶胶囊或列内空白看整体统计，悬停或钉住单个图例结局查看该结局题数、中位数与全距。"
        )
        if section.subheader[0].value.startswith("阶段 3"):
            assert "ΔQ" in caption.value and "D=all − D=0" in caption.value
            assert "跨层均值" in caption.value and "缺少 D=0 时留空" in caption.value


def _check_distribution(layers):
    background = layers[0]
    assert background["mark"] == {"type": "rect", "fill": "#64748b"}
    assert background["params"] == [{
        "name": "col_hover",
        "select": {
            "type": "point", "fields": ["设置"], "on": "pointerover",
            "clear": "pointerout", "toggle": False,
        },
    }]
    hit = background["encoding"]
    assert hit["y"] == {"value": 0} and hit["y2"] == {"value": {"expr": "height"}}
    assert hit["fillOpacity"] == {
        "condition": {"param": "col_hover", "empty": False, "value": 0.06}, "value": 0,
    }
    boxes = background["data"]["values"]
    assert [row["x_pos"] for row in boxes] == list(range(9))
    for i, row in enumerate(boxes):
        assert row[hit["x"]["field"]] == i - 0.46 and row[hit["x2"]["field"]] == i + 0.46
        assert row["短标注"] == f"中位 {row['中位数']}"

    whisker, box, median, scatter, diamond, annotations = layers[-6:]
    assert [item["encoding"]["y"]["field"] for item in layers[-6:-1]] == [
        "p10", "p25", "p50", "值", "mean",
    ]
    assert whisker["encoding"]["y2"]["field"] == "p90"
    assert box["encoding"]["y2"]["field"] == "p75"
    assert median["mark"]["type"] == "rule" and median["mark"]["strokeWidth"] == 2.8
    assert scatter["mark"]["type"] == "point" and scatter["encoding"]["opacity"]["value"] == 0.08
    assert diamond["mark"]["type"] == "point" and diamond["mark"]["shape"] == "diamond"
    assert diamond["mark"]["size"] == 56 and diamond["mark"]["strokeWidth"] == 1.6
    assert (diamond["mark"]["fill"], diamond["mark"]["stroke"]) == ("#ffffff", "#1e293b")
    tooltip = box["encoding"]["tooltip"]
    assert hit["tooltip"] == diamond["encoding"]["tooltip"] == tooltip
    assert [t.get("title", t["field"]) for t in tooltip] == [
        "设置", "题数", "中位数 (p50)", "均值", "IQR (p25–p75)", "p10–p90", "全距 (min–max)",
    ]
    assert box["data"]["values"] == boxes
    for row in boxes:
        assert all(row[t["field"]] is not None for t in tooltip)

    calculate, aggregate = annotations["transform"]
    assert calculate["as"] == "_is_vis_pin"
    assert 'legend_pinned["结局"]' in calculate["calculate"]
    assert 'legend_hidden["结局"]' in calculate["calculate"]
    assert calculate["calculate"].endswith("? datum._outcome_idx : null")
    assert aggregate["joinaggregate"] == [
        {"op": "min", "field": "_is_vis_pin", "as": "_min_pin"},
        {"op": "max", "field": "_is_vis_pin", "as": "_max_pin"},
    ]
    top, active = annotations["layer"]
    assert top["encoding"] == {"tooltip": tooltip}
    default, overall = top["transform"]
    assert overall == {"filter": "!isValid(datum._outcome_idx)"}
    main = dashboard_charts._visible_hover_test("legend_hover", '"结局"')
    pin = dashboard_charts._visible_hover_test("legend_pin_hover", '"结局"')
    single = "(isValid(datum._min_pin) && datum._min_pin === datum._max_pin)"
    assert default["filter"] == f"!({main} || {pin} || {single})"
    expr = active["transform"][0]["filter"]
    assert expr == (
        f'{main} ? datum["结局"] === legend_hover["结局"][0] : '
        f'{pin} ? datum["结局"] === legend_pin_hover["结局"][0] : '
        f'{single} && datum._outcome_idx === datum._min_pin'
    )
    for name in ("legend_hover", "legend_pin_hover"):
        assert f'indexof(legend_hidden["结局"], {name}["结局"][0]) >= 0' in expr
    assert active["encoding"]["color"] == scatter["encoding"]["color"]
    tooltip = active["encoding"]["tooltip"]
    assert [t.get("title", t["field"]) for t in tooltip] == [
        "结局", "设置", "题数", "占比", "中位数 (p50)", "均值", "p10–p90", "全距 (min–max)",
    ]
    extent, tick, colored, summary = active["layer"]
    assert extent["mark"] == {"type": "rule", "strokeWidth": 2.2}
    assert extent["encoding"]["y"]["field"] == "min" and extent["encoding"]["y2"]["field"] == "max"
    assert tick["mark"]["type"] == "rule" and tick["encoding"]["y"]["field"] == "p50"
    assert tick["encoding"]["x"]["field"] == "left" and tick["encoding"]["x2"]["field"] == "right"
    for layer in (whisker, box, median, scatter, diamond, extent, tick):
        assert layer["encoding"]["y"]["scale"]["range"] == [{"expr": "height"}, 36]
    neutral, label = top["layer"]
    assert neutral["mark"]["fill"] == "#f1f5f9" and label["mark"]["color"] == "#334155"
    assert colored["mark"]["fillOpacity"] == 0.14 and colored["mark"]["strokeWidth"] == 1
    assert colored["encoding"]["stroke"] == active["encoding"]["color"]
    for capsule, text in ((neutral, label), (colored, summary)):
        assert capsule["mark"]["type"] == "rect" and capsule["mark"]["cornerRadius"] == 4
        enc = capsule["encoding"]
        assert enc["x"] == hit["x"] and enc["x2"] == hit["x2"]
        assert enc["y"] == {"value": 2} and enc["y2"] == {"value": 26}
        assert text["mark"]["type"] == "text" and text["mark"]["baseline"] == "middle"
        assert text["encoding"]["x"]["field"] == "x_pos"
        assert text["encoding"]["y"] == {"value": 14}
        assert text["encoding"]["text"]["field"] == "短标注"
    data = annotations["data"]["values"]
    assert [r for r in data if "_outcome_idx" not in r] == boxes
    rows = [r for r in data if "_outcome_idx" in r]
    assert rows
    for row in rows:
        assert all(row[t["field"]] is not None for t in tooltip)
        assert row["题数"] > 0 and row["min"] <= row["p50"] <= row["max"]
        assert row["短标注"] == f"n={row['题数']} · 中位 {row['中位数']}"
    return scatter["encoding"], boxes, rows


def test_three_stage_distributions(report):
    app = _app(report)
    _check_distribution_captions(app, 3)
    assert app.main.checkbox[0].label == "对数纵轴"
    linear, _ = _chart(app.get("vega_lite_chart")[1], height=340)
    assert _check_distribution(linear)[0]["y"]["scale"] == {
        "zero": True, "range": [{"expr": "height"}, 36],
    }
    app.main.checkbox[0].check().run()
    assert not app.exception
    charts = app.get("vega_lite_chart")
    assert len(charts) == 3
    for index, chart in enumerate(charts):
        layers, rows = _chart(chart, height=340)
        enc, boxes, outcomes = _check_distribution(layers)
        *dividers, reference = [item for item in layers if "strokeDash" in item.get("mark", {})]
        assert [d["encoding"]["x"]["datum"] for d in dividers] == [i + 0.5 for i in range(8)]
        assert reference["encoding"]["y"]["datum"] == (1, 1, 0)[index]
        assert reference["mark"]["color"] == "#cbd5df"
        assert {r["中位数"] for r in boxes} == {("0.640", "1.32×", "-16.2%")[index]}
        wrong = next(r for r in outcomes if r["x_pos"] == 1 and r["结局"] == "错答")
        assert wrong["题数"] == 2 and wrong["占比"] == 0.5
        if index == 0:
            assert wrong["短标注"] == "n=2 · 中位 0.640"
            assert wrong["全距"] == "[0.490, 0.790]"
        if index == 1:
            assert {"filter": "datum.min > 0"} in layers[-1]["layer"][1]["transform"]
        assert enc["x"]["field"] == "x_pos" and enc["x"]["type"] == "quantitative"
        assert enc["x"]["axis"]["values"] == list(range(9))
        assert all(s.short_label in enc["x"]["axis"]["labelExpr"] for s in DEFAULT_SETTINGS)
        assert (enc["y"]["scale"].get("type") == "log") == (index == 1)
        assert {"题号", "设置", "值", "模型回答"} <= {t["field"] for t in enc["tooltip"]}
        colors = enc["color"]["scale"]
        expected = {OUTCOME_LABELS[k]: v for k, v in OUTCOME_COLORS.items() if k != "no_info"}
        assert dict(zip(colors["domain"], colors["range"], strict=True)) == expected
        positions = {s.label: i for i, s in enumerate(DEFAULT_SETTINGS)}
        assert len(rows) == 36
        assert all(abs(r["x_pos"] - positions[r["设置"]]) <= 0.24 for r in rows)

    app.sidebar.radio[1].set_value("all").run()
    chart = app.get("vega_lite_chart")[0]
    _chart(chart, height=340)
    legend = json.loads(chart.proto.spec)["layer"][1]
    wide = [row["_legend_tiers"][4] for row in legend["data"]["values"]]
    assert [cell["lines"] for cell in wide] == [[label] for label in OUTCOME_LABELS.values()]
    assert len({cell["y0"] for cell in wide}) == 1


def test_layer_curve_shared_legend_and_controls(report):
    app = _app(report)
    app.sidebar.radio[0].set_value(dashboard.VIEWS[1]).run()
    assert not app.exception and app.main.radio[0].options == ["E", "E/H"]
    app.main.radio[0].set_value("E/H")
    app.main.slider[0].set_range(21, 30)
    app.main.checkbox[0].check().run()
    assert not app.exception
    (chart,) = app.get("vega_lite_chart")
    layers, rows = _chart(chart)
    window, band, mean, hover_band, median, point = layers
    assert [layer["mark"]["type"] for layer in layers] == [
        "rect", "area", "line", "rect", "line", "point",
    ]
    assert window["encoding"]["x"]["datum"] == 21.5
    assert window["encoding"]["x2"]["datum"] == 29.5
    assert band["encoding"]["y"]["field"] == "p10" and band["encoding"]["y2"]["field"] == "p90"
    assert mean["mark"]["strokeDash"] and "strokeDash" not in median["mark"]
    assert mean["encoding"]["y"]["field"] == "均值"
    assert median["encoding"]["y"]["field"] == "中位数"
    assert hover_band["mark"]["fill"] == "#64748b"
    hover = hover_band["encoding"]["fillOpacity"]["condition"]
    assert hover["value"] == 0.14 and "x_hover" in hover["test"]
    assert point["encoding"]["y"] == median["encoding"]["y"]
    assert point["encoding"]["size"] == {
        "condition": {"test": hover["test"], "value": 64}, "value": 18,
    }
    assert band["mark"]["fillOpacity"] == 0.12
    for layer in (band, mean, point):
        assert layer["transform"] == median["transform"]
        assert layer["encoding"]["opacity"] == median["encoding"]["opacity"]
        assert "strokeWidth" not in layer["encoding"]
    assert median["encoding"]["strokeWidth"]["condition"]["value"] == 3.2
    assert {r["层号"] for r in rows} == set(range(21, 31))
    assert {r["中位数"] for r in rows if r["层号"] == 24} == {0.5}
    assert app.dataframe[0].value["L24 均值"].tolist() == [0.375] * 9
    app.main.checkbox[1].uncheck()
    app.main.slider[0].set_range(1, 7).run()
    layers, _ = _chart(app.get("vega_lite_chart")[0])
    assert [layer["mark"]["type"] for layer in layers] == ["line", "rect", "line", "point"]


def test_deep_view_sqrt_zero_coverage_and_detail_filter(report):
    app = _app(report)
    app.sidebar.radio[0].set_value(dashboard.VIEWS[2]).run()
    assert not app.exception
    _check_distribution_captions(app, 1)
    assert app.main.selectbox[0].options == list(DEEP_VIEW_KEYS)
    assert [cb.label for cb in app.main.checkbox] == ["纵轴低值放大（平方根刻度）"]
    linear, _ = _chart(app.get("vega_lite_chart")[0], height=340)
    assert _check_distribution(linear)[0]["y"]["scale"]["type"] == "linear"
    app.main.checkbox[0].check().run()
    scatter, coverage = app.get("vega_lite_chart")
    layers, points = _chart(scatter, height=340)
    enc, boxes, summaries = _check_distribution(layers)
    assert enc["y"]["scale"]["type"] == "sqrt"
    assert {r["中位数"] for r in boxes} == {"23.4%"}
    assert {r["短标注"] for r in summaries if r["结局"] == "空串"} == {"n=1 · 中位 0.00%"}
    assert sum(p["值"] == 0 for p in points) == 9
    curve, rows = _chart(coverage)
    assert curve[-2]["mark"]["interpolate"] == "step-after"
    assert curve[-1]["encoding"]["size"]["value"] == 12
    assert {(r["阈值"], r["覆盖率"]) for r in rows} == {(0, 0.75), (0.09375, 0.5), (0.375, 0)}
    app.main.selectbox[0].select("L24")
    app.main.radio[0].set_value("E/H")
    app.main.selectbox[1].select("icae_cr4").run()
    app.main.selectbox[2].select("repeat").run()
    assert not app.exception
    layers, points = _chart(app.get("vega_lite_chart")[0], height=340)
    _, _, summaries = _check_distribution(layers)
    assert all(r["结局"] != "空串" for r in summaries)
    assert {r["短标注"] for r in summaries if r["结局"] == "复读"} == {"n=1 · 中位 12.5%"}
    assert sorted(p["值"] for p in points) == pytest.approx([0.125] * 9 + [0.5] * 18)
    outcomes, auc, details = (table.value for table in app.dataframe)
    assert outcomes["题数"].sum() == 36
    assert auc.loc[auc["设置"] == "ICAE 4×", "L22–L29 E"].item() == pytest.approx(5 / 6)
    assert details["题号"].tolist() == ["low"] and details["设置"].tolist() == ["ICAE 4×"]
    assert details["结局"].tolist() == ["复读"]


def _check_figure_bundle(bundle):
    assert [item["key"] for item in bundle] == FIGURE_KEYS
    assert [item["is_supplement"] for item in bundle] == [False, False, True]
    for item in bundle:
        assert item["title"] and item["caption"]
        png = item["png_bytes"]
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", png[16:24]) == (item["width_px"], item["height_px"])
        assert "<svg" in item["svg_text"]


def test_figure_bundle_preserves_data_and_style(report):
    data = json.loads(report.read_text())
    # copy() 保留尚未选择的 backend，遍历全局配置本身会触发后端选择。
    style = mpl.rcParams.copy()
    _check_figure_bundle(figures.render_figure_bundle(data, dpi=72))
    assert data == json.loads(report.read_text())
    assert mpl.rcParams.copy() == style


def test_filtered_guard_figures_use_selected_settings_for_supplement(report):
    data = json.loads(report.read_text())
    # 两个设置均不在 S1 的优先列表内，补充图应从筛选结果补齐。
    keys = ("lclm_cr4", "sdcc_r00625")
    bundle = figures.render_figure_bundle(data, "guard", keys, dpi=72)
    _check_figure_bundle(bundle)
    for item in bundle:
        svg = item["svg_text"]
        assert "LCLM 4×" in svg and "SDCC 16×" in svg
        assert "原生基线" not in svg and "ICAE 4×" not in svg
    assert "AUC —" in bundle[1]["svg_text"]


def test_sparse_guard_figures_without_baseline_or_retrieval_window(tmp_path):
    settings = (DEFAULT_SETTINGS[1], DEFAULT_SETTINGS[-1])
    for setting in settings:
        _write_run(tmp_path, setting, {"guard": "guard"}, 9, with_d0=False)
    extract = tmp_path / "probe.json"
    prepare.extract_probe_data(tmp_path / "exp7", extract)
    data = prepare.build_dashboard_data(extract, tmp_path / "data.json", tmp_path)
    group = data["cohorts"]["guard"]
    assert all(q["deep_dq"] is None and not q["deep"] for q in group["questions"])
    assert all(stats["e"] is None for stats in group["setting_auc"].values())
    keys = tuple(s.key for s in settings)
    _check_figure_bundle(figures.render_figure_bundle(data, "guard", keys, dpi=72))
    # 直接传入预览数据时，缺字段和显式空值都应能渲染。
    del group["questions"][0]["deep_dq"]
    del group["stage_summaries"][settings[0].key]["deep_dq"]
    preview = dashboard._render_preview_cached(
        "", 0, 0, "guard", keys, 72, True, fallback_data_json=json.dumps(data),
    )
    _check_figure_bundle(preview)


def test_save_figures_and_cli(report, tmp_path):
    output = tmp_path / "bundle"
    paths = figures.save_figures(json.loads(report.read_text()), output, dpi=72)
    assert set(paths) == {output / f"{key}.{ext}" for key in FIGURE_KEYS for ext in ("png", "svg")}
    cli = tmp_path / "cli"
    figures.main([
        "--input-path", str(report), "--output-dir", str(cli), "--cohort", "guard",
        "--dpi", "72", "--no-supplement",
    ])
    assert {p.stem for p in cli.iterdir()} == set(FIGURE_KEYS[:2])
    for directory, keys in ((output, FIGURE_KEYS), (cli, FIGURE_KEYS[:2])):
        for key in keys:
            assert (directory / f"{key}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert "<svg" in (directory / f"{key}.svg").read_text()


def test_static_preview_writes_only_on_export(report, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert DEFAULT_FIGURES_DIR == DEFAULT_DASHBOARD_DATA_PATH.parent / "figures"
    app = _app(report)
    app.sidebar.radio[0].set_value(dashboard.VIEWS[3]).run(timeout=30)
    assert not app.exception and len(app.get("image")) == 3
    assert app.main.radio[0].value == "180 DPI（快速预览）"
    supplement = app.main.checkbox[0]
    assert supplement.label == "显示补充图 S1（代表设置跨层检索窗）"
    assert supplement.value
    supplement.uncheck().run(timeout=30)
    assert not app.exception and len(app.get("image")) == 2
    app.main.radio[0].set_value("300 DPI（高清校验）").run(timeout=30)
    assert not app.exception and len(app.get("image")) == 2
    assert sum("300 DPI · 同源矢量 SVG 可导出" in item.value for item in app.caption) == 2
    assert not (tmp_path / "artifacts").exists()
    assert app.main.button[0].label == "导出 PNG + SVG 到 artifacts"
    app.main.button[0].click().run(timeout=30)
    assert not app.exception and str(DEFAULT_FIGURES_DIR) in app.success[0].value
    assert "4 个文件" in app.success[0].value
    assert {p.name for p in DEFAULT_FIGURES_DIR.iterdir()} == {
        f"{key}.{ext}" for key in FIGURE_KEYS[:2] for ext in ("png", "svg")
    }


def test_dashboard_script():
    path = Path(dashboard.__file__)
    script = path.parent / "scripts/dashboard.sh"
    assert script.is_file() and os.access(script, os.X_OK)
    assert "tmp/downstream_dynamics/dashboard.py" in script.read_text()


@pytest.mark.parametrize("module", [dashboard, dashboard_charts, spec, figures])
def test_no_streamlit_magic(module):
    path = Path(module.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {
        node.body[0] for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "prepare" not in ast.unparse(node)
        if isinstance(node, ast.Expr) and node not in docs:
            assert isinstance(node.value, (ast.Call, ast.Yield, ast.YieldFrom)), ast.unparse(node)
