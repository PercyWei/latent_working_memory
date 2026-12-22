"""用独立的临时产物验证统一探针看板。"""

import ast
from colorsys import rgb_to_hls
import json
from math import log
import os
from pathlib import Path
import shutil

from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest

from benchmarks.io import write_json, write_jsonl
from latent_working_memory import dashboard_sidebar
from latent_working_memory.dashboard_charts import GROUPED_BAR_CONFIG, LEGEND_TIERS
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe import (
    EXPERIMENT_ARTIFACT_ROOT,
    dashboard,
    summarize,
)


ICAE = "longmemeval/independent/icae/tiny-icae/cr4_s"
LCLM = "longmemeval/independent/lclm/tiny-lclm/full_context_s"
COHORTS = {"q0": "answerable", "q1": "answerable", "q0_abs": "guard"}


def _record(qid, cohort, condition, layers):
    present = condition["distractors"] != 0
    end = 22 if present else 6
    spans = {"0": [[2, 6]]}
    if present:
        spans["1"] = [[6, end]]
    shift = (0.5 if condition["variant"] == "full" else 0.2) + (cohort == "guard")
    rows = []
    for i in layers:
        ratio = 1 + 1.7 * shift if present and i >= 7 else 1
        di = {
            "tokens": 16, "eligible_tokens": 16, "head_lse": [log(26) + shift] * 2,
            "head_mean_logit": [shift + 10 / 16 * log(2)] * 2, "head_c10": [20 / 26] * 2,
            "head_r_eff": [0.95] * 2, "top10_position": [list(range(6, 16)), list(range(12, 22))],
            "top10_logit": [[shift + log(2)] * 10] * 2, "top10_bias_logit": [[0.1] * 10] * 2,
            "head_lse_bias_only": [log(16)] * 2, "head_mean_logit_bias_only": [0.0] * 2,
            "cos_to_l0": 1 - i / 10, "v_r_bias_raw": 0.7, "v_r_bias_debias_mean": 0.2,
            "post_o_norm": shift + i,
        }
        rows.append({
            "layer": i, "q_norm": (i + 1) * ratio,
            "q_norm_ratio_vs_d0": ratio if present else None,
            "q_cosine_vs_d0": 1 - i / 20 if present else None,
            "regions": {
                "sink_or_system": {"tokens": 2, "head_lse": [log(2)] * 2},
                "evidence_soft": {"tokens": 4, "head_lse": [log(4) + 1] * 2},
                "distractor_soft": di if present else None,
                "question_suffix": {"tokens": 2, "head_lse": [log(2)] * 2},
            },
        })
    return {"question_id": qid, "cohort": cohort, "session_spans": spans,
            "regions": {"question_suffix": [[end, end + 2]]}, "layers": rows}


def _geometry(condition, layers, samples):
    present = condition["distractors"] != 0
    periodic = condition["method"] == "icae"
    has_text_reference = condition["method"] == "icae" and present and condition["variant"] == "full"
    phases = {}
    if present and periodic:
        for i in layers:
            lift = [0.75] * 8 if i == 7 else [1.0] * 8
            lift[3] = 2.75 if i == 7 else 1.0
            phases[str(i)] = {"phase_lift": lift, "phase_mass": [x * samples / 8 for x in lift],
                              "phase_exposure": [samples / 8] * 8}
    return {
        "l0_hidden": {
            "evidence_soft": {"tokens": samples * 4, "mean_norm": 2, "norm_ratio_vs_vocab": 1,
                              "subspace_angle_mean_vs_vocab": 30},
            "distractor_soft": {"tokens": samples * 16, "mean_norm": 3, "norm_ratio_vs_vocab": 1.5,
                                "subspace_angle_mean_vs_vocab": 45} if present else None,
        },
        "k_pre_rope_p_global": {
            str(i): {"evidence_soft": 0.4, "distractor_soft": 0.5 if present else None} for i in layers
        },
        "k_pre_rope_erank_centered": {
            str(i): {"evidence_soft": 2.5, "distractor_soft": 3.5 if present else None} for i in layers
        },
        "k_pre_rope_mean_cos_vs_text": {str(i): 0.8 if has_text_reference else None for i in layers},
        "distractor_phase_lift": {"phase_kind": "icae_segment" if periodic else None,
                                  "phase_period": 8 if periodic else None, "layers": phases},
    }


@pytest.fixture
def artifacts(tmp_path):
    root = tmp_path / "exp7_unified_xray_probe"
    for run, method, compression, depth in ((ICAE, "icae", "cr4", 9), (LCLM, "lclm", "full_context", 1)):
        directory = root / run
        settings = {"benchmark": "longmemeval", "source": "s", "method": method, "model": "tiny",
                    "compression": compression, "checkpoint": f"tiny-{method}", "ratio": None,
                    "pool": f"tiny-{method}", "pool_kind": "independent"}
        modes = [(0, "full"), ("all", "full")]
        if method == "icae":
            modes.append(("all", "text"))
        else:
            settings["lclm_mode"] = "full_context"
        conditions, geometry = {}, {}
        for d, variant in modes:
            name = f"s_d{d}_{variant}"
            condition = {**settings, "distractors": d, "variant": variant}
            conditions[name] = condition
            folder = directory / name
            folder.mkdir(parents=True)
            write_json(folder / "condition.json", condition)
            write_jsonl(folder / "records.jsonl", (
                _record(qid, cohort, condition, range(depth)) for qid, cohort in COHORTS.items()
            ))
            geometry[name] = {cohort: _geometry(condition, range(depth), n)
                              for cohort, n in (("all", 3), ("answerable", 2), ("guard", 1))}
        write_json(directory / "plan.json", {"cohorts": COHORTS, "conditions": conditions})
        write_json(directory / "geometry.json", {"vocab_baseline": {"mean_norm": 2}, "conditions": geometry})
        write_json(directory / "done.json", {"records": len(COHORTS) * len(conditions)})
    (root / "unfinished").mkdir()
    write_json(root / "unfinished/plan.json", {})
    summary_only = tmp_path / "summary-only"
    (summary_only / "report").mkdir(parents=True)
    write_json(summary_only / "report/summary.json", summarize.collect(root))
    return root, summary_only


def test_dashboard_cli():
    assert dashboard.parse_args([]).input_root == EXPERIMENT_ARTIFACT_ROOT
    args = dashboard.parse_args(["--input-root", "report/summary.json"])
    assert args.input_root == Path("report/summary.json")
    with pytest.raises(SystemExit):
        dashboard.parse_args(["--exp1-summary", "x"])


def test_dashboard_orders_lclm_ratios_numerically():
    runs = [
        ("longmemeval/independent/sdcc/s1/dynamic_s", "sdcc", "dynamic"),
        ("longmemeval/independent/sdcc/s1/ratio0.0625_s", "sdcc", "ratio0.0625"),
        ("longmemeval/independent/sdcc/s1/ratio0.25_s", "sdcc", "ratio0.25"),
        ("longmemeval/independent/sdcc/s1/ratio0.125_s", "sdcc", "ratio0.125"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-16x/cr16_s", "lclm", "cr16"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-8x/cr8_s", "lclm", "cr8"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-4x/cr4_s", "lclm", "cr4"),
        ("longmemeval/independent/lclm/0.6b-4b-LCLM-8x/full_context_s", "lclm", "full_context"),
        ("longmemeval/independent/icae/i1/cr4_s", "icae", "cr4"),
    ]
    data = {"conditions": {}, "geometry": {}}
    for run, method, comp in runs:
        data["geometry"][run] = {"vocab_baseline": {"mean_norm": 1.0}, "conditions": {"s_dall_full": {"answerable": {}}}}
        data["conditions"][f"{run}/s_dall_full"] = {
            "condition": {"method": method, "compression": comp, "source": "s", "distractors": "all", "variant": "full"},
            "cohorts": {"answerable": {"samples": 1, "max_q_norm_rel_step": None, "layers": [], "slices": {}}},
        }
    entries = dashboard._entries(data, "answerable")
    assert [(e["condition"]["method"], e["condition"]["compression"]) for e in entries] == [
        ("icae", "cr4"), ("lclm", "cr4"), ("lclm", "cr8"), ("lclm", "cr16"),
        ("lclm", "full_context"),
        ("sdcc", "ratio0.25"), ("sdcc", "ratio0.125"), ("sdcc", "ratio0.0625"), ("sdcc", "dynamic"),
    ]


def test_dashboard_native_full_context_label_and_order():
    entries = [
        {"run": method, "condition": {"method": method, "compression": compression,
                                      "model": "Qwen3-4B-Instruct-2507", "source": "s"}}
        for method, compression in (("sdcc", "dynamic"), ("lclm", "full_context"),
                                    ("icae", "cr4"), ("full_context", "full_context"))
    ]
    labels = dashboard._run_labels(entries)
    entries.sort(key=lambda e: dashboard._run_order_key(e["run"], e["condition"]))
    assert [labels[e["run"]] for e in entries] == [
        "Qwen3-4B-Instruct-2507 full_context · s", "ICAE cr4 · s", "LCLM full_context · s", "SDCC dynamic · s",
    ]


def test_collect_is_read_only_and_matches_summarize(artifacts, capsys):
    root, _ = artifacts
    report = root / "report/summary.json"
    raw = {path for path in root.rglob("*") if path.is_file()}
    assert summarize.artifact_paths(root) == raw
    assert summarize.artifact_paths(report) == set()
    data = summarize.collect(root)
    assert not capsys.readouterr().out and not report.parent.exists()
    assert data["incomplete_runs"] == ["unfinished"]
    assert data.keys() == {"conditions", "geometry", "paired", "incomplete_runs"}
    assert data == summarize.summarize(root) == json.loads(report.read_text())
    assert "完成 2 个运行、5 个条件" in capsys.readouterr().out
    write_json(report.parent / "plan.json", {})
    assert summarize.artifact_paths(root) == raw | {report}
    assert summarize.artifact_paths(report) == {report}


def test_dashboard_reads_summary_only_and_reports_missing_or_stale(artifacts, monkeypatch):
    root, summary_only = artifacts
    report = root / "report/summary.json"

    def fail_collect(*args, **kwargs):
        pytest.fail("dashboard called summarize.collect")

    monkeypatch.setattr(summarize, "collect", fail_collect)
    data = dashboard.load_dashboard_data(root)
    assert data == {
        "summary_exists": False,
        "summary_path": str(report),
        "conditions": {},
        "geometry": {},
        "paired": [],
        "incomplete_runs": ["unfinished"],
        "stale_runs": sorted((ICAE, LCLM)),
    }
    assert not report.parent.exists()
    app = _dashboard_app(root)
    assert not app.exception and any("summarize" in info.value for info in app.info)
    assert app.sidebar.caption[0].value == "数据源 · summary.json（缺失）"
    assert ICAE in app.sidebar.info[0].value and LCLM in app.sidebar.info[0].value
    assert "unfinished" in app.sidebar.warning[0].value

    monkeypatch.undo()
    summary = summarize.summarize(root)
    monkeypatch.setattr(summarize, "collect", fail_collect)
    standalone = summary_only / "report/summary.json"
    for path, expected_report in (
        (root, report), (report, report), (summary_only, standalone), (standalone, standalone),
    ):
        data = dashboard.load_dashboard_data(path)
        assert data == {**summary, "summary_exists": True, "summary_path": str(expected_report), "stale_runs": []}

    raw = root / ICAE / "s_dall_full/records.jsonl"
    mtime = report.stat().st_mtime_ns
    os.utime(raw, ns=(mtime, mtime))
    assert dashboard.load_dashboard_data(root)["stale_runs"] == []
    os.utime(raw, ns=(mtime, mtime + 1_000_000_000))
    data = dashboard.load_dashboard_data(root)
    assert data["summary_exists"] is True and data["stale_runs"] == [ICAE]
    assert dashboard.load_dashboard_data(report)["stale_runs"] == []


def test_dashboard_tracks_disk_changes_without_recollecting(artifacts, monkeypatch):
    root, _ = artifacts
    summary = summarize.summarize(root)
    monkeypatch.setattr(
        summarize, "collect", lambda *args, **kwargs: pytest.fail("dashboard called summarize.collect"),
    )
    report = root / "report/summary.json"
    mtime = report.stat().st_mtime_ns
    running = root / "running"
    (running / "s_d0_full").mkdir(parents=True)
    write_json(running / "plan.json", {})
    write_json(running / "s_d0_full/condition.json", {})
    os.utime(running / "plan.json", ns=(mtime, mtime + 2_000_000_000))
    os.utime(running / "s_d0_full/condition.json", ns=(mtime, mtime + 2_000_000_000))

    expected = {**summary, "summary_exists": True, "summary_path": str(report), "stale_runs": []}
    data = dashboard.load_dashboard_data(root)
    assert data == {**expected, "incomplete_runs": ["running", "unfinished"]}

    shutil.rmtree(root / "unfinished")
    data = dashboard.load_dashboard_data(root)
    assert data == {**expected, "incomplete_runs": ["running"]}

    new_run = root / "longmemeval/independent/lclm/tiny-lclm/cr8_s"
    shutil.copytree(root / LCLM, new_run)
    data = dashboard.load_dashboard_data(root)
    assert data["summary_exists"] is True
    assert set(data["geometry"]) == set(summary["geometry"])
    assert data["stale_runs"] == ["longmemeval/independent/lclm/tiny-lclm/cr8_s"]
    assert data["incomplete_runs"] == ["running"]
    app = _dashboard_app(root)
    assert not app.exception
    assert any("longmemeval/independent/lclm/tiny-lclm/cr8_s" in warning.value for warning in app.sidebar.warning)
    assert any("running" in warning.value for warning in app.sidebar.warning)


def _dashboard_app(root):
    return AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe.dashboard import main\n"
        f"main(['--input-root', {str(root)!r}])"
    ).run()


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _sections(app, *titles):
    assert not app.exception
    sections = [
        element for element in app.main
        if element.type == "flex_container" and element.proto.flex_container.border is True
    ]
    assert [section.subheader[0].value for section in sections] == list(titles)
    return sections


def _check_log_axis(app, label):
    _widget(app.checkbox, label).check().run()
    assert not app.exception
    lines = [
        layer["encoding"]["y"] for chart in app.get("vega_lite_chart")
        for layer in json.loads(chart.proto.spec)["layer"][0].get("layer", [])
        if layer["mark"]["type"] == "line"
    ]
    assert sum(y.get("scale") == {"type": "log"} for y in lines) == 1


def _chart_rows(chart, spec):
    dataset = next(ds for ds in chart.proto.datasets if ds.name == spec["data"]["name"])
    return open_stream(dataset.data.data).read_all().to_pylist()


def test_sidebar_bordered_cards_and_collapsible_method_groups(artifacts):
    _, summary_only = artifacts
    report = summary_only / "report/summary.json"
    data = json.loads(report.read_text())
    compressed = "longmemeval/independent/lclm/tiny-lclm/cr4_s"
    data["geometry"][compressed] = data["geometry"][LCLM]
    for name in ("s_d0_full", "s_dall_full"):
        item = data["conditions"][f"{LCLM}/{name}"]
        data["conditions"][f"{compressed}/{name}"] = {
            **item, "condition": {**item["condition"], "compression": "cr4", "lclm_mode": "compressed", "ratio": 4},
        }
    write_json(report, data)
    app = _dashboard_app(report)

    def box(label):
        return _widget(app.sidebar.checkbox, label)

    assert not app.exception
    cards = [
        element for element in app.sidebar
        if element.type == "flex_container" and element.proto.flex_container.border
    ]
    assert [card.markdown[0].value for card in cards] == [
        "**数据概览**", "**看板视图**", "**题群**", "**运行**", "**干扰与变体**", "**层号范围**",
    ]
    assert cards[0].caption[0].value == "数据源 · summary.json  \n3 个运行 · 7 个条件"
    assert "unfinished" in cards[0].warning[0].value
    assert cards[0].button[0].label == "刷新数据"
    for card, prefix in ((cards[3], "exp7-run"), (cards[4], "option")):
        assert card.button(key=f"{prefix}-select-all").label == "全选"
        assert card.button(key=f"{prefix}-clear-all").label == "清空"
    assert all(button.proto.type == "tertiary" for button in app.sidebar.button)
    assert [cb.label for cb in cards[3].checkbox] == ["ICAE cr4 · s", "**LCLM**（2/2）"]
    assert cards[3].caption[0].value == "当前选中 · 3 / 3 个运行"
    toggle = "exp7-run-toggle:lclm"
    assert app.sidebar.button(key=toggle).label == "▸"
    box("**LCLM**（2/2）").uncheck().run()
    assert not app.exception and set(app.dataframe[0].value["运行"]) == {ICAE}
    box("**LCLM**（0/2）").check().run()
    assert not app.exception and set(app.dataframe[0].value["运行"]) == {ICAE, LCLM, compressed}

    app.sidebar.button(key=toggle).click().run()
    assert app.sidebar.button(key=toggle).label == "▾"
    assert box("cr4 · s").help == compressed and box("full_context · s").help == LCLM
    box("cr4 · s").uncheck().run()
    assert not box("**LCLM**（1/2）").value
    app.sidebar.button(key=toggle).click().run()
    assert app.sidebar.button(key=toggle).label == "▸"
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[1]).run()
    app.sidebar.button(key=toggle).click().run()
    assert not app.exception and not box("**LCLM**（1/2）").value
    assert not box("cr4 · s").value and box("full_context · s").value

    app.sidebar.button(key="option-clear-all").click().run()
    assert not app.exception and app.main.info[0].value == "请勾选至少一个干扰与变体条件。"
    app.sidebar.button(key="option-select-all").click().run()
    assert not app.exception and app.get("vega_lite_chart") and not box("cr4 · s").value
    assert all(box(label).value for label in ("D=0 · full", "D=all · full", "D=all · text"))
    app.sidebar.button(key="exp7-run-clear-all").click().run()
    assert not app.exception and app.main.info[0].value == "请勾选至少一个运行。"
    app.sidebar.button(key="exp7-run-select-all").click().run()
    assert not app.exception and app.get("vega_lite_chart") and all(cb.value for cb in app.sidebar.checkbox)


def test_dashboard_chart_contract(artifacts):
    _, summary_only = artifacts
    app = _dashboard_app(summary_only)
    for view in dashboard.VIEWS:
        _widget(app.sidebar.radio, "看板视图").set_value(view).run()
        assert not app.exception and app.get("vega_lite_chart")
        assert all("符号说明" not in caption.value for caption in app.caption)
        for chart in app.get("vega_lite_chart"):
            spec = json.loads(chart.proto.spec)
            assert "横轴" in spec["description"] and "纵轴" in spec["description"]
            assert spec["config"]["view"]["stroke"] is None
            if "vconcat" in spec:
                legend, grid = spec["vconcat"]
                assert grid["columns"] == 2
                assert grid["facet"]["field"] == "区域"
                assert grid["facet"]["sort"] == ["系统区", "证据区", "干扰区", "问题区"]
                assert grid["resolve"]["scale"] == {"x": "shared", "y": "independent"}
                plot = grid["spec"]
            else:
                plot, legend = spec["layer"]
            if "phase_slot" in spec["description"]:
                assert plot["encoding"]["x"]["scale"]["domain"] == list(range(8))
                assert legend["encoding"]["y"]["datum"] == 1
                assert set(_chart_rows(chart, spec)[0]) == {
                    "phase_slot", "phase_lift", "phase_mass", "phase_exposure",
                }
                continue
            layer = next(item for item in plot["layer"] if item["mark"]["type"] in ("line", "bar"))
            enc = layer["encoding"]
            assert enc["x"]["title"] is enc["y"]["title"] is None
            rows = _chart_rows(chart, spec)
            domain = enc["color"]["scale"]["domain"]
            assert set(domain) == {row["序列"] for row in rows}
            assert all(row["值"] is not None for row in rows)
            if layer["mark"]["type"] == "bar":
                assert spec["config"]["bar"] == GROUPED_BAR_CONFIG["bar"]
                assert enc["x"]["axis"]["gridDash"] == [4, 4]
                assert enc["xOffset"]["sort"] == domain
                cap, zero_label = plot["layer"][-2:]
                assert cap["mark"]["yOffset"] < 0 and cap["encoding"]["y2"] == {"datum": 0}
                assert zero_label["mark"]["text"] == "0"
                assert cap["transform"][-1] == zero_label["transform"][-1] == {"filter": 'datum["值"] === 0'}
            if "vconcat" in spec:
                assert [name.split()[0] for name in domain] == ["ICAE"] * 3 + ["LCLM"] * 2
                assert all(value is not None for row in rows for value in row.values())
            if not any("LCLM" in name for name in domain):
                continue
            assert domain == sorted(domain, key=lambda s: "LCLM" in s)
            cells = legend["data"]["values"]
            assert [cell["序列"] for cell in cells] == domain
            for tier in range(len(LEGEND_TIERS)):
                layout = [cell["_legend_tiers"][tier] for cell in cells]
                widths = [cell["x1"] - cell["x0"] for cell in layout]
                assert widths == pytest.approx([widths[0]] * len(widths))
                rows_by_run = [{cell["y0"] for name, cell in zip(domain, layout, strict=True)
                                if method in name} for method in ("ICAE", "LCLM")]
                assert rows_by_run[0].isdisjoint(rows_by_run[1])


def test_dashboard_styles_and_layer_range(artifacts):
    _, summary_only = artifacts
    app = _dashboard_app(summary_only)

    def q_styles():
        assert not app.exception
        chart = app.get("vega_lite_chart")[-1]
        spec = json.loads(chart.proto.spec)
        assert "q_norm" in spec["description"]
        enc = spec["layer"][0]["layer"][-2]["encoding"]
        return (enc["strokeDash"]["scale"]["range"], enc["color"]["scale"]["range"],
                {row["层号"] for row in _chart_rows(chart, spec)})

    dashes, colors, layers = q_styles()
    assert layers == set(range(9))
    assert dashes == [[8, 3, 2, 3], [1, 0], [6, 4], [8, 3, 2, 3], [1, 0]]
    assert len(set(colors)) == 5
    hls = [rgb_to_hls(*(v / 255 for v in bytes.fromhex(color[1:]))) for color in colors]
    assert hls[0][0] == pytest.approx(hls[1][0], abs=0.005)
    assert hls[1][0] == pytest.approx(hls[2][0], abs=0.005)
    assert hls[1][1] < hls[2][1]
    _widget(app.sidebar.slider, "层号范围").set_range(4, 6).run()
    assert q_styles() == (dashes[:3], colors[:3], {4, 5, 6})
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[2]).run()
    assert not app.exception
    assert _widget(app.selectbox, "相位层号").options == ["L4", "L5", "L6"]


def test_dashboard_overview_separates_cohorts(artifacts):
    root, _ = artifacts
    summarize.summarize(root)
    app = _dashboard_app(root)
    sections = _sections(app, "实验摘要", "H 端（历史上下文区）：L0 输入几何与相对 L0 方向余弦",
                         "Q 端（问题区）：相对 D=0 变化与相邻层模长比")
    assert [len(section.get("vega_lite_chart")) for section in sections] == [0, 3, 5]
    assert _widget(app.sidebar.radio, "看板视图").options == list(dashboard.VIEWS) == [
        "总览、H 历史上下文与 Q 问题区", "K 宏观四区分配与同题配对",
        "K 微观集中度、Top-10 归因与相位", "V/O 静态偏置与投影输出",
    ]
    assert any("固定切片和摘要表沿用完整汇总。" in caption.value for caption in app.caption)
    cohort = _widget(app.sidebar.radio, "题群")
    assert cohort.options == ["全部", "可答题", "不可答题"]
    assert cohort.value == "all"
    assert not app.sidebar.multiselect
    assert [(box.label, box.value) for box in app.sidebar.checkbox] == [
        ("ICAE cr4 · s", True),
        ("LCLM full_context · s", True),
        ("D=0 · full", True),
        ("D=all · full", True),
        ("D=all · text", True),
    ]
    assert _widget(app.sidebar.checkbox, "ICAE cr4 · s").help == ICAE
    assert _widget(app.sidebar.slider, "层号范围").value == (0, 8)
    assert any("unfinished" in warning.value for warning in app.sidebar.warning)
    assert [title.value for title in sections[2].markdown] == [
        "**Q 余弦（相对 D=0）**", "**Q 模长比（相对 D=0）**", "**相邻层 Q 模长比（相对 D=0）**",
        "**相邻层 Q 模长比**", "**Q 平均模长**",
    ]
    q_charts = sections[2].get("vega_lite_chart")
    for idx, chart in enumerate(q_charts):
        rows = _chart_rows(chart, json.loads(chart.proto.spec))
        has_d0 = any("D=0" in row["序列"] for row in rows)
        assert has_d0 == (idx >= 3)
    (overview,) = (table.value for table in app.dataframe)
    assert overview["题数"].tolist() == [3] * 5
    assert {"L6→L7 · 2.417", "—"} <= set(overview["最大相邻层 Q 相对模长比"])
    assert set(overview.loc[overview["条件"] == "D=0 · full", "最大相邻层 Q 相对模长比"]) == {"—"}
    cohort.set_value("answerable").run()
    assert not app.exception
    (overview,) = (table.value for table in app.dataframe)
    assert overview["题数"].tolist() == [2] * 5
    assert {"L6→L7 · 1.85", "—"} <= set(overview["最大相邻层 Q 相对模长比"])
    _widget(app.sidebar.radio, "题群").set_value("guard").run()
    assert not app.exception
    assert app.dataframe[0].value["题数"].tolist() == [1] * 5
    _widget(app.sidebar.radio, "题群").set_value("answerable")
    _check_log_axis(app, "Q 模长使用对数纵轴")
    assert app.dataframe[0].value["题数"].tolist() == [2] * 5
    _widget(app.sidebar.checkbox, "D=all · text").uncheck().run()
    assert not app.exception
    assert app.dataframe[0].value["题数"].tolist() == [2] * 4
    _widget(app.sidebar.checkbox, "D=0 · full").uncheck()
    _widget(app.sidebar.checkbox, "D=all · full").uncheck().run()
    assert not app.exception and any(info.value == "请勾选至少一个干扰与变体条件。" for info in app.info)
    _widget(app.sidebar.checkbox, "ICAE cr4 · s").uncheck()
    _widget(app.sidebar.checkbox, "LCLM full_context · s").uncheck().run()
    assert not app.exception and any(info.value == "请勾选至少一个运行。" for info in app.info)


def test_dashboard_linked_region_grid_uses_container_width(artifacts):
    _, summary_only = artifacts
    app = _dashboard_app(summary_only)
    app.session_state["_lwm_container_width:exp7-linked-region-grid"] = 2032
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[1]).run()
    assert not app.exception
    legend, grid = json.loads(app.get("vega_lite_chart")[0].proto.spec)["vconcat"]
    assert grid["spec"]["width"] == 944
    assert grid["spec"]["height"] == 320
    assert legend["width"] == 2000


def test_dashboard_macro_contrasts_and_full_context(artifacts):
    _, summary_only = artifacts
    app = _dashboard_app(summary_only)
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[1]).run()
    titles = ("四区注意力质量与有效打分", "干扰区 Jensen 差距、仅偏置打分与 RoPE 前 K 几何",
              "同题配对差值（full − text / D=all − D=0）")
    sections = _sections(app, *titles)
    assert [len(section.get("vega_lite_chart")) for section in sections] == [1, 6, 4]

    def region_grid(section, title):
        (chart,) = section.get("vega_lite_chart")
        spec = json.loads(chart.proto.spec)
        assert title in spec["description"]
        layers = spec["vconcat"][1]["spec"]["layer"]
        line = next(layer for layer in layers if layer["mark"]["type"] == "line")
        rows = _chart_rows(chart, spec)
        assert {(row["区域"], row["层号"]) for row in rows} == {
            (region, layer) for region in ("系统区", "证据区", "干扰区", "问题区") for layer in range(9)
        }
        return line["encoding"]["y"], rows

    metric = _widget(sections[0].radio, "四区指标")
    assert metric.options == ["注意力质量", "有效打分"] and metric.value == "注意力质量"
    y, rows = region_grid(sections[0], "四区注意力质量")
    assert y["scale"] == {"zero": True} and y["axis"]["format"] == ".1~%"
    assert any(row["区域"] == "干扰区" and "D=0" in row["序列"] and row["值"] == 0 for row in rows)
    metric.set_value("有效打分").run()
    sections = _sections(app, *titles)
    y, rows = region_grid(sections[0], "四区有效打分 eff")
    assert y["scale"] == {"zero": False}
    assert all(row["值"] == pytest.approx(1.0) for row in rows if row["区域"] == "证据区")
    assert not any(row["区域"] == "干扰区" and "D=0" in row["序列"] for row in rows)

    rank, cosine = sections[1].get("vega_lite_chart")[-2:]
    assert "k_pre_rope_erank_centered" in json.loads(rank.proto.spec)["description"]
    spec = json.loads(cosine.proto.spec)
    assert "k_pre_rope_mean_cos_vs_text" in spec["description"]
    assert [row["值"] for row in _chart_rows(cosine, spec)] == [0.8] * 9
    contrast = _widget(app.selectbox, "配对方向")
    assert contrast.options == ["D=all：full − text", "full：D=all − D=0"]
    assert contrast.value == "full_minus_text"
    assert [title.value for title in sections[-1].markdown[-2:]] == [
        "**干扰区输出投影模长差值 Δpost_o_norm**", "**干扰区 Top-10 质量占比差值 ΔC10**",
    ]
    full_text = sections[-1].dataframe[0].value
    assert list(full_text.columns) == [
        "运行", "配对数", "层切片", "Δ(证据−干扰) eff", "Δ证据 eff", "Δ干扰 eff",
        "Δ干扰区质量", "Δ输出投影模长", "ΔTop-10 占比",
    ]
    n_full_text = len(full_text)
    assert full_text["层切片"].tolist() == list(summarize.SLICE_NAMES)
    assert full_text["Δ输出投影模长"].tolist() == pytest.approx([0.3] * n_full_text)
    contrast.select("dall_minus_d0").run()
    assert not app.exception and _widget(app.radio, "四区指标").value == "有效打分"
    assert len(app.dataframe[0].value) == n_full_text + 1
    assert app.dataframe[0].value["Δ输出投影模长"].isna().all()
    _widget(app.selectbox, "配对方向").select("full_minus_text").run()
    assert not app.exception and len(app.dataframe[0].value) == n_full_text
    _widget(app.sidebar.checkbox, "ICAE cr4 · s").uncheck().run()
    assert not app.exception
    geometry = _sections(app, *titles)[1]
    assert geometry.markdown[-1].value == "**RoPE 前干扰区 K 均值与 text 余弦**"
    assert [info.value for info in geometry.info] == [dashboard.NO_POINTS]
    assert _widget(app.selectbox, "配对方向").options == ["full：D=all − D=0"]
    assert any("full − text" in info.value for info in app.info)


def test_dashboard_phase_and_residual_views(artifacts):
    _, summary_only = artifacts
    app = _dashboard_app(summary_only)
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[2]).run()
    sections = _sections(app, "干扰区注意力集中度（按干扰质量加权）",
                         "Top-10 位置归因（偏置 vs 残差、跨头重合与位置特征）",
                         "周期槽位相位分布（ICAE / LCLM 压缩模式）")
    assert [len(section.get("vega_lite_chart")) for section in sections] == [4, 4, 1]
    assert sections[1].markdown[0].value == "**Top-10 偏置增量 vs 残差增量（相对均值）**"
    assert sections[1].markdown[-1].value == "**Top-10 相对问题区末位距离 (T − j) · token**"
    phase = sections[-1]
    assert len(phase.selectbox[0].options) == 2 and phase.selectbox[1].value == 7
    assert phase.metric[2].label == "所选范围最高相位比值"
    assert [title.value for title in phase.markdown] == [
        "**L7 各槽位相位比值（质量 / 可见曝光）**", "**L7 相位比值最高的 10 个槽位**",
    ]
    slots = phase.dataframe[0].value
    assert list(slots.columns) == ["槽位", "相位比值", "质量", "可见曝光"]
    assert len(slots) == 8 and slots.iloc[0].tolist() == [3, 2.75, 1.03125, 0.375]
    phase.selectbox[1].select(1)
    _check_log_axis(app, "n_eff 使用对数纵轴")
    assert app.dataframe[0].value["相位比值"].tolist() == [1.0] * 8
    _widget(app.sidebar.checkbox, "ICAE cr4 · s").uncheck().run()
    assert not app.exception
    assert any("无周期槽位相位数据" in info.value for info in app.info)
    _widget(app.sidebar.checkbox, "ICAE cr4 · s").check()
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[3]).run()
    sections = _sections(app, "V 端（干扰区）：静态偏置原始 vs 双折样本外去均值",
                         "O 端（干扰区）：输出投影模长（post_o_norm）", "切片数值汇总表")
    assert [len(section.get("vega_lite_chart")) for section in sections] == [2, 2, 0]
    assert [title.value for title in sections[0].markdown] == ["**逐层 V 偏置比**", "**各切片 V 偏置比**"]
    assert [title.value for title in sections[1].markdown] == ["**逐层输出投影模长**", "**各切片输出投影模长**"]
    _check_log_axis(app, "post_o_norm 使用对数纵轴")
    table = app.dataframe[0].value
    assert list(table.columns) == [
        "运行", "条件", "层切片", "V 偏置比（原始）", "V 偏置比（去均值）",
        "偏置差值 (raw − debias)", "输出投影模长", "相对 L0 余弦",
    ]
    differences = table["偏置差值 (raw − debias)"].dropna().tolist()
    assert differences and differences == pytest.approx([0.5] * len(differences))


def test_single_cohort_and_zero_output_on_log_axis(artifacts):
    _, summary_only = artifacts
    report = summary_only / "report/summary.json"
    data = json.loads(report.read_text())
    del data["conditions"][f"{LCLM}/s_d0_full"]
    data["paired"] = [pair for pair in data["paired"] if pair["target"].startswith(ICAE)]
    for item in [*data["conditions"].values(), *data["paired"]]:
        del item["cohorts"]["all"]
        del item["cohorts"]["answerable"]
    stats = data["conditions"][f"{LCLM}/s_dall_full"]["cohorts"]["guard"]
    stats["layers"][0]["post_o_norm"] = stats["slices"]["L0"]["post_o_norm"] = 0
    write_json(report, data)

    app = _dashboard_app(report)
    assert not app.exception
    assert _widget(app.sidebar.radio, "题群").options == ["不可答题"]
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[3]).run()
    _check_log_axis(app, "post_o_norm 使用对数纵轴")
    curve = json.loads(app.get("vega_lite_chart")[2].proto.spec)
    assert all("LCLM" not in cell["序列"] for cell in curve["layer"][1]["data"]["values"])
    _widget(app.sidebar.checkbox, "ICAE cr4 · s").uncheck().run()
    assert not app.exception and not app.sidebar.slider
    assert any("线性纵轴" in caption.value for caption in app.caption)
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[0]).run()
    assert not app.exception and app.dataframe[0].value["最大相邻层 Q 相对模长比"].tolist() == ["—"]
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[1]).run()
    assert not app.exception
    assert any(info.value == "当前筛选下暂无同题配对记录。" for info in app.info)


def test_phase_preserves_unexposed_slots_in_128_slot_period(artifacts):
    _, summary_only = artifacts
    report = summary_only / "report/summary.json"
    data = json.loads(report.read_text())
    geometry = data["geometry"][ICAE]["conditions"]["s_dall_full"]["all"]
    lifts = [0.5 + i / 128 for i in range(1, 128)]
    geometry["distractor_phase_lift"].update(phase_period=128, layers={"0": {
        "phase_lift": [None, *lifts], "phase_mass": [0, *(v * 3 / 127 for v in lifts)],
        "phase_exposure": [0] + [3 / 127] * 127,
    }})
    write_json(report, data)
    app = _dashboard_app(report)
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[2]).run()
    assert not app.exception
    chart = app.get("vega_lite_chart")[-1]
    spec = json.loads(chart.proto.spec)
    x = spec["layer"][0]["encoding"]["x"]
    assert x["scale"]["domain"] == list(range(128)) and x["axis"]["labelOverlap"] == "greedy"
    assert [row["phase_slot"] for row in _chart_rows(chart, spec)] == list(range(1, 128))
    assert app.dataframe[0].value["槽位"].tolist() == list(range(127, 117, -1))


def test_dashboard_script():
    script = Path(dashboard.__file__).parent / "scripts/dashboard.sh"
    assert script.is_file() and os.access(script, os.X_OK)
    assert "exp7_unified_xray_probe/dashboard.py" in script.read_text()


@pytest.mark.parametrize("module", [dashboard, dashboard_sidebar])
def test_dashboard_has_no_bare_expressions_for_streamlit_magic(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    docstrings = {
        node.body[0] for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    unexpected = [
        (node.lineno, ast.unparse(node)) for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and node not in docstrings
        and not isinstance(node.value, (ast.Call, ast.Yield, ast.YieldFrom))
    ]
    assert not unexpected
