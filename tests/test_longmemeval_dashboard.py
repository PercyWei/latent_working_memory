"""用独立的 LongMemEval 评分产物验证跨运行看板及公共展示接口。"""

import ast
from colorsys import rgb_to_hls
import json
import os
from pathlib import Path

from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest

from benchmarks.comparison_runs import prepare_runs
from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval import dashboard
from benchmarks.longmemeval.data import QUESTION_TYPES
from benchmarks.longmemeval.judge import JUDGE_MODEL, summarize_scores
from latent_working_memory.dashboard_charts import GROUPED_BAR_CONFIG, LEGEND_TIERS


S, ORACLE = "longmemeval_s_cleaned", "longmemeval_oracle"
SDCC = "sdcc-Qwen3-4B-Instruct-2507-compression-ratio-4-training-step-123456789"
FULL = "Qwen3-4B-Instruct-2507"
LABELS = ["sdcc · scale0", "sdcc · scale1", f"full-context · {FULL}"]
METRICS = [
    "总体准确率", "单会话·用户", "单会话·偏好", "单会话·助手", "跨会话", "时间推理", "知识更新", "不可回答",
]


@pytest.fixture
def paths(tmp_path):
    paths = {}
    for scope, prefix, correct in ((S, "s", {0, 4}), (ORACLE, "o", {0, 2, 3})):
        for alias, method, settings in (
            ("1", "sdcc", {"checkpoint": SDCC, "compress_ratio_scale": 1}),
            ("0", "sdcc", {"checkpoint": SDCC, "compress_ratio_scale": 0}),
            ("full", "full-context", {"model": {"model_name_or_path": FULL}}),
        ):
            directory = tmp_path / f"{prefix}-{alias}"
            directory.mkdir()
            paths[directory.name] = directory
            rows = [
                {
                    "question_id": "Q_abs_2" if i == 2 else f"Q{i}",
                    "metadata": {"question": "Which city?" if i == 2 else f"Question {i}?",
                                 "question_type": kind, "question_date": f"date-{prefix}"},
                    "reference": f"reference {i}", "hypothesis": f"{directory.name} answer {i}",
                    "autoeval_label": {"model": JUDGE_MODEL, "label": i in correct},
                }
                for i, kind in enumerate(QUESTION_TYPES)
            ]
            # 两份结果刻意逆序，配对与答案必须按题号对齐。
            if scope == ORACLE:
                rows.reverse()
            write_jsonl(directory / "details.jsonl", rows)
            write_json(directory / "summary.json", {
                "benchmark": scope, "method": method, "settings": settings,
                "data": {"benchmark": scope, "source_commit": "test", "filename": f"{scope}.json",
                         "samples": len(rows), "fingerprint": scope},
                "judge": {"model": JUDGE_MODEL}, "metrics": summarize_scores(rows),
            })
    return paths


def test_script_and_cli(tmp_path):
    script = Path(dashboard.__file__).parent / "scripts/dashboard.sh"
    assert script.is_file() and os.access(script, os.X_OK)
    source = script.read_text()
    assert 'exec .venv/bin/python -m benchmarks.longmemeval.dashboard "$@"' in source
    assert 'exec .venv/bin/python -m streamlit run benchmarks/longmemeval/dashboard.py -- "$@"' in source
    manifest = tmp_path / "runs.txt"
    manifest.write_text("# 说明\n\n b/run \n")
    argv = ["--run", "a/run", "--run", "other", "--run-file", str(manifest)]
    root = script.parents[3]
    assert dashboard.parse_run_paths("LongMemEval", argv) == {
        "run": root / "a/run", "other": root / "other", "b/run": root / "b/run",
    }
    for args in ([], [*argv, "--run", "b/../b/run"]):
        with pytest.raises(SystemExit) as error:
            dashboard.main(args)
        assert error.value.code == 2


def test_config_pairing_and_compact_labels(paths):
    prepared = dashboard.load_prepared_runs(paths)
    configs = dashboard._config_entries(prepared)
    dashboard._assign_compact_labels(configs)
    assert [cfg["label"] for cfg in configs] == LABELS
    assert [cfg["short_label"] for cfg in configs] == ["scale0", "scale1", LABELS[-1]]
    assert len({cfg["id"] for cfg in configs}) == 3
    for cfg in configs:
        assert set(cfg["runs"]) == {S, ORACLE}
        assert cfg["color"] == next(iter(cfg["runs"].values()))["color"]
        assert cfg["stage"] is None and cfg["judge"] == JUDGE_MODEL
        assert all(str(run["directory"]) in cfg["help"] for run in cfg["runs"].values())
    assert SDCC in configs[0]["help"]
    assert dashboard._legend_groups(configs, "label") == [LABELS[:2], LABELS[2:]]


def test_icae_stages_and_checkpoint_legend_groups():
    runs = []
    for stage, checkpoint in (("finetuned", "a.pt"), ("pretrained", "z.pt")):
        for ratio in (16, 8, 4):
            alias = f"{stage}-{ratio}"
            settings = {"stage": stage, "checkpoint": checkpoint, "fixed_mem_size": 128,
                        "mean_compression_rate": ratio}
            runs.append({"label": alias, "directory": Path(alias), "summary": {
                "benchmark": S, "method": "icae", "settings": settings, "judge": {"model": JUDGE_MODEL},
            }})
    prepared = prepare_runs(runs)
    configs = dashboard._config_entries(prepared)
    dashboard._assign_compact_labels(configs)
    labels = [f"icae · {stage} · mem128_cr{ratio}"
              for stage in ("pretrained", "finetuned") for ratio in (4, 8, 16)]
    assert [cfg["label"] for cfg in configs] == labels
    assert [cfg["short_label"] for cfg in configs] == [s.removeprefix("icae · ") for s in labels]
    chart_runs = [dict(run, chart_label=cfg["label"]) for run, cfg in zip(prepared, configs, strict=True)]
    assert dashboard._legend_groups(chart_runs) == [labels[:3], labels[3:]]
    assert dashboard._legend_groups(chart_runs[:3]) is None
    assert dashboard._legend_groups(chart_runs[::3]) is None
    assert dashboard._legend_groups([chart_runs[0], chart_runs[3], chart_runs[1]]) is None


def test_checkpoint_judge_and_repeated_directory_disambiguation():
    runs = []
    for checkpoint, judge, alias in (
        ("model10", "a", "other"), ("model2", "a", "repeat2"),
        ("model2", "a", "repeat1"), ("model2", "b", "judge-b"),
    ):
        for scope in (S, ORACLE):
            runs.append({
                "directory": Path(checkpoint, judge, scope), "label": f"{alias}-{scope}",
                "summary": {"benchmark": scope, "method": "lclm", "judge": {"model": judge},
                            "settings": {"mode": "compressed", "checkpoint": checkpoint,
                                         "compression_ratio": 4}},
            })
    prepared = prepare_runs(runs)
    configs = dashboard._config_entries(prepared)
    dashboard._assign_compact_labels(configs)
    assert len({cfg["id"] for cfg in configs}) == 4
    assert [cfg["checkpoint"] for cfg in configs] == ["model2"] * 3 + ["model10"]
    assert all(set(cfg["runs"]) == {S, ORACLE} for cfg in configs)
    assert {cfg["label"] for cfg in configs} == {
        "lclm · model10 · cr4", "lclm · model2 · cr4 · b",
        *(f"lclm · model2 · cr4 · a · {alias}-{ORACLE}" for alias in ("repeat1", "repeat2")),
    }


def test_prepared_cache_uses_size_and_mtime_for_each_file(paths):
    directory = paths["s-0"]
    items = [("alias", directory)]
    original = dashboard.load_prepared_runs(dict(items))[0]
    summary = directory / "summary.json"
    mtime = summary.stat().st_mtime_ns
    content = json.loads(summary.read_text())
    content["settings"]["compress_ratio_scale"] = 2
    write_json(summary, content)
    os.utime(summary, ns=(mtime, mtime))
    # 内容有变，签名完全相同，应命中之前从字典输入建立的缓存。
    assert dashboard.load_prepared_runs(items)[0] == original
    os.utime(summary, ns=(mtime, mtime + 1_000_000_000))
    assert dashboard.load_prepared_runs(items)[0]["setting"] == "scale2"
    content["settings"]["compress_ratio_scale"] = 12
    write_json(summary, content)
    os.utime(summary, ns=(mtime, mtime + 1_000_000_000))
    assert dashboard.load_prepared_runs(items)[0]["setting"] == "scale12"

    details = directory / "details.jsonl"
    mtime = details.stat().st_mtime_ns
    details.write_text(details.read_text().replace("answer 0", "answer X"))
    os.utime(details, ns=(mtime, mtime + 1_000_000_000))
    assert dashboard.load_prepared_runs(items)[0]["records"]["Q0"]["hypothesis"] == "s-0 answer X"
    details.write_text(details.read_text().replace("answer X", "answer changed"))
    os.utime(details, ns=(mtime, mtime + 1_000_000_000))
    assert dashboard.load_prepared_runs(items)[0]["records"]["Q0"]["hypothesis"] == "s-0 answer changed"
    details.unlink()
    with pytest.raises(FileNotFoundError):
        dashboard.load_prepared_runs(items)


def _app(*directories):
    argv = ["--run", *map(str, directories)]
    return AppTest.from_string(f"from benchmarks.longmemeval.dashboard import main\nmain({argv!r})").run()


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _sections(app):
    assert not app.exception and not app.error
    return [element for element in app.main
            if element.type == "flex_container" and element.proto.flex_container.border]


def _chart_rows(chart, spec):
    dataset = next(ds for ds in chart.proto.datasets if ds.name == spec["data"]["name"])
    return open_stream(dataset.data.data).read_all().to_pylist()


def _check_chart(chart, field):
    spec = json.loads(chart.proto.spec)
    assert spec["config"]["view"]["stroke"] is None
    assert spec["config"]["bar"] == GROUPED_BAR_CONFIG["bar"]
    plot, legend = spec["layer"]
    bar, cap, zero = plot["layer"][-3:]
    enc = bar["encoding"]
    assert bar["mark"]["type"] == "bar"
    assert enc["x"]["field"] == "指标" and enc["x"]["sort"] == METRICS
    assert enc["x"]["axis"]["title"] is enc["y"]["title"] is None
    assert enc["x"]["axis"]["gridDash"] == [4, 4]
    assert enc["color"]["scale"]["domain"] == enc["xOffset"]["sort"] == LABELS
    assert enc["y"]["field"] == field
    assert cap["mark"]["yOffset"] < 0 and cap["encoding"]["y2"] == {"datum": 0}
    assert zero["mark"]["text"] == "0"
    assert cap["transform"][-1] == zero["transform"][-1] == {"filter": f'datum["{field}"] === 0'}
    assert "legend_hover" in enc["opacity"]["condition"]["test"]
    assert bar["transform"] == [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    main, pin = legend["layer"][-2:]
    for hitbox, hover, click in (
        (main, "legend_hover", "legend_hidden"),
        (pin, "legend_pin_hover", "legend_pinned"),
    ):
        params = {p["name"]: p["select"] for p in hitbox["params"]}
        source = f"@{hitbox['name']}_marks:"
        assert params[hover]["on"] == source + "pointerover"
        assert params[click]["on"] == source + "click"
        assert all(p["fields"] == ["运行"] for p in params.values())
    cells = legend["data"]["values"]
    assert [cell["运行"] for cell in cells] == LABELS
    for tier in range(len(LEGEND_TIERS)):
        layout = [cell["_legend_tiers"][tier] for cell in cells]
        widths = [cell["x1"] - cell["x0"] for cell in layout]
        assert widths == pytest.approx([widths[0]] * len(widths))
        assert layout[-1]["y0"] not in {cell["y0"] for cell in layout[:2]}

    tooltips = {t["field"]: t.get("format") for t in enc["tooltip"]}
    assert {"运行", "checkpoint / 模型", "指标"} <= tooltips.keys()
    if field == "差值":
        assert spec["description"] == "横轴为指标，纵轴为同配置 S 减 Oracle 的准确率差值，参考线为 0"
        assert plot["layer"][0]["mark"]["type"] == "rule"
        assert plot["layer"][0]["encoding"]["y"]["datum"] == 0
        assert enc["y"]["axis"]["format"] == "+.0%"
        assert tooltips["差值"] == "+.2%" and tooltips["Oracle"] == tooltips["S"] == ".2%"
    else:
        assert "设置" in tooltips and tooltips["准确率"] == ".2%"
        assert enc["y"]["scale"]["domain"] == [0, 1] and enc["y"]["axis"]["format"] == ".0%"
    rows = _chart_rows(chart, spec)
    assert {row["运行"] for row in rows} == set(LABELS)
    assert any(row[field] == 0 for row in rows)
    return rows, enc["color"]["scale"]["range"]


def test_overview_charts_and_paired_counts(paths):
    app = _app(*paths.values())
    sections = _sections(app)
    assert app.title[0].value == "LongMemEval · 运行比较"
    assert _widget(app.sidebar.radio, "看板视图").options == ["总览与准确率对比", "逐题回答对照"]
    assert [section.subheader[0].value for section in sections] == [
        "LongMemEval-S · 准确率", "LongMemEval-Oracle · 准确率", "同配置 S − Oracle 差值", "准确率统计",
    ]
    assert [len(section.get("vega_lite_chart")) for section in sections] == [1, 1, 1, 0]
    s, oracle, delta = app.get("vega_lite_chart")
    for chart, scope in ((s, "S"), (oracle, "Oracle")):
        desc = json.loads(chart.proto.spec)["description"]
        assert desc == f"横轴为指标，纵轴为LongMemEval-{scope}准确率（0%–100%）"
        rows, colors = _check_chart(chart, "准确率")
        assert {row["设置"] for row in rows} == {scope}
        assert {row["checkpoint / 模型"] for row in rows} == {SDCC, FULL}
        if scope == "S":
            s_colors = colors
        else:
            assert colors == s_colors
    rows, colors = _check_chart(delta, "差值")
    assert colors == s_colors and len(set(colors)) == len(LABELS)
    assert all(row["差值"] == pytest.approx(row["S"] - row["Oracle"]) for row in rows)
    assert {row["差值"] for row in rows} >= {-1, 0, 1}
    paired, table = (frame.value for frame in app.dataframe)
    assert list(paired.columns) == [
        "运行", "Oracle 总体", "S 总体", "Δ总体", "Δ题型宏平均", "Δ不可回答",
        "同对", "仅 Oracle 对", "仅 S 对", "同错",
    ]
    assert paired["运行"].tolist() == LABELS
    for row in paired.values:
        assert row[1:].tolist() == pytest.approx([3 / 6, 2 / 6, -1 / 6, -1 / 6, -1, 1, 2, 1, 2])
    assert list(table.columns) == [
        "运行", "设置", "方法", "checkpoint / 模型", "评估设置", "裁判", "题数", "不可回答题数",
        *METRICS, "题型宏平均",
    ]
    assert table["运行"].tolist() == [name for name in LABELS for _ in range(2)]
    assert table["设置"].tolist() == ["S", "Oracle"] * 3
    assert table["评估设置"].tolist() == ["scale0"] * 2 + ["scale1"] * 2 + ["—"] * 2
    assert table["题数"].tolist() == [6] * 6 and table["不可回答题数"].tolist() == [1] * 6
    assert sections[-1].expander[0].label == "运行配置"
    assert len(sections[-1].expander[0].json) == 6


def test_unavailable_metrics_and_empty_series(paths):
    directories = paths["s-0"], paths["o-0"]
    for directory in directories:
        rows = list(dashboard.load_run("subset", directory)["records"].values())
        rows = [row for row in rows if row["question_id"] == "Q0"]
        summary = directory / "summary.json"
        content = json.loads(summary.read_text())
        content["metrics"] = summarize_scores(rows)
        content["data"]["samples"] = len(rows)
        write_json(summary, content)
        write_jsonl(directory / "details.jsonl", rows)
    app = _app(*directories)
    assert not app.exception and len(app.get("vega_lite_chart")) == 3
    for chart in app.get("vega_lite_chart"):
        rows = _chart_rows(chart, json.loads(chart.proto.spec))
        assert [row["指标"] for row in rows] == METRICS[:2]
    assert app.dataframe[0].value[["Δ题型宏平均", "Δ不可回答"]].isna().all().all()
    empty = AppTest.from_string(
        "from benchmarks.longmemeval.dashboard import _render_accuracy_chart\n"
        "_render_accuracy_chart([], {}, title_label='S')"
    ).run()
    assert not empty.exception and not empty.get("vega_lite_chart")
    assert empty.info[0].value == dashboard.NO_POINTS


def test_skipped_runs_excluded_from_verdicts_and_transitions(paths):
    directory = paths["s-0"]
    run = dashboard.load_run("S", directory)
    rows = list(run["records"].values())
    for row in rows:
        row.update(status="skipped", skip_reason="too long", hypothesis=None, autoeval_label=None)
    write_jsonl(directory / "details.jsonl", rows)
    write_json(directory / "summary.json", {**run["summary"], "metrics": summarize_scores(rows)})
    app = _app(directory, paths["o-0"])
    assert not app.exception and not app.error
    paired, table = (frame.value for frame in app.dataframe)
    assert paired[["同对", "仅 Oracle 对", "仅 S 对", "同错"]].sum().sum() == 0
    assert paired["Δ总体"].isna().all()
    assert table["覆盖率"].tolist() == [0, 1]
    _widget(app.sidebar.radio, "看板视图").set_value("逐题回答对照").run()
    assert not app.exception and any("已跳过 · too long" in c.value for c in app.caption)
    assert "1/1 对" in _widget(app.selectbox, "题目").options[0]
    _widget(app.selectbox, "判定筛选").select("all_wrong").run()
    assert app.info and not app.exception and not app.code


def test_refresh_revalidates_aligned_questions(paths):
    app = _app(paths["s-0"], paths["o-0"])
    details = paths["o-0"] / "details.jsonl"
    mtime = details.stat().st_mtime_ns
    details.write_text(details.read_text().replace("reference 0", "reference X"))
    os.utime(details, ns=(mtime, mtime))
    _widget(app.sidebar.button, "刷新数据").click().run()
    assert not app.exception and not app.get("vega_lite_chart")
    assert app.error[0].value == "无法读取评估结果。o-0 的题目或参考答案与其他运行不一致"


def test_sidebar_selection_and_scope_switch(paths):
    app = _app(*paths.values())

    def box(label):
        return _widget(app.sidebar.checkbox, label)

    sidebar_boxes = [
        element for element in app.sidebar
        if element.type == "flex_container" and element.proto.flex_container.border
    ]
    assert len(sidebar_boxes) == 4
    for action in ("全选", "清空"):
        button = _widget(app.sidebar.button, action)
        assert button.proto.type == "tertiary"

    assert all(cb.value for cb in app.sidebar.checkbox)
    assert [cb.label for cb in app.sidebar.checkbox] == [
        "LongMemEval-S", "LongMemEval-Oracle", "**sdcc**（2/2）", LABELS[-1],
    ]
    toggle = app.sidebar.button(key="lme-toggle:sdcc")
    assert toggle.label == "▸"
    box("**sdcc**（2/2）").uncheck().run()
    assert not app.exception
    assert app.dataframe[0].value["运行"].tolist() == LABELS[-1:]

    toggle = app.sidebar.button(key="lme-toggle:sdcc")
    toggle.click().run()
    assert app.sidebar.button(key="lme-toggle:sdcc").label == "▾"
    assert SDCC in box("scale0").help
    assert not box("scale0").value and not box("scale1").value

    box("scale1").check().run()
    assert not box("**sdcc**（1/2）").value
    app.sidebar.button(key="lme-toggle:sdcc").click().run()
    assert app.sidebar.button(key="lme-toggle:sdcc").label == "▸"
    _widget(app.sidebar.radio, "看板视图").set_value("逐题回答对照").run()
    _widget(app.sidebar.radio, "看板视图").set_value("总览与准确率对比").run()
    app.sidebar.button(key="lme-toggle:sdcc").click().run()
    assert not box("scale0").value and box("scale1").value and not box("**sdcc**（1/2）").value

    box("**sdcc**（1/2）").check().run()
    assert box("scale0").value and box("scale1").value and box("**sdcc**（2/2）").value
    _widget(app.sidebar.button, "清空").click().run()
    assert not app.exception and app.info[0].value == "请在左侧勾选至少一个运行配置。"
    assert not app.get("vega_lite_chart") and box("LongMemEval-S").value
    _widget(app.sidebar.button, "全选").click().run()
    assert len(app.get("vega_lite_chart")) == 3 and all(cb.value for cb in app.sidebar.checkbox)
    box("LongMemEval-Oracle").uncheck().run()
    assert [section.subheader[0].value for section in _sections(app)] == [
        "LongMemEval-S · 准确率", "准确率统计",
    ]
    assert app.dataframe[0].value["设置"].tolist() == ["S"] * 3
    assert any(c.value == "当前选中 · 3 / 6 份结果" for c in app.sidebar.caption)
    box("LongMemEval-S").uncheck().run()
    assert not app.exception and app.info[0].value == "请在左侧勾选至少一个评估设置。"
    box("LongMemEval-Oracle").check().run()
    assert app.dataframe[0].value["设置"].tolist() == ["Oracle"] * 3


def test_unpaired_results_and_single_scope(paths):
    app = _app(paths["s-0"], paths["o-1"])
    assert len(app.get("vega_lite_chart")) == 2 and len(app.dataframe) == 1
    _widget(app.sidebar.checkbox, "LongMemEval-S").uncheck().run()
    assert not app.exception and _widget(app.sidebar.checkbox, LABELS[1]).value
    app = _app(paths["s-0"])
    single_boxes = [
        element for element in app.sidebar
        if element.type == "flex_container" and element.proto.flex_container.border
    ]
    assert len(single_boxes) == 3
    assert [cb.label for cb in app.sidebar.checkbox] == LABELS[:1]
    assert [b.label for b in app.sidebar.button] == ["刷新数据"]
    _widget(app.sidebar.radio, "看板视图").set_value("逐题回答对照").run()
    verdict = _widget(app.selectbox, "判定筛选")
    assert verdict.options == ["全部", "错误", "正确"]
    verdict.select("wrong").run()
    assert len(_widget(app.selectbox, "题目").options) == 4
    _widget(app.selectbox, "判定筛选").select("correct").run()
    assert not app.exception and len(_widget(app.selectbox, "题目").options) == 2
    assert app.markdown[0].value == f"**{LABELS[0]}**"


def test_answer_filters_and_cards(paths):
    app = _app(*paths.values())
    _widget(app.sidebar.radio, "看板视图").set_value("逐题回答对照").run()
    assert not app.exception and not app.get("vega_lite_chart")
    assert _widget(app.selectbox, "题型").options == ["全部", *METRICS[1:-1]]
    assert _widget(app.selectbox, "题群").options == ["全部", "可答题", "不可答题"]
    assert _widget(app.selectbox, "判定筛选").options == ["全部", "存在分歧", "全部错误", "全部正确"]
    for verdict, expected in (("all_correct", 1), ("all_wrong", 2), ("disagree", 3)):
        _widget(app.selectbox, "判定筛选").select(verdict).run()
        assert len(_widget(app.selectbox, "题目").options) == expected
        assert any(c.value == f"符合筛选条件：{expected} / 6 题" for c in app.caption)
    _widget(app.selectbox, "题群").select("answerable").run()
    assert len(_widget(app.selectbox, "题目").options) == 2
    _widget(app.selectbox, "题型").select("single-session-assistant").run()
    assert not app.exception and app.info[0].value == "当前筛选条件下没有题目。"
    assert not app.code and not app.text
    _widget(app.selectbox, "题群").select("unanswerable").run()
    for keyword in ("q_ABS", "ciTY"):
        _widget(app.text_input, "关键词筛选").input(keyword).run()
        assert _widget(app.selectbox, "题目").options == ["Q_abs_2 · [单会话·助手 · 不可答] · 3/6 对 · Which city?"]
    assert app.text[0].value == "Which city?" and app.code[0].value == "reference 2"
    cards = [section for section in _sections(app) if len(section.code) == 1 and section.markdown]
    assert len(cards) == 6
    for index, card in enumerate(cards):
        scope, prefix, verdict = ("S", "s", ":red[错误]") if index % 2 == 0 else ("Oracle", "o", ":green[正确]")
        assert card.markdown[0].value == f"**{LABELS[index // 2]} · {scope}**"
        assert card.markdown[1].value == f"判定 {verdict} · 设置 {scope} · 提问日期 date-{prefix}"
        assert card.code[0].value == f"{prefix}-{('0', '1', 'full')[index // 2]} answer 2"
    _widget(app.text_input, "关键词筛选").input("absent").run()
    assert app.info[0].value == "当前筛选条件下没有题目。"


def test_raw_runs_public_api_and_interleaved_legend(paths):
    items = [(name, paths[name]) for name in ("s-0", "s-full", "s-1")]
    runs = dashboard.load_runs(items)
    assert dashboard._legend_groups(runs, "label") is None
    assert dashboard._legend_groups([runs[0], runs[2], runs[1]], "label") == [["s-0", "s-1"], ["s-full"]]
    source = (
        "from pathlib import Path\n"
        "from benchmarks.longmemeval.dashboard import load_runs, show_runs, show_scores, show_answers\n"
        f"items = [(key, Path(path)) for key, path in {[(k, str(p)) for k, p in items]!r}]\n"
    )
    app = AppTest.from_string(source + "show_runs(items)").run()
    assert len(_sections(app)) >= 2 and app.expander[0].label == "运行配置"
    assert len(app.get("vega_lite_chart")) == 1 and len(app.code) == 4
    table = app.dataframe[0].value
    assert list(table.columns) == ["运行", "设置", "方法", "裁判", "题数", "不可回答题数", *METRICS, "题型宏平均"]
    assert table["运行"].tolist() == ["s-0", "s-full", "s-1"]
    source += "runs = load_runs(items)\n"
    colors = {"s-0": "#112233", "s-full": "#334455", "s-1": "#556677"}
    app = AppTest.from_string(source + f"show_scores(runs, {colors!r})\nshow_answers(runs)").run()
    assert not app.exception and app.dataframe[0].value.equals(table)
    assert [header.value for header in app.subheader] == ["准确率统计", "逐题回答对照"]
    spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
    bar = spec["layer"][0]["layer"][0]
    assert bar["encoding"]["color"]["scale"] == {"domain": list(colors), "range": list(colors.values())}
    app = AppTest.from_string(source + "show_scores(runs, show_chart=False)").run()
    assert not app.exception and not app.get("vega_lite_chart") and app.dataframe[0].value.equals(table)


def test_disjoint_setting_checkpoints_share_hue_family():
    runs = []
    for stage, checkpoint in (("finetuned", "ft.pt"), ("pretrained", "pt.pt")):
        for ratio in (16, 8, 4):
            for scope in (S, ORACLE):
                runs.append({
                    "label": f"icae-{stage}-{ratio}-{scope}",
                    "directory": Path("icae", stage, str(ratio), scope),
                    "summary": {
                        "benchmark": scope, "method": "icae", "judge": {"model": JUDGE_MODEL},
                        "settings": {"stage": stage, "checkpoint": checkpoint,
                                     "fixed_mem_size": 128, "mean_compression_rate": ratio},
                    },
                })
    for ratio in (16, 4, 8):
        for scope in (S, ORACLE):
            runs.append({
                "label": f"lclm-{ratio}-{scope}",
                "directory": Path("lclm", f"0.6b-4b-LCLM-{ratio}x", scope),
                "summary": {
                    "benchmark": scope, "method": "lclm", "judge": {"model": JUDGE_MODEL},
                    "settings": {"mode": "compressed",
                                 "checkpoint": f"/models/0.6b-4b-LCLM-{ratio}x",
                                 "compression_ratio": ratio},
                },
            })
    for ratio in (8, 16, 4):
        for scope in (S, ORACLE):
            runs.append({
                "label": f"lp-{ratio}-{scope}",
                "directory": Path("lp", f"qwen_cr{ratio}", scope),
                "summary": {
                    "benchmark": scope, "method": "latentpress", "judge": {"model": JUDGE_MODEL},
                    "settings": {"factor": ratio, "enc_window": 512,
                                 "checkpoint": f"/models/qwen_cr{ratio}"},
                },
            })

    prepared = prepare_runs(runs)
    configs = dashboard._config_entries(prepared)
    dashboard._assign_compact_labels(configs)

    def hls(hex_color):
        r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return rgb_to_hls(r, g, b)

    by_method = {}
    for cfg in configs:
        by_method.setdefault(cfg["method"], []).append(cfg)
        assert cfg["runs"][S]["color"] == cfg["runs"][ORACLE]["color"] == cfg["color"]

    lclm_hls = [hls(cfg["color"]) for cfg in by_method["lclm"]]
    lp_hls = [hls(cfg["color"]) for cfg in by_method["latentpress"]]
    icae_pt_hls = [hls(cfg["color"]) for cfg in by_method["icae"][:3]]
    icae_ft_hls = [hls(cfg["color"]) for cfg in by_method["icae"][3:]]

    for family in (lclm_hls, lp_hls, icae_pt_hls, icae_ft_hls):
        hues = [item[0] for item in family]
        lights = [item[1] for item in family]
        assert max(hues) - min(hues) < 0.015
        assert lights[0] < lights[1] < lights[2]

    assert abs(lclm_hls[0][0] - lp_hls[0][0]) > 0.05
    assert abs(icae_pt_hls[0][0] - icae_ft_hls[0][0]) > 0.05
    assert dashboard._legend_groups(configs, "label") == [
        [cfg["label"] for cfg in by_method["icae"][:3]],
        [cfg["label"] for cfg in by_method["icae"][3:]],
        [cfg["label"] for cfg in by_method["lclm"]],
        [cfg["label"] for cfg in by_method["latentpress"]],
    ]


def test_dashboard_has_no_bare_expressions_for_streamlit_magic():
    tree = ast.parse(Path(dashboard.__file__).read_text(encoding="utf-8"))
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
