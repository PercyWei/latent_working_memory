"""以小型评分产物端到端检查公共 benchmark 与各方法的 Streamlit 看板。"""

import ast
from colorsys import rgb_to_hls
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest

from benchmarks.dashboard_data import file_signature
from benchmarks.data import LOCOMO_COMMIT, RULER_TASKS
from benchmarks.io import write_json, write_jsonl
from benchmarks.judge_score import score_run
from benchmarks.locomo.records import summarize
from benchmarks.longbench_qa.evaluate import summarize_scores as longbench_scores
from benchmarks.musique.evaluate import summarize_scores as musique_scores
from benchmarks.qasper.evaluate import summarize_scores as qasper_scores
from benchmarks.scoring import summarize_scores
from benchmarks.vendor.longbench import score_answer as longbench_f1
from benchmarks.vendor.qasper import ANSWER_TYPES
from latent_working_memory.dashboard_charts import GROUPED_BAR_CONFIG


ROOT = Path(__file__).resolve().parents[1]
TTT = ("e2_ttt", "lact", "in_place_ttt")
ENTRIES = {
    "benchmarks/locomo": "compare",
    **{f"benchmarks/{name}": "dashboard"
       for name in ("longmemeval", "musique", "qasper", "longbench_qa")},
    **{f"reproductions/{name}": "evaluation/dashboard"
       for name in ("icae", "autocompressors", "sdcc", "lclm", "latentpress", "gmsa", "cocom", "pisco", *TTT)},
}
SDCC = {"checkpoint": "/models/sdcc", "compress_ratio_scale": 1}
FULL = {"model": {"model_name_or_path": "/models/Qwen"}}
VIEWS = ["总览与指标对比", "逐题回答对照"]


@pytest.mark.parametrize("directory,entry", ENTRIES.items())
def test_executable_dashboard_scripts(directory, entry):
    script = ROOT / directory / "scripts/dashboard.sh"
    assert script.is_file() and os.access(script, os.X_OK)
    source = script.read_text()
    module = f"{directory}/{entry}"
    assert f'exec .venv/bin/python -m {module.replace("/", ".")} "$@"' in source
    assert f'exec .venv/bin/python -m streamlit run {module}.py -- "$@"' in source


@pytest.mark.parametrize("module", [
    *(f"{folder}/{entry}" for folder, entry in ENTRIES.items()),
    "benchmarks/dashboard_data", "benchmarks/comparison_runs", "benchmarks/dashboard_ui",
    "benchmarks/comparison_dashboard", "benchmarks/checkpoint_dashboard",
    "benchmarks/locomo/dashboard", "benchmarks/ruler_dashboard",
    "src/latent_working_memory/dashboard_sidebar",
    *(f"src/latent_working_memory/baselines/{method}/dashboard"
      for method in ("vanilla", "bm25_rag", "dense_rag")),
])
def test_no_bare_expressions_for_streamlit_magic(module):
    tree = ast.parse((ROOT / f"{module}.py").read_text(encoding="utf-8"))
    docstrings = {
        node.body[0] for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    assert not [
        (node.lineno, ast.unparse(node)) for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and node not in docstrings
        and not isinstance(node.value, (ast.Call, ast.Yield, ast.YieldFrom))
    ]


def _write(directory, summary, rows):
    directory.mkdir(parents=True)
    write_json(directory / "summary.json", summary)
    write_jsonl(directory / "details.jsonl", rows)
    return directory


def _locomo(directory, method, settings, scores=(1, 0.5, 0, 1), judge=None, ratio=None):
    rows = [
        {"id": f"Q{i}", "metadata": {"category": i + 1, "conversation_id": f"c{i // 2}",
                                    "question": f"Which city {i}?"},
         "references": [f"city {i}"], "prediction": f"{method} answer {i}", "score": score}
        for i, score in enumerate(scores)
    ]
    if ratio:
        for row in rows:
            row["context"] = {"context_tokens": 16, "memory_tokens": 16 // ratio}
    summary = summarize({
        "method": method, "settings": settings, "benchmark": "locomo",
        "data": {"source_commit": LOCOMO_COMMIT, "samples": len(rows), "fingerprint": "tiny"},
    }, rows)
    if ratio:
        summary["method_metrics"] = {"mean_memory_tokens": 16 // ratio, "mean_retention_ratio": 1 / ratio}
    _write(directory, summary, rows)
    if judge is not None:
        write_jsonl(directory / "judge_details.jsonl", [
            {"question_id": row["id"], "correct": correct, "reason": f"{method} verdict {row['id']}"}
            for row, correct in zip(rows, judge, strict=True)
        ])
        write_json(directory / "judge_summary.json", {
            "benchmark": "locomo", "model": "tiny-judge",
            "details_sha256": sha256((directory / "details.jsonl").read_bytes()).hexdigest(),
            "metrics": {
                "metric": "judge_accuracy", "samples": len(rows), "score": sum(judge) / len(rows),
                "groups": [{"category": i, "samples": 1, "score": int(correct)}
                           for i, correct in enumerate(judge, 1)],
            },
        })
    return directory


def _qa(directory, benchmark, settings, rows):
    split, scorer = ("dev", musique_scores) if benchmark == "musique" else ("test", qasper_scores)
    return _write(directory, {
        "benchmark": benchmark, "split": split, "method": "sdcc", "settings": settings,
        "data": {"split": split, "samples": len(rows), "filename": f"{split}.json",
                 "source_release": "tiny", "fingerprint": settings.get("input_variant", split)},
        "scoring": {"source_commit": "test"}, "metrics": scorer(rows),
    }, rows)


def _comparison(name, *paths):
    entry = ENTRIES[f"benchmarks/{name}"]
    argv = ["--run", *map(str, paths)]
    return AppTest.from_string(f"from benchmarks.{name}.{entry} import main\nmain({argv!r})").run()


def _baseline(monkeypatch, name, *paths):
    script = (ROOT / "src/latent_working_memory/baselines/vanilla/dashboard.py" if name == "vanilla"
              else ROOT / f"reproductions/{name}/evaluation/dashboard.py")
    monkeypatch.setattr(sys, "argv", [str(script), "--output-dir", *map(str, paths)])
    return AppTest.from_file(str(script)).run()


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _boxes(area):
    return [block for block in area
            if block.type == "flex_container" and block.proto.flex_container.border]


def _overview(app, count):
    assert not app.exception and not app.error
    assert len(_boxes(app.sidebar)) == count
    view = _widget(app.sidebar.radio, "看板视图")
    assert view.options == VIEWS and view.value == VIEWS[0]
    assert _widget(app.sidebar.button, "刷新数据").proto.type == "tertiary"
    assert not app.text_input


def _answers(app):
    _widget(app.sidebar.radio, "看板视图").set_value(VIEWS[1]).run()
    assert not app.exception and not app.error and not app.get("vega_lite_chart")
    assert _boxes(app.main)[0].subheader[0].value == VIEWS[1]


def _chart(chart, delta=False):
    spec = json.loads(chart.proto.spec)
    assert "横轴" in spec["description"] and "纵轴" in spec["description"]
    assert spec["config"]["view"]["stroke"] is None
    assert spec["config"]["bar"] == GROUPED_BAR_CONFIG["bar"]
    plot, legend = spec["layer"]
    bar, cap, zero = plot["layer"][-3:]
    enc = bar["encoding"]
    scale = enc["color"]["scale"]
    field = enc["y"]["field"]
    assert bar["mark"]["type"] == "bar" and enc["color"]["legend"] is None
    assert enc["x"]["axis"]["gridDash"] == [4, 4]
    assert enc["x"]["axis"]["title"] is enc["y"]["title"] is None
    assert enc["xOffset"]["sort"] == scale["domain"]
    assert cap["mark"]["yOffset"] < 0 and cap["encoding"]["y2"] == {"datum": 0}
    assert zero["mark"]["text"] == "0"
    assert cap["transform"][-1] == zero["transform"][-1] == {"filter": f'datum["{field}"] === 0'}
    assert bar["transform"] == [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
    assert "legend_hover" in enc["opacity"]["condition"]["test"]
    main, pin = legend["layer"][-2:]
    for hitbox, hover, click in (
        (main, "legend_hover", "legend_hidden"),
        (pin, "legend_pin_hover", "legend_pinned"),
    ):
        params = {p["name"]: p["select"] for p in hitbox["params"]}
        source = f"@{hitbox['name']}_marks:"
        assert params[hover]["on"] == source + "pointerover"
        assert params[click]["on"] == source + "click"
        assert all(p["fields"] == [enc["color"]["field"]] for p in params.values())
    assert [cell[enc["color"]["field"]] for cell in legend["data"]["values"]] == scale["domain"]
    if delta:
        rule = plot["layer"][0]
        assert rule["mark"]["type"] == "rule" and rule["encoding"]["y"]["datum"] == 0
        assert enc["y"]["axis"]["format"] == "+.0%"
    else:
        assert enc["y"]["scale"]["domain"] == [0, 1] and enc["y"]["axis"]["format"] == ".0%"
    dataset = next(ds for ds in chart.proto.datasets if ds.name == spec["data"]["name"])
    rows = open_stream(dataset.data.data).read_all().to_pylist()
    assert {row[enc["color"]["field"]] for row in rows} == set(scale["domain"])
    return scale, rows


def test_locomo_judge_and_answer_comparison(tmp_path):
    sdcc = _locomo(tmp_path / "a", "sdcc", SDCC, judge=(True, False, False, True))
    full = _locomo(tmp_path / "b", "vanilla", FULL, scores=(1, 0.25, 0, 1),
                   judge=(False, False, True, True))
    app = _comparison("locomo", sdcc, full)
    _overview(app, 3)
    assert [box.subheader[0].value for box in _boxes(app.main)] == [
        "LoCoMo · F1", "LoCoMo · Judge Accuracy", "指标统计",
    ]
    f1, judge = app.get("vega_lite_chart")
    palette, scores = _chart(f1)
    assert palette["domain"] == ["sdcc · scale1", "vanilla · Qwen"]
    assert len(set(palette["range"])) == 2
    assert any(row["得分"] == 0 for row in scores)
    judge_palette, verdicts = _chart(judge)
    assert judge_palette == palette
    assert {row["Judge Accuracy"] for row in verdicts} == {0, 0.5, 1}
    for chart in (f1, judge):
        bar = json.loads(chart.proto.spec)["layer"][0]["layer"][0]
        tooltip = {t["field"]: t.get("format") for t in bar["encoding"]["tooltip"]}
        assert {"运行", "checkpoint / 模型", "指标"} <= tooltip.keys()
        assert tooltip[bar["encoding"]["y"]["field"]] == ".2%"
    table = app.dataframe[0].value
    assert table["checkpoint / 模型"].tolist() == ["sdcc", "Qwen"]
    assert table["评估设置"].tolist() == ["scale1", "—"]
    assert len(_widget(app.expander, "运行配置").json) == 2
    _answers(app)
    assert _widget(app.selectbox, "筛选").options == ["全部", "裁判分歧", "全错", "全对"]
    for condition, n in (("全错", 1), ("全对", 1), ("裁判分歧", 2)):
        _widget(app.selectbox, "筛选").select(condition).run()
        assert len(_widget(app.selectbox, "题目").options) == n
        assert any(c.value == f"符合筛选条件：{n} / 4 题" for c in app.caption)
    _widget(app.selectbox, "对话").select("c1").run()
    _widget(app.selectbox, "题型").select(3).run()
    _widget(app.text_input, "关键词筛选").input("CiTy 2").run()
    assert app.text[0].value == "Which city 2?" and app.code[0].value == "city 2"
    cards = [box for box in _boxes(app.main) if len(box.code) == 2]
    assert [card.markdown[0].value for card in cards] == [f"**{label}**" for label in palette["domain"]]
    assert [card.code[0].value for card in cards] == ["sdcc answer 2", "vanilla answer 2"]
    for card, verdict, method in zip(cards, (":red[错误]", ":green[正确]"), ("sdcc", "vanilla"), strict=True):
        assert verdict in card.markdown[1].value and "tiny-judge" in card.markdown[1].value
        assert card.code[1].value == f"{method} verdict Q2"

    # 只有一份完成评分时，裁判图仍沿用主图配色，逐题筛选按 F1 进行。
    (sdcc / "judge_summary.json").unlink()
    partial = _comparison("locomo", sdcc, full)
    assert _chart(partial.get("vega_lite_chart")[1])[0] == {
        "domain": ["vanilla · Qwen"], "range": palette["range"][1:],
    }
    _answers(partial)
    _widget(partial.selectbox, "筛选").select("存在差异").run()
    assert _widget(partial.selectbox, "题目").options == ["Q1 · Which city 1?"]


def test_signature_changes_refresh_cached_details_and_judge(tmp_path):
    directory = _locomo(tmp_path / "a", "sdcc", SDCC, judge=(True, False, False, True))
    app = _comparison("locomo", directory)
    _answers(app)
    names = ("summary.json", "details.jsonl", "judge_summary.json", "judge_details.jsonl")
    assert file_signature([directory]) == tuple(
        (str(path), path.stat().st_size, path.stat().st_mtime_ns)
        for path in (directory / name for name in names)
    )

    def replace(path, old, new, time_delta=0):
        timestamp = path.stat().st_mtime_ns + time_delta
        path.write_text(path.read_text().replace(old, new))
        os.utime(path, ns=(timestamp, timestamp))
        app.run()
        assert not app.exception and not app.error

    def codes():
        return [block.value for block in app.code]

    judgments = directory / "judge_details.jsonl"
    replace(judgments, "verdict Q0", "verdict QX")
    assert "sdcc verdict Q0" in codes()
    _widget(app.sidebar.button, "刷新数据").click().run()
    assert "sdcc verdict QX" in codes()
    replace(judgments, "QX", "QY", 1_000_000_000)
    assert "sdcc verdict QY" in codes()
    replace(judgments, "QY", "updated")
    assert "sdcc verdict updated" in codes()
    replace(directory / "judge_summary.json", "tiny-judge", "new-judge")
    assert any("new-judge" in note.value for note in app.markdown)
    # 原回答改变但时间戳相同，文件大小仍应使摘要和逐题缓存同时失效。
    replace(directory / "details.jsonl", "answer 0", "answer changed")
    assert "sdcc answer changed" in codes() and "sdcc verdict updated" not in codes()
    assert _widget(app.selectbox, "筛选").options == ["全部", "非满分", "满分"]
    assert any("Judge Accuracy" in warning.value for warning in app.warning)
    (directory / "judge_summary.json").unlink()
    app.run()
    assert not app.warning and len(file_signature([directory])) == 3


def test_locomo_all_skipped_on_single_and_comparison_dashboards(tmp_path, monkeypatch):
    directory = _locomo(tmp_path / "locomo", "lact", {"checkpoint": "/models/tiny-ttt"})
    rows = [json.loads(line) for line in (directory / "details.jsonl").read_text().splitlines()]
    for row in rows:
        row.update(status="skipped", skip_reason="no state", prediction=None, score=None)
    plan = json.loads((directory / "summary.json").read_text())
    write_json(directory / "summary.json", summarize(plan, rows))
    write_jsonl(directory / "details.jsonl", rows)
    judge = score_run(directory)["metrics"]
    assert judge["answered_samples"] == 0 and judge["score"] is None
    single = _baseline(monkeypatch, "lact", tmp_path)
    assert [metric.value for metric in single.metric] == ["—", "4", "0.00%"]
    for app in (single, _comparison("locomo", directory)):
        assert not app.exception and not app.get("vega_lite_chart")
        _answers(app)
        assert any("已跳过 · no state" in c.value for c in app.caption)


def test_musique_paired_differences_and_sidebar_state(tmp_path):
    paths = []
    for scale in (1, 0):
        for variant in ("official", "ext"):
            settings = {**SDCC, "compress_ratio_scale": scale, "input_variant": variant}
            scores = (1, 0.5, 0) if variant == "official" else (scale, scale, 0)
            rows = [
                {"question_id": f"{hops}hop", "hops": hops, "question": f"Question {hops}?",
                 "references": [f"ref {hops}"], "predicted_answer": f"{variant} {scale} {hops}",
                 "score": score, "exact_match": int(score == 1)}
                for hops, score in enumerate(scores, 2)
            ]
            if variant == "ext":
                rows.reverse()
            paths.append(_qa(tmp_path / f"{variant}-{scale}", "musique", settings, rows))
    app = _comparison("musique", *paths)
    _overview(app, 4)
    assert all(button.proto.type == "tertiary" for button in app.sidebar.button)
    assert [box.label for box in app.sidebar.checkbox] == [
        "MuSiQue · dev", "MuSiQue · dev 扩长版", "**sdcc**（2/2）",
    ]
    assert [box.subheader[0].value for box in _boxes(app.main)] == [
        "MuSiQue · dev · Answer F1", "MuSiQue · dev · Answer EM",
        "MuSiQue · dev 扩长版 · Answer F1", "MuSiQue · dev 扩长版 · Answer EM",
        "同配置 dev-ext − dev 差值", "指标统计",
    ]
    *charts, delta = app.get("vega_lite_chart")
    palette, rows = _chart(delta, delta=True)
    assert palette["domain"] == ["sdcc · scale0", "sdcc · scale1"]
    assert len(charts) == 4 and all(_chart(chart)[0] == palette for chart in charts)
    assert [row["指标"] for row in rows] == ["Answer F1", "Answer EM"] * 2
    assert [row["差值"] for row in rows] == pytest.approx([-0.5, -1 / 3, 1 / 6, 1 / 3])
    assert all(row["差值"] == pytest.approx(row["dev-ext"] - row["dev"]) for row in rows)
    paired, totals = [table.value for table in app.dataframe[:2]]
    assert paired["运行"].tolist() == palette["domain"]
    assert paired["ΔAnswer F1"].tolist() == pytest.approx([-0.5, 1 / 6])
    assert paired["ΔAnswer EM"].tolist() == pytest.approx([-1 / 3, 1 / 3])
    assert totals["评估设置"].tolist() == ["scale0", "scale0", "scale1", "scale1"]
    assert len(set(totals["运行"])) == 4

    _widget(app.sidebar.button, "▸").click().run()
    assert str(paths[0]) in _widget(app.sidebar.checkbox, "scale1").help
    _widget(app.sidebar.checkbox, "scale0").uncheck().run()
    assert not _widget(app.sidebar.checkbox, "**sdcc**（1/2）").value
    assert app.dataframe[0].value["运行"].tolist() == ["sdcc · scale1"]
    _widget(app.sidebar.button, "▾").click().run()
    _answers(app)
    _widget(app.selectbox, "判定筛选").select("存在分歧").run()
    _widget(app.selectbox, "推理跳数").select(3).run()
    _widget(app.text_input, "关键词筛选").input("3HOP").run()
    assert _widget(app.selectbox, "问题").options == ["Question 3?"]
    assert [code.value for code in app.code] == ["ref 3", "official 1 3", "ext 1 3"]
    _widget(app.sidebar.radio, "看板视图").set_value(VIEWS[0]).run()
    _widget(app.sidebar.button, "▸").click().run()
    assert not _widget(app.sidebar.checkbox, "scale0").value
    assert _widget(app.sidebar.checkbox, "scale1").value
    _widget(app.sidebar.checkbox, "**sdcc**（1/2）").check().run()
    assert all(box.value for box in app.sidebar.checkbox)
    _widget(app.sidebar.button, "清空").click().run()
    assert not app.get("vega_lite_chart") and app.info
    _widget(app.sidebar.button, "全选").click().run()
    assert len(app.get("vega_lite_chart")) == 5
    _widget(app.sidebar.checkbox, "MuSiQue · dev 扩长版").uncheck().run()
    assert len(app.get("vega_lite_chart")) == 2
    assert any(c.value == "当前选中 · 2 / 4 份结果" for c in app.sidebar.caption)
    unpaired = _comparison("musique", paths[0], paths[3])
    assert not unpaired.exception and len(unpaired.get("vega_lite_chart")) == 4


def test_qasper_filters_and_cards(tmp_path):
    paths = []
    for scale in (0, 1):
        rows = [
            {"question_id": f"Q{i}", "paper_id": f"P{i // 2}", "answer_type": kind,
             "question": f"Study {i}?", "references": [{"answer": f"reference {i}", "type": kind}],
             "predicted_answer": f"prediction {scale} {i}", "score": (1, 0.5, scale, 0)[i]}
            for i, kind in enumerate(ANSWER_TYPES)
        ]
        paths.append(_qa(tmp_path / str(scale), "qasper", {**SDCC, "compress_ratio_scale": scale}, rows))
    app = _comparison("qasper", *paths)
    _overview(app, 3)
    [chart] = app.get("vega_lite_chart")
    palette, rows = _chart(chart)
    assert len(rows) == 10 and set(palette["domain"]) == {"sdcc · scale0", "sdcc · scale1"}
    assert app.dataframe[0].value["Answer F1"].tolist() == [0.375, 0.625]
    _answers(app)
    assert _widget(app.selectbox, "答案类型").options == ["全部", "抽取", "自由文本", "是非", "不可回答"]
    assert _widget(app.selectbox, "得分筛选").options == ["全部", "存在差异", "非满分", "全满分"]
    for condition, n in (("非满分", 3), ("全满分", 1), ("存在差异", 1)):
        _widget(app.selectbox, "得分筛选").select(condition).run()
        assert len(_widget(app.selectbox, "问题").options) == n
    _widget(app.selectbox, "论文").select("P1").run()
    _widget(app.selectbox, "答案类型").select("boolean").run()
    _widget(app.text_input, "关键词筛选").input("sTuDy 2").run()
    assert _widget(app.selectbox, "问题").options == ["Study 2?"]
    assert [code.value for code in app.code] == ["reference 2", "prediction 0 2", "prediction 1 2"]
    assert len([box for box in _boxes(app.main) if len(box.code) == 1]) == 2
    _widget(app.text_input, "关键词筛选").input("missing").run()
    assert not app.exception and app.info[0].value == "当前筛选条件下没有题目。" and not app.code
    _widget(app.text_input, "关键词筛选").input("q2").run()
    _widget(app.selectbox, "答案类型").select("none").run()
    assert app.info and not app.code


def test_qasper_judge_coverage_and_fixed_groups(tmp_path, monkeypatch):
    span = {"answer": "Oslo", "type": "extractive"}
    abstain = {"answer": "Unanswerable", "type": "none"}
    rows = [
        {"question_id": f"Q{i}", "paper_id": "P", "question": f"Study {i}?",
         "references": refs, "answer_type": refs[0]["type"], "answerability": group,
         "predicted_answer": prediction, "score": score}
        for i, (refs, group, prediction, score) in enumerate([
            ([span], "answerable", None, None),
            ([abstain], "unanswerable", "Unanswerable", 1),
            ([span, abstain], "mixed", "Paris", 0),
        ])
    ]
    rows[0].update(status="skipped", skip_reason="outside window")
    directory = _qa(tmp_path / "run", "qasper", SDCC, rows)
    requests = []

    def completion(model, messages, **options):
        request = json.loads(messages[1]["content"])
        requests.append(request["question"])
        verdict = {"correct": request["prediction"] == "Unanswerable", "reason": "test"}
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(verdict)}}]}

    monkeypatch.setattr("benchmarks.answer_judge.chat_completion", completion)
    summary = score_run(directory, concurrency=1)
    assert score_run(directory, resume=True) == summary
    assert requests == ["Study 1?", "Study 2?"]
    assert json.loads((directory / "judge_details.jsonl").read_text().splitlines()[0]) == {
        "question_id": "Q0", "correct": None, "status": "skipped", "skip_reason": "outside window",
    }
    for metrics in (summary["metrics"], qasper_scores(rows)):
        assert metrics["samples"] == 3 and metrics["answered_samples"] == 2
        assert metrics["skipped_samples"] == 1 and metrics["coverage"] == 2 / 3
        assert metrics["score"] == 0.5
        assert [(g["answerability"], g["samples"], g["answered_samples"], g["skipped_samples"],
                 g["score"]) for g in metrics["by_answerability"]] == [
            ("answerable", 1, 0, 1, None), ("unanswerable", 1, 1, 0, 1), ("mixed", 1, 1, 0, 0),
        ]
    app = _comparison("qasper", directory)
    _overview(app, 3)
    assert app.dataframe[2].value["可答性"].tolist() == ["一致可答", "一致不可答", "标注分歧"]
    assert app.dataframe[3].value["评估范围"].tolist()[-3:] == ["一致可答", "一致不可答", "标注分歧"]
    _answers(app)
    assert any("已跳过 · outside window" in c.value for c in app.caption)
    _widget(app.selectbox, "得分筛选").select("非满分").run()
    assert _widget(app.selectbox, "问题").options == ["Study 2?"]
    rows[0]["skip_reason"] = "changed"
    write_jsonl(directory / "details.jsonl", rows)
    with pytest.raises(ValueError, match="details differ"):
        score_run(directory, resume=True)


def test_musique_all_skipped_and_paired_delta(tmp_path, monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("skipped questions must never be sent to the judge")

    monkeypatch.setattr("benchmarks.answer_judge.chat_completion", unexpected_request)
    row = {"question_id": "2hop", "hops": 2, "question": "Where?", "references": ["Oslo"],
           "predicted_answer": "Oslo", "score": 1, "exact_match": 1}
    dev = _qa(tmp_path / "dev", "musique", {**SDCC, "input_variant": "official"}, [row])
    skipped = {**row, "predicted_answer": None, "status": "skipped", "skip_reason": "too long",
               "score": None, "exact_match": None}
    ext = _qa(tmp_path / "ext", "musique", {**SDCC, "input_variant": "ext"}, [skipped])
    judge = score_run(ext)["metrics"]
    assert judge["score"] is None and judge["coverage"] == 0
    assert all(group["score"] is None for group in judge["groups"])
    app = _comparison("musique", dev, ext)
    _overview(app, 4)
    assert app.dataframe[0].value[["ΔAnswer F1", "ΔAnswer EM"]].isna().all().all()
    _answers(app)
    assert any("已跳过 · too long" in c.value for c in app.caption)


def test_longbench_judge_excludes_uncovered_subset(tmp_path, monkeypatch):
    rows = [
        {"question_id": "Q1", "question": "Where?", "dataset": "narrativeqa",
         "references": ["Oslo"], "score": None, "predicted_answer": None,
         "status": "skipped", "skip_reason": "too long"},
        {"question_id": "Q2", "question": "Where?", "dataset": "hotpotqa",
         "references": ["Lima"], "score": 1, "predicted_answer": "Lima"},
    ]
    directory = _write(tmp_path / "run", {
        "benchmark": "longbench_qa", "split": "test", "method": "sdcc", "settings": SDCC,
        "data": {"split": "test", "subsets": ["narrativeqa", "hotpotqa"], "samples": 2,
                 "source_release": "tiny", "fingerprint": "tiny"},
        "scoring": {"source_commit": "test"}, "metrics": longbench_scores(rows),
    }, rows)

    def completion(model, messages, **options):
        assert json.loads(messages[1]["content"])["prediction"] == "Lima"
        result = json.dumps({"correct": True, "reason": "exact match"})
        return {"choices": [{"finish_reason": "stop", "message": {"content": result}}]}

    monkeypatch.setattr("benchmarks.answer_judge.chat_completion", completion)
    judge = score_run(directory)["metrics"]
    assert judge["score"] == judge["micro_score"] == 1
    assert [group["score"] for group in judge["groups"]] == [None, 1]
    app = _comparison("longbench_qa", directory)
    _overview(app, 3)
    _answers(app)
    assert any("已跳过 · too long" in c.value for c in app.caption)
    _widget(app.selectbox, "判定筛选").select("错误").run()
    assert app.info and not app.exception and not app.code


def test_longbench_qa_dashboard_and_checkpoint_integration(tmp_path, monkeypatch):
    def chat_completion(model, messages, **kwargs):
        item = json.loads(messages[1]["content"])
        prediction = item["prediction"]
        verdict = {"correct": prediction in [*item["references"], "NYC"],
                   "reason": f"Verdict for {prediction}"}
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(verdict)}}]}

    monkeypatch.setattr("benchmarks.answer_judge.chat_completion", chat_completion)
    subsets = ["qasper", "hotpotqa"]
    paths = []
    for scale, predictions in enumerate((("Paris", "Lima", "Boston"), ("Paris", "Rome", "NYC"))):
        rows = []
        for i, (prediction, reference) in enumerate(zip(
            predictions, ("Paris", "Rome", "New York City"), strict=True,
        )):
            dataset = "qasper" if i == 0 else "hotpotqa"
            rows.append({
                "question_id": f"{dataset}:Q{i}", "dataset": dataset, "question": f"City {i}?",
                "references": [reference], "predicted_answer": prediction,
                "score": longbench_f1(prediction, [reference]),
            })
        directory = _write(tmp_path / f"scale{scale}", {
            "benchmark": "longbench_qa", "split": "test", "subsets": subsets, "method": "sdcc",
            "settings": {**SDCC, "compress_ratio_scale": scale},
            "data": {"split": "test", "subsets": subsets, "samples": len(rows),
                     "source_release": "tiny", "fingerprint": "tiny"},
            "scoring": {"source_commit": "test"}, "metrics": longbench_scores(rows),
        }, rows)
        score_run(directory)
        paths.append(directory)

    app = _comparison("longbench_qa", *paths)
    _overview(app, 3)
    assert [box.subheader[0].value for box in _boxes(app.main)] == [
        "LongBench-QA · Answer F1", "LongBench-QA · Judge Accuracy", "指标统计",
    ]
    f1, judge = app.get("vega_lite_chart")
    palette, scores = _chart(f1)
    judge_palette, verdicts = _chart(judge)
    assert palette == judge_palette
    assert [row["指标"] for row in scores] == ["总体 Answer F1", "QASPER", "HotpotQA"] * 2
    assert [row["得分"] for row in scores] == [0.5, 1, 0, 0.75, 1, 0.5]
    assert [row["指标"] for row in verdicts] == ["总体", "QASPER", "HotpotQA"] * 2
    assert [row["Judge Accuracy"] for row in verdicts] == [0.5, 1, 0, 1, 1, 1]
    totals, groups, judgments = [table.value for table in app.dataframe]
    assert totals["宏平均 F1"].tolist() == [0.5, 0.75]
    assert totals["微平均 F1"].tolist() == pytest.approx([1 / 3, 2 / 3])
    assert groups["题数"].tolist() == [1, 2, 1, 2]
    assert judgments["评估范围"].tolist() == ["总体", "QASPER", "HotpotQA"] * 2
    _answers(app)
    assert _widget(app.selectbox, "数据集").options == ["全部", "QASPER", "HotpotQA"]
    _widget(app.selectbox, "数据集").select("hotpotqa").run()
    assert _widget(app.selectbox, "问题").options == ["City 1?", "City 2?"]
    _widget(app.selectbox, "判定筛选").select("全对").run()
    assert app.info and not app.code
    _widget(app.selectbox, "判定筛选").select("存在分歧").run()
    _widget(app.text_input, "关键词筛选").input("cItY 2").run()
    assert _widget(app.selectbox, "问题").options == ["City 2?"]
    assert app.code[0].value == "New York City"
    cards = [box for box in _boxes(app.main) if len(box.code) == 2]
    assert [card.code[0].value for card in cards] == ["Boston", "NYC"]
    assert all(any("Answer F1 0.00%" in c.value for c in card.caption) for card in cards)
    assert ":red[错误]" in cards[0].markdown[1].value
    assert ":green[正确]" in cards[1].markdown[1].value
    assert cards[1].code[1].value == "Verdict for NYC"

    _qa(tmp_path / "qasper", "qasper", SDCC, [{
        "question_id": "Q", "paper_id": "P", "question": "Why?", "answer_type": "none",
        "references": [{"answer": "Unanswerable", "type": "none"}],
        "predicted_answer": "Unanswerable", "score": 1,
    }])
    checkpoint = _baseline(monkeypatch, "sdcc", tmp_path)
    _overview(checkpoint, 4)
    assert [box.label for box in checkpoint.sidebar.checkbox[:2]] == [
        "QASPER · test", "LongBench-QA",
    ]
    _, f1, judge = checkpoint.get("vega_lite_chart")
    assert [row["Answer F1"] for row in _chart(f1)[1]] == [row["得分"] for row in scores]
    assert _chart(judge)[0] == _chart(f1)[0]
    _answers(checkpoint)
    _widget(checkpoint.selectbox, "评估任务").select("longbench_qa").run()
    _widget(checkpoint.text_input, "关键词筛选").input("HOTpotqa:q2").run()
    assert _widget(checkpoint.selectbox, "问题").options == ["City 2?"]
    assert [code.value for code in checkpoint.code] == [code.value for code in app.code]

    (paths[0] / "judge_summary.json").unlink()
    partial = _comparison("longbench_qa", *paths)
    _answers(partial)
    _widget(partial.selectbox, "得分筛选").select("存在差异").run()
    assert _widget(partial.selectbox, "问题").options == ["City 1?"]


@pytest.mark.parametrize("method", ["lclm", "latentpress", "gmsa", "cocom", "pisco"])
def test_multicheckpoint_shades_and_memory(tmp_path, monkeypatch, method):
    first, second = tmp_path / "model10", tmp_path / "model2"
    if method == "lclm":
        settings = [
            (first, 4, {"mode": "compressed", "compression_ratio": 4}),
            (second, 8, {"mode": "compressed", "compression_ratio": 8}),
            (first, 1, {"mode": "full_context", "compression_ratio": 1}),
        ]
        labels = ["cr4", "cr8", "full_context"]
    else:
        factor = {"gmsa": "merge_size", "latentpress": "factor",
                  "cocom": "compr_rate", "pisco": "compr_rate"}[method]
        window = 128 if method in ("cocom", "pisco") else 0
        settings = [
            (first, 4, {factor: 4, "enc_window": window}),
            (first, 4, {factor: 4, "enc_window": 512}),
            (second, 8, {factor: 8, "enc_window": 512}),
        ]
        labels = [f"cr4_w{window}", "cr4_w512", "cr8_w512"]
    for i, (path, ratio, config) in enumerate(settings):
        _locomo(path / f"run{3-i}", method, {"checkpoint": str(path), **config}, ratio=ratio)
    app = _baseline(monkeypatch, method, second, first)
    _overview(app, 3)
    single_label = "cr8" if method == "lclm" else "cr8_w512"
    assert [box.label for box in app.sidebar.checkbox] == ["**model10**（2/2）", single_label]
    [chart] = app.get("vega_lite_chart")
    palette, _ = _chart(chart)
    assert palette["domain"] == labels
    hls = [rgb_to_hls(*(channel / 255 for channel in bytes.fromhex(color[1:])))
           for color in palette["range"]]
    hues, lightness, _ = zip(*hls, strict=True)
    assert max(hues) - min(hues) < 0.015 and lightness[0] < lightness[1] < lightness[2]
    assert _widget(app.expander, "详细统计").dataframe
    assert len(_widget(app.expander, "运行配置").json) == 3
    assert _boxes(app.main)[-1].subheader[0].value == "LoCoMo 记忆用量"
    overview, details = [table.value for table in app.dataframe[-2:]]
    assert overview["运行"].tolist() == labels
    assert overview["平均保留比例 (%)"].tolist() == [100 / ratio for _, ratio, _ in settings]
    assert details["记忆 token 数"].tolist() == [16 // ratio for _, ratio, _ in settings for _ in range(2)]
    _widget(app.sidebar.button, "▸").click().run()
    child = _widget(app.sidebar.checkbox, labels[0])
    assert str(first) in child.help
    child.uncheck().run()
    assert not _widget(app.sidebar.checkbox, "**model10**（1/2）").value
    assert app.dataframe[-2].value["运行"].tolist() == labels[1:]
    assert _chart(app.get("vega_lite_chart")[0])[0]["range"] == palette["range"][1:]
    _widget(app.sidebar.button, "▾").click().run()
    _answers(app)
    assert _widget(app.selectbox, "筛选").options == ["全部", "存在差异", "非满分", "全满分"]
    assert len(app.code) == 3


def test_vanilla_locomo_and_ruler(tmp_path, monkeypatch):
    paths = [tmp_path / "model10", tmp_path / "model2"]
    for i, path in enumerate(paths):
        model = {"model_name_or_path": f"/models/{path.name}"}
        _locomo(path / "locomo", "vanilla", {"model": model})
        rows = [
            {"id": f"{length}-{task}", "metadata": {"length": length, "task": task, "index": 0},
             "references": [f"target {task}"], "prediction": f"{path.name} {task}",
             "score": i if task == "qa_1" else 0.5 if task == "qa_2" else 1}
            for length in (4096, 8192) for task in RULER_TASKS
        ]
        _write(path / "ruler", {
            "benchmark": "ruler", "method": "vanilla", "model": model,
            "data": {"samples": len(rows), "source_commit": "test"}, "samples": len(rows),
            "comparison_data": {"lengths": [4096, 8192]}, "metrics": summarize_scores("ruler", rows),
            "protocol": {"decoding": "greedy"}, "resources": {},
        }, rows)
    app = _baseline(monkeypatch, "vanilla", *paths)
    _overview(app, 4)
    assert [box.label for box in app.sidebar.checkbox] == ["LoCoMo", "RULER", "model2", "model10"]
    assert [section.subheader[0].value for section in _boxes(app.main)] == ["LoCoMo", "RULER"]
    locomo, ruler = app.get("vega_lite_chart")
    palette, rows = _chart(ruler)
    assert palette == _chart(locomo)[0] and palette["domain"] == ["model2", "model10"]
    assert {row["指标"] for row in rows} == {"总体准确率", "4,096 tokens", "8,192 tokens"}
    assert {row["checkpoint / 模型"] for row in rows} == {"model2", "model10"}
    _answers(app)
    _widget(app.selectbox, "评估任务").select("ruler").run()
    _widget(app.selectbox, "长度档（token）").select(8192).run()
    _widget(app.selectbox, "判定筛选").select("全部错误").run()
    assert _widget(app.selectbox, "题号").options == ["8192-qa_2"]
    _widget(app.selectbox, "判定筛选").select("存在分歧").run()
    _widget(app.selectbox, "子任务").select("qa_1").run()
    _widget(app.text_input, "关键词筛选").input("TARGET QA").run()
    assert _widget(app.selectbox, "题号").options == ["8192-qa_1"]
    assert [code.value for code in app.code] == ["target qa_1", "model2 qa_1", "model10 qa_1"]
    _widget(app.sidebar.checkbox, "LoCoMo").uncheck().run()
    _widget(app.sidebar.checkbox, "model2").uncheck().run()
    assert not app.exception and all(box.label != "评估任务" for box in app.selectbox)
    assert _widget(app.selectbox, "判定筛选").options == ["全部", "错误", "正确"]
    assert any(c.value == "当前选中 · 1 / 4 份结果" for c in app.sidebar.caption)


@pytest.mark.parametrize("entry", TTT)
def test_ttt_single_run_scores_and_answers(tmp_path, monkeypatch, entry):
    method = entry.replace("_", "-")
    judge = (False, True, False, True) if entry == "lact" else None
    _locomo(tmp_path / "locomo", method, {"checkpoint": "/models/tiny-ttt"}, judge=judge)
    app = _baseline(monkeypatch, entry, tmp_path)
    _overview(app, 2)
    assert any("tiny-ttt" in c.value for c in app.caption)
    assert [metric.value for metric in app.metric] == ["62.50%", "4"]
    f1, *judge_charts = app.get("vega_lite_chart")
    palette, rows = _chart(f1)
    assert [row["F1"] for row in rows] == [0.625, 1, 0.5, 0, 1]
    assert app.dataframe[0].value["F1 (%)"].tolist() == [100, 50, 0, 100]
    if judge:
        assert _chart(judge_charts[0])[0] == palette
    else:
        assert not judge_charts
    _answers(app)
    assert not app.metric and not app.dataframe
    options = ["全部", "错误", "正确"] if judge else ["全部", "非满分", "满分"]
    assert _widget(app.selectbox, "得分筛选").options == options
    _widget(app.selectbox, "得分筛选").select(options[1]).run()
    assert len(_widget(app.selectbox, "题目").options) == 2
    _widget(app.selectbox, "对话").select("c1").run()
    _widget(app.selectbox, "题型").select(3).run()
    _widget(app.text_input, "关键词筛选").input("q2").run()
    assert any(c.value == "符合筛选条件：1 / 4 题" for c in app.caption)
    cards = [box for box in _boxes(app.main) if box.code and not box.subheader]
    assert [card.markdown[0].value for card in cards] == ["**模型回答**", "**参考答案**"]
    assert [card.code[0].value for card in cards] == [f"{method} answer 2", "city 2"]
    if judge:
        assert cards[0].code[1].value == "lact verdict Q2"
