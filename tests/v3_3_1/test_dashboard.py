import ast
from colorsys import rgb_to_hls
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest

from latent_working_memory.v3_3_1.evaluation import dashboard, dashboard_data, dashboard_views


LM_METRICS = {
    "num_chunks": 8,
    "ntp_tokens": 256,
    "ae_tokens": 128,
    "ntp_recovery": 1.25,
    "stage0_loss": 1.1,
    "ntp_loss": 1.0,
    "ntp_raw_loss": 1.5,
    "ntp_no_ctx_loss": 3.5,
    "ae_loss": 1.2,
    "ntp_delta_vs_raw": -0.5,
    "ntp_ppl": 2.72,
    "ntp_raw_ppl": 4.48,
    "ntp_no_ctx_ppl": 33.12,
    "ae_ppl": 3.32,
    "ae_token_acc": 0.8,
    "coarse_effective_rank": 14.0,
    "inter_chunk_cos": -0.2,
    "intra_chunk_cos": 0.6,
    "coarse_norm": 2.2,
    "backbone_embed_norm": 2.0,
    "coarse_to_embed_norm_ratio": 1.1,
}
AE_METRICS = {
    "ae_gen_rouge_l": 0.7,
    "ae_gen_token_f1": 0.8,
    "ae_gen_number_recall": 1.0,
    "ae_gen_len_ratio": 0.9,
}
QA_METRICS = {
    "zero_expand_em": 0.0,
    "zero_expand_f1": 0.2,
    "zero_expand_confidence": 0.7,
    "zero_expand_margin": 0.4,
}
JUDGE_FIXTURE_OPTIONS = {"reasoning_effort": "none", "temperature": 0, "max_completion_tokens": 128}


def _write_eval(
    directory, task, step, run, *, details=True, stage="stage0", gold_confidence=0.9, gold_margin=0.6,
):
    if task == "lm":
        sources = ("fineweb", "wikipedia")
        summary_metrics = {**LM_METRICS, **AE_METRICS, "ae_gen_samples": 2}
        row = {
            **LM_METRICS,
            **AE_METRICS,
            "title": "Tiny LM article",
            "ae_reference": "The original AE sample contains 12 tokens.",
            "ae_prediction": f"AE sample reconstructed by {run}.",
        }
    else:
        sources = (
            ("musique",) if directory.name == "musique-dev-ext" else ("musique", "hotpotqa", "2wiki")
        )
        correct = run == "run2"
        summary_metrics = dict(QA_METRICS, zero_expand_em=1.0, zero_expand_f1=1.0) if correct else QA_METRICS
        row = {
            "question": "Where was the answer found?",
            "references": ["Reference City", "Reference"],
            "zero_expand_prediction": "Reference" if correct else f"Wrong city from {run}",
            **summary_metrics,
        }
        if stage == "stage_a":
            stage_a_scores = {
                "gold_expand_em": float(correct),
                "gold_expand_f1": 1.0 if correct else 0.2,
                "gold_expand_confidence": gold_confidence,
                "gold_expand_margin": gold_margin,
                "zero_expand_ecr": 8.0,
                "gold_expand_ecr": 2.5,
            }
            summary_metrics = {**QA_METRICS, **stage_a_scores}
            row.update({
                **stage_a_scores,
                "zero_expand_em": 0.0,
                "zero_expand_f1": 0.2,
                "zero_expand_prediction": "Coarse prediction",
                "gold_expand_prediction": "Reference City" if correct else f"Gold view from {run}",
                "num_chunks": 4,
                "evidence_chunks": [1],
            })
    encoding = (
        {"pooling_type": "gist", "num_coarse_tokens": 64, "mask_type": "chunk_independent"}
        if run == "run2"
        else {"pooling_type": "mean_pool", "num_coarse_tokens": 32,
              "mask_type": "chunk_contextualized"}
    )
    checkpoint_path = f"/remote/{run}/train/checkpoints/global_step_{step}/state.pt"
    summary = {
        "task": task,
        "output_id": directory.name,
        "checkpoint": {"path": checkpoint_path, "step": step, "stage": stage},
        "config": {"encoding": {**encoding, "max_chunk_tokens": 512}},
        "inputs": {"data": f"/remote/data/{directory.name}.jsonl"},
        "overall": {"samples": len(sources), **summary_metrics},
        "by_source": {source: {"samples": 1, **summary_metrics} for source in sources},
    }
    if task == "qa":
        summary["inputs"]["read_mode"] = "causal" if stage == "stage0" else "block_prefill"
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if details:
        rows = [
            {"index": index, "id": f"id-{index}", "source": source, **row}
            for index, source in enumerate(sources)
        ]
        (directory / "details.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in rows), encoding="utf-8"
        )
    return directory


def _write_judge(directory):
    content = (directory / "details.jsonl").read_bytes()
    details = [json.loads(line) for line in content.splitlines()]
    views = ["zero_expand"]
    if "gold_expand_prediction" in details[0]:
        views.append("gold_expand")
    judgments = []
    by_source = {}
    for detail in details:
        row = {key: detail[key] for key in ("index", "source", "id")}
        metrics = {"samples": 1}
        for view in views:
            prediction = detail[f"{view}_prediction"]
            correct = prediction == "Reference City" or detail["source"] == "hotpotqa"
            row[f"{view}_judge_correct"] = correct
            row[f"{view}_judge_reason"] = f"Judged {prediction}."
            metrics[f"{view}_judge_acc"] = float(correct)
        judgments.append(row)
        by_source[detail["source"]] = metrics
    summary = {
        "task": "qa", "benchmark": "musique", "model": "fixture-judge", "views": views,
        **JUDGE_FIXTURE_OPTIONS, "system_prompt": "Grade the answer.",
        "details_sha256": sha256(content).hexdigest(),
        "overall": {
            "samples": len(judgments),
            **{
                f"{view}_judge_acc": sum(row[f"{view}_judge_correct"] for row in judgments) / len(judgments)
                for view in views
            },
        },
        "by_source": by_source,
    }
    (directory / "judge_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (directory / "judge_details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in judgments), encoding="utf-8"
    )


@pytest.fixture
def artifacts(tmp_path):
    first = tmp_path / "run2/eval"
    second = tmp_path / "run10/eval"
    for step in (100, 900):
        _write_eval(first / f"global_step_{step}/lm_test", "lm", step, "run2")
        _write_eval(first / f"global_step_{step}/multihop-gold-qa", "qa", step, "run2")
    _write_eval(second / "global_step_300/lm_test", "lm", 300, "run10")
    _write_eval(second / "global_step_300/multihop-gold-qa", "qa", 300, "run10")
    _write_eval(first / "global_step_900/musique-dev-ext", "qa", 900, "run2")
    _write_eval(
        second / "global_step_300/musique-dev-ext", "qa", 300, "run10", details=False
    )
    train = tmp_path / "run2/train"
    train.mkdir()
    (train / "summary.json").write_text('{"stage": "stage0"}', encoding="utf-8")
    (tmp_path / "unused.json").write_text("{}", encoding="utf-8")
    _write_eval(tmp_path / ".locks/lm_test", "lm", 1, "locked")
    return tmp_path


def test_parse_args_defaults_and_repeated_input(tmp_path):
    assert dashboard.DEFAULT_INPUT_ROOT == Path("artifacts/v3-3-1")
    assert dashboard.parse_args([]).input == [dashboard.DEFAULT_INPUT_ROOT]
    inputs = [Path("first"), tmp_path / "second", Path("third")]
    args = dashboard.parse_args(["--input", *map(str, inputs[:2]), "--input", str(inputs[2])])
    assert args.input == inputs


def test_discover_eval_entries_at_each_granularity(artifacts, monkeypatch):
    run2, run10 = (artifacts / name for name in ("run2", "run10"))
    step = run2 / "eval/global_step_900"
    directory = step / "lm_test"
    monkeypatch.chdir(artifacts)
    from_root = dashboard.discover_eval_entries([artifacts])
    assert dashboard.discover_eval_entries([Path("run10"), directory, run2, step]) == from_root
    assert dashboard.discover_eval_entries([step]) == [
        entry for entry in from_root if entry["directory"].parent == step.resolve()
    ]
    assert dashboard.discover_eval_entries([directory]) == [from_root[1]]
    assert [(entry["task"], entry["output_id"], entry["run_name"], entry["step"])
            for entry in from_root] == [
        ("lm", "lm_test", "run2", 100),
        ("lm", "lm_test", "run2", 900),
        ("lm", "lm_test", "run10", 300),
        ("qa", "multihop-gold-qa", "run2", 100),
        ("qa", "multihop-gold-qa", "run2", 900),
        ("qa", "multihop-gold-qa", "run10", 300),
        ("qa", "musique-dev-ext", "run2", 900),
        ("qa", "musique-dev-ext", "run10", 300),
    ]
    assert {entry["stage"] for entry in from_root} == {"stage0"}
    assert from_root[0]["config_tag"] == "gist · 8× (m=64) · indep"
    assert from_root[2]["config_tag"] == "mean_pool · 16× (m=32) · ctx"
    assert all(entry["directory"].is_absolute() for entry in from_root)
    assert [entry["run_name"] for entry in from_root if not entry["has_details"]] == ["run10"]
    monkeypatch.chdir(run2)
    monkeypatch.setattr(dashboard, "PROJECT_ROOT", artifacts)
    assert dashboard.discover_eval_entries([Path("run10")]) == [
        entry for entry in from_root if entry["run_name"] == "run10"
    ]


@pytest.mark.parametrize(("layout", "path", "expected"), [
    ("eval/copied-checkpoint/lm_test", "/remote/run2/checkpoints/global_step_9/state.pt",
     "copied-checkpoint"),
    ("summary-copy/lm_test", "/remote/run2/train/checkpoints/global_step_9/state.pt", "run2"),
    ("summary-copy/lm_test", "/remote/run2/checkpoints/global_step_9/state.pt", "run2"),
    ("summary-copy/lm_test", "/remote/state.pt", "lm_test"),
])
def test_run_name_for_copied_outputs(tmp_path, layout, path, expected):
    directory = _write_eval(tmp_path / layout, "lm", 9, "run2")
    summary = directory / "summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["checkpoint"]["path"] = path
    summary.write_text(json.dumps(data), encoding="utf-8")
    entry, = dashboard.discover_eval_entries([directory])
    assert entry["run_name"] == expected


def test_cached_reads_follow_summary_and_details_changes(tmp_path):
    directory = _write_eval(tmp_path / "run2/eval/global_step_9/lm_test", "lm", 9, "run2")
    summary_path = directory / "summary.json"
    details_path = directory / "details.jsonl"
    data = dashboard.discover_eval_entries([directory])[0]["summary"]
    rows = dashboard.load_details(directory)
    assert data["overall"]["samples"] == len(rows) == 2

    data["overall"]["samples"] = 100
    summary_path.write_text(json.dumps(data), encoding="utf-8")
    with details_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**rows[0], "id": "new-record", "index": 2}) + "\n")
    assert dashboard.discover_eval_entries([directory])[0]["summary"]["overall"]["samples"] == 100
    assert dashboard.load_details(directory)[-1]["id"] == "new-record"


@pytest.mark.parametrize("overall", [
    {"samples": 1, "em": 0.0},
    {"samples": 1, "zero_expand_em": "invalid"},
    {"samples": 1, "causal": {"em": 0.0}, "prefill": {"em": 1.0}},
    {"samples": 1, **QA_METRICS, "zero_expand_easy_rate": 0.0},
    {"samples": 1, **QA_METRICS, "gold_expand_em": 1.0, "gold_expand_margin": 0.6},
    {"samples": 1, **QA_METRICS, "gold_expand_em": 1.0, "gold_expand_confidence": 0.9},
])
def test_discover_eval_entries_rejects_noncanonical_qa_summary(tmp_path, overall):
    stage = "stage_a" if "gold_expand_em" in overall else "stage0"
    directory = _write_eval(tmp_path / "qa_test", "qa", 10, "run2", stage=stage)
    path = directory / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["overall"] = overall
    path.write_text(json.dumps(summary), encoding="utf-8")
    assert dashboard.discover_eval_entries([directory]) == []


def _hls(color):
    return rgb_to_hls(*(int(color[offset:offset + 2], 16) / 255 for offset in (1, 3, 5)))


def test_run_colors_have_distinct_hues():
    expected_hues = (0.60, (0.60 + 0.61803398875) % 1)
    for index, expected_hue in enumerate(expected_hues):
        hue, lightness, _ = _hls(dashboard.run_color(index))
        assert hue == pytest.approx(expected_hue, abs=0.005)
        assert lightness == pytest.approx(0.46, abs=0.005)


def _app(input_path):
    return AppTest.from_string(
        "from latent_working_memory.v3_3_1.evaluation.dashboard import main\n"
        f"main(['--input', {str(input_path)!r}])"
    ).run()


def _rendered_text(app):
    return "\n".join(
        str(element.value)
        for element in app
        if element.type in {"caption", "code", "info", "markdown", "subheader", "text", "title"}
    )


def _chart_specs(app):
    specs = []
    for chart in app.get("vega_lite_chart"):
        spec = json.loads(chart.proto.spec)
        spec["datasets"] = {
            dataset.name: open_stream(dataset.data.data).read_all().to_pylist()
            for dataset in chart.proto.datasets
        }
        specs.append(spec)
    return specs


def _bordered_containers(app):
    return [
        element for element in app
        if element.type == "flex_container" and element.proto.flex_container.border is True
    ]


def _chart_data(spec):
    return next(iter(spec["datasets"].values()))


def test_dashboard_renders_lm_and_switches_qa_outputs(artifacts):
    app = _app(artifacts)
    assert not app.exception
    lm_charts = _chart_specs(app)
    assert len(lm_charts) == 12
    assert lm_charts[0]["description"] == "总损失（NLL）"
    assert [spec["description"] for spec in lm_charts] == [
        title for _, title, _, _ in dashboard.LM_TRENDS
    ]
    assert all(spec["layer"][0]["layer"][-2]["mark"]["type"] == "line" for spec in lm_charts)
    lm_scale = lm_charts[0]["layer"][0]["layer"][-2]["encoding"]["color"]["scale"]
    lm_headings = ["质量与损失", "写入几何", "汇总统计", "逐样本 AE 重构与指标对照"]
    assert [h.value for h in app.subheader] == lm_headings
    assert len(_bordered_containers(app)) == 4
    assert len(app.sidebar.selectbox) == 0
    assert {element.value for element in [*app.sidebar.header, *app.sidebar.caption]}.isdisjoint(
        {"对比步数", "用于汇总统计与逐样本对照"}
    )

    quality_source = "lm-quality-source:lm_test"
    geometry_source = "lm-geometry-source:lm_test"
    app.selectbox(quality_source).select("fineweb").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == (
        [{"fineweb"}] * 8 + [{"Overall"}] * 4
    )
    app.selectbox(geometry_source).select("wikipedia").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == (
        [{"fineweb"}] * 8 + [{"wikipedia"}] * 4
    )
    app.selectbox(quality_source).select(None)
    app.selectbox(geometry_source).select(None)
    app.run()
    assert not app.exception

    lm_stats_step = "stats-step:lm:lm_test:run2"
    lm_samples_step = "lm-samples-step:lm_test:run2"
    for key in (lm_stats_step, lm_samples_step):
        step = app.selectbox(key)
        assert step.options == ["100", "900"]
        assert step.value == 900
    app.selectbox(lm_stats_step).select(100).run()
    assert not app.exception
    summary = app.dataframe[0].value.set_index("run")
    assert summary["step"].to_dict() == {"run2": 100, "run10": 300}
    assert {"ntp_delta_vs_raw", "ntp_ppl", "ae_gen_len_ratio", "backbone_embed_norm"} <= set(
        summary.columns
    )
    assert app.dataframe[1].value.set_index("run")["step"].to_dict() == {"run2": 900, "run10": 300}
    app.selectbox(lm_samples_step).select(100).run()
    assert not app.exception
    assert app.dataframe[1].value.set_index("run")["step"].to_dict() == {"run2": 100, "run10": 300}
    lm_text = _rendered_text(app)
    assert "参考原文" in lm_text
    assert "AE sample reconstructed by run2." in lm_text
    assert "AE sample reconstructed by run10." in lm_text
    assert next(
        widget for widget in app.checkbox if widget.label == "仅看含 AE 生成样例"
    ).value

    lm_run2 = "run:lm:lm_test:run2"
    app.sidebar.checkbox(lm_run2).uncheck().run()
    assert not app.exception
    lm_single_charts = _chart_specs(app)
    assert len(lm_single_charts) == 5
    assert [spec["description"] for spec in lm_single_charts] == [
        "恢复率与 AE 质量", "损失对比（NLL，越低越好）", "有效秩", "余弦相似度", "粗向量 / 词嵌入范数比",
    ]
    assert all(any(layer["mark"] == "bar" for layer in spec["layer"]) for spec in lm_single_charts)
    assert len(app.sidebar.selectbox) == 0
    assert all("checkpoint step" not in widget.label for widget in app.selectbox)
    assert [h.value for h in app.subheader] == lm_headings
    assert len(_bordered_containers(app)) == 4
    quality = lm_single_charts[0]
    assert {
        layer["encoding"]["y"]["datum"] for layer in quality["layer"]
        if isinstance(mark := layer["mark"], dict) and mark["type"] == "rule"
    } == {0, 1}
    lm_bar = next(layer["encoding"] for layer in quality["layer"] if layer["mark"] == "bar")
    assert lm_bar["y"]["scale"]["domain"] == [0, 1.25]
    loss_bar = next(
        layer["encoding"] for layer in lm_single_charts[1]["layer"] if layer["mark"] == "bar"
    )
    assert loss_bar["x"]["sort"] == ["总损失", "NTP", "NTP Raw", "NTP No Ctx", "AE"]

    app.selectbox(quality_source).select("fineweb").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == (
        [{"fineweb"}] * 2 + [{"Overall"}] * 3
    )
    app.selectbox(geometry_source).select("wikipedia").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == (
        [{"fineweb"}] * 2 + [{"wikipedia"}] * 3
    )
    app.selectbox(quality_source).select(None)
    app.selectbox(geometry_source).select(None)
    app.sidebar.checkbox(lm_run2).check().run()
    assert not app.exception

    app.sidebar.radio[0].set_value("qa").run()
    assert not app.exception
    qa_charts = _chart_specs(app)
    assert [spec["description"] for spec in qa_charts] == [
        "零展开 EM", "零展开 F1", "零展开 Confidence", "零展开 Margin",
    ]
    assert all(spec["layer"][0]["layer"][-2]["mark"]["type"] == "line" for spec in qa_charts)
    assert [h.value for h in app.subheader] == ["问答质量与诊断", "汇总统计", "逐题回答合并对照"]
    assert len(_bordered_containers(app)) == 3
    assert len(app.sidebar.selectbox) == 1
    assert {element.value for element in [*app.sidebar.header, *app.sidebar.caption]}.isdisjoint(
        {"对比步数", "用于汇总统计与逐题对照"}
    )
    qa_source = "qa-metrics-source:multihop-gold-qa"
    app.selectbox(qa_source).select("musique").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == [{"musique"}] * 4
    app.selectbox(qa_source).select(None).run()
    assert not app.exception
    assert qa_charts[0]["layer"][0]["layer"][-2]["encoding"]["color"]["scale"] == lm_scale

    qa_run2 = "run:qa:multihop-gold-qa:run2"
    app.sidebar.checkbox(qa_run2).uncheck().run()
    assert not app.exception
    qa_filtered_charts = _chart_specs(app)
    assert len(qa_filtered_charts) == 2
    qa_bar_headings = ["问答 EM / F1", "置信度与边际（Confidence / Margin）"]
    assert [spec["description"] for spec in qa_filtered_charts] == qa_bar_headings
    assert [row["category"] for row in _chart_data(qa_filtered_charts[0])] == ["零展开 EM", "零展开 F1"]
    assert [row["category"] for row in _chart_data(qa_filtered_charts[1])] == [
        "零展开 Confidence", "零展开 Margin",
    ]
    assert all(any(layer["mark"] == "bar" for layer in spec["layer"]) for spec in qa_filtered_charts)
    app.selectbox(qa_source).select("musique").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == [{"musique"}] * 2
    app.selectbox(qa_source).select(None)
    app.sidebar.checkbox(qa_run2).check().run()
    assert not app.exception

    app.selectbox("stats-step:qa:multihop-gold-qa:run2").select(100).run()
    assert not app.exception
    assert app.dataframe[0].value.set_index("run")["step"].to_dict() == {"run2": 100, "run10": 300}
    assert app.dataframe[1].value.set_index("run")["step"].to_dict() == {"run2": 900, "run10": 300}
    app.selectbox("qa-samples-step:qa:multihop-gold-qa:run2").select(100).run()
    assert not app.exception
    assert app.dataframe[1].value.set_index("run")["step"].to_dict() == {"run2": 100, "run10": 300}
    assert QA_METRICS.keys() <= set(app.dataframe[0].value.columns)
    details = app.dataframe[1].value
    assert list(details.columns) == [
        "run", "step", "zero_expand_em", "zero_expand_f1", "zero_expand_confidence", "zero_expand_margin",
    ]
    assert details["run"].to_list() == ["run2", "run10"]
    qa_text = _rendered_text(app)
    assert "Where was the answer found?" in qa_text
    assert "Reference City" in qa_text
    assert [block.value for block in app.code] == [
        "Reference City\nReference", "Reference", "Wrong city from run10",
    ]

    status = next(widget for widget in app.selectbox if widget.label == "答题状态")
    assert status.options == ["全部", "仅看答错", "仅看分歧"]
    for option in ("仅看答错", "仅看分歧"):
        status.select(option).run()
        assert not app.exception and any(widget.label == "题目" for widget in app.selectbox)
    status.select("全部").run()

    output = next(widget for widget in app.sidebar.selectbox if "musique-dev-ext" in widget.options)
    output.select("musique-dev-ext").run()
    assert not app.exception
    qa_single_charts = _chart_specs(app)
    assert len(qa_single_charts) == 2
    assert [spec["description"] for spec in qa_single_charts] == qa_bar_headings
    assert len(_bordered_containers(app)) == 3
    assert all(widget.label != "查看范围" for widget in app.selectbox)
    assert all("checkpoint step" not in widget.label for widget in app.selectbox)
    qa_bar = next(
        layer["encoding"] for layer in qa_single_charts[0]["layer"] if layer["mark"] == "bar"
    )
    assert qa_bar["color"]["scale"] == lm_scale
    assert len(app.sidebar.selectbox) == 1
    assert "Where was the answer found?" in _rendered_text(app)
    assert any("details.jsonl" in block.value and "run10" in block.value for block in app.info)
    for run in app.sidebar.checkbox:
        run.uncheck()
    app.run()
    assert not app.exception and not app.get("vega_lite_chart")
    assert app.info


def test_dashboard_renders_stage_a_qa_views(tmp_path):
    single_step = _write_eval(
        tmp_path / "run2/eval/global_step_100/qa_test", "qa", 100, "run2", stage="stage_a",
    )
    _write_eval(tmp_path / "run2/eval/global_step_200/qa_test", "qa", 200, "run2", stage="stage_a")
    _write_eval(tmp_path / "run10/eval/global_step_100/qa_test", "qa", 100, "run10", stage="stage_a")

    app = _app(single_step)
    assert not app.exception
    assert app.title[0].value == "v3.3.1 评估看板"
    charts = _chart_specs(app)
    assert [spec["description"] for spec in charts] == [
        "问答 EM / F1", "置信度与边际（Confidence / Margin）", "有效压缩率（ECR）",
    ]
    assert all(any(layer["mark"] == "bar" for layer in spec["layer"]) for spec in charts)
    assert [row["category"] for row in _chart_data(charts[0])] == [
        "真值展开 EM", "真值展开 F1", "零展开 EM", "零展开 F1",
    ]
    assert [row["category"] for row in _chart_data(charts[1])] == [
        "真值展开 Confidence", "真值展开 Margin", "零展开 Confidence", "零展开 Margin",
    ]
    assert [row["category"] for row in _chart_data(charts[2])] == ["零展开 ECR", "真值展开 ECR"]
    ecr_bar = next(layer["encoding"] for layer in charts[2]["layer"] if layer["mark"] == "bar")
    assert "format" not in (ecr_bar["y"].get("axis") or {})

    captions = [caption.value for caption in app.caption]
    assert "run2 · 零展开" in captions
    assert "run2 · 真值展开" in captions
    assert [block.value for block in app.code] == [
        "Reference City\nReference", "Coarse prediction", "Reference City",
    ]
    details = app.dataframe[1].value
    assert list(details.columns) == [
        "run", "step", "zero_expand_em", "zero_expand_f1", "zero_expand_confidence",
        "zero_expand_margin", "gold_expand_em", "gold_expand_f1", "gold_expand_confidence", "gold_expand_margin",
        "zero_expand_ecr", "gold_expand_ecr",
    ]
    assert details.loc[0, ["gold_expand_confidence", "gold_expand_margin"]].to_list() == [0.9, 0.6]
    assert details.loc[0, ["zero_expand_em", "gold_expand_em", "zero_expand_ecr", "gold_expand_ecr"]].to_list() == [
        0.0, 1.0, 8.0, 2.5,
    ]

    app.selectbox("qa-sample-status:qa_test").select("仅看答错").run()
    assert not app.exception and any("没有题目" in block.value for block in app.info)

    app = _app(tmp_path)
    assert not app.exception
    charts = _chart_specs(app)
    assert [spec["description"] for spec in charts] == [
        "真值展开 EM", "真值展开 F1", "零展开 EM", "零展开 F1",
        "真值展开 Confidence", "真值展开 Margin", "零展开 Confidence", "零展开 Margin",
        "零展开 ECR", "真值展开 ECR",
    ]
    assert all(spec["layer"][0]["layer"][-2]["mark"]["type"] == "line" for spec in charts)

    status = app.selectbox("qa-sample-status:qa_test")
    for option in ("仅看答错", "仅看分歧"):
        status.select(option).run()
        assert not app.exception and any(widget.label == "题目" for widget in app.selectbox)


def test_dashboard_renders_stage_a_with_null_gold_confidence_and_margin(tmp_path):
    run = tmp_path / "run2/eval"
    _write_eval(run / "global_step_100/qa_test", "qa", 100, "run2", stage="stage_a")
    directory = _write_eval(
        run / "global_step_200/qa_test", "qa", 200, "run2", stage="stage_a",
        gold_confidence=None, gold_margin=None,
    )
    gold_metrics = ["gold_expand_confidence", "gold_expand_margin"]
    entry, = dashboard.discover_eval_entries([directory])
    assert all(entry["summary"]["overall"][metric] is None for metric in gold_metrics)

    app = _app(directory)
    assert not app.exception
    confidence_bar = _chart_specs(app)[1]
    assert confidence_bar["description"] == "置信度与边际（Confidence / Margin）"
    assert [row["metric"] for row in _chart_data(confidence_bar)] == [
        "zero_expand_confidence", "zero_expand_margin",
    ]
    assert app.dataframe[1].value[gold_metrics].isna().all().all()

    app = _app(run)
    assert not app.exception
    charts = {chart["description"]: chart for chart in _chart_specs(app)}
    for metric in ("Confidence", "Margin"):
        assert [row["step"] for row in _chart_data(charts[f"真值展开 {metric}"])] == [100]
        assert [row["step"] for row in _chart_data(charts[f"零展开 {metric}"])] == [100, 200]
    details = app.dataframe[1].value
    assert details["step"].to_list() == [200]
    assert details[gold_metrics].isna().all().all()


@pytest.mark.parametrize("stage", ["stage0", "stage_a"])
def test_dashboard_renders_qa_judge_bars_statistics_and_samples(tmp_path, stage):
    directory = _write_eval(
        tmp_path / "run2/eval/global_step_100/qa_test", "qa", 100, "run2", stage=stage,
    )
    _write_judge(directory)
    app = _app(directory)
    assert not app.exception and not app.warning

    chart = _chart_specs(app)[0]
    assert chart["description"] == "问答质量（Judge / EM / F1）"
    has_gold = stage == "stage_a"
    views = ["gold_expand", "zero_expand"] if has_gold else ["zero_expand"]
    expected_metrics = [f"{view}_{metric}" for view in views for metric in ("judge_acc", "em", "f1")]
    assert [row["metric"] for row in _chart_data(chart)] == expected_metrics
    bar = next(layer["encoding"] for layer in chart["layer"] if layer["mark"] == "bar")
    assert bar["x"]["sort"] == [row["category"] for row in _chart_data(chart)]

    summary = app.dataframe[0].value.iloc[0]
    assert summary["samples"] == 3
    assert summary["zero_expand_judge_acc"] == pytest.approx(1 / 3)
    if has_gold:
        assert summary["gold_expand_judge_acc"] == 1.0
    metadata = json.loads(app.json[0].value)["judge"]
    assert metadata["model"] == "fixture-judge"
    assert metadata["views"] == list(reversed(views))
    assert {key: metadata[key] for key in JUDGE_FIXTURE_OPTIONS} == JUDGE_FIXTURE_OPTIONS

    details = app.dataframe[1].value.iloc[0]
    assert not details["zero_expand_judge_correct"]
    assert ("gold_expand_judge_correct" in details) == has_gold
    predictions = ["Coarse prediction", "Reference City"] if has_gold else ["Reference"]
    assert [block.value for block in app.code][1:] == [
        value for prediction in predictions for value in (prediction, f"Judged {prediction}.")
    ]
    assert all(block.proto.wrap_lines for block in app.code)
    assert any("错误" in caption.value for caption in app.caption)
    if has_gold:
        assert details["gold_expand_judge_correct"]
        assert any("正确" in caption.value for caption in app.caption)

    app.selectbox("stats-source:qa:qa_test").select("hotpotqa")
    app.selectbox("qa-sample-source:qa_test").select("hotpotqa").run()
    assert not app.exception
    summary = app.dataframe[0].value.iloc[0]
    assert summary["samples"] == 1
    assert summary["zero_expand_judge_acc"] == 1.0
    assert app.dataframe[1].value.iloc[0]["zero_expand_judge_correct"]
    assert any("正确" in caption.value for caption in app.caption)


def test_dashboard_renders_qa_judge_trends_for_scored_steps(tmp_path):
    for step in (100, 200, 300):
        directory = _write_eval(
            tmp_path / f"run2/eval/global_step_{step}/qa_test", "qa", step, "run2", stage="stage_a",
        )
        if step != 200:
            _write_judge(directory)
    app = _app(tmp_path)
    assert not app.exception
    charts = {chart["description"]: chart for chart in _chart_specs(app)}
    for view in ("真值展开", "零展开"):
        judge_chart = charts[f"{view} Judge Acc"]
        assert judge_chart["layer"][0]["layer"][-2]["mark"]["type"] == "line"
        assert [row["step"] for row in _chart_data(judge_chart)] == [100, 300]
        for metric in ("EM", "F1"):
            assert [row["step"] for row in _chart_data(charts[f"{view} {metric}"])] == [100, 200, 300]

    app.selectbox("stats-step:qa:qa_test:run2").select(200)
    app.selectbox("qa-samples-step:qa:qa_test:run2").select(200).run()
    assert not app.exception
    assert "zero_expand_judge_acc" not in app.dataframe[0].value.columns
    assert "zero_expand_judge_correct" not in app.dataframe[1].value.columns


def test_dashboard_warns_and_drops_qa_judge_data_when_details_change(tmp_path):
    directory = _write_eval(tmp_path / "run2/eval/global_step_100/qa_test", "qa", 100, "run2")
    _write_judge(directory)
    app = _app(directory)
    assert not app.exception and not app.warning

    with (directory / "details.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")

    entry, = dashboard.discover_eval_entries([directory])
    assert entry["judge_stale"] and entry["judge_summary"] is None
    app.run()
    assert not app.exception
    assert any("details.jsonl" in warning.value for warning in app.warning)
    assert _chart_specs(app)[0]["description"] == "问答 EM / F1"
    assert "zero_expand_judge_acc" not in app.dataframe[0].value.columns
    assert "zero_expand_judge_correct" not in app.dataframe[1].value.columns
    assert [block.value for block in app.code] == ["Reference City\nReference", "Reference"]


def _write_condition(root, output_id, score, overrides, dataset_id="musique_dev", step=100):
    extended = output_id.startswith("musique-dev-ext")
    source = "musique-dev-ext" if extended else "musique"
    data = "musique-dev-ext/dev.jsonl" if extended else "musique/musique_ans_v1.0_dev.jsonl"
    inputs = {"data": f"/remote/{data}", **overrides}
    if dataset_id is not None:
        inputs["dataset_id"] = dataset_id
    scores = {
        **QA_METRICS, "adaptive_expand_em": 0.0, "adaptive_expand_f1": score,
        "adaptive_expand_ecr": 2.5, "adaptive_expand_evidence_recall": score,
    }
    summary = {
        "task": "qa", "benchmark": "musique", "output_id": output_id, "inputs": inputs,
        "checkpoint": {"stage": "stage_b", "step": step},
        "config": {
            "fine_prefill_loop": overrides.get("fine_prefill_loop", "independent"),
            "fine_prefill_answer": overrides.get("fine_prefill_answer", "independent"),
            "expansion": {"router_rel_threshold": overrides.get("router_rel_threshold")},
        },
        "overall": {"samples": 1, **scores}, "by_source": {source: {"samples": 1, **scores}},
    }
    row = {
        "source": source, "index": 0, "id": "2hop-1", "question": "Where?", "references": ["City"],
        "zero_expand_prediction": "Coarse", "adaptive_expand_prediction": f"{output_id} at {step}", **scores,
    }
    directory = root / f"run9/eval/global_step_{step}" / output_id
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (directory / "details.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def _write_vanilla(root, variant):
    directory = root / "vanilla" / variant
    directory.mkdir(parents=True)
    summary = {
        "method": "vanilla", "benchmark": "musique", "split": "dev", "data": {},
        "settings": {
            "input_variant": variant, "max_new_tokens": 32, "seed": 42,
            "model": {"model_name_or_path": "/remote/Qwen3-4B-Instruct-2507"},
        },
        "metrics": {"metric": "answer_f1", "score": 1.0, "exact_match": 1.0, "samples": 1, "groups": []},
    }
    row = {
        "question_id": "2hop-1", "question": "Where?", "references": ["City"],
        "predicted_answer": f"Vanilla {variant}", "score": 1.0, "exact_match": 1.0,
    }
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (directory / "details.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_dashboard_compares_same_checkpoint_conditions_with_vanilla(tmp_path):
    conditions = [
        ("musique_dev", {}, "pf:indep", 0.1),
        ("musique_dev_pf-indep_s-chain", {"fine_prefill_loop": "independent", "fine_prefill_answer": "s_chain"},
         "pf:indep/s-chain", 0.2),
        ("musique_dev_pf-s-indep_s-chain", {"fine_prefill_loop": "s_independent", "fine_prefill_answer": "s_chain"},
         "pf:s-indep/s-chain", 0.3),
        ("musique_dev_pf-s-chain", {"fine_prefill_loop": "s_chain", "fine_prefill_answer": "s_chain"},
         "pf:s-chain", 0.4),
        ("musique_dev_rel020", {"router_rel_threshold": 0.2}, "pf:indep rel:0.2", 0.5),
    ]
    for output_id, overrides, _, score in conditions:
        dataset_id = None if "router_rel_threshold" in overrides else "musique_dev"
        _write_condition(tmp_path, output_id, score, overrides, dataset_id)
    _write_condition(tmp_path, "musique-dev-ext_rel020", 0.6, {"router_rel_threshold": 0.2}, None)
    for variant in ("official", "ext"):
        _write_vanilla(tmp_path, variant)

    entries = dashboard.discover_eval_entries([tmp_path])
    methods = [e for e in entries if e["dataset_id"] == "musique_dev" and e["step"] == 100]
    expected = {f"run9 [{tag}]": score for _, _, tag, score in conditions}
    assert {e["run_name"] for e in methods} == {"run9"}
    assert {e["series_label"] for e in methods} == expected.keys()
    assert len({e["condition_key"] for e in methods}) == len(conditions)
    assert {e["config_tag"] for e in methods} == {"", "pf:indep/s-chain", "pf:s-indep/s-chain", "pf:s-chain", "rel:0.2"}

    app = _app(tmp_path)
    assert not app.exception and not app.error
    dataset = app.sidebar.selectbox("dataset:qa")
    assert set(dataset.options) == {"musique_dev", "musique-dev-ext"}
    dataset.select("musique_dev").run()
    assert not app.exception and not app.error and not app.warning
    assert {widget.key for widget in app.sidebar.checkbox} == {
        f"run:qa:musique_dev:{name}" for name in [*expected, "Vanilla · 32"]
    }
    assert not any("checkpoint step" in widget.label for widget in app.selectbox)
    quality, efficiency, evidence = _chart_specs(app)
    rows = _chart_data(quality)
    assert {r["run"]: r["value"] for r in rows if r["metric"] == "adaptive_expand_f1"} == expected
    assert {r["run"] for r in rows if r["metric"] == "full_context_f1"} == {"Vanilla · 32"}
    colors = quality["layer"][0]["layer"][0]["encoding"]["color"]["scale"]
    assert len(set(colors["range"])) == len(expected) + 1
    threshold_color = colors["range"][colors["domain"].index("run9 [pf:indep rel:0.2]")]
    for chart in (efficiency, evidence):
        assert {r["run"] for r in _chart_data(chart)} == expected.keys()
    comparison = app.dataframe[0].value
    adaptive = comparison[comparison["模式"] == "自主展开"].set_index("运行")
    assert adaptive["F1"].to_dict() == expected
    assert adaptive.loc["run9 [pf:indep/s-chain]", "fine_prefill"] == "indep/s-chain"
    assert adaptive["router_rel_threshold"].dropna().to_dict() == {"run9 [pf:indep rel:0.2]": 0.2}
    assert set(app.dataframe[1].value["运行"]) == {*expected, "Vanilla · 32"}
    assert {f"{name} at 100" for name, *_ in conditions} | {"Vanilla official"} <= {c.value for c in app.code}

    app.sidebar.checkbox("run:qa:musique_dev:run9 [pf:s-chain]").uncheck().run()
    assert not app.exception and not app.error
    assert set(app.dataframe[0].value["运行"]) == (set(expected) - {"run9 [pf:s-chain]"}) | {"Vanilla · 32"}
    assert "musique_dev_pf-s-chain at 100" not in _rendered_text(app)
    app.sidebar.selectbox("dataset:qa").select("musique-dev-ext").run()
    assert not app.exception and not app.error
    assert set(app.dataframe[0].value["运行"]) == {"run9 [rel:0.2]", "Vanilla · 32"}
    assert {"Vanilla ext", "musique-dev-ext_rel020 at 100"} <= {c.value for c in app.code}
    ext_colors = _chart_specs(app)[0]["layer"][0]["layer"][0]["encoding"]["color"]["scale"]
    assert ext_colors["range"][ext_colors["domain"].index("run9 [rel:0.2]")] == threshold_color


def test_dashboard_condition_steps_are_independently_selectable(tmp_path):
    for step in (100, 200):
        _write_condition(tmp_path, "musique_dev", 0.1, {}, step=step)
        _write_condition(tmp_path, "custom", 0.3, {"fine_prefill_answer": "s_chain"}, step=step)
    app = _app(tmp_path)
    assert not app.exception and not app.error
    baseline, other = "run9 [pf:indep]", "run9 [pf:indep/s-chain]"
    assert {(r["run"], r["step"]) for r in _chart_data(_chart_specs(app)[0])} == {
        (name, step) for name in (baseline, other) for step in (100, 200)
    }
    app.selectbox(f"stats-step:qa:musique_dev:{baseline}").select(100)
    app.selectbox(f"qa-samples-step:qa:musique_dev:{other}").select(100).run()
    assert not app.exception
    assert app.dataframe[0].value.set_index("运行")["步数"].to_dict() == {baseline: 100, other: 200}
    assert {"musique_dev at 200", "custom at 100"} <= {c.value for c in app.code}


@pytest.mark.parametrize(("output_id", "inputs", "dataset_id"), [
    ("musique_dev_rel0p125_pf-s-chain", {}, "musique_dev"),
    ("musique-dev-ext_rel020", {}, "musique-dev-ext"),
    ("qasper_test_pf-ans-s-chain", {}, "qasper_test"),
    ("locomo_rel005", {}, "locomo"),
    ("arbitrary_rel020", {}, "arbitrary_rel020"),
    ("arbitrary_pf-s-chain", {}, "arbitrary_pf-s-chain"),
    ("custom", {"data": "/remote/musique-dev-ext/dev.jsonl", "router_rel_threshold": 0.2}, "musique-dev-ext"),
    ("locomo_rel020", {"dataset_id": "other"}, "other"),
])
def test_dashboard_resolves_dataset_id(tmp_path, output_id, inputs, dataset_id):
    directory = _write_eval(tmp_path / output_id, "qa", 100, "run9", stage="stage_b")
    path = directory / "summary.json"
    summary = json.loads(path.read_text())
    summary["inputs"].update(inputs)
    path.write_text(json.dumps(summary))
    entry, = dashboard.discover_eval_entries([directory])
    assert entry["dataset_id"] == dataset_id
    assert entry["output_id"] == output_id


def test_dashboard_compares_legacy_conditions_without_override_fields(tmp_path):
    step = tmp_path / "run9/eval/global_step_100"
    for suffix in ("", "_rel020", "_pf-s-chain", "_rel0p125_pf-s-indep_s-chain"):
        _write_eval(step / f"musique_dev{suffix}", "qa", 100, "run9", stage="stage_b")

    app = _app(tmp_path)
    assert not app.exception and not app.error
    table = app.dataframe[0].value.set_index("run")
    assert table["fine_prefill"].to_dict() == {
        "run9 [pf:indep]": "indep", "run9 [pf:indep rel:0.2]": "indep",
        "run9 [pf:s-chain]": "s-chain", "run9 [pf:s-indep/s-chain rel:0.125]": "s-indep/s-chain",
    }
    assert table["router_rel_threshold"].dropna().to_dict() == {
        "run9 [pf:indep rel:0.2]": 0.2, "run9 [pf:s-indep/s-chain rel:0.125]": 0.125,
    }
    assert set(app.dataframe[1].value["run"]) == set(table.index)


@pytest.mark.parametrize("module", [dashboard, dashboard_data, dashboard_views])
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


@pytest.mark.parametrize("exists", [True, False])
def test_dashboard_empty_input(tmp_path, exists):
    directory = tmp_path / "empty"
    if exists:
        directory.mkdir()
    app = _app(directory)
    assert not app.exception
    assert any("eval_lm.sh" in block.value and "eval_qa.sh" in block.value for block in app.info)


def test_dashboard_script_help_outside_project_root(tmp_path):
    script = (
        Path(__file__).resolve().parents[2]
        / "src/latent_working_memory/v3_3_1/scripts/dashboard.sh"
    )
    assert script.is_file() and script.stat().st_mode & 0o111
    result = subprocess.run(
        ["bash", str(script), "--help"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "--input" in result.stdout
