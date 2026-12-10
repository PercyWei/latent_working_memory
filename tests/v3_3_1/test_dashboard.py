from colorsys import rgb_to_hls
import json
from pathlib import Path
import subprocess

from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest

from latent_working_memory.v3_3_1.evaluation import dashboard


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
    "zero_expand_easy_rate": 0.0,
}


def _write_eval(directory, task, step, run, *, details=True, stage="stage0"):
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
        summary_metrics = QA_METRICS
        if run == "run2":
            summary_metrics = dict(
                QA_METRICS, zero_expand_em=1.0, zero_expand_f1=1.0, zero_expand_easy_rate=1.0
            )
        answer_metrics = summary_metrics.copy()
        easy = bool(answer_metrics.pop("zero_expand_easy_rate"))
        row = {
            "question": "Where was the answer found?",
            "references": ["Reference City", "Reference"],
            "zero_expand_prediction": "Reference" if easy else f"Wrong city from {run}",
            "zero_expand_easy": easy,
            **answer_metrics,
        }
        if stage == "stage_a":
            stage_a_scores = {
                "gold_expand_em": float(easy),
                "gold_expand_f1": 1.0 if easy else 0.2,
                "zero_expand_ecr": 8.0,
                "gold_expand_ecr": 2.5,
            }
            summary_metrics = {**QA_METRICS, **stage_a_scores}
            row.update({
                **stage_a_scores,
                "zero_expand_em": 0.0,
                "zero_expand_f1": 0.2,
                "zero_expand_easy": False,
                "zero_expand_prediction": "Coarse prediction",
                "gold_expand_prediction": "Reference City" if easy else f"Gold view from {run}",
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


@pytest.fixture
def artifacts(tmp_path):
    first = tmp_path / "run2/eval"
    second = tmp_path / "run10/eval"
    for step in (100, 900):
        _write_eval(first / f"global_step_{step}/lm_test", "lm", step, "run2")
        _write_eval(first / f"global_step_{step}/multihop-gold-dev", "qa", step, "run2")
    _write_eval(second / "global_step_300/lm_test", "lm", 300, "run10")
    _write_eval(second / "global_step_300/multihop-gold-dev", "qa", 300, "run10")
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
        ("qa", "multihop-gold-dev", "run2", 100),
        ("qa", "multihop-gold-dev", "run2", 900),
        ("qa", "multihop-gold-dev", "run10", 300),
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
])
def test_discover_eval_entries_rejects_noncanonical_qa_summary(tmp_path, overall):
    directory = _write_eval(tmp_path / "qa_test", "qa", 10, "run2")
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
    assert all(spec["layer"][0]["layer"][-1]["mark"]["type"] == "line" for spec in lm_charts)
    lm_scale = lm_charts[0]["layer"][0]["layer"][-1]["encoding"]["color"]["scale"]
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
    assert len(qa_charts) == 5
    assert [spec["description"] for spec in qa_charts] == [
        "零展开 EM", "零展开 F1", "零展开 Easy rate", "零展开 Confidence", "零展开 Margin",
    ]
    assert all(spec["layer"][0]["layer"][-1]["mark"]["type"] == "line" for spec in qa_charts)
    assert [h.value for h in app.subheader] == ["问答质量与诊断", "汇总统计", "逐题回答合并对照"]
    assert len(_bordered_containers(app)) == 3
    assert len(app.sidebar.selectbox) == 1
    assert {element.value for element in [*app.sidebar.header, *app.sidebar.caption]}.isdisjoint(
        {"对比步数", "用于汇总统计与逐题对照"}
    )
    qa_source = "qa-metrics-source:multihop-gold-dev"
    app.selectbox(qa_source).select("musique").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == [{"musique"}] * 5
    app.selectbox(qa_source).select(None).run()
    assert not app.exception
    assert qa_charts[0]["layer"][0]["layer"][-1]["encoding"]["color"]["scale"] == lm_scale

    qa_run2 = "run:qa:multihop-gold-dev:run2"
    app.sidebar.checkbox(qa_run2).uncheck().run()
    assert not app.exception
    qa_filtered_charts = _chart_specs(app)
    assert len(qa_filtered_charts) == 2
    qa_bar_headings = ["问答 EM / F1", "粗读诊断"]
    assert [spec["description"] for spec in qa_filtered_charts] == qa_bar_headings
    assert [row["category"] for row in _chart_data(qa_filtered_charts[0])] == ["零展开 EM", "零展开 F1"]
    assert [row["category"] for row in _chart_data(qa_filtered_charts[1])] == [
        "零展开 Easy rate", "零展开 Confidence", "零展开 Margin",
    ]
    assert all(any(layer["mark"] == "bar" for layer in spec["layer"]) for spec in qa_filtered_charts)
    app.selectbox(qa_source).select("musique").run()
    assert not app.exception
    assert [{row["source"] for row in _chart_data(spec)} for spec in _chart_specs(app)] == [{"musique"}] * 2
    app.selectbox(qa_source).select(None)
    app.sidebar.checkbox(qa_run2).check().run()
    assert not app.exception

    app.selectbox("stats-step:qa:multihop-gold-dev:run2").select(100).run()
    assert not app.exception
    assert app.dataframe[0].value.set_index("run")["step"].to_dict() == {"run2": 100, "run10": 300}
    assert app.dataframe[1].value.set_index("run")["step"].to_dict() == {"run2": 900, "run10": 300}
    app.selectbox("qa-samples-step:qa:multihop-gold-dev:run2").select(100).run()
    assert not app.exception
    assert app.dataframe[1].value.set_index("run")["step"].to_dict() == {"run2": 100, "run10": 300}
    assert QA_METRICS.keys() <= set(app.dataframe[0].value.columns)
    details = app.dataframe[1].value
    assert list(details.columns) == [
        "run", "step", "zero_expand_em", "zero_expand_f1", "zero_expand_confidence",
        "zero_expand_margin", "zero_expand_easy",
    ]
    assert details["run"].to_list() == ["run2", "run10"]
    qa_text = _rendered_text(app)
    assert "Where was the answer found?" in qa_text
    assert "Reference City" in qa_text
    assert [block.value for block in app.code] == [
        "Reference City\nReference", "Reference", "Wrong city from run10",
    ]

    status = next(widget for widget in app.selectbox if widget.label == "答题状态")
    for option in ("仅看 easy", "仅看答错", "仅看分歧"):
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
    assert [spec["description"] for spec in charts] == ["问答 EM / F1", "粗读诊断", "有效压缩率（ECR）"]
    assert all(any(layer["mark"] == "bar" for layer in spec["layer"]) for spec in charts)
    assert [row["category"] for row in _chart_data(charts[0])] == [
        "真值展开 EM", "真值展开 F1", "零展开 EM", "零展开 F1",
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
        "zero_expand_margin", "zero_expand_easy", "gold_expand_em", "gold_expand_f1",
        "zero_expand_ecr", "gold_expand_ecr",
    ]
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
        "零展开 Easy rate", "零展开 Confidence", "零展开 Margin", "零展开 ECR", "真值展开 ECR",
    ]
    assert all(spec["layer"][0]["layer"][-1]["mark"]["type"] == "line" for spec in charts)

    status = app.selectbox("qa-sample-status:qa_test")
    for option in ("仅看答错", "仅看分歧"):
        status.select(option).run()
        assert not app.exception and any(widget.label == "题目" for widget in app.selectbox)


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
