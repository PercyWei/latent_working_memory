import ast
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil

from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest

from latent_working_memory.dashboard_charts import LEGEND_TIERS, grouped_bar_x_offset_encoding
from latent_working_memory.v3_3.exploration.exp4_causal_intervention import (
    EXPERIMENT_ARTIFACT_ROOT,
    dashboard,
    summarize,
)
from latent_working_memory.v3_3.exploration.exp4_causal_intervention.interventions import PRESETS


FORBIDDEN = ("\u69fd", "\u8bcd\u5143")
FORBIDDEN_RENDERED = (*FORBIDDEN, "Token F1", "三元组多样性", "模板拒答", "护栏")
QUESTIONS = ("q0", "q1", "q2_abs", "q3_abs")
SETTINGS = {
    "benchmark": "longmemeval",
    "method": "icae",
    "checkpoint": "tiny-icae",
    "pool": "tiny-icae",
    "pool_kind": "independent",
    "model": "tiny-model",
    "compression": "cr4",
    "source": "s",
    "ratio": None,
}
SETTINGS_PATH = Path("longmemeval", "independent", "icae", SETTINGS["checkpoint"], "cr4_s")
RUN_D0 = "d0-80-20"
RUN_SCREEN = "dall-screen-20"
RUN_FULL = "dall-80-20"
BASELINE = "baseline"
TARGET = "v_l0_6"
JUDGMENTS = {
    BASELINE: ((False, True), (True, False), (True, True), (False, False)),
    TARGET: ((True, False), (False, False), (True, True), (False, False)),
}
ACCURACY_LABELS = ("总准确率", "可答题准确率", "应拒答题准确率")
REFUSAL_LABELS = ("可答题拒答率", "应拒答题拒答率")
FAILURE_LABELS = ("首步 EOS", "预算内复读")
NO_DISTRACTOR = (
    "r_bias_distractor", "di_eff_per_token_logit", "ev_minus_di_eff", "di_cos_to_l0",
    "q_drift_cosine_mean", "q_drift_cosine_last", "q_norm_ratio_vs_d0",
)


def _json_line(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"


def _write_json(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_line(row), encoding="utf-8")


def _condition(spec, settings=SETTINGS):
    return {
        **settings, **asdict(spec.resolve_for_method(settings["method"])),
        "condition_name": spec.condition_name(),
    }


def _layer(index, distractors, shift):
    metrics = {
        "layer": index, "sink_or_system": 0.1, "evidence_soft": 0.2 + index / 100,
        "distractor_soft": 0.2 if distractors else 0.0,
        "question_suffix": 0.7 - index / 100 - (0.2 if distractors else 0.0),
        "pre_o_norm": 2.0, "post_o_norm": 3.0,
        "r_bias_soft": 0.6, "r_bias_evidence": 0.7, "r_bias_distractor": 0.5,
        "q_norm": 2 + index + shift, "q_intra_cosine": 0.7,
        "q_drift_cosine_mean": 0.8, "q_drift_cosine_last": 0.9 - shift / 100,
        "q_norm_ratio_vs_d0": 1 + shift / 10,
        "ev_eff_per_token_logit": 1.2 + shift / 10, "di_eff_per_token_logit": 0.8,
        "ev_minus_di_eff": 0.4 + shift / 10, "soft_cos_to_l0": 1 - index / 30,
        "soft_rel_layer_delta": 0.15, "soft_residual_norm": 1.0 + shift,
        "ev_cos_to_l0": 1 - index / 20, "di_cos_to_l0": 1 - index / 10,
    }
    return metrics if distractors else {**metrics, **dict.fromkeys(NO_DISTRACTOR)}


def _record(question_id, condition):
    target = condition["v_mode"] != "none" or condition["l0_mode"] != "none"
    shift = QUESTIONS.index(question_id) + int(target)
    hypothesis = f"{condition['condition_name']} 答案 {question_id}"
    reference = f"参考 {question_id}"
    if question_id == "q0":
        hypothesis += f" {FORBIDDEN[0]}"
        reference += f" {FORBIDDEN[1]}"
    return {
        "question_id": question_id, "hypothesis": hypothesis,
        "reference": reference, "fold": QUESTIONS.index(question_id) % 2,
        "context": {}, "session_order": [0], "token_ids": [1, 2], "l0_metadata": {},
        "regions": {"distractor_soft": [[2, 3]] if condition["distractors"] else []},
        "generated_tokens": 2 + shift, "first_eos": False, "budget_repetition": target,
        "delta_eos": -2.0 + shift,
        "stop_reason": "budget" if target else "eos",
        "layers": [_layer(i, condition["distractors"], shift) for i in range(10)],
    }


def _write_run(directory, specs, row_counts=None, judgments=None, settings=SETTINGS):
    conditions = {spec.condition_name(): _condition(spec, settings) for spec in specs}
    plan = {
        **settings, "phase": f"d{specs[0].distractors}", "conditions": conditions,
        "question_ids": QUESTIONS, "basis_path": str(directory.parent / "basis" / "basis.pt"),
    }
    _write_json(directory / "plan.json", plan)
    for name, condition in conditions.items():
        folder = directory / name
        _write_json(folder / "condition.json", condition)
        row_count = len(QUESTIONS) if row_counts is None else row_counts[name]
        rows = [_record(qid, condition) for qid in QUESTIONS[:row_count]]
        tail = '{"question_id":' if row_counts is not None else ""
        (folder / "records.jsonl").write_text("".join(map(_json_line, rows)) + tail, encoding="utf-8")
        if judgments and name in judgments:
            details = [
                {
                    "question_id": row["question_id"], "hypothesis": row["hypothesis"],
                    "autoeval_label": {"model": "gpt-6-luna", "label": label},
                    "refusal_label": {"model": "gpt-6-luna", "label": refusal},
                }
                for row, (label, refusal) in zip(rows, judgments[name], strict=True)
            ]
            (folder / "details.jsonl").write_text("".join(map(_json_line, details)), encoding="utf-8")
    if row_counts is None:
        _write_json(directory / "done.json", {
            "questions": len(QUESTIONS), "conditions": len(conditions),
            "records": len(QUESTIONS) * len(conditions), "elapsed_seconds": 1.0,
        })


@pytest.fixture
def artifacts(tmp_path):
    root = tmp_path / "artifacts"
    settings_dir = root / SETTINGS_PATH
    _write_json(settings_dir / "basis" / "basis_summary.json", {
        **SETTINGS, "fold_soft_token_counts": [41, 44], "overlap_hashes": ["shared"],
        "stability": {
            "h0_mean": 0.98, "h0_slot_template": 0.91,
            "k_mean": {"mean": 0.9}, "v_mean": {"mean": 0.95},
        },
    })
    baseline, target = (replace(PRESETS[name], distractors="all") for name in (BASELINE, TARGET))
    _write_run(settings_dir / RUN_D0, [PRESETS[BASELINE], PRESETS["norm_scale"]])
    _write_run(
        settings_dir / RUN_SCREEN, [target, baseline, replace(target, lambda_v=0.5)],
        judgments=JUDGMENTS,
    )
    _write_json(settings_dir / RUN_SCREEN / BASELINE / "judge_summary.json", {
        "metrics": {"samples": 4, "score": 0.5, "abstention": {"samples": 2, "score": 0.5}},
        "answerable": {"samples": 2, "score": 0.5},
        "refusal": {
            "overall": {"samples": 4, "rate": 0.5},
            "answerable": {"samples": 2, "rate": 0.5},
            "abstention": {"samples": 2, "rate": 0.5},
        },
    })
    _write_run(
        settings_dir / RUN_FULL, [baseline, target], row_counts={BASELINE: 2, TARGET: 1},
    )
    summary = summarize.summarize(root)
    summary_only = tmp_path / "summary-only"
    summary_path = summary_only / "report" / "summary.json"
    summary_path.parent.mkdir(parents=True)
    shutil.copyfile(root / "report" / "summary.json", summary_path)
    return root, summary_only, summary


def _entry(data, run, name):
    return next(row for row in data["conditions"].values()
                if row["run_tag"] == run and row["condition"]["condition_name"] == name)


def test_dashboard_cli_and_series_order():
    assert dashboard.parse_args([]).input_root == EXPERIMENT_ARTIFACT_ROOT
    assert dashboard.parse_args(["--input-root", "report/summary.json"]).input_root == Path(
        "report/summary.json"
    )
    target = PRESETS[TARGET]
    entries = [
        {"id": f"{run}/{spec.condition_name()}", "run_id": run, "run_tag": run,
         "condition": _condition(spec)}
        for run in (RUN_SCREEN, RUN_FULL)
        for spec in (*PRESETS.values(), replace(target, lambda_v=0.5), replace(target, lambda_v=0.25))
    ]
    ordered = sorted(entries, key=lambda entry: dashboard._condition_order(entry["condition"]))
    expected = list(PRESETS)
    start = expected.index(TARGET)
    expected[start:start] = [f"{TARGET}_lv0.25", f"{TARGET}_lv0.5"]
    assert [row["condition"]["condition_name"] for row in ordered[::2]] == expected

    styles = dashboard._series_styles(entries)
    assert styles == dashboard._series_styles(list(reversed(entries)))
    assert styles.keys() == {entry["id"] for entry in entries}
    assert len(styles) == len({(color, tuple(dash)) for color, dash in styles.values()})


def test_dashboard_contextual_labels():
    short = {"id": "short", "run_tag": RUN_D0, "condition": _condition(PRESETS[BASELINE])}
    other_run = {
        "id": "other-run", "run_tag": RUN_FULL,
        "condition": _condition(replace(PRESETS[BASELINE], distractors="all")),
    }
    long = {**short, "id": "long", "condition": {**short["condition"], "checkpoint": "a" * 33}}
    model_labels = dashboard._compact_model_labels([short, other_run, long])
    short_model = "ICAE · tiny-icae (cr4)"
    long_model = "ICAE · tiny-model (cr4)"
    assert set(model_labels.values()) == {short_model, long_model}
    assert dashboard._chart_labels([short], model_labels) == {"short": BASELINE}
    assert dashboard._chart_labels([short, other_run], model_labels) == {
        "short": "d0-80-20 · baseline", "other-run": "dall-80-20 · baseline",
    }
    assert dashboard._chart_labels([short, long], model_labels) == {
        "short": f"{short_model} · {BASELINE}", "long": f"{long_model} · {BASELINE}",
    }
    assert dashboard._chart_labels([short, other_run, long], model_labels) == {
        "short": f"{short_model} · {RUN_D0} · {BASELINE}",
        "other-run": f"{short_model} · {RUN_FULL} · {BASELINE}",
        "long": f"{long_model} · {RUN_D0} · {BASELINE}",
    }

    threshold = {**short, "condition": {**short["condition"], "checkpoint": "a" * 32}}
    assert list(dashboard._compact_model_labels([threshold]).values()) == [f"ICAE · {'a' * 32} (cr4)"]
    other_source = {**long, "condition": {**long["condition"], "source": "oracle"}}
    assert set(dashboard._compact_model_labels([short, other_source]).values()) == {
        f"{short_model} · s", f"{long_model} · oracle",
    }

    other_long = {**long, "id": "other-long", "condition": {**long["condition"], "checkpoint": "b" * 33}}
    duplicate = {**long, "id": "duplicate"}
    entries = [long, other_long, duplicate]
    model_labels = dashboard._compact_model_labels(entries)
    assert len(set(model_labels.values())) == 2
    assert all(long_model in label for label in model_labels.values())
    labels = dashboard._chart_labels(entries, model_labels)
    assert labels.keys() == {entry["id"] for entry in entries}
    assert len(set(labels.values())) == len(entries)


def test_dashboard_default_run_tags_prefer_completed_then_priority():
    priority = (
        RUN_FULL, "dall-80-10", RUN_SCREEN, "dall-other", RUN_D0, "d0-20", "alternate", "unrelated",
    )
    entries = [{"run_id": tag, "run_tag": tag, "run_complete": True} for tag in priority]
    for index, tag in enumerate(priority):
        assert dashboard._default_run_tags(entries[index:][::-1]) == [tag]
    live = {**entries[0], "run_complete": False, "complete": True}
    assert dashboard._default_run_tags([live, *entries[1:]]) == [priority[1]]
    assert dashboard._default_run_tags([live]) == [RUN_FULL]


def test_dashboard_loads_live_and_completed_records(artifacts):
    root, _, summary = artifacts
    data = dashboard.load_dashboard_data(root)
    assert data["source"] == "records" and data["has_records"]
    assert {Path(run).name for run in data["incomplete_runs"]} == {RUN_FULL}
    assert len(data["conditions"]) == 7 and data["bases"] == summary["bases"]
    for key, expected in summary["conditions"].items():
        row = data["conditions"][key]
        assert {field: row[field] for field in expected} == expected
        assert row["complete"] and row["done_count"] == row["expected_count"] == len(QUESTIONS)
        assert [layer["layer"] for layer in row["layers"]] == list(range(10))
        assert row["layers"][0].keys() == _layer(0, row["condition"]["distractors"], 0).keys()
        assert row["layers"][7]["q_norm"] == pytest.approx(
            sum(record["layers"][7]["q_norm"] for record in
                data["records_by_condition"][key].values()) / len(QUESTIONS)
        )
    a = _entry(data, RUN_D0, BASELINE)
    assert all(layer[field] is None for layer in a["layers"] for field in NO_DISTRACTOR)
    assert a["judge_samples"] == 0 and a["judge_overall_acc"] is None
    b = _entry(data, RUN_SCREEN, TARGET)
    records = data["records_by_condition"][b["id"]]
    assert {qid: row["judge_label"] for qid, row in records.items()} == {
        "q0": True, "q1": False, "q2_abs": True, "q3_abs": False,
    }
    assert {qid: row["refusal_label"] for qid, row in records.items()} == {
        "q0": False, "q1": False, "q2_abs": True, "q3_abs": False,
    }
    assert FORBIDDEN[0] in records["q0"]["hypothesis"]
    assert b["judge_abstention_acc"] == b["refusal_abstention_rate"] == 0.5
    pairs = {row["condition"]: row for row in data["paired"]}
    for expected in summary["paired"]:
        assert {field: pairs[expected["condition"]][field] for field in expected} == expected
    d0_target = _entry(data, RUN_D0, "norm_scale")
    assert pairs[d0_target["id"]]["baseline"] == a["id"]
    assert pairs[b["id"]]["baseline"] == _entry(data, RUN_SCREEN, BASELINE)["id"]
    assert pairs[b["id"]]["judge_deltas"] == {"q0": 1, "q1": -1, "q2_abs": 0, "q3_abs": 0}
    assert pairs[b["id"]]["refusal_answerable_rate"] == -0.5
    live = _entry(data, RUN_FULL, TARGET)
    assert not live["complete"] and (live["done_count"], live["expected_count"]) == (1, 4)
    assert set(data["records_by_condition"][live["id"]]) == {"q0"}
    assert pairs[live["id"]]["pairs"] == 1 and pairs[live["id"]]["judge_pairs"] == 0
    assert pairs[live["id"]]["baseline"] == _entry(data, RUN_FULL, BASELINE)["id"]
    done = dashboard.load_dashboard_data(root, include_incomplete=False)
    assert all(row["complete"] for row in done["conditions"].values())
    assert done["conditions"].keys() == summary["conditions"].keys()
    assert dashboard._series_styles([*done["entries"], *done["hidden_style_entries"]]) == (
        dashboard._series_styles(data["entries"])
    )

    path = root / live["id"] / "records.jsonl"
    content = path.read_text(encoding="utf-8").rsplit("\n", maxsplit=1)[0] + "\n"
    path.write_text(content + _json_line(_record("q1", live["condition"])) + '{"broken"',
                    encoding="utf-8")
    updated = dashboard.load_dashboard_data(root)
    assert updated["conditions"][live["id"]]["done_count"] == 2
    assert set(updated["records_by_condition"][live["id"]]) == {"q0", "q1"}
    assert next(row["pairs"] for row in updated["paired"] if row["condition"] == live["id"]) == 2


def test_dashboard_loads_report_directly_and_as_directory(artifacts):
    root, summary_only, summary = artifacts
    for source in (root / "report" / "summary.json", summary_only, summary_only / "report" / "summary.json"):
        data = dashboard.load_dashboard_data(source)
        assert data["source"] == "summary" and not data["has_records"]
        assert not data["records_by_condition"]
        assert data["conditions"].keys() == summary["conditions"].keys()
        assert data["paired"] == summary["paired"] and data["bases"] == summary["bases"]
        for key, row in data["conditions"].items():
            assert not row["layers"]
            assert row["layer_slices"] == summary["conditions"][key]["layer_slices"]


@pytest.mark.parametrize("chart_type", ["bar", "line"])
def test_dashboard_chart_legends_group_interleaved_runs(artifacts, monkeypatch, chart_type):
    root, _, _ = artifacts
    data = dashboard.load_dashboard_data(root)
    d0 = [_entry(data, RUN_D0, condition) for condition in (BASELINE, "norm_scale")]
    screen = [
        _entry(data, RUN_SCREEN, condition)
        for condition in (BASELINE, f"{TARGET}_lv0.5", TARGET)
    ]
    full = [_entry(data, RUN_FULL, condition) for condition in (BASELINE, TARGET)]
    entries = [d0[0], screen[0], full[0], *screen[1:], d0[1], full[1]]
    styles = dashboard._series_styles(entries)
    charts = []
    monkeypatch.setattr(dashboard, "render_vega_chart", lambda rows, spec: charts.append(spec))

    if chart_type == "bar":
        dashboard._bars("Test", [(entry, {"metric": 1}) for entry in entries], styles, ["metric"])
    else:
        dashboard._layer_chart(entries, styles, (0, 9), "q_norm")

    spec, = charts
    plot, legend = spec["layer"]
    layer = next(layer for layer in plot["layer"] if layer["mark"]["type"] == chart_type)
    encoding = layer["encoding"]
    ordered_entries = [*d0, *screen, *full]
    expected = [
        f"{entry['run_tag']} · {entry['condition']['condition_name']}" for entry in ordered_entries
    ]
    assert {"d0-80-20 · baseline", "dall-80-20 · baseline"} <= set(expected)
    assert encoding["color"]["scale"] == {
        "domain": expected, "range": [styles[entry["id"]][0] for entry in ordered_entries],
    }
    if chart_type == "bar":
        assert encoding["xOffset"]["sort"] == expected
    else:
        assert encoding["strokeDash"]["scale"] == {
            "domain": expected, "range": [list(styles[entry["id"]][1]) for entry in ordered_entries],
        }

    legend_rows = legend["data"]["values"]
    for tier in range(len(LEGEND_TIERS)):
        cells = {row["序列"]: row["_legend_tiers"][tier] for row in legend_rows}
        assert sorted(cells, key=lambda label: (cells[label]["y0"], cells[label]["x0"])) == expected
        rows_by_tag = [
            {cells[label]["y0"] for label in expected if label.startswith(f"{tag} · ")}
            for tag in (RUN_D0, RUN_SCREEN, RUN_FULL)
        ]
        assert len(set.union(*rows_by_tag)) == sum(map(len, rows_by_tag))
        widths = [cell["x1"] - cell["x0"] for cell in cells.values()]
        assert widths == pytest.approx([widths[0]] * len(widths))


def _dashboard_app(input_root):
    return AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.exp4_causal_intervention.dashboard import main\n"
        f"main(['--input-root', {str(input_root)!r}])"
    ).run()


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _bordered_containers(app):
    return [
        element for element in app
        if element.type == "flex_container" and element.proto.flex_container.border is True
    ]


def _charts(app):
    for chart in app.get("vega_lite_chart"):
        spec = json.loads(chart.proto.spec)
        name = spec["data"]["name"]
        assert name == f"ds_{spec['usermeta']['data_hash']}"
        dataset = next(data for data in chart.proto.datasets if data.name == name)
        rows = open_stream(dataset.data.data).read_all().to_pylist()
        assert rows
        yield spec, rows


def _bars(charts):
    percent_bars = {
        "官方裁判准确率": ACCURACY_LABELS,
        "语义拒答率": REFUSAL_LABELS,
        "生成失败行为": FAILURE_LABELS,
    }
    for spec, rows in charts:
        plot, legend = spec["layer"]
        *references, bar, cap, zero_label = plot["layer"]
        assert bar["mark"] == {"type": "bar"}
        assert bar["transform"] == [{"filter": {"not": {"param": "legend_hidden", "empty": False}}}]
        main, pin = legend["layer"][-2:]
        assert [p["name"] for p in main["params"]] == ["legend_hover", "legend_hidden"]
        assert [p["name"] for p in pin["params"]] == ["legend_pin_hover", "legend_pinned"]
        assert {
            "type": "point", "shape": "square", "xOffset": 14, "filled": True,
            "size": 70, "tooltip": None,
        } in [layer["mark"] for layer in legend["layer"]]
        encoding = bar["encoding"]
        color = encoding["color"]
        field = color["field"]
        domain = color["scale"]["domain"]
        assert color["legend"] is None
        assert encoding["xOffset"] == grouped_bar_x_offset_encoding(
            {"field": field, "type": "nominal", "sort": domain}
        )
        assert spec["config"]["bar"] == {"discreteBandSize": {"band": 1}}
        assert domain == [row[field] for row in legend["data"]["values"]]
        assert len(domain) == len(set(domain))
        assert set(domain) == {row[field] for row in rows}
        assert all(layer["mark"]["type"] == "rule" for layer in references)
        x = encoding["x"]
        y = encoding["y"]
        title = spec["description"]
        assert y["title"] is None
        assert x["axis"]["title"] is None
        assert x["axis"]["bandPosition"] == -0.125
        assert x["axis"]["tickExtra"] is False
        assert x["axis"]["gridOpacity"] == {
            "condition": {"test": "datum.index === 0", "value": 0},
            "value": 1,
        }
        assert cap["mark"] == {"type": "bar", "yOffset": -3, "y2Offset": 0}
        assert cap["encoding"]["y2"] == {"datum": 0}
        assert zero_label["mark"]["type"] == "text" and zero_label["mark"]["text"] == "0"
        assert "legend_hover" in encoding["opacity"]["condition"]["test"]
        for layer in (cap, zero_label):
            assert layer["transform"] == [*bar["transform"], {"filter": 'datum["值"] === 0'}]
            for channel in ("color", "xOffset", "opacity", "tooltip"):
                assert layer["encoding"][channel] == encoding[channel]
        if labels := percent_bars.get(title.removeprefix("Δ ")):
            assert x["sort"] == list(labels)
            assert {row["指标"] for row in rows} == set(labels)
            assert y["axis"]["format"] == ".0%"
            if not title.startswith("Δ "):
                assert y["scale"]["domain"] == [0, 1]
        yield (title, [layer["encoding"]["y"]["datum"] for layer in references],
               dict(zip(domain, color["scale"]["range"], strict=True)))


def _lines(app):
    for spec, rows in _charts(app):
        layers = spec.get("layer", [])
        if not layers or "layer" not in layers[0]:
            continue
        plot, legend = layers
        line, point = plot["layer"][-2:]
        assert line["mark"]["type"] == "line"
        assert point["mark"]["type"] == "point"
        encoding = line["encoding"]
        color = encoding["color"]["scale"]
        dash = encoding["strokeDash"]["scale"]
        main, pin = legend["layer"][-2:]
        assert [p["name"] for p in main["params"]] == ["legend_hover", "legend_hidden"]
        assert [p["name"] for p in pin["params"]] == ["legend_pin_hover", "legend_pinned"]
        field = encoding["color"]["field"]
        points = [(row[field], row[encoding["x"]["field"]]) for row in rows]
        assert len(points) == len(set(points))
        assert color["domain"] == dash["domain"] == [row[field] for row in legend["data"]["values"]]
        assert len(color["domain"]) == len(set(color["domain"]))
        assert set(color["domain"]) == {name for name, _ in points}
        yield encoding, {label: (hex_color, tuple(pattern)) for label, hex_color, pattern in zip(
            color["domain"], color["range"], dash["range"], strict=True
        )}


def _rendered_text(app, charts=()):
    return "\n".join([
        *(str(element.value) for element in app
          if element.type in {
              "title", "header", "subheader", "markdown", "caption", "info", "code", "text", "metric",
          }),
        *(str((element.label, getattr(element, "options", ())))
          for element in app if hasattr(element, "label")),
        *(table.value.to_string(index=False) for table in app.dataframe),
        *(json.dumps(spec, ensure_ascii=False) + str(rows) for spec, rows in charts),
    ])


@pytest.mark.parametrize("raw", [True, False], ids=["records", "summary"])
def test_dashboard_renders_all_views(artifacts, raw):
    root, summary_only, _ = artifacts
    app = _dashboard_app(root if raw else summary_only)
    assert not app.exception
    views = app.sidebar.radio[0]
    assert views.label == "看板视图" and tuple(views.options) == tuple(dashboard.VIEWS)
    assert len(views.options) == 4
    assert any(widget.label == "显示进行中运行" for widget in app.sidebar.checkbox) == raw
    tags = _widget(app.sidebar.multiselect, "评估运行 run-tag")
    assert tags.value == [RUN_SCREEN]
    assert RUN_D0 in tags.options and (RUN_FULL in tags.options) == raw
    assert not any(widget.label == "图表布局" for widget in app.radio)
    default_styles = {name: style for title, _, styles in _bars(_charts(app))
                      if title == "生成失败行为" for name, style in styles.items()}
    assert default_styles.keys() == {BASELINE, TARGET, f"{TARGET}_lv0.5"}
    if raw:
        tags.set_value([RUN_SCREEN, RUN_FULL]).run()
    for index, view in enumerate(dashboard.VIEWS):
        _widget(app.sidebar.radio, "看板视图").set_value(view).run()
        assert not app.exception
        charts = list(_charts(app))
        rendered = _rendered_text(app, charts)
        assert all(word not in rendered for word in FORBIDDEN_RENDERED)
        if index == 0:
            bases, summary, comparison = _bordered_containers(app)
            assert [section.subheader[0].value for section in (bases, summary, comparison)] == [
                "静态基稳定性", "条件汇总", "核心指标对比",
            ]
            assert bases.dataframe and len(comparison.get("vega_lite_chart")) == 4
            assert "L7/L6 Q 模长比" in rendered and BASELINE in rendered and "41" in rendered
            assert set((
                *ACCURACY_LABELS, *REFUSAL_LABELS, *FAILURE_LABELS, "干扰会话", "EOS margin", "生成长度",
                "L7/L6 Q 模长比", "L1 Q 漂移余弦", "L4–L6 软区 L0 余弦", "L7 证据占比",
                "L8+ 证据占比", "L8+ Δeff",
            )).issubset(summary.dataframe[0].value.columns)
            bars = list(_bars(charts))
            assert [(title, refs) for title, refs, _ in bars] == [
                ("官方裁判准确率", []), ("语义拒答率", []), ("生成失败行为", []), (dashboard.Q_JUMP, [1]),
            ]
            overview_styles = next(styles for title, _, styles in bars if title == "生成失败行为")
            if raw:
                assert overview_styles.keys() == {
                    *(f"{RUN_SCREEN} · {name}" for name in default_styles),
                    f"{RUN_FULL} · {BASELINE}", f"{RUN_FULL} · {TARGET}",
                }
                assert all(overview_styles[f"{RUN_SCREEN} · {name}"] == color
                           for name, color in default_styles.items())
            else:
                assert overview_styles == default_styles
        elif index == 1:
            summary, settings, comparison = _bordered_containers(app)
            assert [section.subheader[0].value for section in (summary, settings, comparison)] == [
                "同题配对差汇总", "配对层指标设置", "配对差对比",
            ]
            assert summary.caption[0].value == (
                "各差值按同运行内的同题干预值减基线值计算。准确率差和拒答率差统计两侧均已评分的题目。"
            )
            assert summary.dataframe and len(comparison.get("vega_lite_chart")) == 4
            assert [widget.label for widget in settings.selectbox] == ["配对层切片", "配对层指标"]
            assert TARGET in rendered and BASELINE in rendered and "Δ 官方裁判准确率" in rendered
            bars = list(_bars(charts))
            assert [(title, refs) for title, refs, _ in bars] == [(title, [0]) for title in (
                "Δ 官方裁判准确率", "Δ 语义拒答率", "Δ 生成失败行为", "Δ 动力学指标",
            )]
            for title, _, styles in bars:
                if title in ("Δ 官方裁判准确率", "Δ 语义拒答率"):
                    assert styles == {TARGET: default_styles[TARGET]}
                else:
                    assert all(overview_styles[name] == color for name, color in styles.items())
        elif index == 2 and raw:
            controls, geometry, query, attention = _bordered_containers(app)
            assert [section.subheader[0].value for section in (controls, geometry, query, attention)] == [
                "动力学范围", "软区表征与 V 偏置", "Q 模长与漂移", "注意力分配与证据区分",
            ]
            assert controls.multiselect[0].label == "动力学运行" and controls.slider[0].label == "层号范围"
            for section in (geometry, query, attention):
                assert [len(column.get("vega_lite_chart")) for column in section.columns] == [1, 1]
            assert query.selectbox[0].label == "Q 方向指标" and len(query.get("vega_lite_chart")) == 3
            assert not any(column.selectbox for column in query.columns)
            lines = list(_lines(app))
            assert len(lines) >= 6
            assert "相对 D=0 的 Q 模长比" in {encoding["y"]["title"] for encoding, _ in lines}
            all_styles = {}
            for _, styles in lines:
                assert all(all_styles[label] == style for label, style in styles.items()
                           if label in all_styles)
                assert len(set(styles.values())) == len(styles)
                all_styles.update(styles)
            assert any(RUN_FULL in label and BASELINE in label for label in all_styles)
            assert any(RUN_SCREEN in label and BASELINE in label for label in all_styles)
            assert all(all_styles[name][0] == color for name, color in overview_styles.items())
        elif index == 2:
            assert app.info or app.dataframe or charts
        elif not raw:
            assert any("需要原始逐题记录" in item.value for item in app.info)
        if index in (0, 1):
            assert not any(column.get("vega_lite_chart") for column in app.columns)

    if raw:
        (root / SETTINGS_PATH / RUN_FULL / TARGET / "records.jsonl").write_text(
            '{"invalid"\n', encoding="utf-8",
        )
        _widget(app.sidebar.checkbox, "显示进行中运行").uncheck()
        _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[0]).run()
        _widget(app.sidebar.button, "刷新最新磁盘数据").click().run()
        assert not app.exception
        assert RUN_FULL not in _widget(app.sidebar.multiselect, "评估运行 run-tag").options
    _widget(app.sidebar.multiselect, "模型与压缩设置").set_value([]).run()
    assert not app.exception and app.info and not app.get("vega_lite_chart")


@pytest.mark.parametrize(("view_index", "title", "condition"), [
    (0, "生成失败行为", BASELINE), (1, "Δ 生成失败行为", TARGET),
])
def test_dashboard_defaults_to_separate_models_and_can_merge(artifacts, view_index, title, condition):
    root, _, _ = artifacts
    settings = {**SETTINGS, "checkpoint": "checkpoint-" * 4, "pool": "checkpoint-" * 4, "model": "other-model"}
    second_path = SETTINGS_PATH.parent.parent / settings["checkpoint"] / SETTINGS_PATH.name
    specs = [replace(PRESETS[name], distractors="all") for name in (BASELINE, TARGET)]
    _write_run(root / second_path / RUN_SCREEN, specs, judgments=JUDGMENTS, settings=settings)

    app = _dashboard_app(root)
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[view_index]).run()
    assert not app.exception
    layout = _widget(app.radio, "图表布局")
    assert layout.options == ["按模型分图", "合并同图"] and layout.value == "按模型分图"
    charts = list(_charts(app))
    assert all(word not in _rendered_text(app, charts) for word in FORBIDDEN_RENDERED)
    assert len(charts) == 8
    sections = _bordered_containers(app)
    assert len(sections) == 4
    assert {section.subheader[0].value for section in sections[2:]} == {
        f"ICAE · {model} (cr4)" for model in (SETTINGS["checkpoint"], settings["model"])
    }
    assert [len(section.get("vega_lite_chart")) for section in sections] == [0, 0, 4, 4]
    assert not any(column.get("vega_lite_chart") for column in app.columns)
    separate = [styles for name, _, styles in _bars(charts) if name == title]
    assert len(separate) == 2 and all(condition in styles for styles in separate)

    layout.set_value("合并同图").run()
    assert not app.exception
    charts = list(_charts(app))
    assert all(word not in _rendered_text(app, charts) for word in FORBIDDEN_RENDERED)
    assert len(charts) == 4
    merged, = [styles for name, _, styles in _bars(charts) if name == title]
    assert len(merged) == sum(map(len, separate))
    for model in (SETTINGS["checkpoint"], settings["model"]):
        prefix = f"ICAE · {model} (cr4) · "
        styles = {name.removeprefix(prefix): color for name, color in merged.items()
                  if name.startswith(prefix)}
        assert styles in separate


def test_dashboard_paired_judgments_and_question_comparison(artifacts):
    root, _, _ = artifacts
    app = _dashboard_app(root)
    _widget(app.sidebar.multiselect, "评估运行 run-tag").set_value([RUN_D0, RUN_SCREEN])
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[3]).run()
    assert all(widget.label != "干扰会话" for widget in app.sidebar.multiselect)
    run = _widget(app.selectbox, "诊断运行")
    run.select(str(SETTINGS_PATH / RUN_SCREEN)).run()
    target = _widget(app.selectbox, "目标干预条件")
    target.select(str(SETTINGS_PATH / RUN_SCREEN / TARGET)).run()
    assert not app.exception
    counts = {metric.label: str(metric.value) for metric in app.metric}
    assert {name: counts[name] for name in ("翻对", "翻错", "均对", "均错")} == dict.fromkeys(
        ("翻对", "翻错", "均对", "均错"), "1"
    )
    flip = _widget([*app.radio, *app.selectbox], "裁判翻转")
    flip.set_value("翻对").run()
    question = _widget(app.selectbox, "题目 question_id")
    assert question.options == ["q0"]
    comparison = _widget(app.multiselect, "对照条件")
    comparison.set_value([str(SETTINGS_PATH / RUN_SCREEN / name) for name in (BASELINE, TARGET)])
    _widget(app.selectbox, "诊断层号").select(5).run()
    assert not app.exception
    filters, metrics, generation, *cards = _bordered_containers(app)
    assert [item.value for item in app.subheader] == ["诊断筛选与裁判翻转", "逐题指标", "单题生成对照"]
    assert [section.subheader[0].value for section in (filters, metrics, generation)] == [
        item.value for item in app.subheader
    ]
    assert {widget.label for widget in filters.selectbox} == {"诊断运行", "队列", "目标干预条件", "裁判翻转"}
    assert filters.caption[0].value == f"同运行基线 · {BASELINE}" and len(filters.metric) == 4
    assert metrics.selectbox[0].label == "诊断层号"
    assert generation.selectbox[0].label == "题目 question_id" and generation.multiselect[0].label == "对照条件"
    assert len(generation.columns) == len(cards) == 2
    for column, card, condition in zip(generation.columns, cards, (BASELINE, TARGET), strict=True):
        assert _bordered_containers(column) == [card]
        assert card.markdown[0].value == f"**{condition}**" and card.dataframe
    table = metrics.dataframe[0].value.set_index("条件")
    assert table.loc[BASELINE, "Q 模长"] == 7 and table.loc[TARGET, "Q 模长"] == 8
    assert table["裁判判定"].to_dict() == {BASELINE: "错", TARGET: "对", f"{TARGET}_lv0.5": "待判定"}
    assert table["语义拒答"].to_dict() == {BASELINE: "是", TARGET: "否", f"{TARGET}_lv0.5": "待判定"}
    text = _rendered_text(app)
    assert f"{BASELINE} 答案 q0 slot" in text and f"{TARGET} 答案 q0 slot" in text
    assert "参考 q0 token" in text
    assert {"裁判判定 · 错", "裁判判定 · 对", "语义拒答 · 是", "语义拒答 · 否"} <= {
        item.value for item in app.caption
    }
    assert all(word not in text for word in FORBIDDEN_RENDERED)

    _widget([*app.radio, *app.selectbox], "裁判翻转").set_value("全部")
    queue = _widget(app.selectbox, "队列")
    assert queue.options == ["全部", "可答题", "应拒答题"]
    queue.set_value("可答题").run()
    assert _widget(app.selectbox, "题目 question_id").options == ["q0", "q1"]
    _widget(app.selectbox, "队列").set_value("应拒答题").run()
    assert not app.exception
    assert _widget(app.selectbox, "题目 question_id").options == ["q2_abs", "q3_abs"]

    run = _widget(app.selectbox, "诊断运行")
    run.select(str(SETTINGS_PATH / RUN_D0)).run()
    _widget([*app.radio, *app.selectbox], "队列").set_value("全部").run()
    assert not app.exception
    assert _widget(app.selectbox, "题目 question_id").options == list(QUESTIONS)
    assert "语义拒答 · 待判定" in {item.value for item in app.caption}


def test_dashboard_layer_controls_handle_d0_missing_metrics(artifacts):
    root, _, _ = artifacts
    app = _dashboard_app(root)
    _widget(app.sidebar.multiselect, "评估运行 run-tag").set_value([RUN_D0, RUN_SCREEN])
    _widget(app.sidebar.radio, "看板视图").set_value(dashboard.VIEWS[2]).run()
    initial_styles = {label: style for _, styles in _lines(app) for label, style in styles.items()}
    assert _widget(app.slider, "层号范围").value == (0, 9)
    _widget(app.multiselect, "动力学运行").set_value([str(SETTINGS_PATH / RUN_D0)]).run()
    _widget(app.slider, "层号范围").set_value((2, 5))
    _widget(app.checkbox, "Q 模长使用对数纵轴").check()
    _widget(app.selectbox, "软区几何指标").select("di_cos_to_l0")
    _widget(app.selectbox, "V 偏置区域").select("r_bias_distractor").run()
    assert not app.exception and app.info
    for encoding, styles in _lines(app):
        assert encoding["x"]["scale"]["domain"] == [2, 5]
        assert all(label in (BASELINE, "norm_scale") for label in styles)
        assert all(initial_styles[f"{RUN_D0} · {label}"] == style for label, style in styles.items())
    y_scales = {encoding["y"]["title"]: encoding["y"]["scale"] for encoding, _ in _lines(app)}
    assert y_scales["Q 模长"] == {"type": "log"}
    assert "干扰区 L0 余弦" not in y_scales and "干扰区 V 偏置比" not in y_scales


def test_dashboard_script_and_sources():
    folder = Path(dashboard.__file__).parent
    script = folder / "scripts" / "dashboard.sh"
    assert script.is_file() and os.access(script, os.X_OK)
    paths = (*folder.rglob("*.py"), *folder.rglob("*.md"), script, Path(__file__))
    for path in paths:
        content = path.read_text(encoding="utf-8")
        assert all(word not in content for word in FORBIDDEN), path.name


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
