"""验证路线一看板的数据加载、实时未完成条件兼容与配色一致性。"""

import json

from streamlit.testing.v1 import AppTest

from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism import dashboard
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import (
    SDCC_CHECKPOINT,
    _palette_order,
    distractor_label,
    load_dashboard_data,
    parse_args,
    series_color,
    series_label,
    stamp_vega_spec,
)
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.summarize_results import summarize


MISTRAL = "mistral_7b_ft_icae"
QWEN = "qwen3-4b-instruct-2507_finetune-e2_mem128-cr4"
BASE_CONDITION = {
    "benchmark": "longmemeval",
    "method": "icae",
    "checkpoint": MISTRAL,
    "model": "Mistral-7B-Instruct-v0.2",
    "compression": "cr4",
    "step": 1,
    "distractors": "all",
    "source": "s",
    "position": "chronological",
    "variant": "full",
    "gamma": 0.0,
    "demean": False,
    "start_layer": 8,
}


def _make_condition(root, c, rows, complete=True, judged=False):
    root = root / f"step{c['step']}" / c["benchmark"]
    if c["benchmark"] == "longmemeval":
        c = {**c, "pool": c["checkpoint"], "pool_kind": "independent"}
        root /= "independent"
    directory = (
        root / c["method"] / c["checkpoint"]
        / "run" / f"{c['source']}_d{c['distractors']}_{c['variant']}_g{c['gamma']:g}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory.parent / "plan.json").write_text(
        json.dumps({"question_ids": ["q1", "q2"]}), encoding="utf-8"
    )
    (directory / "condition.json").write_text(json.dumps(c), encoding="utf-8")
    content = "\n".join(json.dumps(r) for r in rows) + "\n"
    if not complete:
        content += '{"question_id": "partial_truncated_line"'
    (directory / "records.jsonl").write_text(content, encoding="utf-8")
    if complete:
        preds = [{"question_id": r["question_id"], "hypothesis": r["hypothesis"]} for r in rows]
        (directory / "predictions.jsonl").write_text(
            "\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8"
        )
    if judged:
        details = [
            {
                "question_id": r["question_id"],
                "hypothesis": r["hypothesis"],
                "autoeval_label": {"model": "gpt-6-luna", "label": True},
            }
            for r in rows
        ]
        (directory / "details.jsonl").write_text(
            "\n".join(json.dumps(d) for d in details) + "\n", encoding="utf-8"
        )


def _sample_record(qid="q1"):
    return {
        "question_id": qid,
        "hypothesis": "Paris",
        "reference": "Paris",
        "metadata": {"question_type": "single-session-user", "question": "Where?"},
        "generated_tokens": 2,
        "stop_reason": "eos",
        "first_eos": False,
        "budget_repetition": False,
        "delta_eos": -10.0,
        "token_f1": 1.0,
        "template_refusal": False,
        "reader_tokens": 20,
        "reader_window": 4096,
        "budget_exceeds_window": False,
        "context": {"memory_tokens": 8},
        "regions": {
            "sink_or_system": [[0, 2]],
            "evidence_soft": [[2, 6]],
            "distractor_soft": [[6, 10]],
            "question_suffix": [[10, 14]],
        },
        "layers": [
            {
                "layer": 8,
                "sink_or_system": 0.3,
                "evidence_soft": 0.2,
                "distractor_soft": 0.1,
                "question_suffix": 0.4,
                "pre_o_norm": 2.0,
                "post_o_norm": 5.0,
                "r_bias": 0.25,
            }
        ],
    }


def test_loads_completed_and_live_in_progress_conditions(tmp_path):
    base_cond = {
        **BASE_CONDITION,
        "method": "sdcc",
        "checkpoint": SDCC_CHECKPOINT,
        "model": "Qwen3-4B-Instruct-2507",
        "compression": "ratio0.125",
        "distractors": 8,
    }
    _make_condition(
        tmp_path,
        base_cond,
        [_sample_record("q1")],
        complete=True,
        judged=True,
    )
    _make_condition(
        tmp_path,
        {**base_cond, "variant": "slice"},
        [_sample_record("q1")],
        complete=False,
    )

    only_done = load_dashboard_data(tmp_path, include_incomplete=False)
    assert len(only_done) == 1 and only_done[0]["complete"]
    assert only_done[0]["cohorts"]["answerable"]["judge_accuracy"] == 1.0

    with_live = load_dashboard_data(tmp_path, include_incomplete=True)
    assert len(with_live) == 2
    live = next(e for e in with_live if not e["complete"])
    assert live["done_count"] == 1 and live["expected_count"] == 2
    for e in with_live:
        e["_series"] = series_label(e["condition"])
    domain, colors = _palette_order(with_live)
    label = f"SDCC · {SDCC_CHECKPOINT} (ratio0.125)"
    assert domain == [label, f"{label} · 证据切片剥离"]
    assert len(set(colors)) == 2
    _make_condition(tmp_path, {**base_cond, "checkpoint": "another-sdcc"}, [_sample_record()])
    reloaded = load_dashboard_data(tmp_path, include_incomplete=True)
    assert {e["condition"]["checkpoint"] for e in reloaded} == {SDCC_CHECKPOINT, "another-sdcc"}


def test_distractor_label_and_color_family_separation():
    assert distractor_label({"source": "oracle", "distractors": 0}) == "Oracle 0"
    assert distractor_label({"source": "s", "distractors": "all"}) == "D=all"
    colors = {
        series_color("icae", MISTRAL, "cr4"),
        series_color("icae", QWEN, "cr4"),
        series_color("sdcc", SDCC_CHECKPOINT, "dynamic"),
        series_color("sdcc", SDCC_CHECKPOINT, "dynamic", "text"),
        series_color("sdcc", SDCC_CHECKPOINT, "ratio0.125"),
        series_color("icae", "step-1000", "cr4"),
        series_color("icae", "step-2000", "cr4"),
    }
    assert len(colors) == 7
    assert str(parse_args([]).input_root) == "artifacts/v3-3/exploration/exp1_collapse_mechanism"


def test_summary_only_loads_from_dir_and_file_and_renders(tmp_path):
    _make_condition(tmp_path, BASE_CONDITION, [_sample_record()])
    archive = tmp_path / "archive"
    summary = summarize(tmp_path, archive / "report")
    path = archive / "report/summary.json"
    from_file = load_dashboard_data(path)
    assert load_dashboard_data(archive) == from_file
    entry, = from_file
    assert entry["cohorts"] == summary["runs"][entry["id"]]["cohorts"]
    assert entry["complete"] and entry["done_count"] == entry["expected_count"] == 1
    assert entry["records"] == {}

    app = AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import main\n"
        f"main(['--input-root', {str(path)!r}])"
    ).run()
    assert not app.exception
    assert app.dataframe[0].value["数据来源"].tolist() == ["s"]
    assert app.dataframe[0].value["干扰会话数 D"].tolist() == ["D=all"]
    app.sidebar.radio[0].set_value("逐题生成对照").run()
    assert not app.exception
    assert app.info[0].value == "暂无可浏览的逐题记录。"


def test_stamp_vega_spec_separates_same_shape_models():
    spec = {"mark": "bar"}
    icae_rows = [{"条件": "D=all · 软前缀", "区域": "无关干扰区", "注意力占比": 0.851}]
    sdcc_rows = [{"条件": "D=all · 软前缀", "区域": "无关干扰区", "注意力占比": 0.132}]
    s_icae = stamp_vega_spec(icae_rows, spec)
    s_sdcc = stamp_vega_spec(sdcc_rows, spec)
    assert s_icae["data"]["name"] != s_sdcc["data"]["name"]
    assert s_icae["usermeta"]["data_hash"] != s_sdcc["usermeta"]["data_hash"]


def test_same_method_checkpoints_in_charts_and_selectors(tmp_path, monkeypatch):
    models = {MISTRAL: BASE_CONDITION["model"], QWEN: "Qwen3-4B-Instruct-2507"}
    labels = [f"ICAE · {checkpoint} ({model})" for checkpoint, model in models.items()]
    for step in (1, 2, 3):
        for checkpoint, model in models.items():
            condition = {**BASE_CONDITION, "step": step, "checkpoint": checkpoint, "model": model}
            record = {
                **_sample_record(), "hypothesis": checkpoint, "token_f1": int(checkpoint == QWEN)
            }
            record["layers"][0]["r_bias"] = 0.25 if checkpoint == MISTRAL else 0.75
            _make_condition(tmp_path, condition, [record])
            if step == 3:
                loco = {**condition, "benchmark": "locomo", "source": "locomo"}
                row = {**record, "metadata": {"category": 1}, "score": record["token_f1"]}
                _make_condition(tmp_path, loco, [row])

    charts = []
    monkeypatch.setattr(dashboard, "_render_vega", lambda data, spec: charts.append((data, spec)))
    app = AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.dashboard import main\n"
        f"main(['--input-root', {str(tmp_path)!r}])"
    ).run()
    assert not app.exception
    line_data, line_spec = charts[0]
    lines = {row["序列"]: row["得分"] for row in line_data}
    assert lines == {f"ICAE · {MISTRAL} (cr4)": 0, f"ICAE · {QWEN} (cr4)": 1}
    plot_group, legend_group = line_spec["layer"]
    assert {row["序列"] for row in legend_group["data"]["values"]} == set(lines)
    main, pin = legend_group["layer"][-2:]
    assert [p["name"] for p in main["params"]] == ["legend_hover", "legend_hidden"]
    assert [p["name"] for p in pin["params"]] == ["legend_pin_hover", "legend_pinned"]
    assert plot_group["layer"][-2]["mark"]["type"] == "line"
    assert plot_group["layer"][-1]["mark"]["type"] == "point"
    assert app.dataframe[0].value.set_index("Checkpoint")["基座模型"].to_dict() == models

    views = app.sidebar.radio[0].options
    app.sidebar.radio[0].set_value(views[1]).run()
    assert not app.exception
    probe = app.main.radio[0]
    assert probe.options == labels
    for checkpoint, r_bias in ((MISTRAL, 0.25), (QWEN, 0.75)):
        app.main.radio[0].set_value(("icae", checkpoint)).run()
        assert not app.exception
        assert app.dataframe[0].value["中深层 R_bias"].tolist() == [r_bias]

    charts.clear()
    app.sidebar.radio[0].set_value(views[2]).run()
    assert not app.exception
    line_data, _ = charts[0]
    assert {row["序列"] for row in line_data} == {f"{label} · 仅打分校准" for label in lines}
    bar_data, _ = charts[-1]
    bars = {row["序列"]: row["Token F1"] for row in bar_data if row["指标"] == "总体 F1"}
    assert bars == {f"{label} · 仅打分校准 · γ=0": value for label, value in lines.items()}

    app.sidebar.radio[0].set_value(views[3]).run()
    app.selectbox[0].set_value(3).run()
    assert app.selectbox[1].options == labels
    for checkpoint in models:
        app.selectbox[1].set_value(("icae", checkpoint)).run()
        assert not app.exception
        assert [card.value for card in app.code] == [checkpoint]
