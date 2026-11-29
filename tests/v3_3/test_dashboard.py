"""验证路线一看板的数据加载、实时未完成条件兼容与配色一致性。"""

import json

from latent_working_memory.v3_3.exploration.dashboard import (
    _palette_order,
    k_label,
    load_dashboard_data,
    parse_args,
    series_color,
    series_label,
    stamp_vega_spec,
)


def _make_condition(root, rel_dir, condition, rows, complete=True, judged=False):
    directory = root / rel_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory.parent / "plan.json").write_text(
        json.dumps({"question_ids": ["q1", "q2"]}), encoding="utf-8"
    )
    (directory / "condition.json").write_text(json.dumps(condition), encoding="utf-8")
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
        "benchmark": "longmemeval",
        "method": "sdcc",
        "compression": "ratio0.125",
        "step": 1,
        "k": 8,
        "clock": "s",
        "position": "chronological",
        "variant": "full",
        "gamma": 0.0,
        "demean": False,
        "start_layer": 8,
    }
    _make_condition(
        tmp_path,
        "step1/sdcc/run/s_k8_full_g0",
        base_cond,
        [_sample_record("q1")],
        complete=True,
        judged=True,
    )
    _make_condition(
        tmp_path,
        "step1/sdcc/run/s_k8_slice_g0",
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
    assert domain == ["SDCC (ratio0.125)", "SDCC (ratio0.125) · 证据切片剥离"]
    assert len(set(colors)) == 2


def test_k_label_and_color_family_separation():
    assert k_label({"clock": "oracle", "k": 0}) == "Oracle 0"
    assert k_label({"clock": "s", "k": "all"}) == "all"
    c_icae = series_color("icae", "cr4", "full")
    c_sdcc = series_color("sdcc", "dynamic", "full")
    c_sdcc_text = series_color("sdcc", "dynamic", "text")
    assert len({c_icae, c_sdcc, c_sdcc_text}) == 3
    assert str(parse_args([]).input_root) == "artifacts/v3-3/exploration"


def test_stamp_vega_spec_separates_same_shape_models():
    spec = {"mark": "bar"}
    icae_rows = [{"条件": "k=all · 软前缀", "区域": "无关干扰区", "注意力占比": 0.851}]
    sdcc_rows = [{"条件": "k=all · 软前缀", "区域": "无关干扰区", "注意力占比": 0.132}]
    s_icae = stamp_vega_spec(icae_rows, spec)
    s_sdcc = stamp_vega_spec(sdcc_rows, spec)
    assert s_icae["data"]["name"] != s_sdcc["data"]["name"]
    assert s_icae["usermeta"]["data_hash"] != s_sdcc["usermeta"]["data_hash"]
