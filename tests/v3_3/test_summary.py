from copy import deepcopy
from datetime import datetime
import json
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval.judge import JUDGE_MODEL
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism import summarize_results
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.summarize_results import summarize


def record(qid, h=None, empty=False):
    row = {
        "question_id": qid, "hypothesis": "" if empty else "May", "reader_tokens": 9,
        "regions": {"evidence_soft": [[1, 3]], "distractor_soft": [[3, 6]]},
        "reader_window": 10, "budget_exceeds_window": True, "generated_tokens": 1 if empty else 4,
        "stop_reason": "eos", "first_eos": empty, "budget_repetition": False,
        "delta_eos": 2 if empty else -2, "token_f1": int(not empty),
        "template_refusal": False, "layers": [],
    }
    if h is not None:
        row["hidden_state"] = h
    return row


def publish(path, condition, rows, judgments=None):
    path.mkdir(parents=True)
    predictions = [{"question_id": r["question_id"], "hypothesis": r["hypothesis"]} for r in rows]
    write_json(path / "condition.json", condition)
    write_jsonl(path / "predictions.jsonl", predictions)
    write_jsonl(path / "records.jsonl", rows)
    if judgments:
        write_jsonl(path / "details.jsonl", [
            {**p, "autoeval_label": {"model": JUDGE_MODEL, "label": judgments[p["question_id"]]}}
            for p in reversed(predictions) if p["question_id"] in judgments
        ])


BASE = {
    "step": 2, "benchmark": "longmemeval", "method": "sdcc", "compression": "ratio0.125",
    "checkpoint": "ctxcomp-semi-dynamic", "model": "Qwen3-4B",
    "distractors": 32, "source": "oracle", "position": "chronological", "gamma": 0.0, "demean": False,
    "variant": "full", "start_layer": 1,
}


def test_paired_summary_attentions_hidden_cosines_and_partial_judges(tmp_path):
    rows = [record("b", [0, 4]), record("a", [1, 0], True), record("c", [3, 0]),
            record("u_abs", [1, 1])]
    for r in rows:
        r["layers"] = [
            {"layer": i, "r_bias": 0.6 / (i + 1), "pre_o_norm": 3, "post_o_norm": 2,
             "sink_or_system": 0.1, "evidence_soft": 0.5, "distractor_soft": 0.3,
             "question_suffix": 0.1} for i in range(2)
        ]
    publish(tmp_path / "scan/full", BASE, rows, {"a": False, "c": True})
    control = list(reversed(deepcopy(rows)))
    for r in control:
        r["delta_eos"] -= 2
    publish(tmp_path / "scan/text", {**BASE, "variant": "text"}, control,
            {"a": True, "b": False, "u_abs": True})
    # D=0 的第二个 run 使用不同 plan，不能配成同条件的长度效应。
    publish(tmp_path / "other/zero", {**BASE, "distractors": 0}, rows)
    incomplete = tmp_path / "scan/pending"
    incomplete.mkdir()
    write_json(incomplete / "condition.json", {**BASE, "distractors": 2})
    result = summarize(tmp_path)
    assert result == json.loads((tmp_path / "report/summary.json").read_text())
    report = (tmp_path / "report/report.md").read_text()
    assert result == summarize(tmp_path)
    assert report == (tmp_path / "report/report.md").read_text()
    assert result["incomplete_conditions"] == ["scan/pending"]
    full = result["runs"]["scan/full"]["cohorts"]
    a = full["answerable"]
    assert a["samples"] == a["hidden_pairs"] == a["budget_exceeds_window"] == 3
    assert a["actual_exceeds_window"] == 2
    assert a["mean_hidden_pair_cosine"] == pytest.approx(1 / 3)
    assert a["first_eos_rate"] == pytest.approx(1 / 3)
    assert a["judge_accuracy"] == 0.5 and a["judged_samples"] == 2
    assert a["deep_r_bias"] == pytest.approx(0.3)
    assert [x["r_bias"] for x in a["layers"]] == pytest.approx([0.6, 0.3])
    assert full["guard"]["judge_accuracy"] is None
    assert full["guard"]["mean_hidden_pair_cosine"] is None
    pairs = result["paired"]
    assert [p["contrast"] for p in pairs] == ["text", "text"]
    assert pairs[0]["cohort"] == "answerable"
    assert pairs[0]["pairs"] == 3 and pairs[0]["judged_pairs"] == 1
    assert pairs[0]["delta"]["judge_accuracy"] == 1 and pairs[0]["delta"]["soft_tokens"] == -3
    assert pairs[0]["delta"]["delta_eos"] == -2


def test_slice_length_and_official_locomo_calibration(tmp_path):
    condition = {**BASE, "step": 1}
    rows = [record("a")]
    publish(tmp_path / "step1/oracle_d0_full_g0", {**condition, "distractors": 0}, rows)
    publish(tmp_path / "step1/oracle_d32_full_g0", condition, rows)
    fidelity = {"mean_slot_cosine": 0.42, "l2_norm_ratio": 1.21, "pooled_cosine": 0.75,
                "aligned_slots": 24, "full_l2_norm_ratio": 1.26}
    publish(tmp_path / "step1/oracle_d32_slice_g0", {**condition, "variant": "slice"},
            [{**rows[0], "slice_fidelity": fidelity}])
    loco = {**BASE, "benchmark": "locomo", "source": "locomo", "step": 3, "distractors": "all"}
    rows = [{**record(str(i)), "metadata": {"category": i}, "score": i * 0.1} for i in range(1, 5)]
    publish(tmp_path / "step3/locomo_dall_full_g0", loco, rows)
    publish(tmp_path / "step3/locomo_dall_full_g1", {**loco, "gamma": 1.0},
            [{**r, "score": 1.0} for r in rows])
    result = summarize(tmp_path)
    sliced = result["runs"]["step1/oracle_d32_slice_g0"]["cohorts"]["answerable"]
    assert sliced["slice_fidelity"] == fidelity
    f1 = result["runs"]["step3/locomo_dall_full_g0"]["cohorts"]["locomo"]["official_locomo"]
    assert f1["score"] == 0.25 and f1["samples"] == 4
    assert [r["category"] for r in f1["groups"]] == [1, 2, 3, 4]
    assert {p["contrast"] for p in result["paired"]} == {"length", "slice", "calibration"}
    gamma = next(p for p in result["paired"] if p["contrast"] == "calibration")
    assert gamma["delta"]["locomo_f1"] == pytest.approx(0.75)
    assert "证据切片" in (tmp_path / "report/report.md").read_text()


def test_report_compares_checkpoints_and_pairs_each_length_scan(tmp_path):
    scans = {"qwen-icae": ("Qwen3-4B", 4), "mistral-icae": ("Mistral-7B", 1)}
    for checkpoint, (model, delta) in scans.items():
        directory = tmp_path / "step1/longmemeval/independent/icae" / checkpoint / "cr4_chronological_s"
        condition = {**BASE, "step": 1, "method": "icae", "checkpoint": checkpoint,
                     "pool": checkpoint, "pool_kind": "independent",
                     "model": model, "compression": "cr4", "source": "s"}
        row = record("same")
        publish(directory / "s_d0_full_g0", {**condition, "distractors": 0}, [row])
        target = {**row, "delta_eos": row["delta_eos"] + delta}
        publish(directory / "s_d32_full_g0", condition, [target])

    summary = summarize(tmp_path)
    report = (tmp_path / "report/report.md").read_text()
    assert [r["condition"]["checkpoint"] for r in summary["runs"].values()] == [
        "mistral-icae", "mistral-icae", "qwen-icae", "qwen-icae",
    ]
    assert len(summary["paired"]) == len(scans)
    for pair in summary["paired"]:
        target, baseline = (summary["runs"][pair[k]]["condition"] for k in ("target", "baseline"))
        checkpoint = target["checkpoint"]
        assert baseline["checkpoint"] == checkpoint
        model, delta = scans[checkpoint]
        assert pair["delta"]["delta_eos"] == delta
        assert f"icae · {checkpoint} (cr4) · s/chronological · D=32 full | {model} |" in report


def test_summary_rejects_judgment_for_another_answer(tmp_path):
    run = tmp_path / "condition"
    publish(run, BASE, [record("a")])
    write_jsonl(run / "details.jsonl", [
        {"question_id": "a", "hypothesis": "old", "autoeval_label": {"model": JUDGE_MODEL,
                                                                     "label": True}}
    ])
    with pytest.raises(ValueError, match="mismatched judgment"):
        summarize(tmp_path)


def test_report_creation_and_revision_dates(tmp_path):
    publish(tmp_path / "first", BASE, [record("q")])
    zone = ZoneInfo("Asia/Shanghai")
    with patch.object(summarize_results, "datetime", wraps=datetime) as fixed_datetime:
        fixed_datetime.now.side_effect = [
            datetime(2026, 1, day, 23, 30, 17, tzinfo=zone) for day in (1, 2, 3)
        ]
        summarize(tmp_path)
        path = tmp_path / "report/report.md"
        initial = path.read_text()
        title, created, revised, _ = initial.split("\n\n", 3)
        assert title == "# 20260101_超长软压缩崩溃机理验证"
        assert created == "创建时间：20260101 23:30:17 Asia/Shanghai"
        assert revised == "最后修订时间：20260101 23:30:17 Asia/Shanghai"
        summarize(tmp_path)
        assert path.read_text() == initial
        publish(tmp_path / "second", {**BASE, "distractors": 0}, [record("q")])
        summarize(tmp_path)
        assert path.read_text().split("\n\n", 3)[:3] == [
            title, created, "最后修订时间：20260103 23:30:17 Asia/Shanghai",
        ]
        assert all(call.args == (zone,) for call in fixed_datetime.now.call_args_list)
