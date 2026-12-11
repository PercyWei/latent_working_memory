"""汇总 Stage 1 的 LongMemEval 生成、裁判结果和逐层诊断。"""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import fmean
from time import perf_counter
from zoneinfo import ZoneInfo

from benchmarks.io import run_lock, write_json

from ..exp4_causal_intervention import EXPERIMENT_ARTIFACT_ROOT as EXP4_ROOT
from ..exp4_causal_intervention.summarize import (
    _aggregate,
    _fmt,
    _judgments,
    _observation,
    _read_json,
    _rows_by_id,
    _table,
)
from . import EXPERIMENT_ARTIFACT_ROOT


DEFAULT_EXP4_SUMMARY = EXP4_ROOT / "report" / "summary.json"
ANCHOR_NAMES = {"baseline", "kv_l0_6_lv0.5"}


def _summarize_condition(directory, condition):
    ids = set(condition["question_ids"])
    records = _rows_by_id(directory / "records.jsonl", ids)
    predictions = _rows_by_id(directory / "predictions.jsonl", ids)
    if (
        records.keys() != ids
        or predictions.keys() != ids
        or any(predictions[qid]["hypothesis"] != records[qid]["hypothesis"] for qid in ids)
    ):
        raise ValueError(f"{directory}: records and predictions differ from the evaluation plan")
    judgments, _ = _judgments(directory, ids)
    return {
        "condition": condition,
        "samples": len(records),
        **_aggregate([_observation(row) for row in records.values()]),
        "stop_reasons": dict(Counter(row["stop_reason"] for row in records.values())),
        "token_f1": fmean(row["token_f1"] for row in records.values()),
        **judgments,
    }


def _exp4_anchors(path):
    anchors = {}
    for name, row in _read_json(path)["conditions"].items():
        condition = row["condition"]
        if (condition["method"], condition["model"]) != ("icae", "Qwen3-4B-Instruct-2507"):
            continue
        if condition["condition_name"] not in ANCHOR_NAMES:
            continue
        key = (condition["source"], condition["distractors"], condition["condition_name"])
        if key not in anchors or anchors[key][1]["samples"] < row["samples"]:
            anchors[key] = (name, row)
    return dict(anchors.values())


def _report_row(name, row, extra_layer_metrics=()):
    condition = row["condition"]
    l0 = row["layer_slices"]["L0"] or {}
    l8 = row["layer_slices"]["L8+"] or {}
    metrics = (
        row["judge_overall_acc"],
        row["judge_answerable_acc"],
        row["judge_abstention_acc"],
        row["refusal_answerable_rate"],
        row["refusal_abstention_rate"],
        row["generation"]["first_eos"],
        row["generation"]["budget_repetition"],
        l0.get("r_bias_soft"),
        l0.get("ev_minus_di_eff"),
        row["l7_over_l6_q_norm"],
        l8.get("r_bias_soft"),
        *((row["layer_slices"][layer] or {}).get(field) for _, layer, field in extra_layer_metrics),
    )
    return [
        name,
        str(condition["distractors"]),
        condition["source"],
        str(row["samples"]),
        str(row["judge_samples"]),
        *map(_fmt, metrics),
    ]


def _report(summary, extra_layer_metrics=()):
    headers = [
        "条件",
        "D",
        "来源",
        "题数",
        "已评分",
        "总准确率",
        "可答准确率",
        "应拒答准确率",
        "可答拒答率",
        "应拒答拒答率",
        "首步 EOS",
        "预算内复读",
        "L0 V 偏置比",
        "L0 证据−干扰 logit",
        "L7/L6 Q 模长比",
        "L8+ V 偏置比",
        *(header for header, _, _ in extra_layer_metrics),
    ]
    lines = ["指标按题目等权汇总。破折号表示缺少观测。"]
    if summary["conditions"]:
        lines.extend(
            _table(
                headers,
                (_report_row(f"`{name}`", row, extra_layer_metrics)
                 for name, row in summary["conditions"].items()),
            )
        )
    else:
        lines.extend(("", "尚无已完成的评估。"))
    if summary["anchors"]:
        lines.extend(("", "## exp4 Qwen3-ICAE 参照"))
        lines.extend(
            _table(
                headers,
                (
                    _report_row(
                        f"`{row['condition']['condition_name']}`（{Path(name).parent.name}）",
                        row,
                        extra_layer_metrics,
                    )
                    for name, row in summary["anchors"].items()
                ),
            )
        )
    if summary["incomplete_conditions"]:
        lines.extend(("", "## 未完成的评估", ""))
        lines.extend(f"- `{name}`" for name in summary["incomplete_conditions"])
    return "\n".join(lines) + "\n"


def summarize(root, exp4_summary=DEFAULT_EXP4_SUMMARY, title_suffix="exp5_防偏投影器", extra_layer_metrics=()):
    """按评估条件汇总训练结果，可引入 exp4 Qwen3-ICAE 参照。"""
    root = Path(root).expanduser()
    eval_root = root / "eval"
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")
    summary = {
        "generated_at": now,
        "conditions": {},
        "anchors": {},
        "incomplete_conditions": [],
    }
    for path in sorted(eval_root.rglob("condition.json")):
        directory = path.parent
        name = str(directory.relative_to(eval_root))
        if not (directory / "predictions.jsonl").is_file():
            summary["incomplete_conditions"].append(name)
            continue
        summary["conditions"][name] = _summarize_condition(directory, _read_json(path))
    if exp4_summary is not None:
        exp4_summary = Path(exp4_summary).expanduser()
        if exp4_summary != DEFAULT_EXP4_SUMMARY or exp4_summary.is_file():
            summary["anchors"] = _exp4_anchors(exp4_summary)
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        write_json(output / "summary.json", summary)
        path = output / "report.md"
        body = _report(summary, extra_layer_metrics)
        title, created = f"# {now[:8]}_{title_suffix}", f"创建时间：{now}"
        if path.is_file():
            title, created, _, old_body = path.read_text(encoding="utf-8").split("\n\n", 3)
            if old_body == body:
                return summary
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text(
            f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}",
            encoding="utf-8",
        )
        temporary.replace(path)
    return summary


def summary_cli(summarize_run, default_root, description, argv):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--exp4-summary", type=Path, default=DEFAULT_EXP4_SUMMARY)
    args = parser.parse_args(argv)
    started = perf_counter()
    result = summarize_run(args.root, args.exp4_summary)
    print(
        f"LongMemEval | {len(result['conditions'])} 个条件 | "
        f"{args.root / 'report'} | {perf_counter() - started:.1f}s",
        flush=True,
    )


def main(argv=None):
    summary_cli(summarize, EXPERIMENT_ARTIFACT_ROOT, __doc__, argv)


if __name__ == "__main__":
    main()
