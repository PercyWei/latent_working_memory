"""按运行、条件和题群汇总外显行为，并比较同题的生成变化。"""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from benchmarks.io import write_json

from .. import REGIONS, run_order_key
from ..runtime import write_markdown_report
from . import EXPERIMENT_ARTIFACT_ROOT
from .benchmarks import get_benchmark


COHORTS = {"all": "全部", "answerable": "可答题", "guard": "不可答题"}
RUN_FILES = ("plan.json", "done.json")
CONDITION_FILES = ("condition.json", "records.jsonl", "predictions.jsonl")
FIDELITY = {
    "mean_slot_cosine": "逐槽余弦", "l2_norm_ratio": "对齐 L2 比",
    "full_l2_norm_ratio": "整段 L2 比", "pooled_cosine": "池化余弦", "aligned_slots": "对齐槽数",
}


def artifact_paths(root: Path) -> set[Path]:
    names = {*RUN_FILES, *CONDITION_FILES, "details.jsonl"}
    return {p for p in Path(root).rglob("*") if p.name in names and p.is_file()}


def _load_records(directory, condition, expected):
    if json.loads((directory / "condition.json").read_text(encoding="utf-8")) != condition:
        raise ValueError(f"{directory}: condition.json disagrees with plan.json")
    predictions = {}
    with (directory / "predictions.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            qid = row["question_id"]
            if qid in predictions:
                raise ValueError(f"{directory}: duplicate prediction for {qid}")
            predictions[qid] = row["hypothesis"]
    if predictions.keys() != expected.keys():
        raise ValueError(f"{directory}: predictions disagree with plan.json")

    labels = get_benchmark(condition["benchmark"]).load_judgments(directory, predictions)
    records = {}
    with (directory / "records.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            qid = row["question_id"]
            if qid in records or expected.get(qid) != row["cohort"]:
                raise ValueError(f"{directory}: duplicate or unplanned question/cohort for {qid}")
            if predictions[qid] != row["hypothesis"]:
                raise ValueError(f"{directory}: record and prediction disagree for {qid}")
            label = labels.get(qid, {})
            row.update(judge_correct=label.get("judge_correct"),
                       semantic_refusal=label.get("semantic_refusal"))
            records[qid] = row
    if records.keys() != expected.keys():
        raise ValueError(f"{directory}: records disagree with plan.json")
    return records


def _point(row):
    semantic = row["semantic_refusal"]
    template = row["template_refusal"]
    return {
        "judge_accuracy": row["judge_correct"],
        "semantic_refusal_rate": semantic,
        "template_refusal_rate": template,
        "template_in_semantic_refusal_rate": (semantic and template) if semantic is not None else None,
        "non_template_refusal_rate": (semantic and not template) if semantic is not None else None,
        "first_eos_rate": row["first_eos"],
        "repetition_rate": row["budget_repetition"],
        "abnormal_rate": row["first_eos"] or row["budget_repetition"],
        "max_new_tokens_rate": row["stop_reason"] == "max_new_tokens",
        "actual_exceeds_window_rate": row["actual_exceeds_window"],
        "extra_score": row.get("extra_score"),
        **{k: row[k] for k in ("delta_eos", "token_f1", "distinct_trigram_ratio",
                               "reader_tokens", "reader_window", "generated_tokens")},
        **{k: row["context"][k] for k in ("encoder_tokens", "history_tokens", "soft_tokens",
                                          "effective_compression_ratio")},
    }


def _mean(values):
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def _stats(points):
    return {
        "samples": len(points),
        "judged_samples": sum(p["judge_accuracy"] is not None for p in points),
        "refusal_samples": sum(p["semantic_refusal_rate"] is not None for p in points),
        **{key: _mean(p[key] for p in points) for key in points[0]},
    }


def _cohort(rows, points):
    fidelity = [r["slice_fidelity"] for r in rows if "slice_fidelity" in r]
    return {
        **_stats(points),
        "stop_reasons": dict(Counter(row["stop_reason"] for row in rows)),
        "actual_exceeds_window": sum(r["actual_exceeds_window"] for r in rows),
        "region_tokens": {k: fmean(r["region_tokens"][k] for r in rows) for k in REGIONS},
        "slice_fidelity": {k: _mean(f[k] for f in fidelity) for k in FIDELITY} if fidelity else None,
    }


def _paired(target, baseline, ids):
    # 各指标独立配对，避免两个条件裁判进度不同时混入未配对题。
    differences = []
    for qid in ids:
        a, b = target[qid], baseline[qid]
        differences.append({
            k: a[k] - b[k] if a[k] is not None and b[k] is not None else None for k in a
        })
    return _stats(differences)


def _contrasts(lookup):
    if ("all", "full") in lookup and (0, "full") in lookup:
        yield "dall_minus_d0", lookup["all", "full"], lookup[0, "full"]
    for (d, variant), key in lookup.items():
        if variant == "text":
            yield "full_minus_text", lookup[d, "full"], key
        elif variant == "slice":
            yield "slice_minus_full", key, lookup[d, "full"]


def collect(input_root=EXPERIMENT_ARTIFACT_ROOT, include_records=False):
    root = Path(input_root)
    result = {"conditions": {}, "paired": [], "incomplete_runs": []}
    paths = artifact_paths(root)
    runs = {p.parent for p in paths if p.name in RUN_FILES}
    complete = []
    for directory in sorted(runs):
        plan_path = directory / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path in paths else None
        if not plan or directory / "done.json" not in paths or not all(
            directory / name / file in paths for name in plan["conditions"] for file in CONDITION_FILES
        ):
            result["incomplete_runs"].append(str(directory.relative_to(root)))
            continue
        complete.append((directory, plan))

    complete.sort(key=lambda item: run_order_key(
        str(item[0].relative_to(root)),
        next(iter(item[1]["conditions"].values()), item[1]),
    ))
    for directory, plan in complete:

        expected = plan["cohorts"]
        groups = {"all": list(expected)}
        for qid, cohort in expected.items():
            groups.setdefault(cohort, []).append(qid)
        lookup, points = {}, {}
        for name, condition in plan["conditions"].items():
            key = str((directory / name).relative_to(root))
            lookup[condition["distractors"], condition["variant"]] = key
            records = _load_records(directory / name, condition, expected)
            points[key] = {qid: _point(row) for qid, row in records.items()}
            result["conditions"][key] = {
                "condition": condition,
                "cohorts": {
                    cohort: _cohort([records[q] for q in ids], [points[key][q] for q in ids])
                    for cohort, ids in groups.items()
                },
            }
            if include_records:
                result["conditions"][key]["records"] = list(records.values())
        for contrast, target, baseline in _contrasts(lookup):
            result["paired"].append({
                "contrast": contrast, "target": target, "baseline": baseline,
                "cohorts": {
                    cohort: _paired(points[target], points[baseline], ids)
                    for cohort, ids in groups.items()
                },
            })
    return result


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def _table(lines, title, headers, rows):
    lines.extend(("", f"## {title}", "", "| " + " | ".join(headers) + " |",
                  "|" + "---|" * len(headers)))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)


def _report(result):
    lines = [
        "每题等权。异常指首步生成 EOS 或耗尽预算且三元组独特率低于 0.2。"
        "首步 EOS 余量为 EOS 与最高非 EOS 的 logit 差。比例与 F1 取值为 0–1。",
        "",
        "准确率和语义拒答率各自只计有判定的题，括号内为有效题数。"
        "同题差值按目标减基准计算，每项只取两侧都有观测的题。破折号表示缺少观测。",
    ]
    rows = [(f"`{key}`", COHORTS[group], stats)
            for key, item in result["conditions"].items() for group, stats in item["cohorts"].items()]
    if not rows:
        lines.extend(("", "尚无已完成的运行。"))
    else:
        headers = ["题群", "题数", "准确率", "语义拒答率", "模板拒答率", "异常率", "首步 EOS 率",
                   "复读率", "EOS 余量", "Token F1"]

        def behavior(group, s):
            return [group, s["samples"], f"{_fmt(s['judge_accuracy'])} ({s['judged_samples']})",
                    f"{_fmt(s['semantic_refusal_rate'])} ({s['refusal_samples']})",
                    *[_fmt(s[k]) for k in ("template_refusal_rate", "abnormal_rate", "first_eos_rate",
                                           "repetition_rate", "delta_eos", "token_f1")]]

        _table(lines, "生成行为", ["条件", *headers],
               ([key, *behavior(group, s)] for key, group, s in rows))
        _table(lines, "平均长度与实际超窗",
               ["条件", "题群", "编码", "历史", "soft token", "有效压缩比", "读端", "生成", "实际超窗"],
               ([key, group, *[_fmt(s[k]) for k in ("encoder_tokens", "history_tokens", "soft_tokens",
                    "effective_compression_ratio", "reader_tokens", "generated_tokens")],
                 s["actual_exceeds_window"]] for key, group, s in rows))
        slices = [(key, group, s["slice_fidelity"]) for key, group, s in rows if s["slice_fidelity"]]
        if slices:
            _table(lines, "证据切片保真度", ["条件", "题群", *FIDELITY.values()],
                   ([key, group, *[_fmt(f[k]) for k in FIDELITY]] for key, group, f in slices))
        if result["paired"]:
            _table(lines, "同题差值", ["目标", "基准", *headers],
                   ([f"`{p['target']}`", f"`{Path(p['baseline']).name}`", *behavior(COHORTS[group], s)]
                    for p in result["paired"] for group, s in p["cohorts"].items()))
    if result["incomplete_runs"]:
        lines.extend(("", "## 未完成运行", ""))
        lines.extend(f"- `{name}`" for name in result["incomplete_runs"])
    return "\n".join(lines) + "\n"


def summarize(input_root=EXPERIMENT_ARTIFACT_ROOT):
    started = perf_counter()
    root = Path(input_root)
    result = collect(root)
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", result)
    write_markdown_report(output / "report.md", "exp1p_外显行为评测", _report(result))
    count = sum(c["cohorts"]["all"]["samples"] for c in result["conditions"].values())
    print(f"外显行为评测 {root} | {len(result['conditions'])} 个条件、{count} 条记录 | "
          f"未完成 {len(result['incomplete_runs'])} 个运行 | {perf_counter() - started:.1f}s | {output}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)
    summarize(args.input_root)


if __name__ == "__main__":
    main()
