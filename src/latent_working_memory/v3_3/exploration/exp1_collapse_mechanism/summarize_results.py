"""按实验条件及题群汇总路线一结果，比较同题的生成、解码器响应和评分。"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import fmean
from zoneinfo import ZoneInfo

import numpy as np

from benchmarks.io import write_json
from benchmarks.longmemeval.judge import JUDGE_MODEL
from benchmarks.scoring import summarize_scores

from . import EXPERIMENT_ARTIFACT_ROOT
from .. import REGIONS


LAYER_METRICS = (*REGIONS, "pre_o_norm", "post_o_norm", "r_bias")
FIDELITY = (
    "mean_slot_cosine", "l2_norm_ratio", "full_l2_norm_ratio", "pooled_cosine", "aligned_slots",
)


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _mean(values):
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def _judgments(directory, predictions):
    labels = {}
    path = directory / "details.jsonl"
    if path.is_file():
        for row in _rows(path):
            qid = row["question_id"]
            result = row["autoeval_label"]
            if (qid in labels or row["hypothesis"] != predictions[qid]
                    or result["model"] != JUDGE_MODEL or type(result["label"]) is not bool):
                raise ValueError(f"{path}: duplicate, invalid or mismatched judgment for {qid}")
            labels[qid] = result["label"]
    return labels


def _cohort(rows, condition, labels):
    # 逐条件处理末层状态，||Σu||² - Σ||u||² 等于所有有序异题对的余弦总和。
    units = []
    zero_hidden_states = 0
    by_layer = defaultdict(list)
    points = {}
    budget_exceeds = actual_exceeds = 0
    for row in rows:
        qid = row["question_id"]
        if "hidden_state" in row:
            h = np.asarray(row["hidden_state"], dtype=np.float64)
            norm = np.linalg.norm(h)
            if norm:
                units.append(h / norm)
            else:
                zero_hidden_states += 1
        for layer in row["layers"]:
            by_layer[layer["layer"]].append(layer)
        deep = [layer for layer in row["layers"] if layer["layer"] >= condition["start_layer"]]
        soft_regions = ("evidence_soft",) if condition["variant"] == "text" else REGIONS[1:3]
        budget_exceeds += row["budget_exceeds_window"]
        actual_exceeds += row["reader_tokens"] + row["generated_tokens"] - 1 > row["reader_window"]
        points[qid] = {
            "soft_tokens": sum(b - a for name in soft_regions for a, b in row["regions"][name]),
            "reader_tokens": row["reader_tokens"], "generated_tokens": row["generated_tokens"],
            "first_eos_rate": row["first_eos"], "repetition_rate": row["budget_repetition"],
            "delta_eos": row["delta_eos"], "local_token_f1": row["token_f1"],
            "refusal_rate": row["template_refusal"],
            "judge_accuracy": labels.get(qid), "locomo_f1": row.get("score"),
            **{f"deep_{name}": _mean(layer[name] for layer in deep) for name in LAYER_METRICS},
        }
    cosine, pair_count = None, len(units) * (len(units) - 1) // 2
    if pair_count:
        matrix = np.stack(units)
        summed = matrix.sum(axis=0)
        cosine = float((summed @ summed - np.square(matrix).sum()) / (2 * pair_count))
        cosine = min(1.0, max(-1.0, cosine))
    values = list(points.values())
    fidelity = [row["slice_fidelity"] for row in rows if "slice_fidelity" in row]
    summary = {
        "samples": len(rows),
        "judged_samples": sum(p["judge_accuracy"] is not None for p in values),
        **{k: _mean(p[k] for p in values) for k in values[0]},
        "stop_reasons": dict(sorted(Counter(row["stop_reason"] for row in rows).items())),
        "budget_exceeds_window": budget_exceeds, "actual_exceeds_window": actual_exceeds,
        "hidden_pairs": pair_count, "mean_hidden_pair_cosine": cosine,
        "zero_hidden_states": zero_hidden_states,
        "layers": [
            {"layer": i, **{k: fmean(r[k] for r in group) for k in LAYER_METRICS}}
            for i, group in sorted(by_layer.items())
        ],
        "slice_fidelity": {k: _mean(r[k] for r in fidelity) for k in FIDELITY}
        if fidelity else None,
    }
    if condition["benchmark"] == "locomo":
        summary["official_locomo"] = summarize_scores("locomo", rows)
    return summary, points


def _condition(directory, condition):
    predictions = {}
    for row in _rows(directory / "predictions.jsonl"):
        qid = row["question_id"]
        if qid in predictions:
            raise ValueError(f"{directory}: duplicate prediction {qid}")
        predictions[qid] = row["hypothesis"]
    labels = _judgments(directory, predictions)
    groups = defaultdict(list)
    for row in _rows(directory / "records.jsonl"):
        qid = row["question_id"]
        if row["hypothesis"] != predictions.pop(qid):
            raise ValueError(f"{directory}: prediction differs from record for {qid}")
        name = ("locomo" if condition["benchmark"] == "locomo" else
                "guard" if "_abs" in qid else "answerable")
        groups[name].append(row)
    if predictions or not groups:
        raise ValueError(f"{directory}: predictions and records cover different questions")
    cohorts, points = {}, {}
    for group, rows in sorted(groups.items()):
        cohorts[group], points[group] = _cohort(rows, condition, labels)
    return cohorts, points


def _pairs(runs, observations):
    # 同一 plan 保证权重、来源、抽样与生成预算相同。使用完整条件匹配单变量对照。
    def key(run_name, condition):
        return Path(run_name).parent, json.dumps(condition, sort_keys=True)

    lookup = {key(name, run["condition"]): name for name, run in runs.items()}
    paired = []
    for name, run in runs.items():
        c = run["condition"]
        contrasts = []
        if c["benchmark"] == "longmemeval" and c["variant"] == "full":
            if c["distractors"] != 0:
                contrasts.append(("length", {**c, "distractors": 0}))
            elif c["source"] == "s":
                contrasts.append(("source", {**c, "source": "oracle"}))
        if c["variant"] in {"text", "slice"}:
            contrasts.append((c["variant"], {**c, "variant": "full"}))
        if c["gamma"] != 0:
            contrasts.append(("calibration", {**c, "gamma": 0.0}))
        for contrast, baseline in contrasts:
            other = lookup.get(key(name, baseline))
            if other is None:
                continue
            for group, points in observations[name].items():
                ref = observations[other].get(group, {})
                shared = sorted(points.keys() & ref.keys())
                if not shared:
                    continue
                delta = {
                    k: _mean(points[q][k] - ref[q][k] for q in shared
                             if points[q][k] is not None and ref[q][k] is not None)
                    for k in points[shared[0]]
                }
                judged = sum(points[q]["judge_accuracy"] is not None
                             and ref[q]["judge_accuracy"] is not None for q in shared)
                paired.append({"contrast": contrast, "target": name, "baseline": other,
                               "cohort": group, "pairs": len(shared), "judged_pairs": judged,
                               "delta": delta})
    return paired


def _fmt(number):
    return "—" if number is None else f"{number:.3f}"


def _table(lines, headers, rows):
    lines.extend(("", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)))
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")


def _label(c):
    method = f"{c['method']} · {c['checkpoint']} ({c['compression']})"
    source = "LoCoMo" if c["benchmark"] == "locomo" else c["source"]
    label = f"{method} · {source}/{c['position']} · D={c['distractors']} {c['variant']}"
    if c["step"] == 3:
        label += f" · γ={c['gamma']:g}" + (" 去均值" if c["demean"] else "")
    return label


def _report(summary):
    runs = summary["runs"]
    lines = [
        "每行对应同一条件、同一题群。比例和 F1 使用 0–1。空串限于首步 EOS，"
        "模板拒答按归一化文本精确匹配。超窗数分别依据最后一次前向的实际位置和计划生成预算统计。"
        "破折号表示该项没有观测。",
    ]
    if any(run["condition"].get("lclm_mode") == "full_context" for run in runs.values()):
        lines.extend(("", "LCLM full_context 用正文 token 作为记忆位置。平均软槽列计入全部正文 token，"
                          "R_bias 与长度校准也使用这些位置。"))
    names = {"answerable": "可答", "guard": "拒答护栏", "locomo": "LoCoMo"}
    headings = ["子断言 1 · 长度扫描与证据切片", "子断言 2 · 注意力及等长位置对照",
                "子断言 3 · 注意力校准与跨基准复核"]
    for step, heading in enumerate(headings, 1):
        entries = [(name, _label(run["condition"]), names[cohort], stats)
                   for name, run in runs.items() if run["condition"]["step"] == step
                   for cohort, stats in run["cohorts"].items()]
        lines.extend(("", f"## {heading}", ""))
        if not entries:
            lines.append("尚无已完成的条件。")
            continue
        _table(lines, ["条件", "基座模型", "题群", "题数", "平均软槽", "空串率", "预算复读率", "Δ_eos",
                       "模板拒答率", "裁判准确率（已裁数）", "参考 F1", "LoCoMo F1",
                       "超窗数（实际/预算）"],
               [[label, runs[name]["condition"]["model"], group, s["samples"],
                 _fmt(s["soft_tokens"]), _fmt(s["first_eos_rate"]),
                 _fmt(s["repetition_rate"]), _fmt(s["delta_eos"]), _fmt(s["refusal_rate"]),
                 f"{_fmt(s['judge_accuracy'])} ({s['judged_samples']})", _fmt(s["local_token_f1"]),
                 _fmt(s["locomo_f1"]), f"{s['actual_exceeds_window']}/{s['budget_exceeds_window']}"]
                for name, label, group, s in entries])
        slices = [(label, group, s["slice_fidelity"]) for _, label, group, s in entries
                  if s["slice_fidelity"]]
        if slices:
            _table(lines, ["切片条件", "题群", "对齐槽余弦", "对齐 L2 比", "整段 L2 比",
                           "池化均值余弦", "平均对齐槽数"],
                   [[label, group, *[_fmt(f[k]) for k in FIDELITY]] for label, group, f in slices])
        if step >= 2:
            _table(lines, ["条件", "题群", "起始层", "系统头", "证据区", "干扰区", "问题后缀",
                           "投影前模长", "投影后模长", "R_bias", "异题隐态余弦（对数）"],
                   [[label, group, runs[name]["condition"]["start_layer"],
                     *[_fmt(s["deep_" + k]) for k in LAYER_METRICS],
                     f"{_fmt(s['mean_hidden_pair_cosine'])} ({s['hidden_pairs']})"]
                    for name, label, group, s in entries if s["layers"]])
            lines.extend(("", "注意力区间沿用读端物理位置。text 对照用普通词替换干扰区，"
                          "R_bias 只统计证据区。LoCoMo 的干扰区列表示全部记忆位置。"))
        categories = [(label, cat) for _, label, _, s in entries
                      for cat in s.get("official_locomo", {}).get("groups", [])]
        if categories:
            _table(lines, ["LoCoMo 条件", "类别", "题数", "官方 Token F1"],
                   [[label, c["category"], c["samples"], _fmt(c["score"])]
                    for label, c in categories])
        comparisons = [p for p in summary["paired"]
                       if runs[p["target"]]["condition"]["step"] == step]
        if comparisons:
            lines.extend(("", "同题差值按目标条件减去基准条件计算，裁判差值仅纳入两侧均获判的题。"))
            _table(lines, ["目标", "基准", "题群", "配对数", "空串率差", "Δ_eos 差",
                           "准确率差（配对数）", "LoCoMo F1 差", "系统头占比差", "问题占比差"],
                   [[_label(runs[p[k]]["condition"]) for k in ("target", "baseline")]
                    + [names[p["cohort"]], p["pairs"], _fmt(p["delta"]["first_eos_rate"]),
                       _fmt(p["delta"]["delta_eos"]),
                       f"{_fmt(p['delta']['judge_accuracy'])} ({p['judged_pairs']})",
                       _fmt(p["delta"]["locomo_f1"]), _fmt(p["delta"]["deep_sink_or_system"]),
                       _fmt(p["delta"]["deep_question_suffix"])] for p in comparisons])
    if summary["incomplete_conditions"]:
        lines.extend(("", "以下条件尚未发布 predictions.jsonl。", ""))
        lines.extend(f"- {name}" for name in summary["incomplete_conditions"])
    return "\n".join(lines) + "\n"


def _write_report(path, body):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")
    if path.exists():
        title, created, _, old_body = path.read_text(encoding="utf-8").split("\n\n", 3)
        if body == old_body:
            return
    else:
        title = f"# {now[:8]}_超长软压缩崩溃机理验证"
        created = f"创建时间：{now}"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}",
                         encoding="utf-8")
    temporary.replace(path)


def summarize(input_root, output_dir=None):
    root = Path(input_root)
    runs, observations, incomplete = {}, {}, []
    configs = sorted(root.rglob("condition.json"))
    if not configs:
        raise ValueError(f"{root}: no condition.json found")
    for path in configs:
        directory = path.parent
        name = str(directory.relative_to(root))
        if not (directory / "predictions.jsonl").is_file():
            incomplete.append(name)
            continue
        condition = json.loads(path.read_text(encoding="utf-8"))
        cohorts, observations[name] = _condition(directory, condition)
        runs[name] = {"condition": condition, "cohorts": cohorts}
    def sweep_order(item):
        name, run = item
        c = run["condition"]
        return (c["step"], c["benchmark"], c["method"], c["checkpoint"], Path(name).parent,
                c["source"], c["distractors"] == "all", c["distractors"],
                c["variant"] != "full", c["variant"], c["gamma"])

    runs = dict(sorted(runs.items(), key=sweep_order))
    result = {"runs": runs, "paired": _pairs(runs, observations),
              "incomplete_conditions": incomplete}
    output = Path(output_dir) if output_dir else root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", result)
    _write_report(output / "report.md", _report(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    parser.add_argument("--output-dir", type=Path, help="默认写入输入根目录下的 report")
    args = parser.parse_args()
    summarize(args.input_root, args.output_dir)


if __name__ == "__main__":
    main()
