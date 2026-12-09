"""汇总已完成的 LongMemEval 干预、逐题配对差和裁判结果。"""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter
from zoneinfo import ZoneInfo

from benchmarks.io import run_lock, write_json

from . import EXPERIMENT_ARTIFACT_ROOT


GENERATION_FIELDS = ("generated_tokens", "first_eos", "budget_repetition", "delta_eos")
JUDGE_FIELDS = ("judge_overall_acc", "judge_answerable_acc", "judge_abstention_acc")
REFUSAL_FIELDS = ("refusal_overall_rate", "refusal_answerable_rate", "refusal_abstention_rate")
LAYER_SLICES = {
    "L0": (0,), "L1": (1,), "L2": (2,), "L4–L6": (4, 5, 6), "L6": (6,), "L7": (7,), "L8+": (),
}


def _mean(values):
    present = [value for value in values if value is not None]
    return fmean(present) if present else None


def _means(rows):
    return {
        key: _mean(row.get(key) for row in rows)
        for key in dict.fromkeys(key for row in rows for key in row)
    }


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows_by_id(path, expected):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["question_id"]
            if qid in rows or qid not in expected:
                raise ValueError(f"{path}: unexpected or duplicate question {qid}")
            rows[qid] = row
    return rows


def _observation(record):
    layers = {row["layer"]: {k: v for k, v in row.items() if k != "layer"}
              for row in record["layers"]}
    if len(layers) != len(record["layers"]) or not layers:
        raise ValueError(f"{record['question_id']}: expected unique layer observations")
    q6, q7 = (layers.get(i, {}).get("q_norm") for i in (6, 7))
    return {
        "generation": {key: record[key] for key in GENERATION_FIELDS},
        "layer_slices": {
            name: _means([layers[i] for i in indices or sorted(layers) if i in layers
                          and (indices or i >= 8)])
            for name, indices in LAYER_SLICES.items()
        },
        "l7_over_l6_q_norm": q7 / q6 if q6 and q7 is not None else None,
    }


def _aggregate(observations):
    return {
        "generation": _means([row["generation"] for row in observations]),
        "layer_slices": {
            name: _means([row["layer_slices"][name] for row in observations]) or None
            for name in LAYER_SLICES
        },
        "l7_over_l6_q_norm": _mean(row["l7_over_l6_q_norm"] for row in observations),
    }


def _cohort_means(labels):
    return (
        _mean(labels.values()),
        _mean(label for qid, label in labels.items() if "_abs" not in qid),
        _mean(label for qid, label in labels.items() if "_abs" in qid),
    )


def _judgments(directory, ids):
    details = directory / "details.jsonl"
    has_details = details.is_file()
    rows = _rows_by_id(details, ids) if has_details else {}
    judgments = {
        kind: {qid: row[field]["label"] for qid, row in rows.items()}
        for kind, field in (("judge", "autoeval_label"), ("refusal", "refusal_label"))
    }
    for kind, labels in judgments.items():
        if any(type(label) is not bool for label in labels.values()):
            raise ValueError(f"{details}: expected boolean {kind} labels")

    stats = {
        "judge_samples": len(rows), "refusal_samples": len(rows),
        **dict(zip(JUDGE_FIELDS, _cohort_means(judgments["judge"]), strict=True)),
        **dict(zip(REFUSAL_FIELDS, _cohort_means(judgments["refusal"]), strict=True)),
    }
    path = directory / "judge_summary.json"
    if path.is_file():
        summary = _read_json(path)
        metrics = summary["metrics"]
        refusal = summary["refusal"]
        saved = {
            "judge_samples": metrics["samples"],
            "judge_overall_acc": metrics["score"],
            "judge_answerable_acc": summary["answerable"]["score"],
            "judge_abstention_acc": metrics["abstention"]["score"],
            "refusal_samples": refusal["overall"]["samples"],
            "refusal_overall_rate": refusal["overall"]["rate"],
            "refusal_answerable_rate": refusal["answerable"]["rate"],
            "refusal_abstention_rate": refusal["abstention"]["rate"],
        }
        if has_details and saved != stats:
            raise ValueError(f"{path}: summary differs from {details.name}")
        stats = saved
    return stats, judgments


def _subtract(a, b):
    return {key: value - b[key] if value is not None and b.get(key) is not None else None
            for key, value in a.items()}


def _paired_delta(observation, baseline):
    a, b = observation, baseline
    x, y = a["l7_over_l6_q_norm"], b["l7_over_l6_q_norm"]
    return {
        "generation": _subtract(a["generation"], b["generation"]),
        "layer_slices": {
            name: _subtract(a["layer_slices"][name], b["layer_slices"][name])
            for name in LAYER_SLICES
        },
        "l7_over_l6_q_norm": x - y if x is not None and y is not None else None,
    }


def _compare(name, baseline, current, control, judgments, baseline_judgments):
    differences = [
        _paired_delta(current[qid], control[qid]) for qid in current if qid in control
    ]
    result = {
        "condition": name, "baseline": baseline, "pairs": len(differences),
        **_aggregate(differences),
    }
    for kind, fields in (("judge", JUDGE_FIELDS), ("refusal", REFUSAL_FIELDS)):
        baseline_labels = baseline_judgments[kind]
        deltas = {
            qid: int(label) - int(baseline_labels[qid])
            for qid, label in judgments[kind].items() if qid in baseline_labels
        }
        result[f"{kind}_pairs"] = len(deltas)
        result.update(zip(fields, _cohort_means(deltas), strict=True))
    return result


def _baseline_name(distractors):
    return "d0_baseline" if distractors == 0 else "dall_baseline"


def _summarize_run(root, path, summary):
    run = path.parent
    label = str(run.relative_to(root))
    plan = _read_json(path)
    done_path = run / "done.json"
    if not done_path.is_file():
        summary["incomplete_runs"].append(label)
        return
    done = _read_json(done_path)
    ids = set(plan["question_ids"])
    conditions = plan["conditions"]
    if (done["questions"], done["conditions"], done["records"]) != (
        len(ids), len(conditions), len(ids) * len(conditions)
    ):
        raise ValueError(f"{done_path}: completion counts differ from the plan")
    if any(not (run / name / filename).is_file()
           for name in conditions for filename in ("condition.json", "records.jsonl")):
        summary["incomplete_runs"].append(label)
        return
    summary["runs"][label] = {"plan": plan, "done": done}
    observations, judgments = {}, {}
    for name, expected in conditions.items():
        directory = run / name
        condition = _read_json(directory / "condition.json")
        records = _rows_by_id(directory / "records.jsonl", ids)
        if condition != expected or records.keys() != ids:
            raise ValueError(f"{directory}: condition or question IDs differ from the plan")
        observations[name] = {qid: _observation(row) for qid, row in records.items()}
        stats, judgments[name] = _judgments(directory, ids)
        summary["conditions"][str(directory.relative_to(root))] = {
            "condition": condition,
            "samples": len(records),
            **_aggregate(list(observations[name].values())),
            "stop_reasons": dict(Counter(row["stop_reason"] for row in records.values())),
            **stats,
        }

    for name, condition in conditions.items():
        baseline = _baseline_name(condition["distractors"])
        if name != baseline and baseline in observations:
            summary["paired"].append(_compare(
                str(Path(label) / name), str(Path(label) / baseline),
                observations[name], observations[baseline], judgments[name], judgments[baseline],
            ))


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def _display_text(value):
    return str(value).replace("\u69fd", "slot").replace("\u8bcd\u5143", "token")


def _table(headers, rows):
    return ["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(row) + " |" for row in rows)]


def _report(summary):
    lines = [
        "各条件对题目等权平均。L4–L6 与 L8+ 先求同题层均值。"
        "配对差按同一运行内、同一题的干预值减基线值计算。破折号表示缺少观测。",
    ]
    if summary["bases"]:
        lines.extend(("", "## 静态基"))
        lines.extend(_table(
            ["缓存摘要", "Fold 0 / 1 软 token", "重叠会话", "L0 均值余弦", "K 均值余弦",
             "V 均值余弦", "位置模板余弦"],
            ([f"`{path}`", " / ".join(map(str, row["fold_soft_token_counts"])),
              str(len(row["overlap_hashes"])), _fmt(row["stability"]["h0_mean"]),
              _fmt(row["stability"]["k_mean"]["mean"]), _fmt(row["stability"]["v_mean"]["mean"]),
              _fmt(row["stability"]["h0_slot_template"])]
             for path, row in summary["bases"].items()),
        ))
    if not summary["runs"]:
        lines.extend(("", "尚无已完成的运行。"))
    for run, info in summary["runs"].items():
        lines.extend(("", f"## {run}", ""))
        lines.append(f"{info['done']['questions']} 题，{info['done']['conditions']} 个条件。")
        results = [
            result for path, result in summary["conditions"].items() if str(Path(path).parent) == run
        ]
        score_headers = ["总准确率", "可答题准确率", "应拒答题准确率", "可答题拒答率", "应拒答题拒答率"]
        score_fields = (*JUDGE_FIELDS, *REFUSAL_FIELDS[1:])
        gen_headers = ["首步 EOS", "预算内复读", "EOS margin", "生成长度"]
        gen_fields = ("first_eos", "budget_repetition", "delta_eos", "generated_tokens")
        lines.extend(_table(
            ["条件", *score_headers, *gen_headers, "L7/L6 Q 模长比"],
            ([row["condition"]["condition_name"], *(_fmt(row[k]) for k in score_fields),
              *(_fmt(row["generation"][k]) for k in gen_fields),
              _fmt(row["l7_over_l6_q_norm"])] for row in results),
        ))
        lines.extend(("", "### 层切片"))
        layer_fields = (
            "sink_or_system", "evidence_soft", "distractor_soft", "question_suffix",
            "r_bias_soft", "ev_minus_di_eff", "q_norm", "q_drift_cosine_last", "soft_cos_to_l0",
        )
        lines.extend(_table(
            ["条件", "层", "系统占比", "证据占比", "干扰占比", "问题占比", "软区 V 偏置比",
             "证据−干扰有效 logit", "Q 模长", "Q 末位漂移余弦", "软区 L0 余弦"],
            ([row["condition"]["condition_name"], name, *(_fmt(layer.get(k)) for k in layer_fields)]
             for row in results for name, layer in row["layer_slices"].items() if layer is not None),
        ))
        pairs = [row for row in summary["paired"] if str(Path(row["condition"]).parent) == run]
        if pairs:
            lines.extend(("", "### 相对基线的同题配对差"))
            lines.extend(_table(
                ["条件", "基线", "配对题数", "裁判配对数", "拒答配对数",
                 *(f"Δ {header}" for header in (*score_headers, *gen_headers, "L7/L6 Q 模长比"))],
                ([Path(row["condition"]).name, Path(row["baseline"]).name, str(row["pairs"]),
                  str(row["judge_pairs"]), str(row["refusal_pairs"]),
                  *(_fmt(row[k]) for k in score_fields), *(_fmt(row["generation"][k]) for k in gen_fields),
                  _fmt(row["l7_over_l6_q_norm"])] for row in pairs),
            ))
            delta_fields = ("evidence_soft", "distractor_soft", "r_bias_soft", "ev_minus_di_eff",
                            "q_norm", "q_drift_cosine_last", "soft_cos_to_l0")
            lines.extend(_table(
                ["条件", "层", "Δ 证据占比", "Δ 干扰占比", "Δ 软区 V 偏置比",
                 "Δ 证据−干扰有效 logit", "Δ Q 模长", "Δ Q 末位漂移余弦", "Δ 软区 L0 余弦"],
                ([Path(row["condition"]).name, name, *(_fmt(layer.get(k)) for k in delta_fields)]
                 for row in pairs for name, layer in row["layer_slices"].items() if layer is not None),
            ))
    if summary["incomplete_runs"]:
        lines.extend(("", "## 未完成的运行", ""))
        lines.extend(f"- `{name}`" for name in summary["incomplete_runs"])
    return _display_text("\n".join(lines)) + "\n"


def _write_report(path, body, now):
    title = f"# {now[:8]}_exp4_软压缩在线因果干预"
    created = f"创建时间：{now}"
    if path.exists():
        title, created, _, old_body = path.read_text(encoding="utf-8").split("\n\n", 3)
        if body == old_body:
            return
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}", encoding="utf-8")
    temporary.replace(path)


def summarize(root):
    root = Path(root).expanduser().resolve()
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")
    summary = {"generated_at": now, "runs": {}, "bases": {}, "conditions": {},
               "paired": [], "incomplete_runs": []}
    for path in sorted(root.rglob("plan.json")):
        _summarize_run(root, path, summary)
    basis_paths = set(root.rglob("basis_summary.json"))
    basis_paths.update(
        Path(result["plan"]["basis_path"]).with_name("basis_summary.json")
        for result in summary["runs"].values()
    )
    for path in sorted(basis_paths):
        if path.is_file():
            key = str(path.relative_to(root) if path.is_relative_to(root) else path)
            summary["bases"][key] = _read_json(path)
    output = root / "report"
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        write_json(output / "summary.json", summary)
        _write_report(output / "report.md", _report(summary), now)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)
    started = perf_counter()
    result = summarize(args.root)
    print(f"LongMemEval | {len(result['runs'])} 次运行，{len(result['conditions'])} 个条件 | "
          f"{args.root} → {args.root / 'report'} | {perf_counter() - started:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    main()
