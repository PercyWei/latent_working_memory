"""按题群汇总 exp9 解码结果，按 question_id 配对比较两个读取条件。"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from math import comb
from pathlib import Path
from random import Random
import re
from statistics import fmean, quantiles
from zoneinfo import ZoneInfo

from benchmarks.io import write_json

from . import EXPERIMENT_ARTIFACT_ROOT


_BEHAVIOR = ("abn", "first_eos", "rep", "trunc", "lexRef")
_METRICS = {
    "longmemeval": ("judge_acc", "semantic_refusal", "template_refusal", *_BEHAVIOR),
    "musique_ext": ("musique_f1", "musique_em", "judge_acc"),
    "squad_ext": ("squad_f1", "squad_em", "contains_answer", *_BEHAVIOR),
}
_LEX_REF = re.compile(
    r"\b(?:no (?:relevant )?information|(?:insufficient|not enough) information|"
    r"not (?:provided|mentioned|specified|stated|available|given)|i (?:do not|don['’]t) know|"
    r"i (?:do not|don['’]t) have (?:enough |that )?information|"
    r"(?:cannot|can['’]t|unable to) (?:answer|determine|find))\b", re.IGNORECASE,
)


def mcnemar(n01: int, n10: int) -> float:
    """以不一致的题对为样本，计算精确双侧 McNemar p 值。"""
    n = n01 + n10
    tail = sum(comb(n, k) for k in range(min(n01, n10) + 1))
    return min(1.0, 2 * tail / (1 << n))


def holm(p_values: list[float]) -> list[float]:
    """按从小到大的顺序逐步校正，再恢复原顺序。"""
    n = len(p_values)
    adjusted = [0.0] * n
    previous = 0.0
    for rank, i in enumerate(sorted(range(n), key=p_values.__getitem__)):
        previous = max(previous, min(1.0, (n - rank) * p_values[i]))
        adjusted[i] = previous
    return adjusted


def bootstrap_ci(deltas: list[float]) -> list[float]:
    """对逐题 F1 差值做配对 bootstrap，取均值的 2.5% 和 97.5% 分位数。"""
    rng = Random(42)
    means = (fmean(rng.choices(deltas, k=len(deltas))) for _ in range(10000))
    cuts = quantiles(means, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def _by_id(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            qid = row["question_id"]
            if qid in rows:
                raise ValueError(f"{path}: duplicate question_id {qid}")
            rows[qid] = row
    return rows


def _grouped(path: Path, records: dict, benchmark: str, budget: int) -> dict:
    names = ("all", "2hop", "3hop", "4hop") if benchmark == "musique_ext" else ("answerable", "guard")
    groups = {name: {} for name in names}
    details = {}
    if benchmark != "squad_ext":
        filename = "details.jsonl" if benchmark == "longmemeval" else "judge_details.jsonl"
        judge_path = path.with_name(filename)
        if judge_path.is_file():
            details = _by_id(judge_path)
            if details.keys() - records.keys():
                raise ValueError(f"{judge_path}: unknown question_id")

    for qid, row in records.items():
        detail = details.get(qid)
        if benchmark == "musique_ext":
            scores = {"musique_f1": row["musique_f1"], "musique_em": row["musique_em"],
                      "judge_acc": detail["correct"] if detail else None}
            groups["all"][qid] = scores
            group = f"{row['hops']}hop"
        else:
            eos, rep = row["first_eos"], row["budget_repetition"]
            scores = {
                "abn": eos or rep, "first_eos": eos, "rep": rep,
                "trunc": row["stop_reason"] == "max_new_tokens" or len(row["token_ids"]) >= budget,
                "lexRef": row["template_refusal"] or bool(_LEX_REF.search(row["hypothesis"])),
            }
            if benchmark == "longmemeval":
                group = "guard" if "_abs" in qid else "answerable"
                if detail and "hypothesis" in detail and detail["hypothesis"] != row["hypothesis"]:
                    raise ValueError(f"{judge_path}: mismatched hypothesis for {qid}")
                scores.update(
                    judge_acc=detail["autoeval_label"]["label"] if detail else None,
                    semantic_refusal=detail["refusal_label"]["label"] if detail else None,
                    template_refusal=row["template_refusal"],
                )
            else:
                group = row["cohort"]
                scores.update(squad_f1=row["squad_f1"], squad_em=row["squad_em"],
                              contains_answer=row["contains_answer"])
        groups[group][qid] = scores
    return groups


def _aggregate(rows: dict, metrics: tuple[str, ...]) -> dict:
    result = {"n": len(rows)}
    for metric in metrics:
        values = [row[metric] for row in rows.values() if row[metric] is not None]
        result[metric] = fmean(values) if values else None
        if metric == "judge_acc":
            result["judge_n"] = len(values)
    return result


def _paired(before: dict, after: dict) -> dict:
    """每个指标仅保留两侧都有观测值的同题，缺失裁判不计为错答。"""
    ids = sorted(before.keys() & after.keys())
    result = {}
    for metric in ("judge_acc", "contains_answer", "abn", "squad_f1", "musique_f1"):
        deltas = [after[q][metric] - before[q][metric] for q in ids
                  if before[q].get(metric) is not None and after[q].get(metric) is not None]
        if not deltas:
            continue
        stats = {"n": len(deltas), "delta": fmean(deltas)}
        if metric.endswith("_f1"):
            stats["ci95"] = bootstrap_ci(deltas)
        else:
            n01, n10 = deltas.count(1), deltas.count(-1)
            stats.update(n01=n01, n10=n10, p=mcnemar(n01, n10))
        result[metric] = stats
    return result


def _summarize_run(directory: Path, args: argparse.Namespace) -> dict | None:
    plan_path = directory / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
    benchmark = plan.get("benchmark")
    conditions, paired, selected = {}, {}, {}
    for path in sorted(directory.glob("*/records.jsonl")):
        records = _by_id(path)
        if not records:
            continue
        if benchmark is None:
            sample = next(iter(records.values()))
            benchmark = ("musique_ext" if "musique_f1" in sample else
                         "squad_ext" if "squad_f1" in sample else "longmemeval")
        if args.benchmark not in ("auto", benchmark):
            return None
        name = path.parent.name
        groups = _grouped(path, records, benchmark, plan.get("max_new_tokens", 128))
        conditions[name] = {g: _aggregate(rows, _METRICS[benchmark]) for g, rows in groups.items()}
        if name in (args.baseline, args.compare):
            selected[name] = groups
    if not conditions:
        raise ValueError(f"{directory}: no nonempty */records.jsonl")
    if args.baseline in selected and args.compare in selected:
        for group, rows in selected[args.baseline].items():
            paired[group] = _paired(rows, selected[args.compare][group])
    fields = ("method", "model", "checkpoint", "compression", "target_tokens", "position",
              "source", "distractors", "max_new_tokens")
    return {
        "run_dir": str(directory), "benchmark": benchmark,
        "plan": {k: plan[k] for k in fields if k in plan},
        "conditions": conditions, "paired": paired,
    }


def _adjust(runs: list[dict]) -> None:
    families = defaultdict(list)
    for run in runs:
        for group, metrics in run["paired"].items():
            for key, stats in metrics.items():
                if "p" in stats:
                    families[run["benchmark"], group, key].append(stats)
    for family in families.values():
        adjusted = holm([item["p"] for item in family])
        for item, value in zip(family, adjusted, strict=True):
            item["p_holm"] = value


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.4g}"


def _table(headers: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def _report(result: dict) -> str:
    lines = [
        f"配对差 Δ = `{result['compare']}` − `{result['baseline']}`。指标用 0–1 表示。"
        "judge_n 为已有裁判判定的题数，— 表示缺失或不适用。仅比较两侧均有观测的同题。",
        "abn 为首步 EOS 或耗尽预算复读（rep），trunc 为达到生成预算。"
        "lexRef 匹配拒答模板或常见英文拒答词组，语义拒答率取自裁判。",
        "二元指标用双侧精确 McNemar 检验，n01 和 n10 分别为 0→1 和 1→0 的题数。"
        "同一基准、题群和指标在所选运行间做 Holm 校正。"
        "F1 差的 95% 区间来自 10,000 次配对 bootstrap（seed=42）。",
    ]
    for run in result["runs"]:
        benchmark = run["benchmark"]
        title = f"{benchmark} · `{run['run_dir']}`"
        lines.append(f"## {title}")
        if run["plan"]:
            lines.append(" · ".join(f"`{key}={value}`" for key, value in run["plan"].items()))
        columns = list(_METRICS[benchmark])
        if "judge_acc" in columns:
            columns.insert(0, "judge_n")
        rows = [[name, group, values["n"], *(_fmt(values[k]) for k in columns)]
                for name, groups in run["conditions"].items()
                for group, values in groups.items() if values["n"]]
        table = _table(["条件", "题群", "n", *columns], rows)
        print(f"\n{title}\n{table}")
        lines.append(table)
        comparisons = []
        for group, metrics in run["paired"].items():
            for key, stats in metrics.items():
                ci = "—"
                if "ci95" in stats:
                    ci = "[{}, {}]".format(*map(_fmt, stats["ci95"]))
                comparisons.append([group, key, stats["n"], _fmt(stats["delta"]), ci,
                                    *(_fmt(stats.get(k)) for k in ("n01", "n10", "p", "p_holm"))])
        lines.append(_table(["题群", "指标", "配对数", "Δ", "95% CI", "n01", "n10", "p", "p_holm"],
                            comparisons) if comparisons else "无可用配对。")
    return "\n\n".join(lines) + "\n"


def _write_report(path: Path, body: str) -> None:
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d %H:%M:%S Asia/Shanghai")
    title = f"# {now[:8]}_exp9 解码结果"
    created = f"创建时间：{now}"
    if path.is_file():
        title, created, _, previous = path.read_text(encoding="utf-8").split("\n\n", 3)
        if previous == body:
            return
    path.write_text(f"{title}\n\n{created}\n\n最后修订时间：{now}\n\n{body}", encoding="utf-8")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--decode-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT / "decode")
    source.add_argument("--run-dir", type=Path, action="extend", nargs="+",
                        help="仅汇总指定运行，并在这些运行内做 Holm 校正")
    parser.add_argument("--benchmark", choices=("auto", *_METRICS), default="auto")
    parser.add_argument("--baseline", default="B")
    parser.add_argument("--compare", default="QKV-s-top4-recenter")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT_ARTIFACT_ROOT / "report")
    args = parser.parse_args(argv)
    directories = args.run_dir or sorted({
        p.parent.parent for p in args.decode_root.rglob("*/records.jsonl")
    })
    runs = [run for d in dict.fromkeys(directories) if (run := _summarize_run(d, args))]
    if not runs:
        parser.error("no matching decode runs with */records.jsonl")
    _adjust(runs)
    result = {"baseline": args.baseline, "compare": args.compare, "runs": runs}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", result)
    _write_report(output / "report.md", _report(result))
    print(f"\n{len(runs)} 个运行 | {output}/summary.json | {output}/report.md")
    return result


if __name__ == "__main__":
    main()
