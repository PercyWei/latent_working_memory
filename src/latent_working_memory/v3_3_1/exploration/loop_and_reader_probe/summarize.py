"""汇总已完成的两组探针，输出 Markdown 表格和 report.json。"""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.io import write_json

from ._common import TASK_VIEWS, base_budget_for, protect_output


DEFAULT_ROOT = Path("artifacts/v3-3-1/exploration/20261230_loop_and_reader_probe")
EXPERIMENTS = {"exp1_r0_topk": "probe_r0_topk", "exp2_reader_replay": "probe_reader_replay"}
METRICS = ("f1", "em", "judge_acc", "evidence_recall", "all_evidence_recall")


def _strata(summary, judge):
    result = {}
    for name, stats in summary["strata"].items():
        row = dict(stats)
        if judge:
            graded = judge["strata"][name]
            row.update({k: v for k, v in graded.items() if k.endswith("_judge_acc") or k == "paired"})
        result[name] = row
    return result


def _dataset(directory, task):
    summary = json.loads((directory / "summary.json").read_text())
    if summary["task"] != task:
        raise ValueError(f"{directory}: expected {task}")
    judge = {}
    judge_path = directory / "judge_summary.json"
    if judge_path.exists():
        judge = json.loads(judge_path.read_text())
        with (directory / "details.jsonl").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if judge["task"] != task or judge["details_sha256"] != digest:
            raise ValueError(f"{directory}: judge results do not match predictions")

    budget = summary["inputs"]["max_new_tokens"]
    data = {
        "benchmark": summary["benchmark"], "official_budget": budget,
        "strata": _strata(summary, judge),
    }
    if task == "probe_reader_replay":
        data["base_budget"] = (
            {k: base_budget_for(v) for k, v in budget.items()} if isinstance(budget, dict)
            else base_budget_for(budget)
        )
    if data["benchmark"] == "longbench_qa":
        data["by_group"] = {
            name: {"strata": _strata(group, judge["by_group"][name] if judge else {})}
            for name, group in summary["by_group"].items()
        }
        data["macro"] = {"strata": _strata(summary["macro"], judge.get("macro"))}
    return data


def _groups(datasets):
    for name, data in datasets.items():
        yield name, data["strata"], data, None
        if "macro" in data:
            for subset, group in data["by_group"].items():
                yield f"LB / {subset}", group["strata"], data, subset
            yield "LB / macro", data["macro"]["strata"], data, None


def _line(*values):
    print("| " + " | ".join(str(v) if v is not None else "—" for v in values) + " |")


def _header(*columns):
    print()
    _line(*columns)
    _line(*(["---"] * len(columns)))


def _percent(value):
    return "—" if value is None else f"{value:.2%}"


def _fraction(stats):
    ratio = _percent(stats["ratio"])
    if "count" not in stats:
        return ratio
    return f"{stats['count']}/{stats['total']} ({ratio})"


def _scores(stats, view, metrics, minus=None):
    values = []
    for metric in metrics:
        score = stats.get(f"{view}_{metric}")
        reference = stats.get(f"{minus}_{metric}") if minus else 0
        if score is None or reference is None:
            values.append("—")
        elif minus:
            values.append(f"{100 * (score - reference):+.2f}")
        else:
            values.append(f"{100 * score:.2f}")
    return " / ".join(values)


def _print_topk(datasets):
    print("\n## 实验 1 · 原始展开与首轮 Top-K")
    print("\n后两项集合占比、Overlap 和 Jaccard 均在 non_all_expanded 内统计。")
    _header("数据集", "non_all_expanded / total", "exact_set_match", "changed_set", "Overlap", "Jaccard")
    for name, strata, _, _ in _groups(datasets):
        partial = strata["non_all_expanded"]
        _line(name, _fraction(partial), _fraction(strata["exact_set_match"]),
              _fraction(strata["changed_set"]), _percent(partial["overlap_ratio"]), _percent(partial["jaccard"]))

    views = TASK_VIEWS["probe_r0_topk"]
    print("\n各列依次为 F1 / EM / Judge / Recall / All-Recall（%）。Δ 为 adaptive_nolatent 减 r0_topk（百分点）。")
    _header("数据集", "分层", "题数", *views, "Δ")
    for name, strata, _, _ in _groups(datasets):
        for key in ("all", "non_all_expanded", "changed_set"):
            stats = strata[key]
            _line(name, key, stats.get("count"), *(_scores(stats, v, METRICS) for v in views),
                  _scores(stats, "adaptive_nolatent", METRICS, minus="r0_topk"))


def _budget(value, subset):
    if isinstance(value, dict):
        if subset:
            return value[subset]
        return ", ".join(map(str, sorted(set(value.values()))))
    return value


def _print_readers(datasets):
    print("\n## 实验 2 · 相同展开块上的四种阅读器")
    print("\n各列依次为 F1 / EM / Judge（%）。生成上限按前三种阅读器 / base_qwen3_raw 列出，单位为 token。")
    views = TASK_VIEWS["probe_reader_replay"]
    _header("数据集", "分层", "题数", "生成上限", *views)
    for name, strata, data, subset in _groups(datasets):
        budgets = " / ".join(str(_budget(data[k], subset)) for k in ("official_budget", "base_budget"))
        for key in ("all", "non_all_expanded"):
            stats = strata[key]
            _line(name, key, stats.get("count"), budgets, *(_scores(stats, v, METRICS[:3]) for v in views))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--probe-root", type=Path, default=DEFAULT_ROOT)
    root = parser.parse_args(argv).probe_root.expanduser().resolve()
    protect_output(root)
    report = {
        experiment: {
            path.parent.name: _dataset(path.parent, task)
            for path in sorted((root / experiment).glob("*/summary.json"))
        }
        for experiment, task in EXPERIMENTS.items()
    }
    if not any(report.values()):
        raise FileNotFoundError(f"no completed probes under {root}")
    print("# Loop 与 Reader 诊断\n\nLB 表示 LongBench-QA，macro 为子集等权均值。— 表示无可用指标。")
    if report["exp1_r0_topk"]:
        _print_topk(report["exp1_r0_topk"])
    if report["exp2_reader_replay"]:
        _print_readers(report["exp2_reader_replay"])
    write_json(root / "report.json", report)
    return root / "report.json"


if __name__ == "__main__":
    main()
