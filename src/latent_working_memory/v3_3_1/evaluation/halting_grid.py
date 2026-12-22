"""在已保存的自主展开轨迹上比较 M9 停机阈值和最大展开轮数。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from benchmarks.qa_extension import read_qa_rows

from ..scoring import summarize_qa_groups
from ._common import mean


DEFAULT_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def round_views(count):
    return tuple(f"round_{r}" for r in range(count))


def round_statistics(stops, budget, ignore_rounds=0):
    """仅主动停机或成功继续的轮次存在可采纳的 M9 决策。终止分布包含所有原因。"""
    counts = Counter(stops)
    remaining = len(stops)
    rows = []
    for r in range(budget + 1):
        ended = sum(n for (t, _), n in counts.items() if t == r)
        remaining -= ended
        halted = counts[r, "m9"]
        decisions = remaining + halted if ignore_rounds <= r < budget else 0
        rows.append({
            "round": r, "decisions": decisions, "m9_stops": halted,
            "halt_rate": halted / decisions if decisions else None,
            "stops": ended, "stop_fraction": ended / len(stops),
        })
    return rows


def _stop(row, threshold, budget):
    # 只有完整轨迹中实际能够继续展开的状态才允许 M9 主动停机。
    end = len(row["expansions"])
    if threshold is not None:
        for r, prob in enumerate(row["halt_probs"][:min(end, budget)]):
            if prob >= threshold:
                return r, "m9"
    if end < budget or (end == budget and row["stop_reason"] == "all_expanded"):
        return end, row["stop_reason"]
    return budget, "round_limit"


def summarize_grid(details, summary, judgments=None, thresholds=None):
    expansion = summary["config"]["expansion"]
    baseline = expansion["halt_threshold"]
    limit = expansion["max_rounds"] - 1
    if thresholds is None:
        thresholds = summary["inputs"]["thresholds"]
    thresholds = sorted({*thresholds, baseline})
    policies = [(None, 0)] + [
        (threshold, budget) for budget in range(1, limit + 1) for threshold in (*thresholds, None)
    ]

    def summarize(rows):
        reference = [_stop(row, baseline, limit)[0] for row in rows]
        results = []
        for threshold, budget in policies:
            stops = [_stop(row, threshold, budget) for row in rows]
            rounds = [r for r, _ in stops]
            reasons = Counter(reason for _, reason in stops)
            selected = [row["states"][r] for row, r in zip(rows, rounds, strict=True)]
            result = {
                "threshold": threshold, "budget": budget,
                "avg_rounds": sum(rounds) / len(rows),
                "by_round": round_statistics(stops, budget, budget if threshold is None else 0),
                "budget_reached_rate": rounds.count(budget) / len(rows),
                "stop_counts": reasons,
                **{key: mean(selected, key) for key in ("em", "f1", "ecr", "evidence_recall", "all_evidence_recall")},
                "avg_expanded_chunks": mean(selected, "expanded_chunks"),
            }
            if judgments is not None:
                changes = [
                    state["correct"] - row["states"][r]["correct"]
                    for state, row, r in zip(selected, rows, reference, strict=True)
                ]
                result.update(
                    judge_acc=mean(selected, "correct"),
                    judge_gains=changes.count(1), judge_losses=changes.count(-1),
                )
            results.append(result)
        return {"samples": len(rows), "policies": results}

    prepared = []
    for row in details:
        evidence = set(row["evidence_chunks"])
        selected = set()
        states = []
        for r, view in enumerate(round_views(len(row["expansions"]) + 1)):
            if r:
                selected.update(row["expansions"][r - 1])
            state = {key: row[f"{view}_{key}"] for key in ("em", "f1", "ecr")}
            state["expanded_chunks"] = len(selected)
            state["evidence_recall"] = len(selected & evidence) / len(evidence) if evidence else None
            state["all_evidence_recall"] = int(evidence <= selected) if evidence else None
            if judgments is not None:
                state["correct"] = judgments[row["index"]][f"{view}_judge_correct"]
            states.append(state)
        prepared.append({**row, "states": states})
    return summarize_qa_groups(prepared, summarize)


def print_grid(overall):
    print(f"n={overall['samples']}  off = ignore M9")
    print("cap     M9   Judge      EM      F1    ECR  rounds  chunks   at cap  gains/losses  halt R0…")
    for row in overall["policies"]:
        threshold = "off" if row["threshold"] is None else f"{row['threshold']:g}"
        judge = changes = "-"
        if "judge_acc" in row:
            judge = f"{row['judge_acc']:.2%}"
            changes = f"+{row['judge_gains']}/-{row['judge_losses']}"
        rates = " ".join("-" if r["halt_rate"] is None else f"{r['halt_rate']:.1%}" for r in row["by_round"][:-1])
        print(
            f"{row['budget']:3} {threshold:>6} {judge:>7} {row['em']:7.2%} {row['f1']:7.2%} "
            f"{row['ecr']:6.2f} {row['avg_rounds']:7.2f} {row['avg_expanded_chunks']:7.2f} "
            f"{row['budget_reached_rate']:7.2%}  {changes}  {rates}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", help="替换默认阈值列表，始终保留原阈值")
    args = parser.parse_args(argv)
    if args.thresholds and not all(0 <= value <= 1 for value in args.thresholds):
        parser.error("thresholds must be in [0, 1]")
    for directory in args.run_dir:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if summary["task"] != "qa_halting_grid":
            raise ValueError(f"{directory}: expected a halting grid evaluation")
        print(directory)
        judge_summary = directory / "judge_summary.json"
        judge = json.loads(judge_summary.read_text(encoding="utf-8")) if judge_summary.exists() else None
        if args.thresholds is None:
            print_grid((judge or summary)["overall"])
            continue
        details_path = directory / "details.jsonl"
        judgments = None
        if judge is not None:
            if judge["details_sha256"] != hashlib.sha256(details_path.read_bytes()).hexdigest():
                raise ValueError(f"{directory}: inconsistent Judge inputs")
            judgments = {
                row["index"]: row for row in read_qa_rows(directory / "judge_details.jsonl")
            }
        result = summarize_grid(read_qa_rows(details_path), summary, judgments, args.thresholds)
        print_grid(result["overall"])


if __name__ == "__main__":
    main()
