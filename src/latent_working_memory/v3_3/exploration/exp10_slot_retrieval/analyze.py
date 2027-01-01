"""按冻结的两组主比较计算配对区间、随机化检验和 Holm 校正。"""

from collections import Counter, defaultdict
from itertools import product
import json
from statistics import fmean

import numpy as np

from benchmarks.io import write_json
from benchmarks.scoring import score_locomo

from . import ROOT

LOCOMO = ("locomo-sdcc8-native", "locomo-lclm8-native")
LME = ("lme-sdcc8-block", "lme-lclm8-native")
GUARDS = ("guard-sdcc8-block", "guard-lclm8-native")
TRANSFER = ("locomo-sdcc8-block", "locomo-lp4-native")


def _predictions(node, prefix=""):
    """路径保留完整层级，如 lengths/4096/generation/GL。"""
    for name, child in node.items():
        if name == "generation":
            if not child:
                raise ValueError(f"empty generation at {prefix}")
            for condition, result in child.items():
                yield f"{prefix}generation/{condition}", result["prediction"]
        elif isinstance(child, dict):
            if name in ("lengths", "placements") and (
                not child or any("generation" not in trial for trial in child.values())
            ):
                raise ValueError(f"incomplete generation at {prefix}{name}")
            yield from _predictions(child, f"{prefix}{name}/")


def read_run(name):
    directory = ROOT / "eval" / name
    plan = json.loads((directory / "plan.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    with (directory / "details.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    ids = [r["id"] for r in rows]
    if ids != plan["question_ids"] or len(set(ids)) != summary["n"] or len(ids) != len(set(ids)):
        raise ValueError(f"{name} does not cover its planned questions exactly once")
    return plan, summary, rows


def recall(row, name, k=4):
    selected = row["rank"][name][:k]
    return fmean(i in selected for i in row["centers"])


def recall_by_half(rows):
    """交叉读出后的分层统计。同一题落在两半的标注分别先在题内平均。"""
    result = {}
    for half in (0, 1):
        groups = []
        for r in rows:
            centers = [i for i in r["centers"] if (2 * i + 1 >= r["n_blocks"]) == half]
            if centers:
                groups.append((r["generation"], centers))
        result[("early", "late")[half]] = {
            "n": len(groups),
            **{
                method: fmean(
                    fmean(i in y[method]["blocks"] for i in centers) for y, centers in groups
                )
                for method in ("GG", "LL")
            },
        }
    return result


def paired(documents, delta):
    """保留题目权重。一次抽中某段对话时纳入该对话的全部题目。"""
    _, index, counts = np.unique(documents, return_inverse=True, return_counts=True)
    sums = np.bincount(index, weights=delta)
    n = len(sums)
    rng = np.random.default_rng(42)
    draw = rng.integers(n, size=(10000, n))
    samples = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    cutoff = abs(sums.sum()) - 1e-12
    if n <= 16:
        signed = np.array(list(product((-1, 1), repeat=n))) @ sums
        p = float(np.mean(abs(signed) >= cutoff))
    else:
        hits = 0
        for _ in range(100):
            signs = 2 * rng.integers(2, size=(1000, n), dtype=np.int8) - 1
            hits += np.count_nonzero(abs(signs @ sums) >= cutoff)
        p = (hits + 1) / 100001
    return {
        "n": len(delta),
        "clusters": n,
        "delta": fmean(delta),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "p": p,
        "clusters_won": int((sums > 0).sum()),
        "clusters_lost": int((sums < 0).sum()),
        "wins": sum(x > 0 for x in delta),
        "losses": sum(x < 0 for x in delta),
    }


def main_tests(runs, names, controls, metric):
    tests = []
    for name in names:
        rows = runs[name][2]
        if metric == "recall4":
            rows = [r for r in rows if r["centers"]]
        for control in controls:
            if metric == "recall4":
                delta = [recall(r, "fine") - recall(r, control) for r in rows]
            else:
                delta = [
                    r["generation"]["fine"]["f1"] - r["generation"][control]["f1"] for r in rows
                ]
            tests.append(
                {
                    "run": name,
                    "metric": metric,
                    "control": control,
                    **paired([r["doc"] for r in rows], delta),
                }
            )
    holm(tests)
    return tests


def holm(tests):
    maximum = 0.0
    for i, row in enumerate(sorted(tests, key=lambda r: r["p"])):
        maximum = max(maximum, min(1.0, row["p"] * (len(tests) - i)))
        row["holm"] = maximum


def audit(plan, summary, rows):
    k = plan["k"]
    for r in rows:
        if set(r["generation"]) != set(plan["decode"]):
            raise ValueError(f"missing condition for {r['id']}")
        for name, y in r["generation"].items():
            if name in r["rank"] and y["blocks"] != sorted(r["rank"][name][:k]):
                raise ValueError(f"rank/replay mismatch: {r['id']}/{name}")
            if y["blocks"] is not None and (
                len(y["blocks"]) != k
                or sorted(set(y["blocks"])) != y["blocks"]
                or not 0 <= min(y["blocks"]) <= max(y["blocks"]) < r["n_blocks"]
            ):
                raise ValueError(f"invalid block budget: {r['id']}/{name}")
            if plan["split"] == "locomo":
                independent = score_locomo(y["prediction"], r["reference"], int(r["category"]))
                if abs(independent - y["f1"]) > 1e-10:
                    raise ValueError(f"incorrect F1: {r['id']}/{name}")
        if "omit" in r["generation"]:
            blocked = set(i for group in r["overlap"] for i in group)
            if not blocked.isdisjoint(r["generation"]["omit"]["blocks"]):
                raise ValueError(f"omit still uses labeled evidence: {r['id']}")
    if "mismatch" in plan["decode"]:
        actual, shifted = [
            Counter((r["doc"], tuple(r["generation"][method]["blocks"])) for r in rows)
            for method in (plan["primary"], "mismatch")
        ]
        if actual != shifted:
            raise ValueError("mismatch changed selected block frequencies")
    for name, metrics in summary["generation"].items():
        for key, value in metrics.items():
            if abs(fmean(r["generation"][name][key] for r in rows) - value) > 1e-10:
                raise ValueError(f"inconsistent metric: {name}/{key}")
    for name, metrics in summary["retrieval"].items():
        if metrics:
            independent = fmean(recall(r, name) for r in rows if r["centers"])
            if abs(independent - metrics["recall4"]) > 1e-10:
                raise ValueError(f"inconsistent retrieval: {name}")


def breakdown(plan, summary, rows):
    groups = defaultdict(list)
    score = "f1" if plan["split"] == "locomo" else "token_f1"
    for r in rows:
        groups["all"].append(r)
        groups[r["category"]].append(r)
        if plan["split"] == "locomo":
            groups[r["doc"]].append(r)
        if r["centers"]:
            ratio = recall(r, "fine")
            groups["all_hit" if ratio == 1 else "miss" if not ratio else "partial"].append(r)
    result = {}
    for group, items in groups.items():
        valid = [r for r in items if r["centers"]]
        result[group] = {
            "n": len(items),
            "labeled": len(valid),
            "r4": {m: fmean(recall(r, m) for r in valid) for m in summary["retrieval"]}
            if valid
            else {},
            score: {
                m: fmean(r["generation"][m][score] for r in items) for m in summary["generation"]
            },
        }
    return {
        "groups": result,
        "mean_tokens": fmean(r["tokens"] for r in rows),
        "mean_blocks": fmean(r["n_blocks"] for r in rows),
        "read_fraction": fmean(r["generation"]["fine"]["slots"] / r["memory_slots"] for r in rows),
    }


def main():
    names = (*LOCOMO, *LME, *GUARDS, *TRANSFER)
    runs = {name: read_run(name) for name in names}
    for name, (plan, summary, rows) in runs.items():
        audit(plan, summary, rows)
        print(f"{name}: {len(rows)} questions, {summary['labeled']} labeled")
    for group, n in [(LOCOMO + TRANSFER, 1540), (LME, 350), (GUARDS, 30)]:
        expected = set(runs[group[0]][0]["question_ids"])
        if len(expected) != n or any(
            set(runs[name][0]["question_ids"]) != expected for name in group
        ):
            raise ValueError(f"incomplete or unmatched target set for {group}")
    pool = json.loads((ROOT.parent / "pools/common-a120-g30.json").read_text())
    if set(pool["answerable"]) & set(runs[LME[0]][0]["question_ids"]):
        raise ValueError("overlap with exploratory pool")
    if set(pool["guards"]) != set(runs[GUARDS[0]][0]["question_ids"]):
        raise ValueError("incorrect abstention set")
    tests = main_tests(runs, LOCOMO, ("full", "random", "mismatch"), "f1")
    tests += main_tests(runs, LME, ("mean", "pooled", "bm25"), "recall4")
    output = ROOT / "report"
    output.mkdir(exist_ok=True)
    write_json(output / "paired.json", tests)
    write_json(output / "breakdown.json", {name: breakdown(*runs[name]) for name in names})
    for t in tests:
        print(t["run"], t["control"], f"{t['delta']:+.4f}", t["ci95"], t["holm"])


if __name__ == "__main__":
    main()
