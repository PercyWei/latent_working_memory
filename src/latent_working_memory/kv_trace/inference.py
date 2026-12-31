"""对齐干预的分簇估计。MuSiQue 的任意重复子问题保持在同一个簇中。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .statistics import MODELS, bootstrap, compare, completed, values


def clusters(rows):
    if "longbench_subset" in rows[0]:
        return [r["document_id"] for r in rows]
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    parts = [r["id"].split("__")[1].split("_") for r in rows]
    for sub in parts:
        for other in sub[1:]:
            parent[root(other)] = root(sub[0])
    return [root(sub[0]) for sub in parts]


def sign_test(diff, groups):
    """簇独立、零假设下簇内差值可整体反号时的双侧随机化检验。"""
    bins = np.unique(groups, return_inverse=True)[1]
    block = np.bincount(bins, weights=diff)
    observed = abs(block.sum())
    rng = np.random.default_rng(77333)
    ge = 0
    for _ in range(100):
        sign = rng.integers(0, 2, (1000, len(block)), dtype=np.int8) * 2 - 1
        ge += np.count_nonzero(abs((sign * block).sum(1)) >= observed - 1e-10)
    return float((ge + 1) / 100001)


def holm(results, field):
    ranks = sorted((stats[field]["p"], model) for model, stats in results.items())
    prev = 0.0
    for i, (p, name) in enumerate(ranks):
        prev = min(1.0, max(prev, p * (len(ranks) - i)))
        results[name][field]["holm"] = prev


def analyze(path):
    rows = completed(path)
    groups = clusters(rows)
    sizes = Counter(groups)
    out = {
        "questions": len(rows),
        "clusters": len(sizes),
        "largest_cluster": max(sizes.values()),
    }
    sensitive, control = "head_swap_sensitive", "head_swap_control"
    for label, a, b in [
        ("H1", "head", "head_swap"),
        ("H2", control, sensitive),
        ("restore", "head_restore_sensitive", "head_restore_control"),
        ("head_to_full", "head", "full"),
        ("head_to_layer", "head", "layer"),
        ("reverse", "head", "head_reverse"),
        ("shift", "head", "head_shift"),
        ("share_js_mass", "share_js", "share_mass"),
        ("share_js_middle", "share_js", "share_middle"),
    ]:
        x, y = values(rows, a, "f1"), values(rows, b, "f1")
        measure = compare(x, y, groups)
        if label in ("H1", "H2"):
            measure["p"] = sign_test(x - y, groups)
            measure["unclustered"] = bootstrap(x - y)[0]
            measure["by_hops"] = {}
            if "longbench_subset" not in rows[0]:
                hops = np.array([int(r["id"][0]) for r in rows])
                for k in (2, 3, 4):
                    use = hops == k
                    if use.any():
                        measure["by_hops"][k] = compare(x[use], y[use], np.asarray(groups)[use])
        out[label] = measure
    harder = np.ones(len(rows), dtype=bool)
    meets = harder.copy()
    for key in ("attention", "score_mass", "changed"):
        baseline = 0.0 if key == "changed" else values(rows, "head", key)
        factor = 1 if key == "changed" else -1
        x, y = [factor * (values(rows, policy, key) - baseline) for policy in (control, sensitive)]
        threshold = 1.02 if key == "changed" else 1.10
        out[key] = {
            "cost": compare(x, y, groups),
            "above_threshold": bootstrap(x - y * threshold, groups)[0],
        }
        harder &= x > y
        meets &= x >= y * threshold
    for name, mask in (("costlier", harder), ("threshold", meets)):
        if mask.any():
            out[name] = compare(
                values(rows, control, "f1")[mask],
                values(rows, sensitive, "f1")[mask],
                np.asarray(groups)[mask],
            )
    return out


def cycle_effects(path):
    rows = completed(path)
    groups = clusters(rows)
    active = np.array([row["active"] for row in rows])
    out = {
        "clusters": len(set(groups)),
        "questions": len(rows),
        "mean_active": float(active.mean()),
        "no_change": int(sum(active == 0)),
    }
    for key in ("f1", "em", "done", "attention", "score_mass", "changed"):
        left = values(rows, "head_control", key)
        right = values(rows, "head_sensitive", key)
        if key == "changed" and (left != right).any():
            raise ValueError("轮换位置数未匹配")
        if key in ("attention", "score_mass"):
            baseline = values(rows, "head", key)
            if (baseline - left + 1.0e-6 < 1.02 * (baseline - right)).any():
                raise ValueError("轮换损失的顺序与预设不一致")
        out[key] = compare(left, right, groups)
        if key == "f1":
            out[key]["p"] = sign_test(left - right, groups)
    return out


def soft_effects(path):
    rows = completed(path)
    groups = clusters(rows)
    target = values(rows, "sensitive", "f1")
    original = values(rows, "routed", "slots")
    used = values(rows, "sensitive", "slots")
    soft = values(rows, "soft", "slots")
    if not np.array_equal(2 * used, original + soft):
        raise ValueError("半数层的实际预算不符")
    out = {
        "questions": len(rows),
        "clusters": len(set(groups)),
        "fraction_saved": float(1 - used.sum() / original.sum()),
        "logical_prefix_mib": float(values(rows, "sensitive", "prefix_mib").mean()),
        "both_views_s_per_question": float(
            np.mean([r["prepare_both_views_s_per_question"] for r in rows])
        ),
    }
    for policy in rows[0]["results"]:
        if policy == "sensitive":
            continue
        if policy not in (
            "soft",
            "routed",
            "quarter",
            "three_quarters",
            "block_before",
            "block_after",
        ):
            if not np.allclose(used, values(rows, policy, "slots"), rtol=0, atol=1e-6):
                raise ValueError(f"对照超出目标预算 {policy}")
        other = values(rows, policy, "f1")
        out[policy] = compare(target, other, groups)
        if policy in ("control", "block_matched", "routed"):
            out[policy]["p"] = sign_test(target - other, groups)
    out["within_two_f1"] = out["routed"]["lo"] > -0.02
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("musique", "longbench"), required=True)
    parser.add_argument("--study", choices=("alignment", "cycles", "soft"), default="alignment")
    args = parser.parse_args()
    models = MODELS.copy()
    if args.benchmark == "longbench":
        models.remove("Meta-Llama-3-8B-Instruct")
    stats = {}
    if args.study == "soft":
        models = MODELS[:1]
    for model in models:
        path = args.input if args.study == "soft" else args.input / model
        plan = json.loads((path / "plan.json").read_text())
        if plan["model"] != model:
            raise ValueError(f"模型或评估集错误 {path}")
        if args.study == "soft":
            if (
                plan["study"] != "soft-depth"
                or plan["subset"] == "train"
                or (plan["subset"] in ("hotpotqa", "2wikimqa")) != (args.benchmark == "longbench")
            ):
                raise ValueError("需要软记忆正式评估结果")
            stats[model] = soft_effects(path)
        elif args.study == "cycles":
            if plan["study"] != "cycle-evaluation" or args.benchmark != "musique":
                raise ValueError("需要三循环评估结果")
            stats[model] = cycle_effects(path)
        else:
            if plan["study"] != (
                "longbench-alignment" if args.benchmark == "longbench" else "alignment"
            ):
                raise ValueError("需要对齐干预结果")
            stats[model] = analyze(path)
    if args.study == "alignment":
        for key in ("H1", "H2"):
            holm(stats, key)
    elif args.study == "cycles":
        holm(stats, "f1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(args.benchmark, len(stats), "models", args.output)


if __name__ == "__main__":
    main()
