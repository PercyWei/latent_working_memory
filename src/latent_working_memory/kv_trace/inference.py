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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("musique", "longbench"), required=True)
    args = parser.parse_args()
    models = MODELS.copy()
    if args.benchmark == "longbench":
        models.remove("Meta-Llama-3-8B-Instruct")
    stats = {}
    for model in models:
        path = args.input / model
        plan = json.loads((path / "plan.json").read_text())
        if plan["model"] != model or (plan["study"] == "longbench-alignment") != (
            args.benchmark == "longbench"
        ):
            raise ValueError(f"模型或评估集错误 {path}")
        stats[model] = analyze(path)
    for key in ("H1", "H2"):
        holm(stats, key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(args.benchmark, len(stats), "models", args.output)


if __name__ == "__main__":
    main()
