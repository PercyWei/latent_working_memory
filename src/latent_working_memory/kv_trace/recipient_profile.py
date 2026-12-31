"""从两个方向的完整三循环校准表分解层内头效应。"""

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from .inference import clusters
from .statistics import completed


def components(response, inclusion):
    # response 为层 × 三元组 × 方向。每一层内组合均匀，和为零的加性系数有闭式解。
    heads = inclusion.shape[1]
    level = response.mean((1, 2))[:, None]
    triple = response.mean(2)
    beta = (triple @ inclusion / inclusion.sum(0) - level) * (heads - 1) / (heads - 3)
    centered = response - level[:, :, None]
    fit = (beta @ inclusion.T)[:, :, None]
    interaction = triple[:, :, None] - level[:, :, None] - fit
    orientation = response - triple[:, :, None]
    return beta, centered, fit, interaction, orientation


def cycle_table(path):
    plan = json.loads((path / "plan.json").read_text())
    rows = completed(path)
    if (plan["study"], plan["seed"], len(rows)) != ("cycle-calibration", 91301, 128):
        raise ValueError("需要同一批 128 题的三循环校准")
    levels = plan["levels"]
    size = len(rows[0]["results"]) // len(levels)
    heads = next(h for h in range(4, size + 1) if comb(h, 3) * 2 == size)
    inclusion = np.zeros((size // 2, heads))
    for i, tri in enumerate(combinations(range(heads), 3)):
        inclusion[i, list(tri)] = 1
    data = np.array(
        [
            [[r["results"][f"{level}_{j}"]["js"] for j in range(size)] for level in levels]
            for r in rows
        ]
    ).reshape(len(rows), len(levels), -1, 2)
    groups = np.asarray(clusters(rows))
    unique = np.unique(groups)
    np.random.default_rng(181121).shuffle(unique)
    first = np.isin(groups, unique[::2])
    return plan, inclusion, data, groups, first


def decompose(path):
    plan, inclusion, data, groups, first = cycle_table(path)
    beta, y, fit, interaction, orientation = components(data.mean(0), inclusion)
    pieces = np.column_stack([(x**2).mean((1, 2)) for x in (fit, interaction, orientation)])
    total = (y**2).mean((1, 2))
    if not np.allclose(pieces.sum(1), total, atol=1e-13, rtol=0):
        raise ValueError("层内平方和分解不成立")
    result = {
        "model": plan["model"],
        "calibration_commit": plan["commit"],
        "calibration_questions": len(data),
        "levels": plan["levels"],
        "beta": beta.tolist(),
        "parts": ["heads", "triples", "directions"],
        "layer_variance": total.tolist(),
        "layer_fraction": (pieces / total[:, None]).tolist(),
        "fraction": (pieces.sum(0) / total.sum()).tolist(),
    }
    for name, train in [("a_to_b", first), ("b_to_a", ~first)]:
        _, source, add, triple, _ = components(data[train].mean(0), inclusion)
        target = components(data[~train].mean(0), inclusion)[1]
        result[name] = {
            "fit_questions": int(train.sum()),
            "predict_questions": int((~train).sum()),
            "fit_clusters": len(set(groups[train])),
            "predict_clusters": len(set(groups[~train])),
            "r2": {
                key: float(1 - ((target - pred) ** 2).sum() / (target**2).sum())
                for key, pred in [("heads", add), ("triples", add + triple), ("full", source)]
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = decompose(args.input)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["model"], result["fraction"], args.output)


if __name__ == "__main__":
    main()
