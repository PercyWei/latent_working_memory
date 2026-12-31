"""从三头循环的方向差反推头对代价，分别在留出问题和留出三元组上验证。"""

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from .recipient_profile import cycle_table
from .statistics import MODELS


def projector(heads):
    # 上三角边 (a,b) 的系数对应把 b 的选位给 a 与相反方向的代价差。
    edges = {p: i for i, p in enumerate(combinations(range(heads), 2))}
    t = np.zeros((comb(heads, 3), len(edges)))
    for row, (a, b, c) in zip(t, combinations(range(heads), 3), strict=True):
        row[edges[a, b]] = row[edges[b, c]] = 1
        row[edges[a, c]] = -1
    p = t @ t.T / heads
    if not np.allclose(p @ t, t) or not np.allclose(p @ p, p):
        raise ValueError("三角关系的投影未通过核对")
    # 留出整个三元组，两种方向一并去掉。
    omitted = (p - np.eye(len(p)) * (3 / heads)) / (1 - 3 / heads)
    return p, omitted


def prediction(target, pred):
    # 同时包含每个三元组的两个方向，两者互为相反数，整体均值严格为零。
    actual = np.square(target).sum()
    estimated = np.square(pred).sum()
    return {
        "r2": float(1 - np.square(target - pred).sum() / actual),
        "correlation": float((target * pred).sum() / np.sqrt(actual * estimated)),
        "correct_sign": float((target * pred > 0).mean()),
        "ties": int((target * pred == 0).sum()),
    }


def analyze(path):
    plan, inclusion, data, groups, first = cycle_table(path)
    heads = inclusion.shape[1]
    p, omitted = projector(heads)
    y = data[..., 0] - data[..., 1]
    avg = y.mean(0)
    stats = {
        "model": plan["model"],
        "heads": heads,
        "layers": plan["levels"],
        "questions": len(y),
        "clusters": len(np.unique(groups)),
        "triples_per_layer": len(p),
        "rank_per_layer": round(np.trace(p)),
        "projection": prediction(avg, avg @ p),
        "leave_triple_out": prediction(avg, avg @ omitted),
        "individual_projection": prediction(y, y @ p),
        "individual_leave_triple_out": prediction(y, y @ omitted),
    }
    for name, fit in [("a_to_b", first), ("b_to_a", ~first)]:
        source, target = y[fit].mean(0), y[~fit].mean(0)
        stats[name] = {
            "lookup": prediction(target, source),
            "projection": prediction(target, source @ p),
            "leave_triple_out": prediction(target, source @ omitted),
        }
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {name: analyze(args.input / name) for name in MODELS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, stats in result.items():
        scores = [stats["projection"]["r2"], stats["leave_triple_out"]["r2"]]
        for split in ("a_to_b", "b_to_a"):
            scores.extend(d["r2"] for d in stats[split].values())
        print(name, *(f"{x:.3f}" for x in scores))
    print(args.output)


if __name__ == "__main__":
    main()
