"""仅从 AB 表序的发现样本选取单跳对比表现接近的两个等预算层序。"""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from .statistics import MODELS, completed, values


def choose(path):
    rows = completed(path)
    plan = json.loads((path / "plan.json").read_text())
    if (plan["order"], plan["anchor"], plan["seed"], len(rows)) != ("ab", "joint", 97601, 48):
        raise ValueError("只能用固定的 AB 发现集筛选层序")
    stats = {}
    for key in rows[0]["results"]:
        if set(key) != {"A", "B"}:
            continue
        a = values(rows, key, "first_prefer")
        b = values(rows, key, "last_prefer")
        if min(a.mean(), b.mean()) < 0.80:
            continue
        stats[key] = np.array(
            [
                a.mean(),
                b.mean(),
                (a * b).mean(),
                values(rows, key, "first_margin").mean(),
                values(rows, key, "last_margin").mean(),
                values(rows, key, "chain_prefer").mean(),
            ]
        )
    matched = []
    dominated = []
    for high, low in permutations(stats, 2):
        delta = stats[high] - stats[low]
        if delta[-1] <= 0:
            continue
        changes = sum(x != y for x, y in zip(high, low, strict=True))
        score = (-delta[-1], changes, abs(delta[:3]).sum(), high, low)
        if abs(delta[:3]).max() <= 0.05:
            matched.append(score)
        if np.all(delta[:5] <= 0):
            dominated.append(score)
    out = {"eligible": len(stats)}
    for label, candidates in [("matched", matched), ("dominated", dominated)]:
        out[label + "_count"] = len(candidates)
        if candidates:
            _, changes, _, high, low = min(candidates)
            out[label] = {
                "high": high,
                "low": low,
                "different_layers": changes,
                "high_metrics": stats[high].tolist(),
                "low_metrics": stats[low].tolist(),
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = choose(args.input / args.model / "ab_joint")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.model}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.model, result["eligible"], "eligible", path)


if __name__ == "__main__":
    main()
