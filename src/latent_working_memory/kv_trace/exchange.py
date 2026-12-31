"""仅在全词表单跳表现相近的方案中寻找一次 A/B 互换。"""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .contrast import task_hits
from .statistics import completed


def changes(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]


def select_exchange(path):
    plan = json.loads((path / "plan.json").read_text())
    design = (
        plan["order"],
        plan["seed"],
        plan["quartets"],
        plan["records"],
        plan["target"],
        plan["readout"],
        plan["anchor"],
    )
    if design != ("ab", 120501, 64, 24, "color", "label", "joint"):
        raise ValueError("仅在固定的发现题上选择互换方案")
    base = plan["neighbor_of"]
    rows = completed(path)
    results = {}
    for mask in rows[0]["results"]:
        if set(mask) != {"A", "B"} or len(changes(base, mask)) > 2:
            continue
        hits = np.array([task_hits(row, mask) for row in rows])
        direct, first, last = hits.transpose(1, 0, 2)
        joint = first & last
        performance = np.array([first.mean(), last.mean(), joint.mean()])
        if min(performance[:2]) >= 0.65 and performance[2] >= 0.50:
            results[mask] = direct.astype(float), joint, performance
    matches = []
    for a, b in combinations(results, 2):
        altered = changes(a, b)
        if len(altered) != 2:
            continue
        da, sa, pa = results[a]
        db, sb, pb = results[b]
        common = sa & sb
        if abs(pa - pb).max() > 0.03 or common.mean() < 0.4:
            continue
        effect = ((da - db) * common).mean()
        if effect < 0:
            a, b = b, a
            da, db = db, da
            effect = -effect
        if effect > 0 and da.mean() > db.mean():
            matches.append(
                (-float(effect), -float(da.mean() - db.mean()), float(abs(pa - pb).sum()), a, b)
            )
    summary = {
        "model": plan["model"],
        "base": base,
        "eligible": len(results),
        "matched_count": len(matches),
    }
    if matches:
        gain, diff, _, high, low = min(matches)
        summary["matched"] = {
            "high": high,
            "low": low,
            "layers": changes(high, low),
            "high_isolated": results[high][2].tolist(),
            "low_isolated": results[low][2].tolist(),
            "common": float((results[high][1] & results[low][1]).mean()),
            "direct_gain": -diff,
            "joint_contribution": -gain,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = select_exchange(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
