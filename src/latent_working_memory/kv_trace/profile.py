"""只根据训练问题上的分布扰动，冻结等规模干预层与保留逐头选择的层。"""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def contrast(metrics):
    # 在三个条件上让低敏感对照付出更高代价。用和近似多层干预，独立评估实测其影响。
    triples = np.array(list(combinations(range(len(metrics)), 3)))
    sums = metrics[triples].sum(1)
    ranked = np.argsort(sums[:, 0], kind="stable")
    trip = triples[ranked]
    vals = sums[ranked]
    best = 0.0
    choice = None
    for j in reversed(range(len(trip))):
        if vals[j, 0] - vals[0, 0] <= best:
            break
        if vals[j, 1] <= 0:
            continue
        controls = (vals[:j, 1:] >= vals[j, 1:] * np.array([1.1, 1.1, 1.02])).all(1)
        for k in np.flatnonzero(controls):
            if vals[j, 0] - vals[k, 0] <= best:
                break
            if not set(trip[j]) & set(trip[k]):
                best = float(vals[j, 0] - vals[k, 0])
                choice = {
                    "sensitive": trip[j].tolist(),
                    "control": trip[k].tolist(),
                    "sensitive_sum": vals[j].tolist(),
                    "control_sum": vals[k].tolist(),
                }
                break
    if choice is None:
        raise ValueError("没有符合约束的两个三层集合")
    return choice


def profile(path):
    plan = json.loads((path / "plan.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    if (
        plan["study"] != "single-layer-alignment"
        or plan["split"] != "train"
        or plan["questions"] != summary["pairs"]
    ):
        raise ValueError("只从完整的无标签训练题定位实验选择层")
    data = summary["means"]
    fields = ["js", "mass_loss", "score_loss", "changed"]
    out = {
        "model": plan["model"],
        "seed": plan["seed"],
        "budget": plan["budget"],
        "count": plan["questions"],
        "fields": fields,
    }
    for kind in ("shift", "share"):
        metrics = np.array(
            [[data[f"{kind}_{i}"][v] for v in fields] for i in range(len(data) // 2)]
        )
        out[kind + "_js_rank"] = np.argsort(-metrics[:, 0], kind="stable").tolist()
        out[kind + "_mass_rank"] = np.argsort(-metrics[:, 1], kind="stable").tolist()
        if kind == "shift":
            out.update(contrast(metrics))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected = profile(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n")
    print(selected["model"], selected["sensitive"], "vs", selected["control"], args.output)


if __name__ == "__main__":
    main()
