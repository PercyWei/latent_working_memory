"""复验固定层序。条件结果保留完整分母；同一组四世界在重采样时始终一起抽取。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .statistics import compare, completed, values


def task_hits(row, key, target="color"):
    a, b = row["candidate_ids"]["office"]
    c, d = row["candidate_ids"][target]
    truth = np.array([[c, d, d, c], [a, a, b, b], [c, d, d, c]])
    return np.array(row["results"][key]["output_ids"]) == truth


def paired(rows, high, low, target="color"):
    metrics = [
        "chain_prefer",
        "first_prefer",
        "last_prefer",
        "chain_margin",
        "first_margin",
        "last_margin",
        "chain",
        "chain_four",
        "serial",
        "serial_four",
        "first",
        "last",
    ]
    out = {m: compare(values(rows, high, m), values(rows, low, m)) for m in metrics}
    both = []
    for mask in [high, low]:
        both.append(values(rows, mask, "first_prefer") * values(rows, mask, "last_prefer"))
    out["both_prefer"] = compare(*both)
    common = (both[0] * both[1]).astype(bool)
    for key in ["chain_prefer", "chain_margin", "chain_four"]:
        if common.any():
            out[key + "_common"] = compare(
                values(rows, high, key)[common], values(rows, low, key)[common]
            )
    hits = np.array([[task_hits(r, m, target) for r in rows] for m in [high, low]])
    serial = hits[:, :, 1, :] & hits[:, :, 2, :]
    mask = serial[0] & serial[1]
    direct = hits[:, :, 0, :]
    out["joint_contribution"] = compare(*((direct & mask[None]).mean(2)))
    out["direct_minus_serial"] = compare(*(direct.astype(float) - serial).mean(2))
    out["common_rate"] = float(mask.mean())
    strict = mask.all(1)
    if strict.any():
        out["common_four"] = compare(*direct[:, strict].all(2))
    uncompressed = np.array([task_hits(r, "full", target) for r in rows]).all(1)
    ok = mask & uncompressed
    if ok.any():
        idx = np.repeat(np.arange(len(rows)), 4)[ok.ravel()]
        out["greedy_full_common"] = compare(direct[0][ok], direct[1][ok], idx)
    if mask.any():
        group = np.repeat(np.arange(len(rows)), 4)[mask.ravel()]
        out["greedy_common"] = compare(hits[0, :, 0, :][mask], hits[1, :, 0, :][mask], group)
        out["greedy_common"]["quartets"] = len(np.unique(group))
    return out


def analyze(path, match, target):
    plan = json.loads((path / "plan.json").read_text())
    rows = completed(path)
    if plan["seed"] in (97601, 120501):
        raise ValueError("确认分析不能复用筛选集")
    stats = {
        "model": plan["model"],
        "source": str(path),
        "count": len(rows),
        "order": plan["order"],
        "readout": plan["readout"],
        "anchor": plan["anchor"],
        "full": {
            k: float(values(rows, "full", k).mean())
            for k in ("chain", "chain_four", "chain_prefer", "serial", "serial_four")
        },
    }
    for label in ("matched", "dominated"):
        if label in match:
            stats[label] = paired(rows, match[label]["high"], match[label]["low"], target)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=("color", "mascot"), default="color")
    args = parser.parse_args()
    out = {}
    for summary in sorted(args.input.glob("*/*/summary.json")):
        model, kind = summary.parts[-3:-1]
        selected = json.loads((args.match / f"{model}.json").read_text())
        out.setdefault(model, {})[kind] = analyze(summary.parent, selected, args.target)
    if not out:
        raise ValueError("没有完整结果")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(len(out), "models", args.output)


if __name__ == "__main__":
    main()
