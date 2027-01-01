"""原文证据从未完全离开缓存时，改变每层的头分配有何影响。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .inference import add_diagnostics, clusters
from .statistics import MODELS, compare, completed, values


def effect(rows, groups, a, b):
    x, y = (values(rows, k, "f1") for k in (a, b))
    result = compare(x, y, groups)
    add_diagnostics(result, rows, a, b, x, y, groups)
    result["clusters"] = len(set(groups))
    result["attention"] = compare(
        values(rows, a, "attention"), values(rows, b, "attention"), groups
    )
    return result


def report(path):
    rows = completed(path)
    groups = np.array(clusters(rows))
    out = {}
    for rule, a, b in [("replay", "cross", "head"), ("question", "head", "cross")]:
        key = rule + "_256_"
        hit = values(rows, key + "head", "all_support").astype(bool)
        if not np.array_equal(hit, values(rows, key + "head", "support_union") == 1.0):
            raise ValueError("支撑段完整覆盖标记与比例不符")
        out[rule] = {}
        for stratum, keep in [("covered", hit), ("missing", ~hit)]:
            subset = [r for r, c in zip(rows, keep, strict=True) if c]
            if subset:
                out[rule][stratum] = effect(subset, groups[keep], key + a, key + b)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    estimates = {model: report(args.input / model) for model in MODELS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(estimates, indent=2) + "\n")
    print(len(estimates), "models", args.output)


if __name__ == "__main__":
    main()
