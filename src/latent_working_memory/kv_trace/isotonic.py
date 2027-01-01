"""同一问题和副本下，只看保留分数的单调函数在已测分配上的最小最大误差。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .inference import clusters
from .statistics import MODELS, bootstrap, completed, pair, values


def panel(rows, names, features):
    def matrix(field):
        return np.column_stack([values(rows, k, field) for k in names])

    y = matrix("f1")
    ended = matrix("done").astype(bool)
    complete = ended[:, :, None] & ended[:, None, :]
    score_gap = y[:, :, None] - y[:, None, :]
    by = {k: matrix(key) for k, key in features.items()}
    order = {k: x[:, :, None] <= x[:, None, :] for k, x in by.items()}
    pairs = np.triu_indices(len(names), 1)
    stats = {}
    for label in ("fixed", *features, *(("AS", "RT", "ASRT") if "T" in by else ())):
        precedes = np.ones_like(complete)
        if label != "fixed":
            for key in label:
                precedes &= order[key]
        gap = np.where(precedes, score_gap, 0.0)
        bound = 0.5 * gap.max(axis=(1, 2))
        # 下包络能同时达到所有点的误差上界，包括完全相同的分数。
        lower = np.where(precedes, y[:, :, None] - bound[:, None, None], 0.0).max(1)
        if (np.abs(np.maximum(lower, 0) - y) > bound[:, None] + 1e-12).any():
            raise ValueError("L∞ 保序回归上下界不符")
        comparable = precedes | precedes.transpose(0, 2, 1)
        stats[label] = bound
        stats[label + "_finished"] = 0.5 * np.where(complete, gap, 0).max(axis=(1, 2))
        stats[label + "_comparable"] = comparable[:, pairs[0], pairs[1]].mean(1)
    difference = by["A"][:, None, :] - by["A"][:, :, None]
    reversal = complete & (matrix("em")[:, :, None] == 1) & (y[:, None, :] == 0)
    stats["small"] = (reversal & (difference >= 0.001)).any(axis=(1, 2))
    large = difference >= 0.01
    stats["large"] = (reversal & large).any(axis=(1, 2))
    # 前两项固定为同一副本下的原配和交叉分配。两个方向共用同一对照分母。
    i, j = (0, 1), (1, 0)
    selected = large[:, i, j] & complete[:, i, j]
    contrast = dict(
        conditions=names[:2],
        finished=int(complete[:, 0, 1].sum()),
        separated=int(selected.sum()),
        lower_exact=int((selected & reversal[:, i, j]).sum()),
        higher_exact=int((selected & reversal[:, j, i]).sum()),
    )
    stats["gain"] = stats["fixed"] - stats["A"]
    groups = clusters(rows)
    intervals = bootstrap(np.column_stack(list(stats.values())), groups)
    return dict(
        questions=len(rows),
        clusters=len(set(groups)),
        conditions=names,
        fixed_pair=contrast,
        small_count=int(stats["small"].sum()),
        large_count=int(stats["large"].sum()),
        **dict(zip(stats.keys(), intervals, strict=True)),
    )


def report(path):
    rows = completed(path)
    if path.parent.name == "budgets-dev":
        out = {}
        for source in ("question", "replay"):
            for k in (64, 256):
                labels = ["head", "cross", "swap", "random"]
                if k == 256:
                    labels.extend(("sensitive", "control"))
                prefix = f"{source}_{k}"
                out[prefix] = panel(rows, [prefix + "_" + s for s in labels], {"A": "attention"})
        return out
    original = completed(path.parents[1] / "budgets-dev" / path.name)
    pair(rows, original)
    for r, s in zip(rows, original, strict=True):
        a, b = r["results"]["RR"], s["results"]["replay_256_head"]
        if any(a[k] != b[k] for k in ("prediction", "done", "attention", "question_fraction")):
            raise ValueError(f"原配的题后评分与 P33 不同 {r['id']}")
    names = ["RR", "RT", "raw", "smooth", "rank", "minimax"]
    features = {"A": "attention", "S": "question_fraction", "R": "replay", "T": "template"}
    return {"template_256": panel(rows, names, features)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.name not in {"budgets-dev", "template-dev"}:
        parser.error("只分析完整复述与模板实验")
    out = {}
    for model in MODELS:
        out[model] = report(args.input / model)
        print(model, " ".join(out[model]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
