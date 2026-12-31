"""固定模型的所有层，按题目簇评估校准排序对干预结果的预测。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .inference import clusters
from .statistics import MODELS, bootstrap, completed, pair, values


POLICY = ("js", "mass_loss", "score_loss", "changed", "flip")
CONTROLS = (
    "local",
    "relative",
    "last",
    "no_attention",
    "no_mlp",
    "shift_v",
    "noise_003",
    "noise_010",
    "answer_nll",
    "first_nll",
    "direct_kl",
)
SIGNALS = (*POLICY, *CONTROLS)


def calibration(rows, controls):
    pair(rows, controls)
    layers = len(rows[0]["results"]) // 2
    return np.array(
        [
            [[r["results"][f"shift_{i}"][key] for i in range(layers)] for key in POLICY]
            + [[c["results"][str(i)][key] for i in range(layers)] for key in CONTROLS]
            for r, c in zip(rows, controls, strict=True)
        ]
    )


def ranks(x, local):
    order = rankdata(x, axis=-1)
    order -= order.mean(-1, keepdims=True)
    if local:
        # 每连续四层为一组。去掉组间的平均秩差后，保留组内差异。
        block = order.reshape(*order.shape[:-1], -1, 4)
        block -= block.mean(-1, keepdims=True)
    scale = np.linalg.norm(order, axis=-1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("所有层的秩相同")
    return order / scale


def samples(data, groups, rng):
    bins = np.unique(groups, return_inverse=True)[1]
    counts = np.bincount(bins)
    grouped = np.zeros((len(counts), *data.shape[1:]))
    np.add.at(grouped, bins, data)
    for _ in range(50):
        draws = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=200)
        means = (draws @ grouped.reshape(len(counts), -1)) / (draws @ counts)[:, None]
        yield means.reshape(len(draws), *data.shape[1:])


def estimate(x, xgroups, y, ygroups, local=False):
    """x 与 y 分属互不重叠的样本。校准指标与每个目标均在同一层上配对。"""
    base = ranks(x.mean(0), local)

    def effects(a, b):
        rho = a @ b.swapaxes(-1, -2)
        return np.concatenate([rho, rho[..., :1, :] - rho[..., 1:, :]], axis=-2)

    point = effects(base, ranks(y.mean(0), local))
    fixed, both = [], []
    rng = np.random.default_rng(87171)
    for train, test in zip(samples(x, xgroups, rng), samples(y, ygroups, rng), strict=True):
        target = ranks(test, local)
        fixed.append(effects(base, target))
        both.append(effects(ranks(train, local), target))
    lo, hi = np.quantile(np.concatenate(fixed), [0.025, 0.975], axis=0)
    lo_all, hi_all = np.quantile(np.concatenate(both), [0.025, 0.975], axis=0)
    names = [*SIGNALS, *("js_minus_" + key for key in SIGNALS[1:])]
    return [
        {
            key: {
                "rho": float(point[j, i]),
                "lo": float(lo[j, i]),
                "hi": float(hi[j, i]),
                "joint_lo": float(lo_all[j, i]),
                "joint_hi": float(hi_all[j, i]),
            }
            for j, key in enumerate(names)
        }
        for i in range(point.shape[1])
    ]


def cross_reader(root):
    hard = sorted(completed(root / "localize64" / MODELS[0]), key=lambda r: r["id"])
    soft = sorted(completed(root / "soft-train"), key=lambda r: r["id"])
    pair(hard, soft)
    if any(a["question"] != b["question"] for a, b in zip(hard, soft, strict=True)):
        raise ValueError("不同读者的校准问题不匹配")
    controls = sorted(completed(root / "controls64" / MODELS[0]), key=lambda r: r["id"])
    x = calibration(hard, controls)
    y = np.array([[r["results"][str(i)]["damage"] for i in range(x.shape[-1])] for r in soft])
    groups = np.array(clusters(hard))
    g = np.unique(groups)
    np.random.default_rng(20270103).shuffle(g)
    side = np.isin(groups, g[::2])
    order = np.argsort(-x.mean(0), axis=1)
    depth = np.argsort(-y.mean(0))
    result = {
        "n": len(hard),
        "layers": int(x.shape[-1]),
        "soft_damage": y.mean(0).tolist(),
        "signals": dict(zip(SIGNALS, x.mean(0).tolist(), strict=True)),
        "full_rho": dict(
            zip(SIGNALS, (ranks(x.mean(0), False) @ ranks(y.mean(0), False)).tolist(), strict=True)
        ),
        "full_overlap_half": {
            key: len(set(o[:18]) & set(depth[:18])) for key, o in zip(SIGNALS, order, strict=True)
        },
    }
    for name, train in [("a_to_b", side), ("b_to_a", ~side)]:
        result[name] = {
            "hard_n": int(train.sum()),
            "hard_clusters": len(set(groups[train])),
            "soft_n": int((~train).sum()),
            "soft_clusters": len(set(groups[~train])),
        }
        for key, local in [("rank", False), ("within_four", True)]:
            result[name][key] = estimate(
                x[train], groups[train], y[~train, None, :], groups[~train], local
            )[0]
    return result


def layer_sweep(root, model):
    train = completed(root / "localize64" / model)
    reference = root / "alignment-dev64" / model
    align = completed(reference)
    profile = json.loads((reference / "plan.json").read_text())["profile"]
    test = completed(root / "sweep-dev64" / model)
    pair(test, align)
    for row, ref in zip(test, align, strict=True):
        if any(
            row["results"]["head"][k] != v
            for k, v in ref["results"]["head"].items()
            if k in ("prediction", "slots", "f1", "done")
        ):
            raise ValueError(f"两次逐头基线不一致 {model} {row['id']}")
    x = calibration(train, completed(root / "controls64" / model))
    depth = x.shape[-1]
    keys = ("f1", "answer_changed", "first_changed", "em", "done")
    measured = np.stack(
        [np.stack([values(test, f"shift_{i}", key) for i in range(depth)], axis=1) for key in keys],
        axis=1,
    )
    for j in (0, 3, 4):
        measured[:, j] = values(test, "head", keys[j])[:, None] - measured[:, j]
    groups = clusters(test)
    stats = estimate(x, clusters(train), measured[:, :3], groups)
    out = {
        "n": len(test),
        "clusters": len(set(groups)),
        "layers": depth,
        "signals": dict(zip(SIGNALS, x.mean(0).tolist(), strict=True)),
        "observed": dict(zip(keys, measured.mean(0).tolist(), strict=True)),
        "rank": dict(zip(keys[:3], stats, strict=True)),
        "layer_damage": bootstrap(measured[:, 0], groups),
    }
    for mode in ["sensitive", "control"]:
        combined = values(align, "head", "f1") - values(align, "head_swap_" + mode, "f1")
        added = measured[:, 0, profile[mode]].sum(1)
        out[mode] = {
            "layers": profile[mode],
            "combined": float(combined.mean()),
            "sum": float(added.mean()),
            "interaction": bootstrap(combined - added, groups)[0],
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", choices=("transfer", "sweep"), required=True)
    args = parser.parse_args()
    if args.study == "transfer":
        stats = cross_reader(args.input)
    else:
        stats = {m: layer_sweep(args.input, m) for m in MODELS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(args.study, args.output)


if __name__ == "__main__":
    main()
