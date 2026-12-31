"""按配对样本或文章重采样。主结果逐模型列出，避免把同题的多次运行当作独立题。"""

import argparse
import json
from pathlib import Path

import numpy as np


MODELS = [
    "Qwen3-4B-Instruct-2507",
    "Qwen2.5-7B-Instruct",
    "Meta-Llama-3-8B-Instruct",
    "Mistral-7B-Instruct-v0.2",
]


def completed(path):
    summary = json.loads((path / "summary.json").read_text())
    with (path / "details.jsonl").open() as f:
        rows = [json.loads(s) for s in f]
    if len(rows) != summary["pairs"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"统计前需要完整、无重复的结果 {path}")
    return rows


def pair(left, right):
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("配对顺序不一致")


def values(rows, view, metric):
    return np.array([r["results"][view][metric] for r in rows], dtype=np.float64)


def bootstrap(observations, groups=None):
    data = np.asarray(observations, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    bins = np.arange(len(data)) if groups is None else np.unique(groups, return_inverse=True)[1]
    sizes = np.bincount(bins)
    block = np.zeros((len(sizes), data.shape[1]))
    np.add.at(block, bins, data)
    rng = np.random.default_rng(73191)
    # 分批抽样，簇大小不同时按实际抽中题数归一化。
    samples = []
    for _ in range(50):
        indices = rng.integers(len(sizes), size=(200, len(sizes)))
        samples.append(block[indices].sum(1) / sizes[indices].sum(1)[:, None])
    lo, hi = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    return [
        {"mean": float(point), "lo": float(a), "hi": float(b)}
        for point, a, b in zip(data.mean(0), lo, hi, strict=True)
    ]


def compare(left, right, groups=None):
    a, b = np.array(left, dtype=float), np.array(right, dtype=float)
    return {
        "n": len(a),
        "a": float(a.mean()),
        "b": float(b.mean()),
        "gain": int((a > b).sum()),
        "loss": int((a < b).sum()),
        **bootstrap(a - b, groups)[0],
    }


def binding(root, model):
    out = {}
    for field, other in [("person", "office"), ("office", "person")]:
        left = completed(root / "binding" / model / field)
        right = completed(root / "binding" / model / other)
        pair(left, right)
        if any(
            x["answers"][0] != y["answers"][1] or x["edits"] != y["edits"]
            for x, y in zip(left, right, strict=True)
        ):
            raise ValueError("对调列顺序改变了真实配对")
        full_a, full_b = values(left, "left_full", "both"), values(right, "right_full", "both")
        a, b = values(left, "left_cut", "both"), values(right, "right_cut", "both")
        out[f"{field}_full"] = compare(full_a, full_b)
        out[f"{field}_cut"] = compare(a, b)
        ok = (full_a * full_b).astype(bool)
        out[f"{field}_cut_given_full"] = compare(a[ok], b[ok])
        out[f"{field}_cue_k_vs_v"] = compare(
            values(left, "left_swap_cue_k", "both"), values(left, "left_swap_cue_v", "both")
        )
    for label, other in [("color", "id"), ("id", "color")]:
        ledger = completed(root / "cross" / model / f"{label}_{label}-first")
        reverse = completed(root / "cross" / model / f"{label}_{other}-first")
        pair(ledger, reverse)
        out[f"ledger_{label}"] = compare(
            values(ledger, "evict", "pair_exact"), values(reverse, "evict", "pair_exact")
        )
    year = completed(root / "year-discovery" / model)
    out["years"] = compare(
        values(year, "full", "both"), values(year, "cut", "both"), [r["article"] for r in year]
    )
    out["years_contains"] = compare(
        values(year, "full", "contains_both"),
        values(year, "cut", "contains_both"),
        [r["article"] for r in year],
    )
    return out


def depth(root, model):
    out = {}
    for phase in ["joint", "split"]:
        for order in ("ab", "ba"):
            data = completed(root / "depth" / model / f"{phase}_{order}")
            for a, b in [("AABB", "BBAA"), ("alternate0", "alternate1"), ("ABAB", "BABA")]:
                for key in ["chain", "all_four", "interaction"]:
                    out[f"{phase}_{order}_{a}_{b}_{key}"] = compare(
                        values(data, a, key), values(data, b, key)
                    )
    return out


def oracle(root, model):
    data = completed(root / model)
    out = {}
    for a, b in [
        ("AABB", "BBAA"),
        ("AABB", "BBBB"),
        ("AABB", "all_support"),
        ("all_support", "full"),
        ("ABAB", "BABA"),
        ("alternate0", "alternate1"),
    ]:
        for key in ("f1", "em", "done"):
            out[f"{a}_{b}_{key}"] = compare(values(data, a, key), values(data, b, key))
    for ab in [True, False]:
        group = [r for r in data if (r["support"][0] < r["support"][-1]) == ab]
        out["AABB_BBAA_" + ("ab" if ab else "ba")] = compare(
            values(group, "AABB", "f1"), values(group, "BBAA", "f1")
        )
    return out


def demand(root, model):
    data = completed(root / model)
    out = {}
    for name in (
        "head_reverse",
        "head_shift",
        "head_swap",
        "layer",
        "global",
        "middle",
        "full",
        "recent",
        "random",
        "paired",
    ):
        for key in ("f1", "em"):
            out[f"head_{name}_{key}"] = compare(values(data, "head", key), values(data, name, key))
    out["paired_delta"] = compare(values(data, "paired", "f1"), values(data, "paired_swap", "f1"))
    return out


def alignment(root, model):
    data = completed(root / model)
    out = {}
    tests = [
        ("head", "full"),
        ("head", "head_reverse"),
        ("head", "head_shift"),
        ("head", "head_swap"),
        ("head_swap_control", "head_swap_sensitive"),
        ("head_restore_sensitive", "head_restore_control"),
        ("head", "layer"),
        ("share_js", "layer"),
        ("share_js", "head"),
        ("share_js", "share_mass"),
        ("share_js", "share_middle"),
    ]
    for a, b in tests:
        for metric in ("f1", "em"):
            out[f"{a}-{b}/{metric}"] = compare(values(data, a, metric), values(data, b, metric))
    for metric in ("attention", "score_mass", "changed"):
        out[f"control-sensitive/{metric}"] = compare(
            values(data, "head_swap_control", metric), values(data, "head_swap_sensitive", metric)
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    studies = {
        "binding": binding,
        "depth": depth,
        "oracle": oracle,
        "demand": demand,
        "alignment": alignment,
    }
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", choices=studies, required=True)
    args = parser.parse_args()
    evaluate = studies[args.study]
    results = {model: evaluate(args.input, model) for model in MODELS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(args.study, len(results), "models", args.output)


if __name__ == "__main__":
    main()
