"""以完整参考词序列是否出现作为生成格式的敏感性检查。"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.vendor.musique import normalize_answer
from .inference import clusters
from .statistics import MODELS, compare, completed

VIEWS = {
    "all": ("head", "head_swap"),
    "triples": ("head_swap_control", "head_swap_sensitive"),
}


def mentions(row):
    references = [s for r in row["references"] if (s := normalize_answer(r))]
    flags = {}
    for view in ("full", *VIEWS["all"], *VIEWS["triples"]):
        prediction = " " + normalize_answer(row["results"][view]["prediction"]) + " "
        flags[view] = any(" " + term + " " in prediction for term in references)
    return bool(references), flags


def measure(rows):
    valid, hits = zip(*(mentions(r) for r in rows), strict=True)
    groups = np.array(clusters(rows))
    report = {"empty": len(rows) - sum(valid), "groups": int(len(set(groups)))}
    question = {r["id"]: {"full": v["full"]} for r, v in zip(rows, hits, strict=True)}
    for match, (a, b) in VIEWS.items():
        x, y = (np.array([v[name] for v in hits]) for name in (a, b))
        dx, dy = (np.array([r["results"][name]["done"] for r in rows]) for name in (a, b))
        done = dx & dy
        report[match] = {
            **compare(x, y, groups),
            "left": int(x.sum()),
            "right": int(y.sum()),
            "both_ended": compare(x[done], y[done], groups[done]),
            "worst": float((x & dx).mean() - (y | ~dy).mean()),
        }
        for r, v, d in zip(rows, hits, done, strict=True):
            question[r["id"]][match] = (int(v[a]) - int(v[b]), bool(d))
    return report, question


def shared(predictions):
    ids = sorted(predictions[0])
    if any(sorted(x) != ids for x in predictions):
        raise ValueError("不同模型的问题集合不一致")
    overlap = {}
    n = len(predictions)
    for match in VIEWS:
        d = np.array([[table[i][match][0] for table in predictions] for i in ids])
        full = np.array([all(t[i]["full"] and t[i][match][1] for t in predictions) for i in ids])
        for key, delta in [("left", 1), ("right", -1)]:
            f = (d == delta).sum(1)
            candidates = np.flatnonzero((f == n) & full)
            overlap[match + "_" + key] = {
                "counts": np.bincount(f, minlength=n + 1).tolist(),
                "ended_with_full": len(candidates),
                "first_id": ids[candidates[0]] if len(candidates) else None,
            }
    return overlap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = {}
    for stage in ["alignment-dev64", "longbench-hotpotqa256", "longbench-2wikimqa256"]:
        reports = {}
        predictions = []
        for model in MODELS:
            if stage.startswith("longbench") and model == MODELS[2]:
                continue
            rows = completed(args.input / stage / model)
            report, question = measure(rows)
            reports[model] = report
            predictions.append(question)
        if stage == "alignment-dev64":
            reports["first_three"] = shared(predictions[:3])
            reports["all_four"] = shared(predictions)
        out[stage] = reports
        print(stage, len(predictions), "models", len(predictions[0]), "questions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
