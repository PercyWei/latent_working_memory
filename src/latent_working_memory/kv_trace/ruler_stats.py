"""在两个 RULER QA 任务之间校正，Llama 3 复核与另三模型迁移分别成组。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from benchmarks.vendor.ruler import postprocess_pred, string_match_part

from .inference import holm, sign_test
from .statistics import MODELS, compare, completed, values


def effects(path):
    rows = completed(path)
    groups = np.array([r["group"] for r in rows])
    sizes = Counter(groups)
    first = np.array([r["id"] < 500 for r in rows])
    clean = np.array([not r["overlap"] for r in rows])
    tokens = np.array([r["length"] + r["query_tokens"] for r in rows])
    out = {
        "questions": len(rows),
        "clusters": len(sizes),
        "largest": max(sizes.values()),
        "overlap": dict(Counter(label for r in rows for label in r["overlap"])),
        "clean": int(clean.sum()),
        "first_clusters": len(set(groups[first])),
        "mean_tokens": float(tokens.mean()),
        "max_tokens": int(tokens.max()),
        "cells": {},
    }
    for row in rows:
        d = row["results"]
        widths = {d[key]["slots"] for key in ("AAA", "PPP", "PPA", "AAP", "rotate")}
        if widths != {row["starts"][0] + 64} or d["full"]["slots"] != row["length"]:
            raise ValueError("读出长度不同")
        for a, b in (("PPA", "PPP"), ("AAA", "AAP")):
            if (
                d[a]["attention"] + 1e-5 < d[b]["attention"]
                or d[b]["pooled"] + 1e-5 < d[a]["pooled"]
            ):
                raise ValueError("分配分数方向错误")
        for rec in d.values():
            if (
                rec["hit"]
                != string_match_part([postprocess_pred(rec["prediction"])], [row["references"]])
                / 100
            ):
                raise ValueError("官方命中率与保存值不一致")
    for name in rows[0]["results"]:
        fields = ["hit", "f1", "em", "done", "slots"]
        if name != "full":
            fields.extend(["attention", "pooled", "changed"])
        out["cells"][name] = {f: float(values(rows, name, f).mean()) for f in fields}
        out["cells"][name]["first"] = float(values(rows, name, "hit")[first].mean())
    for key, a, b in (
        ("after", "PPA", "PPP"),
        ("before", "PPA", "AAA"),
        ("rotate", "PPP", "rotate"),
        ("reverse", "AAP", "AAA"),
    ):
        x, y = values(rows, a, "hit"), values(rows, b, "hit")
        d = compare(x, y, groups)
        if key in ("after", "before"):
            d["p"] = sign_test(x - y, groups)
            d["clean"] = compare(x[clean], y[clean], groups[clean])
            d["first"] = compare(x[first], y[first], groups[first])
            d["f1"] = compare(values(rows, a, "f1"), values(rows, b, "f1"), groups)
        out[key] = d
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    primary, transfer = [], []
    for task in ("qa_1", "qa_2"):
        stage = "ruler-" + task
        reports[stage] = {}
        base = None
        for model in MODELS:
            path = args.input / stage / model
            plan = json.loads((path / "plan.json").read_text())
            if (plan["study"], plan["model"], plan["subset"], plan["split"]) != (
                "ruler",
                model,
                task,
                "test",
            ):
                raise ValueError(f"运行身份或来源不同 {path}")
            rows = completed(path)
            this = {
                r["id"]: (r["question"], r["references"], r["group"], r["overlap"]) for r in rows
            }
            if base is not None and this != base:
                raise ValueError("读者间题目、参考、分簇或重叠不一致")
            base = this
            del rows
            result = effects(path)
            reports[stage][model] = result
            group = primary if model == MODELS[2] else transfer
            group.extend((result["after"], result["before"]))
            print(stage, model, result["questions"], result["clusters"], flush=True)
    holm(primary)
    holm(transfer)
    all_tests = primary + transfer
    adjusted = [{"p": d["p"]} for d in all_tests]
    holm(adjusted)
    for d, adj in zip(all_tests, adjusted, strict=True):
        d["all_holm"] = adj["holm"]
    args.output.mkdir(exist_ok=True, parents=True)
    for stage, stats in reports.items():
        path = args.output / (stage + "-inference.json")
        path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
