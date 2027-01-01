"""只在 LoCoMo 按扩容率校准 MaxSim 阈值，在 LongMemEval-S 对照等槽随机分配。

本入口只用 CPU。原预算记录仅含块号，需先对各运行执行 budget <run> --scores-only 补齐分数。
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from . import ROOT, official_judge
from ._intervention import publish
from .analyze import LME, LOCOMO, holm, paired
from .budget import verify_scores
from .budget_analysis import inspect_run

# 正号对应严格大于阈值，负号对应严格小于。
DIRECTIONS = {"z_tail": 1, "top1_top5_margin": -1, "norm_entropy": 1, "top4_mass_drop": -1}


def score_geometry(scores, temperature=0.05):
    """z > τ 的块数超过 4 等价于第 5 大 z > τ。熵对全文所有块归一化。"""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or len(x) < 16 or not np.isfinite(x).all():
        raise ValueError("expected a finite MaxSim vector covering at least 16 blocks")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    x = np.sort(x)[::-1]
    logits = (x - x[0]) / temperature
    weights = np.exp(logits)
    total = weights.sum()
    entropy = math.log(total) - weights @ logits / total
    return {
        "z_tail": float((x[4] - x.mean()) / x.std()) if x[0] != x[-1] else 0.0,
        "top1_top5_margin": float(x[0] - x[4]),
        "norm_entropy": float(entropy / math.log(len(x))),
        "top4_mass_drop": float(x[:4].mean() - x[4:16].mean()) if x[0] != x[15] else 0.0,
    }


def calibrate(features, target_fraction):
    """在可达扩容率中取最接近目标的一档，同分的问题保持同一决策。"""
    if not features or not 0 < target_fraction < 1:
        raise ValueError("expected nonempty calibration data and a target fraction in (0, 1)")
    thresholds = {}
    for name, sign in DIRECTIONS.items():
        values, counts = np.unique([sign * row[name] for row in features], return_counts=True)
        expanded = np.r_[0, counts[::-1].cumsum()]
        i = int(np.argmin(abs(expanded - target_fraction * len(features))))
        if i == 0:
            tau = values[-1]
        elif i == len(values):
            tau = np.nextafter(values[0], -np.inf)
        else:
            tau = (values[-i] + values[-i - 1]) / 2
        thresholds[name] = float(sign * tau)
    return thresholds


def decisions(features, name, tau):
    sign = DIRECTIONS[name]
    return [sign * (row[name] - tau) > 0 for row in features]


def equal_slot_random(expand, extra_slots, short, long):
    """每个槽增量层内随机置换扩容决策，解析计算每题期望得分。"""
    strata = defaultdict(list)
    for decision, extra in zip(expand, extra_slots, strict=True):
        if extra <= 0:
            raise ValueError("16 blocks must use more slots than 4")
        strata[extra].append(decision)
    rate = {cost: fmean(group) for cost, group in strata.items()}
    return [
        lo + rate[extra] * (hi - lo) for extra, lo, hi in zip(extra_slots, short, long, strict=True)
    ]


def _load(name, temperature):
    directory = ROOT / "budget" / name / "maxsim"
    path = directory / "details.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: block IDs cannot recover MaxSim scores. "
            f"Run python -m {__package__}.budget {name} --scores-only once."
        )
    plan = json.loads((directory / "plan.json").read_text())
    budget = json.loads((directory.parent / "plan.json").read_text())
    base, rows = inspect_run(name)
    locomo = name in LOCOMO
    if (
        plan["source"] != name
        or any(
            plan[k] != budget[k]
            for k in ("source", "source_commit", "method", "native", "split", "question_ids")
        )
        or plan["question_ids"] != list(base)
        or plan["split"] != ("locomo" if locomo else "heldout")
        or len(rows) != (1540 if locomo else 350)
        or (not locomo and any("_abs" in qid for qid in base))
    ):
        raise ValueError(f"unexpected cohort for {name}")
    features = []
    for scores, row in zip(official_judge._rows(path), rows, strict=True):
        source = base[row["id"]]
        verify_scores(scores, source, row)
        # LME 的独立 SDCC 写块每块追加 EOS，完整块为 33 槽。按实际短尾复核每题成本。
        width = 32 if plan["native"] else 33
        tail = source["memory_slots"] - width * (source["n_blocks"] - 1)
        for key in ("fine4", "fine16"):
            answer = row["generation"][key]
            count = sum(tail if i == source["n_blocks"] - 1 else width for i in answer["blocks"])
            if not 0 < tail <= width or answer["slots"] != count:
                raise ValueError(f"{row['id']}/{key}: inconsistent slot budget")
        features.append(score_geometry(scores["fine_scores"], temperature))
    return base, rows, features


def _labels(name, base, rows, report_path):
    conditions = ("fine4", "fine16")
    default = ROOT / "report/official_judge_existing.json"
    cache_path = ROOT / "official_judge/cache.jsonl"
    # 只有汇总报告时没有可配对的官方逐题标签。显式指定判分文件时必须核实官方缓存。
    if report_path is None and not (default.exists() and cache_path.exists()):
        labels = json.loads((ROOT / "budget/review/labels.json").read_text())[name]
        if set(labels) != set(base) or any(
            type(r[k]) is not bool for r in labels.values() for k in conditions
        ):
            raise ValueError(f"incomplete local review for {name}")
        return "local_review", {
            k: [labels[r["id"]][k] and bool(r["generation"][k]["prediction"].strip()) for r in rows]
            for k in conditions
        }

    # judge-existing 只汇总条件均值，逐题判定必须按完整输入键从同一次判分的缓存恢复。
    report = json.loads((report_path or default).read_text())
    run = report["runs"][f"budget/{name}"]
    if (
        report["judge_model"] != "gpt-6-luna"
        or report["judge_options"] != official_judge.JUDGE_OPTIONS
        or report["coverage"] != 1
        or report["n_errors"] != 0
        or run["n"] != len(rows)
    ):
        raise ValueError(f"invalid official judge report for {name}")
    cache = {}
    for item in official_judge._rows(cache_path):
        key = official_judge._key(*item["key"])
        if key in cache:
            raise ValueError("duplicate official judge cache key")
        cache[key] = official_judge._label(item)
    scores = {k: [] for k in conditions}
    for row in rows:
        ref = base[row["id"]]
        for k in conditions:
            key = official_judge._key(
                ref["category"],
                False,
                ref["query"],
                ref["reference"],
                row["generation"][k]["prediction"],
            )
            if key not in cache:
                raise ValueError(f"missing official judgment for {name}/{row['id']}/{k}")
            scores[k].append(cache[key])
    if any(fmean(scores[k]) != run["rates"][k] for k in conditions):
        raise ValueError(f"cached labels disagree with official report for {name}")
    return report["judge_model"], scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate-on", choices=("locomo",), default="locomo")
    parser.add_argument("--target-fraction", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--judge-labels", type=Path, help="judge-existing 生成的官方判分报告")
    args = parser.parse_args()
    start = perf_counter()
    report = {
        "calibrate_on": args.calibrate_on,
        "target_fraction": args.target_fraction,
        "temperature": args.temperature,
        "z_tail_count_threshold": 4,
        "calibration": {},
        "runs": {},
        "tests": [],
    }
    calibration_ids, heldout_ids = set(), set()
    for name in LOCOMO:
        base, _, features = _load(name, args.temperature)
        if calibration_ids and calibration_ids != set(base):
            raise ValueError("LoCoMo calibration sets differ")
        calibration_ids = set(base)
        thresholds = calibrate(features, args.target_fraction)
        report["calibration"][name] = {
            "n": len(features),
            "thresholds": thresholds,
            "expansion_fraction": {
                k: fmean(decisions(features, k, tau)) for k, tau in thresholds.items()
            },
        }
        print(
            f"{name} | calibrated on {len(features)} QA | {perf_counter() - start:.1f}s", flush=True
        )

    for source, name in zip(LOCOMO, LME, strict=True):
        base, rows, features = _load(name, args.temperature)
        if calibration_ids.intersection(base) or (heldout_ids and heldout_ids != set(base)):
            raise ValueError("overlapping or unmatched held-out questions")
        heldout_ids = set(base)
        judge, labels = _labels(name, base, rows, args.judge_labels)
        short, long = labels["fine4"], labels["fine16"]
        initial = [r["generation"]["fine4"]["slots"] for r in rows]
        extra = [r["generation"]["fine16"]["slots"] - c for r, c in zip(rows, initial, strict=True)]
        report["runs"][name] = {
            "calibration": source,
            "judge": judge,
            "n": len(rows),
            "fine4": fmean(short),
            "fine16": fmean(long),
        }
        for policy, tau in report["calibration"][source]["thresholds"].items():
            expand = decisions(features, policy, tau)
            random = equal_slot_random(expand, extra, short, long)
            actual = [hi if d else lo for d, lo, hi in zip(expand, short, long, strict=True)]
            delta = [v - r for v, r in zip(actual, random, strict=True)]
            slots = sum(initial) + sum(c for d, c in zip(expand, extra, strict=True) if d)
            report["tests"].append(
                {
                    "run": name,
                    "policy": policy,
                    "tau": tau,
                    "expanded": sum(expand),
                    "expansion_fraction": fmean(expand),
                    "slots": slots / len(rows),
                    "score": fmean(actual),
                    "random": fmean(random),
                    **paired([r["doc"] for r in rows], delta),
                }
            )
        print(f"{name} | {len(rows)} QA | {judge} | {perf_counter() - start:.1f}s", flush=True)
    holm(report["tests"])
    report["n"] = len(heldout_ids)
    publish("adaptive_budget", report, start)


if __name__ == "__main__":
    main()
