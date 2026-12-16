"""服务端逐题提取 exp7 探针，本地配对作答记录并预计算看板数据。"""

import argparse
from dataclasses import asdict
from datetime import datetime
from hashlib import blake2b
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata

from ... import REGIONS
from ...exp7_unified_xray_probe import EXPERIMENT_ARTIFACT_ROOT
from . import DEFAULT_DASHBOARD_DATA_PATH, DEFAULT_EXTRACT_PATH
from .spec import (
    COHORTS,
    DEEP_LAYERS,
    DEEP_VIEW_KEYS,
    DEFAULT_SETTINGS,
    OUTCOME_ORDER,
    classify_outcome,
    setting_color,
)


REPO_ROOT = Path(__file__).resolve().parents[6]
STAGE_FIELDS = ("l1_cos", "l7_norm", "deep_dq")
METRICS = ("e", "eh")


def _save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    temp.replace(path)


def _records(path):
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["question_id"]
            if qid in seen:
                raise ValueError(f"{path}: duplicate question_id {qid}")
            seen.add(qid)
            yield qid, row


def _probe_rows(path, cohorts):
    count = 0
    for count, (qid, row) in enumerate(_records(path), 1):
        if qid not in cohorts or row["cohort"] != cohorts[qid]:
            raise ValueError(f"{path}: question/cohort disagrees with plan.json for {qid}")
        layers = row["layers"]
        if not layers or any(layer["layer"] != i for i, layer in enumerate(layers)):
            raise ValueError(f"{path}: expected consecutive layers starting at L0 for {qid}")
        yield qid, row
    if count != len(cohorts):
        raise ValueError(f"{path}: missing questions from plan.json")


def _mass(layer, names):
    # 与 exp7._layer_metrics 一致，先在各头内按四区归一化，再对头取均值。
    visible = {
        name: np.asarray(region["head_lse"])
        for name, region in layer["regions"].items()
        if region is not None and region["head_lse"] is not None
    }
    lse_all = np.logaddexp.reduce(list(visible.values()))
    return {
        name: round(float(np.exp(visible[name] - lse_all).mean()), 6) if name in visible else 0.0
        for name in names
    }


def _extract_run(directory):
    cohorts = json.loads((directory / "plan.json").read_text(encoding="utf-8"))["cohorts"]
    if not cohorts or not set(cohorts.values()) <= {"answerable", "guard"}:
        raise ValueError(f"{directory}: invalid cohorts in plan.json")
    d0_path = directory / "s_d0_full/records.jsonl"
    baseline = {}
    if d0_path.is_file():
        for qid, row in _probe_rows(d0_path, cohorts):
            baseline[qid] = [
                _mass(layer, ("question_suffix",))["question_suffix"] for layer in row["layers"]
            ]

    questions = []
    for qid, row in _probe_rows(directory / "s_dall_full/records.jsonl", cohorts):
        layers = row["layers"]
        if qid in baseline and len(baseline[qid]) != len(layers):
            raise ValueError(f"{directory}: D=0 and D=all layer counts differ for {qid}")
        if "region_tokens" in row:
            tokens = row["region_tokens"]
        else:
            tokens = {
                name: region["tokens"] if region else 0
                for name, region in layers[0]["regions"].items()
            }
        masses = [_mass(layer, REGIONS) for layer in layers]
        question = {
            "question_id": qid,
            "cohort": cohorts[qid],
            "history_tokens": tokens["evidence_soft"] + tokens["distractor_soft"],
            "d0_mass_question_suffix": baseline.get(qid),
            **{f"mass_{name}": [m[name] for m in masses] for name in REGIONS},
        }
        for field in ("q_cosine_vs_d0", "q_norm_ratio_vs_d0"):
            question[field] = [
                round(layer[field], 6) if layer[field] is not None else None for layer in layers
            ]
        questions.append(question)
    return questions


def extract_probe_data(exp7_root, output_path, settings=DEFAULT_SETTINGS):
    started = perf_counter()
    runs = {}
    total = 0
    for spec in settings:
        directory = Path(exp7_root) / spec.run_relpath
        if not directory.is_dir():
            continue
        questions = _extract_run(directory)
        runs[spec.key] = {"questions": questions}
        total += len(questions)
        print(f"[extract] {spec.key}  {len(questions)} 题", flush=True)
    if not runs:
        raise FileNotFoundError(f"{exp7_root}: 未找到指定的 exp7 运行目录")
    data = {"settings": runs}
    _save(output_path, data)
    print(f"提取 {len(runs)} 个设置 / {total} 题 → {output_path}  {perf_counter() - started:.1f}s")
    return data


def _question(key, probe, detail, record):
    qid = probe["question_id"]
    e = probe["mass_evidence_soft"]
    n = len(e)
    eh = [
        x / (x + y) if x + y > 0 else None
        for x, y in zip(e, probe["mass_distractor_soft"], strict=True)
    ]
    series = {"e": e, "eh": eh}
    deep = {}
    if n > DEEP_LAYERS[0]:
        indices = [i for i in DEEP_LAYERS if i < n]
        valid_eh = [eh[i] for i in indices if eh[i] is not None]
        deep[DEEP_VIEW_KEYS[0]] = {
            "e": fmean(e[i] for i in indices),
            "eh": fmean(valid_eh) if valid_eh else None,
        }
        for i in indices:
            deep[f"L{i}"] = {"e": e[i], "eh": eh[i]}

    d0 = probe["d0_mass_question_suffix"]
    deep_dq = None
    if d0 is not None:
        layers = range(22, min(36, n)) if n > 22 else range(n)
        deep_dq = fmean(probe["mass_question_suffix"][i] - d0[i] for i in layers)
    seed = int.from_bytes(blake2b(qid.encode(), digest_size=4).digest(), "big")
    reference = (detail or {}).get("reference")
    question = {
        "setting_key": key,
        "question_id": qid,
        "cohort": probe["cohort"],
        "history_tokens": probe["history_tokens"],
        "l1_cos": probe["q_cosine_vs_d0"][min(1, n - 1)],
        "l7_norm": probe["q_norm_ratio_vs_d0"][min(7, n - 1)],
        "deep_dq": deep_dq,
        "deep": deep,
        "outcome": classify_outcome(detail, record),
        "jitter": round(0.48 * seed / (2**32 - 1) - 0.24, 6),
        "reference_preview": str(reference)[:120] if reference is not None else "",
        "hypothesis_preview": ((detail or {}).get("hypothesis") or "")[:180],
    }
    return question, series


def _quantiles(values):
    keys = ("min", "p10", "p25", "p50", "p75", "p90", "max")
    valid = [v for v in values if v is not None]
    if not valid:
        return {"n": 0, **dict.fromkeys(("mean", *keys))}
    quantiles = np.percentile(valid, [0, 10, 25, 50, 75, 90, 100]).tolist()
    return {"n": len(valid), "mean": fmean(valid), **dict(zip(keys, quantiles, strict=True))}


def _layer_quantiles(series):
    rows = [{"layer": i} for i in range(len(series[0]["e"]))]
    for metric in METRICS:
        layers = zip(*(s[metric] for s in series), strict=True)
        for row, values in zip(rows, layers, strict=True):
            row.update({f"{metric}_{k}": v for k, v in _quantiles(values).items()})
    return rows


def _ccdf(values):
    """1 − ECDF，阈值上的同值样本同时扣除。"""
    valid = [v for v in values if v is not None]
    if not valid:
        return []
    thresholds, counts = np.unique(valid, return_counts=True)
    points = [[0.0, 1.0]] if thresholds[0] > 0 else []
    remaining = len(valid) - counts.cumsum()
    points.extend([float(t), float(r / len(valid))] for t, r in zip(thresholds, remaining))
    return points


def _auc(questions, values):
    """Mann–Whitney U / (正例数 × 负例数)，同值按平均秩处理。"""
    scores, correct = [], []
    for question, value in zip(questions, values, strict=True):
        if value is not None and question["outcome"] != "unlabeled":
            scores.append(value)
            correct.append(question["outcome"] == "correct")
    pos = sum(correct)
    neg = len(scores) - pos
    if not pos or not neg:
        return None
    u = rankdata(scores)[correct].sum() - pos * (pos + 1) / 2
    return float(u / (pos * neg))


def _outcome_summary(group, total, views):
    deep = {}
    for view in views:
        deep[view] = {}
        for metric in METRICS:
            stats = _quantiles(q["deep"][view][metric] for q in group)
            deep[view][metric] = stats
            deep[view][f"{metric}_mean"] = stats["mean"]
            deep[view][f"{metric}_p50"] = stats["p50"]
    return {
        "count": len(group),
        "share": len(group) / total,
        "stages": {field: _quantiles(q[field] for q in group) for field in STAGE_FIELDS},
        "deep": deep,
    }


def _summarize(groups):
    questions = []
    layers, stages, boxes, ccdf, outcomes, auc = {}, {}, {}, {}, {}, {}
    for key, pairs in groups.items():
        rows, series = zip(*pairs, strict=True)
        questions.extend(rows)
        layers[key] = _layer_quantiles(series)
        views = rows[0]["deep"].keys()
        by_outcome = {name: [q for q in rows if q["outcome"] == name] for name in OUTCOME_ORDER}
        stages[key] = {
            "samples": len(rows),
            "outcome_counts": {name: len(group) for name, group in by_outcome.items()},
            **{field: _quantiles(q[field] for q in rows) for field in STAGE_FIELDS},
        }
        outcomes[key] = {
            name: _outcome_summary(group, len(rows), views) for name, group in by_outcome.items()
        }
        auc[key] = {
            "l1_cos": _auc(rows, (q["l1_cos"] for q in rows)),
            "l7_norm": _auc(rows, (q["l7_norm"] for q in rows)),
            "e": None,
            "eh": None,
        }
        for view in views:
            for metric in METRICS:
                values = [q["deep"][view][metric] for q in rows]
                boxes.setdefault(view, {}).setdefault(metric, {})[key] = _quantiles(values)
                ccdf.setdefault(view, {}).setdefault(metric, {})[key] = _ccdf(values)
                if view == DEEP_VIEW_KEYS[0]:
                    auc[key][metric] = _auc(rows, values)
    return {
        "samples": len(questions),
        "questions": questions,
        "layer_quantiles": layers,
        "stage_summaries": stages,
        "deep_box_summaries": boxes,
        "ccdf": ccdf,
        "outcome_summaries": outcomes,
        "setting_auc": auc,
    }


def build_dashboard_data(extract_path, output_path, repo_root=REPO_ROOT, settings=DEFAULT_SETTINGS):
    started = perf_counter()
    runs = json.loads(Path(extract_path).read_text(encoding="utf-8"))["settings"]
    repo_root = Path(repo_root)
    metadata = []
    groups = {name: {} for name in COHORTS}
    for spec in settings:
        if spec.key not in runs:
            continue
        metadata.append({**asdict(spec), "color": setting_color(spec)})
        details = dict(_records(repo_root / spec.details_relpath)) if spec.details_relpath else {}
        records = (
            dict(_records(repo_root / spec.exp1_records_relpath))
            if spec.exp1_records_relpath else {}
        )
        probes = runs[spec.key]["questions"]
        for probe in probes:
            qid = probe["question_id"]
            pair = _question(spec.key, probe, details.get(qid), records.get(qid))
            for name in (probe["cohort"], "all"):
                groups[name].setdefault(spec.key, []).append(pair)
        ids = {p["question_id"] for p in probes}
        status = "无标签基线"
        if spec.details_relpath:
            status = f"作答匹配 {len(ids & details.keys())}/{len(ids)}"
        if spec.exp1_records_relpath:
            status += f"  exp1 匹配 {len(ids & records.keys())}/{len(ids)}"
        print(f"[merge] {spec.key}  {status}", flush=True)
    if not metadata:
        raise ValueError(f"{extract_path}: 提取结果与指定设置没有交集")
    data = {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "settings": metadata,
        "cohorts": {name: _summarize(group) for name, group in groups.items() if group},
    }
    _save(output_path, data)
    total = data["cohorts"]["all"]["samples"]
    elapsed = perf_counter() - started
    print(f"合并 {len(metadata)} 个设置 / {total} 题 → {output_path}  {elapsed:.1f}s")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("extract", "merge", "all"):
        command = commands.add_parser(name)
        command.add_argument("--extract-path", type=Path, default=DEFAULT_EXTRACT_PATH)
        if name != "merge":
            command.add_argument("--exp7-root", type=Path, default=EXPERIMENT_ARTIFACT_ROOT)
        if name != "extract":
            command.add_argument("--repo-root", type=Path, default=REPO_ROOT)
            command.add_argument("--output-path", type=Path, default=DEFAULT_DASHBOARD_DATA_PATH)
    args = parser.parse_args(argv)
    if args.command in ("extract", "all"):
        extract_probe_data(args.exp7_root, args.extract_path)
    if args.command in ("merge", "all"):
        build_dashboard_data(args.extract_path, args.output_path, args.repo_root)


if __name__ == "__main__":
    main()
