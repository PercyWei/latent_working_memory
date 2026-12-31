"""汇总已完成的 P0 诊断，分解阅读器差异并对照固定 K 与逐题匹配的预算。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from benchmarks.io import write_json

from ..loop_and_reader_probe._common import protect_output
from ..loop_and_reader_probe.summarize import _header, _line, _percent
from . import P0_ROOT, PROBE_ROOT


AUDIT = "p0_1_audit_retrieval"
READERS = "p0_2_reader_no_coarse"
SCAN = "p0_3_budget_k_scan"


def _run(directory, task):
    summary = json.loads((directory / "summary.json").read_text())
    if summary["task"] != task:
        raise ValueError(f"{directory}: expected {task}")
    run = {"summary": summary}
    path = directory / "judge_summary.json"
    if path.is_file():
        judge = json.loads(path.read_text())
        with (directory / "details.jsonl").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if judge["task"] != task or judge["details_sha256"] != digest:
            raise ValueError(f"{directory}: Judge task or details_sha256 mismatch")
        run["judge_summary"] = judge
    return run


def _reference(directory, task, summary):
    if not (directory / "summary.json").is_file():
        return None
    run = _run(directory, task)
    other = run["summary"]
    if (summary["benchmark"] != other["benchmark"]
            or summary["overall"]["samples"] != other["overall"]["samples"]
            or summary.get("source_sha256") != other.get("source_sha256")):
        raise ValueError(f"{directory}: probe used different #23 samples or trajectories")
    return run


def _metrics(run, group):
    stats = dict(run["summary"][group])
    if "judge_summary" in run:
        stats.update(run["judge_summary"][group])
    return stats


def decomposition(current, replay):
    """按相同的题集和汇总口径做差，所有分量与总差均保留原始比例。"""
    result = {}
    for reader, view in (("run22", "run22_replay"), ("run23", "run23_nolatent")):
        result[reader] = {}
        for metric in ("f1", "judge_acc"):
            with_coarse = replay.get(f"{view}_{metric}")
            drop = current.get(f"{reader}_drop_coarse_{metric}")
            native = current.get(f"{reader}_native_raw_{metric}")
            base = replay.get(f"base_qwen3_raw_{metric}")
            if None in (with_coarse, drop, native, base):
                continue
            terms = {
                "coarse_effect": with_coarse - drop,
                "wrap_and_budget_effect": drop - native,
                "lora_drift_vs_base": native - base,
            }
            total = with_coarse - base
            if not math.isclose(math.fsum(terms.values()), total, abs_tol=1e-12):
                raise ValueError(f"{reader} {metric}: decomposition does not sum to total")
            result[reader][metric] = {**terms, "total": total}
    return result


def _points(views, stats):
    metrics = ("f1", "judge_acc", "ecr", "evidence_recall", "all_evidence_recall")
    return {view: {m: stats.get(f"{view}_{m}") for m in metrics} for view in views}


def _readers(root, probe):
    runs = {}
    for path in sorted((root / READERS).glob("*/summary.json")):
        dataset = path.parent.name
        run = _run(path.parent, "probe_reader_no_coarse")
        runs[dataset] = run
        replay = _reference(probe / "exp2_reader_replay" / dataset, "probe_reader_replay", run["summary"])
        if replay:
            run["decomposition"] = decomposition(_metrics(run, "overall"), _metrics(replay, "overall"))
            if "macro" in run["summary"]:
                run["macro_decomposition"] = decomposition(_metrics(run, "macro"), _metrics(replay, "macro"))
        else:
            print(f"[P0-2] {dataset} samples={run['summary']['overall']['samples']} 缺少实验 2，跳过分解")
    if any("decomposition" in run for run in runs.values()):
        print("\n## P0-2 阅读器三项分解（百分点）")
        _header("数据集", "题数", "阅读器", "指标", "粗块", "包装与预算", "LoRA 漂移", "总差")
    for dataset, run in runs.items():
        for key, label in (("decomposition", dataset), ("macro_decomposition", f"{dataset} macro")):
            for reader, measures in run.get(key, {}).items():
                for metric, terms in measures.items():
                    _line(label, run["summary"]["overall"]["samples"], reader, metric,
                          *(f"{100 * x:+.2f}" for x in terms.values()))
    return runs


def _scans(root, probe):
    runs = {}
    labels = {
        "adaptive_orig": "#23 Loop", "adaptive_nolatent": "#23 Loop 无 latent", "r0_topk": "R0 matched-K",
    }
    for path in sorted((root / SCAN).glob("*/*/summary.json")):
        run = _run(path.parent, "probe_budget_k_scan")
        runs.setdefault(path.parents[1].name, {})[path.parent.name] = run
        summary = run["summary"]
        dataset = summary["inputs"]["dataset_id"]
        topk = _reference(probe / "exp1_r0_topk" / dataset, "probe_r0_topk", summary)
        print(f"\n## P0-3 {dataset} · {summary['reader']} · {summary['overall']['samples']} 题")
        _header("汇总", "选块", "F1", "Judge", "ECR", "Recall", "All-Recall")
        for group, key in (("overall", "points"), ("macro", "macro_points")):
            if group not in summary:
                continue
            run[key] = _points(summary["views"], _metrics(run, group))
            if topk:
                run[key].update(_points(labels, _metrics(topk, group)))
            for view, scores in run[key].items():
                ecr = scores["ecr"]
                _line(group, labels.get(view, view), _percent(scores["f1"]), _percent(scores["judge_acc"]),
                      f"{ecr:.2f}" if ecr is not None else None,
                      _percent(scores["evidence_recall"]), _percent(scores["all_evidence_recall"]))
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--p0-root", type=Path, default=P0_ROOT)
    parser.add_argument("--probe-root", type=Path, default=PROBE_ROOT)
    args = parser.parse_args(argv)
    started = time.monotonic()
    root = args.p0_root.expanduser().resolve()
    probe = args.probe_root.expanduser().resolve()
    protect_output(root, [probe, PROBE_ROOT])
    audit = root / AUDIT / "p0_1_report.json"
    report = {
        AUDIT: json.loads(audit.read_text()) if audit.is_file() else {},
        READERS: _readers(root, probe),
        SCAN: _scans(root, probe),
    }
    if not any(report.values()):
        raise FileNotFoundError(f"no completed P0 diagnostics under {root}")
    output = root / "report.json"
    write_json(output, report)
    scans = sum(map(len, report[SCAN].values()))
    print(f"\n[P0] {output} readers={len(report[READERS])} scans={scans} elapsed={time.monotonic()-started:.1f}s")
    return output


if __name__ == "__main__":
    main()
