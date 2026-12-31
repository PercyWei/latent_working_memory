"""P0-1：审计 #23 停机、配对差异和阅读错误，按原分块比较检索曲线。"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr
import torch

from benchmarks.io import write_json, write_jsonl
from latent_working_memory.baselines.bm25_rag.retriever import BM25Retriever
from latent_working_memory.baselines.dense_rag.retriever import DenseRetriever
from latent_working_memory.cli import positive_int

from ...evaluation._common import mean
from ...evaluation.qa_sources import _question_key
from ..loop_and_reader_probe._common import (
    EVIDENCE_METRICS, TASK_VIEWS, adaptive_chunks, evidence_metrics, iter_probe_batches,
    load_source, protect_output,
)
from ..loop_and_reader_probe.judge import _probe_inputs, _scored_probe
from ..loop_and_reader_probe.reader_replay import validate_exp1
from ..loop_and_reader_probe.summarize import _header, _line, _percent
from . import P0_ROOT, PROBE_ROOT


SOURCE_ROOT = Path(
    "artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1600_stage-b_continuous-gain_s-chain_20261228"
    "/eval/global_step_1600"
)
DATASETS = ("musique_dev", "musique-dev-ext", "qasper_test", "locomo", "longbench_qa")
K_VALUES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
READERS = TASK_VIEWS["probe_reader_replay"]
ABSTENTIONS = (
    "unanswerable", "no information available", "not mentioned", "not provided",
    "cannot be determined", "does not mention",
)


def _stats(values):
    median, p90 = np.percentile(values, [50, 90])
    return dict(mean=float(np.mean(values)), median=float(median), p90=float(p90))


def _correlation(x, y, method):
    if len(x) < 2 or np.ptp(x) < 1e-10 or np.ptp(y) < 1e-10:
        return None
    return float(method(x, y).statistic)


def _correlations(x, y, control=None):
    result = dict(pearson=_correlation(x, y, pearsonr), spearman=_correlation(x, y, spearmanr))
    if control is not None:
        # 同时拟合两列，含截距。完全由块数解释的列在数值误差范围内视为常量。
        design = np.column_stack((np.ones(len(control)), control))
        response = np.column_stack((x, y))
        residuals = response - design @ np.linalg.lstsq(design, response, rcond=None)[0]
        result["partial_pearson"] = _correlation(*residuals.T, pearsonr)
    return result


def halting_audit(details):
    """每轮的分母只计实际执行该轮展开的题目。四分位边界上的并列值归入左侧桶。"""
    rounds, counts, sizes, hits = [], [], [], defaultdict(list)
    evidence = []
    for i, row in enumerate(details):
        steps, n = row["adaptive_expand_expansions"], row["num_chunks"]
        rounds.append(len(steps))
        counts.append(len(adaptive_chunks(row)))
        sizes.append(n)
        cap = min(3, max(1, math.ceil(0.2 * n)))
        for number, step in enumerate(steps, 1):
            hits[str(number)].append(len(step) == cap)
        if row["evidence_sets"]:
            evidence.append((i, min(map(len, row["evidence_sets"]))))

    ratios = [k / n for k, n in zip(counts, sizes, strict=True)]
    columns = {"num_rounds": rounds, "k_expanded": counts, "expanded_ratio": ratios}

    def bucket(indices):
        return {
            "samples": len(indices),
            **{k: sum(v[i] for i in indices) / len(indices) if indices else None for k, v in columns.items()},
        }

    bounds = np.percentile(sizes, [25, 50, 75])
    quartiles = np.searchsorted(bounds, sizes)
    result = {
        "samples": len(details),
        **{k: {**_stats(v), "counts": Counter(map(str, v))} for k, v in columns.items()},
        "stop_reasons": Counter(row["adaptive_expand_stop_reason"] for row in details),
        "cap_hit_rate": {r: sum(flags) / len(flags) for r, flags in hits.items()},
        "round_samples": {r: len(flags) for r, flags in hits.items()},
        "correlations": {"num_chunks": _correlations(counts, sizes)},
        "quartile_bounds": bounds.tolist(),
        "by_num_chunks": {f"Q{j+1}": bucket(np.flatnonzero(quartiles == j).tolist()) for j in range(4)},
    }
    if evidence:
        result["correlations"]["min_evidence_chunks"] = _correlations(
            [counts[i] for i, _ in evidence], [m for _, m in evidence], [sizes[i] for i, _ in evidence],
        )
        result["by_min_evidence_chunks"] = {
            label: bucket([i for i, m in evidence if min(m, 4) == j])
            for j, label in enumerate(("1", "2", "3", ">=4"), 1)
        }
    return result


def paired_test(rows, left, right, dataset, bootstrap_samples=10000, seed=42):
    """Judge 正确率差。按文档有放回抽样后以抽中题数为分母，McNemar 仍按题计数。"""
    delta = [int(r[f"{left}_judge_correct"]) - int(r[f"{right}_judge_correct"]) for r in rows]
    b, c = delta.count(1), delta.count(-1)
    clustered = dataset in ("qasper_test", "locomo", "longbench_qa") and any(
        "document_id" in row for row in rows
    )
    ci = [None, None]
    clusters = len(rows)
    if rows:
        if clustered:
            docs = defaultdict(list)
            for row, value in zip(rows, delta, strict=True):
                docs[row["document_id"]].append(value)
            clusters = len(docs)
            sums = np.array([sum(doc) for doc in docs.values()])
            sizes = np.array([len(doc) for doc in docs.values()])
            probs = np.full(clusters, 1 / clusters)
        else:
            # 逐题抽样的差值只有三种，合并同值的多项分布类别可避免生成万行全题权重。
            sums, frequencies = np.unique(delta, return_counts=True)
            sizes = np.ones_like(sums)
            probs = frequencies / clusters
        weights = np.random.default_rng(seed).multinomial(clusters, probs, size=bootstrap_samples)
        ci = np.percentile((weights @ sums) / (weights @ sizes), [2.5, 97.5]).tolist()
    return {
        "samples": len(rows), "clusters": clusters, "unit": "document" if clustered else "question",
        "gains": b, "losses": c, "delta": (b - c) / len(rows) if rows else None,
        "pvalue": float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0, "ci95": ci,
    }


def significance(exp1, exp2, dataset, bootstrap_samples=10000, seed=42):
    """证据分层采用 Exp 1 的固定展开集，未标注题仅计入全体。"""
    def compute(one, two):
        partial = [r for r in one if r["k_expanded"] < r["num_chunks"]]
        groups = {"all": one, "non_all_expanded": partial,
                  "changed_set": [r for r in partial if not r["exact_set_match"]]}
        readers = {"all": two}
        if dataset != "longbench_qa":
            for label, value in (("证据全覆盖", 1), ("证据未全覆盖", 0)):
                readers[label] = [r for a, r in zip(one, two, strict=True)
                                  if a["adaptive_all_evidence_recall"] == value]
        return {
            f"{left}-{right}": {
                name: paired_test(rows, left, right, dataset, bootstrap_samples, seed)
                for name, rows in strata.items()
            }
            for left, right, strata in (
                ("adaptive_nolatent", "r0_topk", groups),
                ("run22_replay", "run23_nolatent", readers),
                ("base_qwen3_raw", "run23_nolatent", readers),
                ("run23_nolatent", "run23_adaptive_orig", readers),
            )
        }

    result = compute(exp1, exp2)
    if dataset == "longbench_qa":
        result["by_group"] = {
            subset: compute([r for r in exp1 if r["dataset"] == subset],
                            [r for r in exp2 if r["dataset"] == subset])
            for subset in sorted({r["dataset"] for r in exp1})
        }
    return result


def answer_type(row):
    """按人工标注固定 QASPER 题型，不使用某个阅读器 F1 最高的参考答案。"""
    if row.get("group") in ("unanswerable", "mixed"):
        return row["group"]
    types = {ref["type"] for ref in row["references"]}
    if len(types) != 1:
        return "mixed"
    kind = types.pop()
    return {"boolean": "yes_no", "none": "unanswerable"}.get(kind, kind)


def _answerability(row):
    if row.get("group") in ("adversarial", "unanswerable"):
        return "unanswerable"
    flags = [ref["type"] == "none" if isinstance(ref, dict) else ref.casefold().strip(" .") in ABSTENTIONS
             for ref in row["references"]]
    if row.get("group") == "mixed" or (any(flags) and not all(flags)):
        return "mixed"
    return "unanswerable" if all(flags) else "answerable"


def _divergence(rows, other):
    primary = "run23_nolatent"
    pairs = [r for r in rows if not r[f"{primary}_judge_correct"] and r[f"{other}_judge_correct"]
             and r[f"{primary}_f1"] > r[f"{other}_f1"]]
    pairs.sort(key=lambda r: r[f"{other}_f1"] - r[f"{primary}_f1"])
    keys = ["id", "group", "question", "references"]
    keys.extend(f"{view}_{key}" for view in (primary, other)
                for key in ("prediction", "f1", "judge_correct", "judge_reason"))
    return {"count": len(pairs), "examples": [{k: r[k] for k in keys if k in r} for r in pairs[:10]]}


def error_taxonomy(rows, dataset):
    labels = [_answerability(r) for r in rows]
    counts = Counter(labels)
    result = {"samples": len(rows), "answerability": counts, "readers": {}}
    for view in READERS[1:]:
        texts = [r[f"{view}_prediction"] for r in rows]
        abstained = Counter(label for label, text in zip(labels, texts, strict=True)
                            if any(marker in text.casefold() for marker in ABSTENTIONS))
        result["readers"][view] = {
            "words": _stats([len(t.split()) for t in texts]), "chars": _stats([len(t) for t in texts]),
            "abstention": {k: abstained[k] / counts[k] if counts[k] else None
                           for k in ("answerable", "unanswerable", "mixed")},
        }
    if dataset in ("qasper_test", "locomo"):
        groups = defaultdict(list)
        for row in rows:
            groups[answer_type(row) if dataset == "qasper_test" else row["group"]].append(row)
        result["by_group"] = {
            label: {"samples": len(group),
                    **{f"{v}_judge_acc": mean(group, f"{v}_judge_correct") for v in READERS},
                    **{f"{v}_f1": mean(group, f"{v}_f1") for v in READERS}}
            for label, group in groups.items()
        }
    if dataset in ("qasper_test", "locomo", "LB/multifieldqa_en"):
        result["divergence"] = {v: _divergence(rows, v) for v in READERS[2:]}
    if dataset == "longbench_qa":
        subset = [r for r in rows if r["dataset"] == "multifieldqa_en"]
        if subset:
            result["LB/multifieldqa_en"] = error_taxonomy(subset, "LB/multifieldqa_en")
    return result


def rrf(order_a, order_b):
    """名次从 1 开始。融合分相同时依次采用首个排序的名次、原块号。"""
    a = {j: rank for rank, j in enumerate(order_a, 1)}
    b = {j: rank for rank, j in enumerate(order_b, 1)}
    return sorted(a, key=lambda j: (-(1 / (60 + a[j]) + 1 / (60 + b[j])), a[j], j))


def _rankings(summary, details, exp1, retrievers):
    # 原批次可能按篇、长度或预算重排。每篇只建一次索引，最后一题入批后即可释放。
    docs = [r.get("document_id", r.get("source_index", r["id"])) for r in details]
    remaining = Counter(docs)
    cache = {}
    rows = [None] * len(details)
    work = iter_probe_batches(
        summary, details, set(range(len(details))), batch_size=32, device=torch.device("cpu"),
        load_v331_model=False,
    )
    for _, _, batch, _ in work:
        indices, queries = [], []
        for i, row, sample in batch:
            key = docs[i]
            if key not in cache:
                chunks = [row["history"][c.char_start:c.char_end] for c in sample["chunks"]]
                cache[key] = {name: engine.index(chunks) for name, engine in retrievers.items()}
            indices.append(cache[key])
            queries.append(row["question"])
            remaining[key] -= 1
            if remaining[key] == 0:
                del cache[key]
            scores, n = exp1[i]["r0_scores"], details[i]["num_chunks"]
            if len(scores) != n or rows[i] is not None:
                raise ValueError(f"invalid R0 scores or duplicate question at index {i}")
            order = sorted(range(n), key=scores.__getitem__, reverse=True)
            rows[i] = {"index": i, "id": row["id"], "num_chunks": n, "rankings": {"r0": order}}
        for name, engine in retrievers.items():
            results = engine.rank_batch([index[name] for index in indices], queries)
            for (i, _, _), (order, _) in zip(batch, results, strict=True):
                ranks = rows[i]["rankings"]
                ranks[name] = order
                ranks[f"rrf_r0_{name}"] = rrf(ranks["r0"], order)
    if None in rows:
        raise ValueError("missing questions in reconstructed rankings")
    return rows


def _coverage(pairs):
    metrics = [evidence_metrics(set(selected), evidence) for selected, evidence in pairs]
    return {"samples": len(metrics), **{key: mean(metrics, key) for key in EVIDENCE_METRICS}}


def retrieval_curve(summary, details, exp1, output_path, dense=None):
    """仅对有证据标注的题目取均值。覆盖率三项按当前选块召回最高的一组标注计算，
    空选择的精确率不计入均值。matched 使用每题 #23 实际展开数。排名指标以所有
    标注的并集为准，MRR 为首次命中名次（从 1 开始）的倒数均值，R@K 为前 K 块
    覆盖并集的比例均值，H@K 为前 K 块至少命中一次的题目比例。"""
    retrievers = {"bm25": BM25Retriever()}
    if dense is not None:
        retrievers["dense"] = dense
    rows = _rankings(summary, details, exp1, retrievers)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, rows)
    annotated = [
        (row["rankings"], adaptive_chunks(detail), detail["evidence_sets"])
        for row, detail in zip(rows, details, strict=True) if detail["evidence_sets"]
    ]
    if not annotated:
        return {}
    result = {"loop": {"matched": _coverage((chunks, ev) for _, chunks, ev in annotated)}}
    for name in rows[0]["rankings"]:
        curve = {}
        for k in (*K_VALUES, "matched"):
            curve[str(k)] = _coverage(
                (rank[name][:(len(chunks) if k == "matched" else k)], ev)
                for rank, chunks, ev in annotated
            )
        rank_metrics = []
        for rank, _, evidence in annotated:
            relevant = set().union(*evidence)
            first = next(j for j, chunk in enumerate(rank[name], 1) if chunk in relevant)
            metrics = {"MRR": 1 / first}
            for k in (1, 3):
                metrics[f"R@{k}"] = len(relevant.intersection(rank[name][:k])) / len(relevant)
                metrics[f"H@{k}"] = int(first <= k)
            rank_metrics.append(metrics)
        curve.update({key: mean(rank_metrics, key) for key in rank_metrics[0]})
        result[name] = curve
    return result


def _scored(directory, task):
    summary = json.loads((directory / "summary.json").read_text())
    if summary["task"] != task:
        raise ValueError(f"{directory}: expected {task}")
    run = _scored_probe(directory, summary, *_probe_inputs(directory, summary))
    if "details_sha256" in summary and summary["details_sha256"] != run.judge["details_sha256"]:
        raise ValueError(f"{directory}: details_sha256 mismatch")
    return summary, [row | run.judgments[i] for i, row in enumerate(run.details)], run.judge["details_sha256"]


def _load_inputs(args, dataset):
    summary, details, digest = load_source(args.source_root / dataset)
    if "details_sha256" in summary and summary["details_sha256"] != digest:
        raise ValueError(f"{dataset}: details_sha256 mismatch")
    if summary["task"] != "qa" or summary["checkpoint"]["stage"] != "stage_b":
        raise ValueError(f"{dataset}: expected a Stage B QA evaluation")
    one, exp1, one_digest = _scored(args.probe_root / "exp1_r0_topk" / dataset, "probe_r0_topk")
    two, exp2, _ = _scored(args.probe_root / "exp2_reader_replay" / dataset, "probe_reader_replay")
    validate_exp1(summary, details, digest, one, exp1)
    if (two["benchmark"] != summary["benchmark"] or two["source_sha256"] != digest
            or two["exp1_sha256"] != one_digest):
        raise ValueError(f"{dataset}: Exp 2 used different #23 or Exp 1 predictions")
    for a, b in zip(exp1, exp2, strict=True):
        if _question_key(a) != _question_key(b) or a["adaptive_chunks"] != b["adaptive_chunks"]:
            raise ValueError(f"{dataset}: unmatched Exp 2 question or selection for {a['id']}")
    return summary, details, exp1, exp2


def _print_tables(datasets):
    _header("数据集", "题数", "均轮数", "均展开数", "展开比例", "停机原因")
    for name, data in datasets.items():
        audit = data["halting_audit"]
        _line(name, audit["samples"], f"{audit['num_rounds']['mean']:.2f}", f"{audit['k_expanded']['mean']:.2f}",
              _percent(audit["expanded_ratio"]["mean"]), dict(audit["stop_reasons"]))
    _header("数据集", "Judge 配对（全部）", "Δ", "95% CI", "McNemar p")
    for name, data in datasets.items():
        for pair, strata in data["significance"].items():
            if pair != "by_group":
                test = strata["all"]
                _line(name, pair, _percent(test["delta"]), " ~ ".join(map(_percent, test["ci95"])),
                      f"{test['pvalue']:.4g}")
    _header("数据集", "阅读器", "平均词数", "可答题拒答率", "不可答题拒答率")
    for name, data in datasets.items():
        for view, stats in data["error_taxonomy"]["readers"].items():
            rates = stats["abstention"]
            _line(name, view, f"{stats['words']['mean']:.1f}", _percent(rates["answerable"]),
                  _percent(rates["unanswerable"]))
    _header("数据集", "检索器", "匹配 K 召回率", "精确率", "全覆盖率", "MRR")
    for name, data in datasets.items():
        for selector, curve in data["retrieval_curve"].items():
            _line(name, selector, *(_percent(curve["matched"][m]) for m in EVIDENCE_METRICS),
                  _percent(curve.get("MRR")))


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--probe-root", type=Path, default=PROBE_ROOT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=P0_ROOT / "p0_1_audit_retrieval")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--dense-model-path", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dense-batch-size", type=positive_int, default=32)
    parser.add_argument("--bootstrap-samples", type=positive_int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.source_root = args.source_root.expanduser().resolve()
    args.probe_root = args.probe_root.expanduser().resolve()
    output = args.out_dir.expanduser().resolve()
    inputs = [args.source_root, args.probe_root, PROBE_ROOT]
    if args.dense_model_path:
        args.dense_model_path = args.dense_model_path.expanduser().resolve()
        inputs.append(args.dense_model_path)
    protect_output(output, inputs)
    print(f"[p0-1] {args.source_root} + {args.probe_root} -> {output}", flush=True)
    dense = None
    if args.dense_model_path:
        dense = DenseRetriever(
            args.dense_model_path, device=args.device, batch_size=args.dense_batch_size,
            attn_implementation="flash_attention_2" if torch.device(args.device).type == "cuda" else "eager",
        )
    report = {
        "source_root": str(args.source_root), "probe_root": str(args.probe_root),
        "dense_model_path": str(args.dense_model_path) if dense else None,
        "bootstrap_samples": args.bootstrap_samples, "seed": args.seed,
        "retrieval_metrics": retrieval_curve.__doc__, "datasets": {},
    }
    for dataset in args.datasets:
        summary, details, exp1, exp2 = _load_inputs(args, dataset)
        path = output / "rankings" / f"{dataset}.jsonl"
        print(f"[p0-1] {dataset} samples={len(details)} -> {path}", flush=True)
        report["datasets"][dataset] = {
            "halting_audit": halting_audit(details),
            "significance": significance(exp1, exp2, dataset, args.bootstrap_samples, args.seed),
            "error_taxonomy": error_taxonomy(exp2, dataset),
            "retrieval_curve": retrieval_curve(summary, details, exp1, path, dense),
        }
        print(f"[p0-1] {dataset} elapsed={time.monotonic() - started:.1f}s", flush=True)
    path = output / "p0_1_report.json"
    write_json(path, report)
    _print_tables(report["datasets"])
    print(f"[p0-1] {path} elapsed={time.monotonic() - started:.1f}s", flush=True)
    return path


if __name__ == "__main__":
    main()
