"""独立 QA 评估与诊断重放共用的预测评分、压缩率和展开统计。"""

from collections import Counter
from itertools import chain
import math

from benchmarks.qasper.evaluate import answer_type_groups
from benchmarks.scoring import score_locomo
from benchmarks.vendor.longbench import score_answer as score_longbench
from benchmarks.vendor.qasper import score_answer as score_qasper

from ..chunking import honest_ecr
from ..scoring import score_answer
from ._common import mean
from .halting_grid import round_statistics


def score_prediction(tokenizer, references, generated, logps, margins, eos_ids, prefix, source="musique", category=None):
    content_len = len(generated)
    while content_len and generated[content_len - 1] in eos_ids:
        content_len -= 1
    prediction = tokenizer.decode(generated[:content_len], skip_special_tokens=True).strip()
    if source == "locomo":
        scores = {f"{prefix}_f1": score_locomo(prediction, references[0], category)}
    elif source == "qasper":
        f1, kind = score_qasper(prediction, references)
        scores = {f"{prefix}_f1": f1, f"{prefix}_answer_type": kind}
    elif source == "longbench_qa":
        scores = {f"{prefix}_f1": score_longbench(prediction, references)}
    else:
        f1, em = score_answer(prediction, references)
        scores = {f"{prefix}_f1": f1, f"{prefix}_em": em}
    if content_len:
        confidence = math.exp(sum(logps[:content_len]) / content_len)
        margin = min(margins[:content_len])
    else:
        confidence = margin = 0.0
    return {
        f"{prefix}_prediction": prediction,
        **scores,
        f"{prefix}_confidence": confidence,
        f"{prefix}_margin": margin,
    }


def qa_ecr(sample, expanded, config):
    chunks = sample["chunks"]
    if not chunks:
        return None
    wrapping = config.model.wrapping
    # Stage 0 每段连续粗块各有一对边界，Block Attention 只包裹整个混合视图。
    spans = 1
    if config.stage == "stage0":
        spans = sum(j not in expanded and (j == 0 or j - 1 in expanded) for j in range(len(chunks)))
    return honest_ecr(
        chunks, expanded, coarse_tokens=config.model.coarse_unit_tokens,
        extra_tokens=len(sample["system_ids"]) + 2 * spans * int(wrapping.wrap_memory),
        wrap_fine=bool(wrapping.wrap_fine),
    )


def add_expansion_metrics(detail, view, result):
    trace = result["expansions"]
    selected = set(chain.from_iterable(trace))
    # 多份独立标注择覆盖率最高的一组，精确率也使用同一组。
    choices = detail.get("evidence_sets", [detail["evidence_chunks"]] if detail["evidence_chunks"] else [])
    best = max(choices, key=lambda group: len(selected.intersection(group)) / len(group), default=())
    hits = len(selected.intersection(best))
    detail[f"{view}_ecr"] = result["ecr"]
    detail[f"{view}_expansions"] = trace
    detail[f"{view}_evidence_recall"] = hits / len(best) if best else None
    detail[f"{view}_evidence_precision"] = hits / len(selected) if selected and best else None
    detail[f"{view}_all_evidence_recall"] = int(hits == len(best)) if best else None
    detail[f"{view}_halt_probs"] = result["halt_probs"]
    detail[f"{view}_stop_reason"] = result["stop_reason"]


def macro_qa_summary(by_group, views, *, judge=False):
    """各非空子集等权，只汇总所有子集均有值的指标。"""
    groups = [group for group in by_group.values() if group["samples"]]
    metrics = ("judge_acc",) if judge else ("f1", "ecr", "avg_rounds", "avg_expanded_chunks")
    summary = {"subsets": list(by_group)}
    for view in views:
        for metric in metrics:
            key = f"{view}_{metric}"
            if groups and all(group.get(key) is not None for group in groups):
                summary[key] = mean(groups, key)
    return summary


def summarize_qa(rows, config, views, ignore_rounds=None):
    summary = {"samples": len(rows)}
    for view in views:
        eligible = [row for row in rows if f"{view}_prediction" in row]
        if view == "gold_expand" and ("adaptive_expand" in views or "evidence_sets" in rows[0]):
            summary["gold_expand_samples"] = len(eligible)
            summary["gold_expand_avg_expanded_chunks"] = (
                sum(len(row["evidence_chunks"]) for row in eligible) / len(eligible) if eligible else None
            )
        for metric in ("em", "f1", "confidence", "margin", "ecr"):
            key = f"{view}_{metric}"
            if metric != "em" or (eligible and key in eligible[0]):
                summary[key] = mean(eligible, key)
        if eligible and f"{view}_answer_type" in eligible[0]:
            summary[f"{view}_by_answer_type"] = answer_type_groups([
                {"score": row[f"{view}_f1"], "answer_type": row[f"{view}_answer_type"]}
                for row in eligible
            ])
        if f"{view}_expansions" not in rows[0]:
            continue
        for metric in ("evidence_recall", "evidence_precision", "all_evidence_recall"):
            key = f"{view}_{metric}"
            summary[key] = mean(rows, key)
            summary[f"{key}_samples"] = sum(row[key] is not None for row in rows)
        traces = [row[f"{view}_expansions"] for row in rows]
        rounds = [len(trace) for trace in traces]
        summary[f"{view}_avg_rounds"] = sum(rounds) / len(rows)
        summary[f"{view}_avg_expanded_chunks"] = sum(len(step) for trace in traces for step in trace) / len(rows)
        stops = list(zip(rounds, (row[f"{view}_stop_reason"] for row in rows), strict=True))
        summary[f"{view}_stop_counts"] = Counter(reason for _, reason in stops)
        summary[f"{view}_by_round"] = round_statistics(
            stops, config.model.expansion.max_rounds - 1, (ignore_rounds or {}).get(view, 0),
        )
    return summary
