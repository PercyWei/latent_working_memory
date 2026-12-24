"""MuSiQue 的多参考答案评分与独立 QA 评估的公共分组。"""

from collections import Counter, defaultdict
import re
import string

from benchmarks.qasper.evaluate import answer_type_groups


def _words(text):
    stripped = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", stripped).split()


def score_answer(prediction, references):
    """返回在全部参考答案上分别取最大值的 token F1 和 EM。"""
    words = _words(prediction)
    counts = Counter(words)
    f1, em = 0.0, 0
    for text in references:
        target = _words(text)
        same = int(words == target)
        common = (counts & Counter(target)).total()
        size = len(words) + len(target)
        f1 = max(f1, 2 * common / size if size else 1.0)
        em = max(em, same)
    return f1, em


def summarize_qa_groups(rows, summarize):
    """各评分方式共用题目划分。MuSiQue 的跳数来自原题 ID，和分块后的证据数量无关。"""
    by_source = defaultdict(list)
    by_hops = defaultdict(list)
    by_group = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
        if "group" in row:
            by_group[row["group"]].append(row)
        elif match := re.match(r"^([234])hop", str(row["id"])):
            by_hops[match[1]].append(row)
    result = {
        "overall": summarize(rows),
        "by_source": {source: summarize(group) for source, group in sorted(by_source.items())},
    }
    if sum(map(len, by_hops.values())) == len(rows):
        result["by_hops"] = {hops: summarize(group) for hops, group in sorted(by_hops.items())}
    if by_group:
        result["by_group"] = {label: summarize(group) for label, group in sorted(by_group.items())}
        paired = [row for row in rows if "gold_expand_prediction" in row]
        if 0 < len(paired) < len(rows):
            result["on_gold"] = summarize_qa_groups(paired, summarize)
    return result


ANSWER_VIEWS = ("A", "B", "C", "D")
PREFILL_VIEWS = ("P0", "P1", "P2", "P3", "P4", "P5", "P6")
SINK_PREFILL_VIEWS = ("P0", "P1S", "P2S", "P3S", "P4S")
AUTO_P1_VIEWS = ("A0", "A1")
ROUTER_CAP_VIEWS = ("cap3", "cap2", "cap1")
_PREFILL_PAIRS = (
    ("P1", "P0"), ("P2", "P0"), ("P3", "P0"), ("P4", "P0"),
    ("P3", "P1"), ("P3", "P2"), ("P4", "P3"), ("P5", "P0"), ("P6", "P5"),
)
_SINK_PREFILL_PAIRS = (
    ("P1S", "P0"), ("P2S", "P0"), ("P3S", "P0"), ("P4S", "P0"),
    ("P3S", "P1S"), ("P4S", "P1S"), ("P4S", "P3S"),
)


def summarize_answer_ablation(rows, judged=False):
    """同题配对比较，正值表示移除相应因素后得分提高。"""
    def summarize(group):
        metrics = {"f1": "f1"}
        if "A_em" in group[0]:
            metrics["em"] = "em"
        if judged:
            metrics["judge_acc"] = "judge_correct"
        scores = {
            v: {"ecr": sum(r[f"{v}_ecr"] for r in group) / len(group)}
            for v in ANSWER_VIEWS
        }
        result = {"samples": len(group), "scores": scores, "effects": {}}
        for name, suffix in metrics.items():
            for v in ANSWER_VIEWS:
                scores[v][name] = sum(r[f"{v}_{suffix}"] for r in group) / len(group)
            a, b, c, d = (scores[v][name] for v in ANSWER_VIEWS)
            result["effects"][name] = {
                "B-A": b - a, "D-C": d - c, "C-A": c - a, "D-B": d - b,
                "remove_latent": ((b - a) + (d - c)) / 2,
                "remove_extra": ((c - a) + (d - b)) / 2,
                "interaction": (d - c) - (b - a),
            }
        if judged:
            result["paired"] = {}
            for new, old in ("BA", "DC", "CA", "DB"):
                delta = [r[f"{new}_judge_correct"] - r[f"{old}_judge_correct"] for r in group]
                result["paired"][f"{new}-{old}"] = {"gains": delta.count(1), "losses": delta.count(-1)}
        return result

    result = summarize_qa_groups(rows, summarize)
    result["by_expansion"] = {}
    for label, extra in (("exact", False), ("with_extra", True)):
        subset = [r for r in rows if bool(r["extra_chunks"]) == extra]
        if subset:
            result["by_expansion"][label] = summarize(subset)
    return result


def _summarize_paired(rows, judged, views, pairs, **groupings):
    def summarize(group):
        metrics = {"f1": "f1"}
        if f"{views[0]}_em" in group[0]:
            metrics["em"] = "em"
        if judged:
            metrics["judge_acc"] = "judge_correct"
        averages = {**metrics, "ecr": "ecr", "confidence": "confidence", "margin": "margin"}
        scores = {}
        for view in views:
            scores[view] = {
                name: sum(row[f"{view}_{suffix}"] for row in group) / len(group)
                for name, suffix in averages.items()
            }
            if f"{view}_answer_type" in group[0]:
                scores[view]["by_answer_type"] = answer_type_groups([
                    {"score": row[f"{view}_f1"], "answer_type": row[f"{view}_answer_type"]}
                    for row in group
                ])
            if views == ROUTER_CAP_VIEWS and f"{view}_expansions" in group[0]:
                traces = [row[f"{view}_expansions"] for row in group]
                scores[view]["avg_rounds"] = sum(map(len, traces)) / len(group)
                scores[view]["avg_expanded_chunks"] = sum(
                    len(step) for trace in traces for step in trace
                ) / len(group)
                for name in ("evidence_recall", "evidence_precision", "all_evidence_recall"):
                    values = [v for row in group if (v := row[f"{view}_{name}"]) is not None]
                    scores[view][name] = sum(values) / len(values) if values else None
        effects = {
            name: {f"{new}-{old}": scores[new][name] - scores[old][name] for new, old in pairs}
            for name in metrics
        }
        paired = {}
        for new, old in pairs:
            pair = f"{new}-{old}"
            paired[pair] = {
                "prediction_changes": sum(r[f"{new}_prediction"] != r[f"{old}_prediction"] for r in group),
            }
            if judged:
                delta = [r[f"{new}_judge_correct"] - r[f"{old}_judge_correct"] for r in group]
                paired[pair].update(gains=delta.count(1), losses=delta.count(-1))
        return {"samples": len(group), "scores": scores, "effects": effects, "paired": paired}

    result = summarize_qa_groups(rows, summarize)
    for name, key in groupings.items():
        groups = defaultdict(list)
        for row in rows:
            groups[key(row)].append(row)
        result[name] = {label: summarize(group) for label, group in sorted(groups.items())}
    return result


def _evidence_blocks(row):
    return "single" if len(row["evidence_chunks"]) == 1 else "multiple"


def _coverage(row):
    if row["covered"] is None:
        return "unannotated"
    return "covered" if row["covered"] else "uncovered"


def summarize_block_prefill(rows, judged=False):
    """按同题差值比较预填方式。证据块数与原自主轨迹的覆盖情况均取自原评估。"""
    return _summarize_paired(
        rows, judged, PREFILL_VIEWS, _PREFILL_PAIRS,
        by_evidence_blocks=_evidence_blocks, by_coverage=_coverage,
    )


def summarize_sink_prefill(rows, judged=False):
    return _summarize_paired(
        rows, judged, SINK_PREFILL_VIEWS, _SINK_PREFILL_PAIRS,
        by_evidence_blocks=_evidence_blocks, by_coverage=_coverage,
    )


def summarize_auto_p1(rows, judged=False):
    return _summarize_paired(
        rows, judged, AUTO_P1_VIEWS, (("A1", "A0"),),
        by_coverage=_coverage, by_extra_bucket=lambda row: row["extra_bucket"],
    )


def summarize_router_cap(rows, judged=False):
    return _summarize_paired(
        rows, judged, ROUTER_CAP_VIEWS, (("cap2", "cap3"), ("cap1", "cap3"), ("cap1", "cap2")),
    )
