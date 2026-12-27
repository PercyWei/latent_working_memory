"""区分标注中心、边界、表面词重合与读出偏好。仅用于主实验后的解释。"""

from collections import Counter, defaultdict
import re
from statistics import fmean

from benchmarks.io import write_json
from benchmarks.qa_extension.bm25 import _STOPWORDS, normalized
from benchmarks.vendor.locomo import normalize_answer

from .analyze import LME, LOCOMO, ROOT, TRANSFER, holm, paired, read_run, recall
from .data import documents


def cues(split):
    """使用与 BM25 相同的词表规范化。去除发言者前缀，保留正文和日期。"""
    result = {}
    for _, text, questions in documents(split):
        for q in questions:
            terms = set(normalized(q.query).split()) - _STOPWORDS
            spans = []
            for start, end in q.evidence:
                content = re.sub(r"^(?:.+? said, |user: |assistant: )", "", text[start:end])
                spans.append(bool(set(normalized(content).split()) & terms))
            result[q.qid] = spans
    return result


def coverage(rows, method):
    def measure(r):
        chosen = set(r["rank"][method][:4])
        groups = [set(hit) for hit in r["overlap"]]
        return {
            "touch": fmean(bool(group & chosen) for group in groups),
            "center": recall(r, method),
            "contain": fmean(group <= chosen for group in groups),
            "all_contained": all(group <= chosen for group in groups),
        }

    items = [measure(r) for r in rows]
    return {key: fmean(item[key] for item in items) for key in items[0]}


def behavior(rows, method, metric):
    """按空格分词后，完整的规范化参考串必须出现在预测中。"""
    scores, lengths, contains, exact, refusal = [], [], [], [], []
    for r in rows:
        y = r["generation"][method]
        scores.append(y[metric])
        lengths.append(y["generated_tokens"])
        refusal.append(y["template_refusal"])
        gold = normalize_answer(r["reference"])
        pred = normalize_answer(y["prediction"])
        contains.append(bool(gold) and f" {gold} " in f" {pred} ")
        exact.append(bool(gold) and gold == pred)
    return {
        metric: fmean(scores),
        "tokens": fmean(lengths),
        "contains": fmean(contains),
        "exact": fmean(exact),
        "refusal": fmean(refusal),
    }


def duplicate_answers(rows):
    counts = Counter()
    for row in rows:
        duplicates = defaultdict(list)
        for item in row["generation"].values():
            if item["blocks"] is not None:
                duplicates[tuple(item["blocks"])].append(item["prediction"])
        for predictions in duplicates.values():
            if len(predictions) > 1:
                counts["matched_inputs"] += 1
                counts["different_text"] += len(set(predictions)) > 1
    return dict(counts)


def report(name, lexical):
    plan, summary, rows = read_run(name)
    metric = "f1" if plan["split"] == "locomo" else "token_f1"
    valid = [r for r in rows if r["centers"]]
    groups = defaultdict(list)
    groups["all"] = rows
    methods = ("fine", "white", "mean", "fine_mean", "pooled", "bm25", "dense", "random")
    for r in valid:
        if len(lexical[r["id"]]) != len(r["centers"]):
            raise ValueError(f"label count differs for {r['id']}")
        groups["word_overlap" if any(lexical[r["id"]]) else "no_word_overlap"].append(r)
        groups["bm25_hit" if recall(r, "bm25") else "bm25_miss"].append(r)
        if r["category"] == "multi-session":
            groups["multi_session"].append(r)
        if len(set(r["centers"])) <= plan["k"]:
            groups["within_budget"].append(r)
        if not any(set(indices) & set(r["rank"]["fine"][:4]) for indices in r["overlap"]):
            groups["untouched"].append(r)
        if all(set(indices) <= set(r["rank"]["fine"][:4]) for indices in r["overlap"]):
            groups["contained"].append(r)
    if name in LME:
        groups["short_nonpreference"] = [
            r
            for r in rows
            if r["category"] != "single-session-preference"
            and 1 <= len(normalize_answer(r["reference"]).split()) <= 5
        ]

    details = {}
    for group, items in groups.items():
        labeled = [r for r in items if r["centers"]]
        details[group] = {
            "n": len(items),
            "labeled": len(labeled),
            "can_contain": sum(len(set().union(*r["overlap"])) <= plan["k"] for r in labeled),
            "did_contain": sum(
                set().union(*r["overlap"]) <= set(r["rank"]["fine"][: plan["k"]]) for r in labeled
            ),
            "recall4": {m: fmean(recall(r, m) for r in labeled) for m in methods},
            "answers": {m: behavior(items, m, metric) for m in summary["generation"]},
        }

    paired_checks = {}
    for control in ("full", "random", "omit", "bm25"):
        delta = [r["generation"]["fine"][metric] - r["generation"][control][metric] for r in rows]
        paired_checks[control] = paired([r["doc"] for r in rows], delta)
    paired_checks["white_vs_fine"] = paired(
        [r["doc"] for r in valid], [recall(r, "white") - recall(r, "fine") for r in valid]
    )
    # 保持查询端分辨率不变，比较块内 MaxSim 与两侧均值的余弦。
    for treatment, control in (("pooled", "mean"), ("fine", "fine_mean")):
        paired_checks[f"{treatment}_vs_{control}"] = paired(
            [r["doc"] for r in valid],
            [recall(r, treatment) - recall(r, control) for r in valid],
        )
    return {
        "coverage": {m: coverage(valid, m) for m in methods},
        "duplicates": duplicate_answers(rows),
        "groups": details,
        "exploratory": paired_checks,
    }


def write_contrasts():
    """原生整篇与带逐块 EOS 的独立写入比较。块边界可有差别。"""
    original, chunks = (read_run(name)[2] for name in (LOCOMO[0], TRANSFER[0]))
    docs = [r["doc"] for r in original]
    gains = {key: [] for key in ("fine", "full", "bm25")}
    for a, b in zip(original, chunks, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("mismatched LoCoMo order")
        for key in gains:
            gains[key].append(b["generation"][key]["f1"] - a["generation"][key]["f1"])
    gains["sparse_gain"] = [a - b for a, b in zip(gains["fine"], gains["full"], strict=True)]
    return {key: paired(docs, delta) for key, delta in gains.items()}


def main():
    output = {}
    for split, names in (("locomo", LOCOMO + TRANSFER), ("heldout", LME)):
        lexical = cues(split)
        for name in names:
            output[name] = report(name, lexical)
            print(name, output[name]["duplicates"])
    holm(
        [
            result["exploratory"][contrast]
            for result in output.values()
            for contrast in ("pooled_vs_mean", "fine_vs_fine_mean")
        ]
    )
    output[TRANSFER[0]]["versus_native_write"] = write_contrasts()
    write_json(ROOT / "report/diagnostics.json", output)


if __name__ == "__main__":
    main()
