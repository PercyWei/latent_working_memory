"""区分标注中心、边界、表面词重合与读出偏好。仅用于主实验后的解释。"""

from collections import Counter, defaultdict
import json
import re
from statistics import fmean, median, quantiles

from benchmarks.io import write_json
from benchmarks.scoring import score_locomo
from benchmarks.qa_extension.bm25 import _STOPWORDS, normalized
from benchmarks.vendor.locomo import normalize_answer

from .aligned import compare
from .analyze import LME, LOCOMO, ROOT, TRANSFER, holm, paired, read_run, recall, recall_by_half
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


def aligned_readout(directory):
    """同题同选块交换读入值。按直接证据的完整覆盖事后分组。"""
    plan, _, original = read_run(directory.name)
    base = {r["id"]: r for r in original}
    method = plan["method"]
    native = "N" if method == "lclm" else "G"
    with (directory / "details.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    if [r["id"] for r in rows] != list(base) or compare(rows, base, method) != json.loads(
        (directory / "summary.json").read_text()
    ):
        raise ValueError("aligned readout does not reproduce the recorded summary")
    groups = defaultdict(list)
    for r in rows:
        source = base[r["id"]]
        y = r["generation"]
        if r["centers"] != source["centers"] or r["reference"] != source["reference"]:
            raise ValueError(f"gold annotation differs for {r['id']}")
        for k, x in y.items():
            if (
                abs(
                    score_locomo(x["prediction"], r["reference"], int(source["category"])) - x["f1"]
                )
                > 1e-10
            ):
                raise ValueError(f"incorrect F1 for {r['id']}/{k}")
        if source["overlap"]:
            evidence = set().union(*source["overlap"])
            label = "".join(k for k in "GL" if evidence <= set(y[k + k]["blocks"]))
            groups[label or "neither"].append(y)
    docs = [r["doc"] for r in rows]
    views = defaultdict(list)
    for r in rows:
        y = r["generation"]
        delta = y["LL"]["f1"] - y["GL"]["f1"] - y["LG"]["f1"] + y["GG"]["f1"]
        replay_diff = y[native + native]["f1"] - base[r["id"]]["generation"]["fine"]["f1"]
        doc = r["doc"]
        views[native + native + "_replay"].append((doc, replay_diff))
        local_interaction = (
            y["LL"]["f1"] - y[native + "L"]["f1"] - y["L" + native]["f1"] + y[native + native]["f1"]
        )
        views["interaction_main_" + native + native].append((doc, local_interaction - replay_diff))
        views["interaction"].append((doc, delta))
        if y["GG"]["slots"] == 128 == y["LL"]["slots"]:
            views["interaction_128"].append((doc, delta))
        if all(0 < i < r["n_blocks"] - 1 for k in ("GG", "LL") for i in y[k]["blocks"]):
            views["interaction_interior"].append((doc, delta))
    sensitivity = {k: paired(*zip(*items, strict=True)) for k, items in views.items()}
    sensitivity["leave_one_out"] = {
        doc: fmean(x for d, x in views["interaction"] if d != doc) for doc in sorted(set(docs))
    }
    sensitivity["by_conversation"] = {
        doc: fmean(x for d, x in views["interaction"] if d == doc) for doc in sorted(set(docs))
    }
    return {
        "sensitivity": sensitivity,
        "recall_by_half": recall_by_half(rows),
        "full_coverage_by_selector": {
            label: {"n": len(v), "f1": {k: fmean(y[k]["f1"] for y in v) for k in v[0]}}
            for label, v in groups.items()
        },
        "exploratory": {
            f"{a}-{b}": paired(
                docs, [r["generation"][a]["f1"] - r["generation"][b]["f1"] for r in rows]
            )
            for a, b in (("GL", "GG"), ("LL", "LG"), ("LG", "GG"), ("LL", "GL"))
        },
    }


def text_readout(directory):
    """与对应的软槽选择逐题匹配。"""
    base = {r["id"]: r for r in read_run(LOCOMO[1])[2]}
    with (directory / "details.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    if [r["id"] for r in rows] != list(base):
        raise ValueError("unexpected raw text question order")
    report = json.loads((directory / "summary.json").read_text())
    differences = defaultdict(list)
    for r in rows:
        ref = base[r["id"]]
        for key, y in r["generation"].items():
            f1 = score_locomo(y["prediction"], ref["reference"], int(ref["category"]))
            if abs(f1 - y["f1"]) > 1e-10:
                raise ValueError(f"incorrect raw text F1 for {r['id']}/{key}")
            if key.endswith("_4x256"):
                method = key.split("_")[0]
                selected = ref["generation"][method]
                size = (ref["tokens"] + 31) // 32
                expected = [
                    j for i in selected["blocks"] for j in range(i * 8, min((i + 1) * 8, size))
                ]
                tokens = sum(min(256, ref["tokens"] - 256 * i) for i in selected["blocks"])
                if y["blocks"] != expected or y["slots"] != tokens:
                    raise ValueError(f"raw and compressed intervals differ for {r['id']}/{method}")
                differences[method].append(f1 - selected["f1"])
    for key, stats in report.items():
        if fmean(r["generation"][key]["f1"] for r in rows) != stats["text_f1"]:
            raise ValueError(f"raw text F1 summary differs for {key}")
    return {k: paired([r["doc"] for r in rows], values) for k, values in differences.items()}


def read_cost(directory):
    with (directory / "details.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    result = json.loads((directory / "summary.json").read_text())
    pilot = read_run(f"pilot-{directory.name}8")[2]
    if [r["id"] for r in rows] != [r["id"] for r in pilot] or len(rows) != 24:
        raise ValueError("timing and pilot questions differ")
    matches = sum(r["order"] == p["rank"]["fine"][:4] for r, p in zip(rows, pilot, strict=True))
    if matches != result["rank_matches"]:
        raise ValueError("incorrect number of matching rankings")
    for key, stats in result["stats"].items():
        values = [r[key] for r in rows]
        if (
            median(values) != stats["median"]
            or quantiles(values, n=10, method="inclusive")[-1] != stats["p90"]
        ):
            raise ValueError(f"timing summary differs for {key}")

    # 首次预填的差额除以单次额外查询成本，给出相同成本下的简单外推。
    crossover = []
    for r in rows:
        overhead = r["sparse_system_cached_ms"] - r["full_cached_ms"]
        if overhead > 0:
            crossover.append((r["full_prefill_ms"] - r["system_prefill_ms"]) / overhead)
    return {
        "cold_full_over_sparse": median(r["full_cold_ms"] / r["sparse_cold_ms"] for r in rows),
        "with_write_full_over_sparse": median(
            (r["write_ms"] + r["full_cold_ms"]) / (r["write_ms"] + r["sparse_cold_ms"])
            for r in rows
        ),
        "cached_sparse_over_full": median(
            r["sparse_system_cached_ms"] / r["full_cached_ms"] for r in rows
        ),
        "full_cache_faster": len(crossover),
        "estimated_crossover": median(crossover) if crossover else None,
        "slot_over_text": median(r["slot_bytes"] / r["text_bytes"] for r in rows),
        "full_kv_over_slot": median(r["full_kv_bytes"] / r["slot_bytes"] for r in rows),
    }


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
    raw = ROOT / "text/locomo"
    if (raw / "summary.json").is_file():
        write_json(ROOT / "report/text_same_blocks.json", text_readout(raw))
    methods = ("sdcc", "lclm")
    if all((ROOT / "timing" / m / "summary.json").is_file() for m in methods):
        write_json(
            ROOT / "report/read_cost.json", {m: read_cost(ROOT / "timing" / m) for m in methods}
        )
    for name, filename in zip(LOCOMO, ("aligned_readout.json", "aligned_lclm.json"), strict=True):
        directory = ROOT / "aligned" / name
        if (directory / "summary.json").is_file():
            write_json(ROOT / "report" / filename, aligned_readout(directory))


if __name__ == "__main__":
    main()
