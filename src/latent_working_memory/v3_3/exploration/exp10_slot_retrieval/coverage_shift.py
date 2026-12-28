"""按标注中心命中变化与固定模板分层，诊断对话与论文问答的交互差异。"""

from collections import defaultdict
import json
from statistics import fmean

import numpy as np
from benchmarks.io import write_json
from benchmarks.vendor.locomo import normalize_answer as normalize_locomo
from benchmarks.vendor.qasper import normalize_answer as normalize_qasper

from .analyze import LOCOMO, ROOT, read_run


STRATA = ("more", "same", "fewer")


def summarize(rows):
    samples = defaultdict(list)
    for row in rows:
        centers = row["centers"]
        if not centers:
            continue
        y = row["generation"]
        global_hits, local_hits = (
            sum(i in y[key]["blocks"] for i in centers) for key in ("GG", "LL")
        )
        # 固定同一组选中块，仅将解码器收到的表示由 G 替换为 L。
        gains = [y[m + "L"]["f1"] - y[m + "G"]["f1"] for m in "GL"]
        item = (row["doc"], *gains)
        samples["labeled"].append(item)
        samples[
            "more" if local_hits > global_hits else "fewer" if local_hits < global_hits else "same"
        ].append(item)
        if global_hits == 0 and local_hits == len(centers):
            samples["none_to_all"].append(item)
            if all(y[k]["slots"] == 128 for k in ("GG", "GL", "LG", "LL")):
                samples["none_to_all_128"].append(item)

    result = {}
    rng = np.random.default_rng(42)
    for key, records in sorted(samples.items()):
        docs, fixed_g, fixed_l = zip(*records, strict=True)
        names, index, counts = np.unique(docs, return_inverse=True, return_counts=True)
        interaction = np.subtract(fixed_l, fixed_g)
        sums = np.bincount(index, weights=interaction)
        draw = rng.integers(len(names), size=(10000, len(names)))
        estimates = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
        result[key] = {
            "n": len(records),
            "documents": len(names),
            "read_at_G": fmean(fixed_g),
            "read_at_L": fmean(fixed_l),
            "interaction": fmean(interaction),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        }
    return result


def answer_behavior(rows, locomo_categories):
    """对相同四种输入改用精确匹配和完整参考串，另检查固定模板在差中之差里的占比。"""
    keys = ("GG", "GL", "LG", "LL")
    stats = defaultdict(list)
    groups = defaultdict(list)
    is_dialogue = locomo_categories is not None
    norm = normalize_locomo if is_dialogue else normalize_qasper
    for r in rows:
        if is_dialogue:
            gold = r["reference"]
            if locomo_categories[r["id"]] == "3":
                gold = gold.split(";")[0]
            targets = [norm(gold)]
        else:
            targets = [norm(x["answer"]) for x in r["references"]]
        targets = [x for x in targets if x]
        outputs = [r["generation"][k] for k in keys]
        predictions = [norm(x["prediction"]) for x in outputs]
        flags = (
            [x["template_refusal"] for x in outputs]
            if is_dialogue
            else [p == "unanswerable" for p in predictions]
        )
        stats["template"].append(flags)
        stats["exact"].append([p in targets for p in predictions])
        stats["contains"].append([any(f" {x} " in f" {p} " for x in targets) for p in predictions])
        stats["tokens"].append([x["generated_tokens"] for x in outputs])
        gg, gl, lg, ll = [x["f1"] for x in outputs]
        group = "all" if all(flags) else "mixed" if any(flags) else "none"
        groups[group].append(ll - gl - lg + gg)

    result = {}
    for name, values in stats.items():
        means = [fmean(col) for col in zip(*values, strict=True)]
        gg, gl, lg, ll = means
        result[name] = dict(zip(keys, means, strict=True), interaction=ll - gl - lg + gg)
    result["template_groups"] = {
        key: {"n": len(v), "interaction": fmean(v), "contribution": sum(v) / len(rows)}
        for key, v in groups.items()
    }
    return result


def main():
    report = {}
    for method, name in zip(("sdcc", "lclm"), LOCOMO, strict=True):
        directory = ROOT / "aligned" / name
        rows = list(map(json.loads, (directory / "details.jsonl").read_text().splitlines()))
        categories = {r["id"]: r["category"] for r in read_run(name)[2]}
        if [r["id"] for r in rows] != list(categories):
            raise ValueError(f"incomplete aligned output for {name}")
        papers = read_run(f"qasper-{method}8")[2]
        lo, hi = min(r["n_blocks"] for r in rows), max(r["n_blocks"] for r in rows)
        common = [r for r in papers if lo <= r["n_blocks"] <= hi]
        dialogue, paper = summarize(rows), summarize(papers)

        # 只改变三层在总体中的权重。两方向均报告，不假定跨任务的条件分布可交换。
        def weighted(values, weights):
            return (
                sum(values[k]["interaction"] * weights[k]["n"] for k in STRATA)
                / weights["labeled"]["n"]
            )

        report[method] = {
            "locomo": dialogue,
            "answers": {
                "locomo": answer_behavior(rows, categories),
                "qasper": answer_behavior(papers, None),
            },
            "qasper": paper,
            "locomo_at_qasper_weights": weighted(dialogue, paper),
            "qasper_at_locomo_weights": weighted(paper, dialogue),
            "locomo_block_range": [lo, hi],
            "qasper_in_range": {"n": len(common), "papers": len({r["doc"] for r in common})},
        }
        print(method, "center gains", dialogue["more"]["n"], paper["more"]["n"])
    write_json(ROOT / "report/coverage_shift.json", report)


if __name__ == "__main__":
    main()
