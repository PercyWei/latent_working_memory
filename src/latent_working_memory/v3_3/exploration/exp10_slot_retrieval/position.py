"""交换两个等长的内部区间，跟踪相同内容移动前后的检索排名。"""

import argparse
from collections import Counter
import json
import os
from statistics import fmean
import subprocess

import torch
import torch.nn.functional as F
from benchmarks.io import write_json, write_jsonl

from ..backends import SDCCBackend, load_backend
from .analyze import LME, LOCOMO, ROOT, holm, paired, read_run
from .calibration import reference_queries
from .data import documents
from .memory import _tokenizer, encode_blocks, encode_document, encode_queries
from .retrieval import slot_ranks
from .musique import support


METHODS = ("fine", "fine_null", "white", "white_null")


def swap(backend, text, blocks):
    """首尾保持原状。每半段含整数个 LCLM 窗，置换为对合。"""
    ids = _tokenizer(backend)(text, add_special_tokens=False).input_ids
    pad = (-(len(ids) + 1)) % 8 if isinstance(backend, SDCCBackend) else 0
    n = len(blocks)
    cuts = [0] + [256 * i - pad for i in range(1, n)] + [len(ids)]
    start = 4
    half = (n - start - 1) // 8 * 4
    mid = start + half
    stop = mid + half
    order = list(range(n))
    order[start:stop] = order[mid:stop] + order[start:mid]
    modified = [token for i in order for token in ids[cuts[i] : cuts[i + 1]]]
    shifted = encode_blocks(backend, [modified], 8)[0].split(list(map(len, blocks)))
    old = torch.cat(blocks[start:stop]).float()
    new = torch.cat([shifted[i] for i in order[start:stop]]).float()
    return shifted, order, start, stop, F.cosine_similarity(old, new).mean().item()


def displacement(before, after, order, start, stop, centers):
    n = stop - start
    mid = start + n // 2
    old = [i for i in before if start <= i < stop]
    new = [i for i in after if start <= i < stop]
    moved = [order[i] for i in new]
    # 从左半移到右半的块，跟随内容计算平均名次百分位增量。
    prior = fmean(rank for rank, i in enumerate(old) if i < mid)
    posterior = fmean(rank for rank, i in enumerate(moved) if i < mid)
    mapped = [order[i] for i in after[:4]]
    return {
        "shift": (prior - posterior) / (n - 1),
        "interior_top_before": (old[0] - start + 0.5) / n,
        "interior_top_after": (new[0] - start + 0.5) / n,
        "top_tracks_content": old[0] == moved[0],
        "top_tracks_position": old[0] == new[0],
        "top": before[0],
        "depth": (before[0] + 0.5) / len(order),
        "original": before[:4],
        "remapped": mapped,
        "recall4": fmean(i in before[:4] for i in centers) if centers else None,
        "remapped_recall4": fmean(i in mapped for i in centers) if centers else None,
    }


def summarize(rows):
    result = {}
    for name in METHODS:
        items = [r[name] for r in rows]
        values = paired([r["doc"] for r in rows], [d["shift"] for d in items])
        for k in (
            "interior_top_before",
            "interior_top_after",
            "top_tracks_content",
            "top_tracks_position",
            "depth",
            "recall4",
            "remapped_recall4",
        ):
            values[k] = fmean(d[k] for d in items if d[k] is not None)
        collisions = []
        for key in sorted({r["doc"] for r in rows}):
            freq = Counter(r[name]["top"] for r in rows if r["doc"] == key)
            n = freq.total()
            collisions.append(sum(v * (v - 1) for v in freq.values()) / (n * (n - 1)))
        values["mean_dialogue_collision"] = fmean(collisions)
        result[name] = values
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*LOCOMO, "compare"))
    args = parser.parse_args()
    if args.source == "compare":
        compare()
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    plan, _, base = read_run(args.source)
    directory = ROOT / "position" / args.source
    directory.mkdir(parents=True, exist_ok=False)
    by_id = {r["id"]: r for r in base}
    backend = load_backend(plan["method"], plan["base"], plan["checkpoint"])
    references = reference_queries(backend)
    rows, info = [], {}
    for key, text, questions in documents("locomo"):
        blocks = encode_document(backend, text, 8, 256, True).blocks
        shifted, order, start, stop, cosine = swap(backend, text, blocks)
        info[key] = {"permutation": order, "start": start, "stop": stop, "mean_cosine": cosine}
        queries = []
        for i in range(0, len(questions), 64):
            queries.extend(encode_queries(backend, [q.query for q in questions[i : i + 64]], 8))
        original = slot_ranks(blocks, queries, references)
        permuted = slot_ranks(shifted, queries, references)
        for q, a, b in zip(questions, original, permuted, strict=True):
            source = by_id[q.qid]
            data = {
                m: displacement(a[m], b[m], order, start, stop, source["centers"]) for m in METHODS
            }
            rows.append({"id": q.qid, "doc": key, **data})
        print(f"{key} · {len(rows)}/{len(base)} · {stop - start} moved · slot cosine {cosine:.6f}")
    if [r["id"] for r in rows] != list(by_id):
        raise ValueError("position and main question IDs differ")
    meta = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "document": info,
        "source": args.source,
        "source_commit": plan["commit"],
        "matches": sum(r["fine"]["original"] == by_id[r["id"]]["rank"]["fine"][:4] for r in rows),
    }
    write_json(directory / "plan.json", meta)
    write_jsonl(directory / "details.jsonl", rows)
    report = summarize(rows)
    write_json(directory / "summary.json", report)
    for k, m in report.items():
        print(k, m["delta"], m["recall4"], m["top_tracks_content"])


def first_choice(rows):
    """事后追踪交换前较早的那批内容，比较移到后段前后成为内部首选的频率。"""
    stats = {}
    for name in METHODS:
        items = [r[name] for r in rows]
        before = [r["interior_top_before"] < 0.5 for r in items]
        after = [r["interior_top_after"] > 0.5 for r in items]
        diff = [a - b for a, b in zip(after, before, strict=True)]
        stats[name] = {
            "before": sum(before),
            "after": sum(after),
            "shared_top4_fraction": fmean(
                len(set(r["original"]) & set(r["remapped"])) / 4 for r in items
            ),
            **paired([r["doc"] for r in rows], diff),
        }
    return stats


def compare():
    """在原生对话、长历史和多跳支撑段落内各做四项成对比较。"""
    results, top = {}, {}
    for dataset, names, folder in (
        ("locomo", LOCOMO, "position"),
        ("heldout", LME, "budget"),
        ("musique", ("musique-sdcc8", "musique-lclm8"), "eval"),
    ):
        tests = []
        for name in names:
            with (ROOT / folder / name / "details.jsonl").open() as stream:
                rows = list(map(json.loads, stream))
            if dataset == "musique":
                clusters = [r["id"] for r in rows]
                scores = {m: [support(r, m)["support_f1"] for r in rows] for m in METHODS}
            elif dataset == "locomo":
                top[name] = first_choice(rows)
                rows = [r for r in rows if r["fine"]["recall4"] is not None]
                clusters = [r["doc"] for r in rows]
                scores = {m: [r[m]["recall4"] for r in rows] for m in METHODS}
            else:
                gold = {r["id"]: r["centers"] for r in read_run(name)[2]}
                clusters = [r["id"] for r in rows]
                scores = {
                    m: [fmean(i in r["rank"][m][:4] for i in gold[r["id"]]) for r in rows]
                    for m in METHODS
                }
            for k in ("fine", "white"):
                baseline, adjusted = scores[k], scores[k + "_null"]
                delta = [a - b for a, b in zip(adjusted, baseline, strict=True)]
                tests.append(
                    {
                        "run": name,
                        "control": k,
                        "baseline": fmean(baseline),
                        "adjusted": fmean(adjusted),
                        **paired(clusters, delta),
                    }
                )
        holm(tests)
        results[dataset] = tests
        for t in tests:
            print(dataset, t["run"], t["control"], t["delta"], t["holm"])
    write_json(ROOT / "report/query_calibration.json", results)
    write_json(ROOT / "report/position_top.json", top)


if __name__ == "__main__":
    main()
