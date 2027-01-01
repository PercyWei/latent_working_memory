"""在同一份历史上改变重放长度，并固定直接证据覆盖以考察背景块的影响。"""

import argparse
from itertools import batched, islice
import json
import math
import random
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.qa_extension.bm25 import BM25Text

from ..backends import load_backend
from . import decode_batch_size, require_single_gpu
from .analyze import LME, LOCOMO, ROOT, paired, read_run
from .calibration import reference_queries
from .data import documents
from .memory import _tokenizer, encode_document, encode_queries, fine_queries
from .replay import replay
from .retrieval import maxima_by_block, slot_ranks
from .run import model_paths


def choose(row, ranks):
    n = row["n_blocks"]
    indices = random.Random(f"42/{row['id']}").sample(range(n), n)
    fine = ranks["fine"]
    fixed = set(fine[:4])
    excluded = fixed | {i for span in row["overlap"] for i in span}
    background = [i for i in indices if i not in excluded][:12]
    if len(background) != 12:
        raise ValueError(f"not enough background for {row['id']}")
    nearest = sorted(
        range(n), key=lambda i: min((abs(i - anchor), j) for j, anchor in enumerate(fine[:4]))
    )
    oracle = list(
        dict.fromkeys([*row["centers"], *(i for hit in row["overlap"] for i in hit), *indices])
    )
    return {
        "near16": sorted(nearest[:16]),
        "oracle16": sorted(oracle[:16]),
        "fine1": fine[:1],
        "fine4": sorted(fine[:4]),
        "white4": sorted(ranks["white"][:4]),
        "fine_null4": sorted(ranks["fine_null"][:4]),
        "white_null4": sorted(ranks["white_null"][:4]),
        "white_null16": sorted(ranks["white_null"][:16]),
        "fine16": sorted(fine[:16]),
        "pooled16": sorted(ranks["pooled"][:16]),
        "bm25_16": sorted(ranks["bm25"][:16]),
        "white16": sorted(ranks["white"][:16]),
        "random16": sorted(indices[:16]),
        "expanded16": sorted([*fixed, *background]),
    }


def verify_scores(row, source, budget):
    """分数按原文块号排列，稳定降序必须同时复现主实验和预算实验的排序。"""
    scores = row["fine_scores"]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if (
        not row["id"] == source["id"] == budget["id"]
        or not row["doc"] == source["doc"] == budget["doc"]
        or len(scores) != source["n_blocks"]
        or len(scores) < 16
        or any(not math.isfinite(v) or abs(v) > 1.00001 for v in scores)
        or order[:8] != source["rank"]["fine"]
        or order[:16] != budget["rank"]["fine"]
    ):
        raise ValueError(f"MaxSim scores disagree with saved rankings for {row['id']}")


@torch.inference_mode()
def _maxsim(backend, text, questions, base, plan):
    """只重建原始 fine 分数，复用已有的选块和生成结果。"""
    memory = encode_document(backend, text, 8, 256, plan["native"])
    slots = F.normalize(torch.cat(memory.blocks).float())
    sizes = torch.tensor(list(map(len, memory.blocks)), device=slots.device)
    index = torch.arange(len(sizes), device=slots.device).repeat_interleave(sizes)
    rows, queries = [], []
    # 问题编码沿用原始每批 64 题和相同填充，按指定批量计算并传回逐题稀疏检索分数。
    for group in batched(questions, 64):
        ids = _tokenizer(backend)([q.query for q in group], add_special_tokens=False).input_ids
        queries.extend(fine_queries(backend, ids))
    for batch in batched(zip(questions, queries, strict=True), plan["sparse_batch_size"]):
        values = []
        for q, query in batch:
            source = base[q.qid]
            expected = source["query"], source["tokens"], source["memory_slots"]
            if (q.query, memory.tokens, len(slots)) != expected:
                raise ValueError(f"input or memory changed for {q.qid}")
            sim = slots @ F.normalize(query.float()).T
            values.append(maxima_by_block(sim, index, len(sizes)).mean(1))
        for (q, _), scores in zip(batch, torch.stack(values).tolist(), strict=True):
            rows.append({"id": q.qid, "doc": base[q.qid]["doc"], "fine_scores": scores})
    return rows


@torch.inference_mode()
def evaluate(backend, text, questions, base, plan, references):
    memory = encode_document(backend, text, 8, 256, plan["native"])
    lexical = BM25Text([text[a:b] for a, b in memory.spans])
    queries = []
    for start in range(0, len(questions), 64):
        queries.extend(encode_queries(backend, [q.query for q in questions[start : start + 64]], 8))
    choices, rows = [], []
    for q, ranks in zip(questions, slot_ranks(memory.blocks, queries, references), strict=True):
        source = base[q.qid]
        if len(memory.blocks) != source["n_blocks"] or memory.tokens != source["tokens"]:
            raise ValueError(f"memory segmentation changed for {q.qid}")
        ranks["bm25"] = list(dict.fromkeys([*lexical.rank(q.query), *range(source["n_blocks"])]))
        if ranks["bm25"][:8] != source["rank"]["bm25"]:
            raise ValueError(f"lexical index differs for {q.qid}")
        choices.append(choose(source, ranks))
        rows.append(
            {
                "id": q.qid,
                "doc": source["doc"],
                "rank": {
                    k: ranks[k][:16]
                    for k in ("fine", "white", "fine_null", "white_null", "pooled", "bm25")
                },
            }
        )
    replay(
        backend,
        memory,
        questions,
        rows,
        choices,
        plan["split"] == "locomo",
        False,
        sparse_batch_size=plan["sparse_batch_size"],
    )
    return rows


def summarize(rows, base, locomo):
    valid = [r for r in rows if base[r["id"]]["centers"]]
    metric = "f1" if locomo else "token_f1"
    matches, same_text, changed_coverage = 0, 0, 0
    for r in rows:
        old = base[r["id"]]["generation"]["fine"]
        y = r["generation"]
        direct = {i for hit in base[r["id"]]["overlap"] for i in hit}
        four = set(y["fine4"]["blocks"])
        expanded = set(y["expanded16"]["blocks"])
        if not four <= expanded or (expanded - four) & direct:
            raise ValueError(f"direct evidence coverage changed for {r['id']}")
        if not four <= set(y["near16"]["blocks"]) or not four <= set(y["fine16"]["blocks"]):
            raise ValueError(f"anchor blocks changed for {r['id']}")
        if four == set(old["blocks"]):
            matches += 1
            same_text += old["prediction"] == y["fine4"]["prediction"]
        changed_coverage += bool((set(y["fine16"]["blocks"]) - four) & direct)

    stats = {}
    for key in rows[0]["generation"]:
        scores = [r["generation"][key] for r in rows]
        recall = [
            fmean(i in r["generation"][key]["blocks"] for i in base[r["id"]]["centers"])
            for r in valid
        ]
        stats[key] = {
            metric: fmean(y[metric] for y in scores),
            "refusal": fmean(y["template_refusal"] for y in scores),
            "slots": fmean(y["slots"] for y in scores),
            "recall": fmean(recall),
            "all": fmean(x == 1 for x in recall),
            "all_contained": fmean(
                all(
                    set(hit) <= set(r["generation"][key]["blocks"])
                    for hit in base[r["id"]]["overlap"]
                )
                for r in valid
            ),
        }

    contrasts = {}
    for a, b in (
        ("fine4", "fine1"),
        ("expanded16", "fine4"),
        ("fine16", "expanded16"),
        ("near16", "expanded16"),
        ("near16", "fine16"),
        ("oracle16", "fine16"),
        ("fine16", "fine4"),
        ("fine16", "random16"),
        ("fine16", "bm25_16"),
        ("pooled16", "fine16"),
        ("white4", "fine4"),
        ("white16", "fine16"),
        ("fine_null4", "fine4"),
        ("white_null4", "white4"),
        ("white_null16", "white16"),
    ):
        deltas = [r["generation"][a][metric] - r["generation"][b][metric] for r in rows]
        contrasts[f"{a}-{b}"] = paired([r["doc"] for r in rows], deltas)
    return {
        "n": len(rows),
        "labeled": len(valid),
        "same_selection": matches,
        "same_prediction_given_selection": same_text,
        "fine16_added_evidence_blocks": changed_coverage,
        "conditions": stats,
        "exploratory": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*LOCOMO, *LME))
    parser.add_argument("--sparse-batch-size", type=int)
    parser.add_argument(
        "--scores-only", action="store_true", help="为已完成的预算实验补存逐块 MaxSim"
    )
    parser.add_argument("--limit", type=int, help="仅补算前若干篇，可继续补齐")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or not args.scores_only):
        parser.error("--limit requires --scores-only and a positive document count")
    cuda_visible_devices = require_single_gpu()
    source, _, old = read_run(args.source)
    base = {r["id"]: r for r in old}
    directory = ROOT / "budget" / args.source
    if args.scores_only:
        budget = list(map(json.loads, (directory / "details.jsonl").read_text().splitlines()))
        layout = source["width"], source["factor"]
        if [r["id"] for r in budget] != list(base) or layout != (256, 8):
            raise ValueError("expected matching 256-token 8x budget and evaluation runs")
        directory /= "maxsim"
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    plan = {
        "source": args.source,
        "sparse_batch_size": decode_batch_size(source["method"], args.sparse_batch_size),
        "source_commit": source["commit"],
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "method": source["method"],
        "native": source["native"],
        "split": source["split"],
        "question_ids": list(base),
        "device": torch.cuda.get_device_name(),
        "cuda_visible_devices": cuda_visible_devices,
        "torch": torch.__version__,
    }
    if args.scores_only:
        local_base, local_checkpoint, _ = model_paths(source["method"], source["factor"])
        model_base, model_checkpoint = local_base, local_checkpoint
        plan.update(
            dtype="bfloat16", attention="flash_attention_2", checkpoint=str(model_checkpoint)
        )
    else:
        model_base, model_checkpoint = source["base"], source["checkpoint"]
    with run_lock(directory):
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError(f"run plan differs in {directory}")
        write_json(path, plan)
        start = perf_counter()
        print(f"{len(base)} QA | {directory}", flush=True)
        backend = load_backend(plan["method"], model_base, model_checkpoint)
        if plan["method"] == "lclm" and backend.adapter.compression_ratio != 8:
            raise ValueError("expected an 8x LCLM checkpoint")
        with torch.inference_mode():
            references = () if args.scores_only else reference_queries(backend)
        rows = []
        for key, text, questions in islice(documents(plan["split"]), args.limit):
            path = parts / f"{key}.json"
            if path.exists():
                batch = json.loads(path.read_text())
            elif args.scores_only:
                batch = _maxsim(backend, text, questions, base, plan)
            else:
                batch = evaluate(backend, text, questions, base, plan, references)
            if args.scores_only:
                for i, (q, row) in enumerate(zip(questions, batch, strict=True), len(rows)):
                    verify_scores(row, base[q.qid], budget[i])
            if not path.exists():
                write_json(path, batch)
            rows.extend(batch)
            print(f"{len(rows)}/{len(base)} {key} · {perf_counter() - start:.1f}s", flush=True)
        if args.scores_only and args.limit is not None and len(rows) < len(base):
            return
        if [r["id"] for r in rows] != list(base):
            raise ValueError("question coverage differs from the main evaluation")
        if args.scores_only:
            write_jsonl(directory / "details.jsonl", rows)
            return
        summary = summarize(rows, base, plan["split"] == "locomo")
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summary)
        for key, values in summary["conditions"].items():
            print(key, {m: round(x, 4) for m, x in values.items()})


if __name__ == "__main__":
    main()
