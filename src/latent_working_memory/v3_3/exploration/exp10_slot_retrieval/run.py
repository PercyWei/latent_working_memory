"""检索实验。各历史独立提交结果，汇总前检查与计划完全一致。"""

import argparse
import json
from pathlib import Path
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import transformers
from benchmarks.io import run_lock, write_json, write_jsonl
from latent_working_memory.baselines.dense_rag.retriever import DenseRetriever

from ..backends import load_backend
from . import ROOT, decode_batch_size, require_single_gpu
from .data import documents, evidence_blocks
from .memory import encode_document, encode_queries
from .retrieval import baselines, slot_ranks
from .replay import replay, selections

SDCC = (
    "sdcc/semi-dynamic/ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-"
    "ratios=0.5_0.03125-enc=Qwen3-4B-Instruct-2507-lora-dec=Qwen3-4B-Instruct-2507-lora"
)


def model_paths(method, factor):
    root = Path.home() / "models"
    if method == "sdcc":
        checkpoint = root / "reproductions" / SDCC
    elif method == "lclm":
        checkpoint = root / "reproductions" / f"lclm/0.6b-4b-LCLM-{factor}x"
    elif method == "latentpress":
        checkpoint = Path(
            "artifacts/reproductions/latentpress/train/qwen3-4b-instruct-2507_sourceqa-2048_cr4"
        )
    else:
        raise ValueError(f"unknown compressor {method}")
    return root / "Qwen3-4B-Instruct-2507", checkpoint, root / "Qwen3-Embedding-0.6B"


def summarize(rows):
    eligible = [r for r in rows if r["centers"]]
    metrics = {}
    for name in rows[0]["rank"]:
        m = {}
        if eligible:
            for k in (1, 2, 4, 8):
                recalls = [fmean(i in r["rank"][name][:k] for i in r["centers"]) for r in eligible]
                m[f"recall{k}"] = fmean(recalls)
                m[f"all{k}"] = fmean(x == 1.0 for x in recalls)
                m[f"hit{k}"] = fmean(x > 0 for x in recalls)
        metrics[name] = m
    answers = {}
    for name in rows[0].get("generation", {}):
        items = [r["generation"][name] for r in rows]
        answers[name] = {
            key: fmean(g[key] for g in items)
            for key in (
                "slots",
                "template_refusal",
                "token_f1",
                "f1",
                "generated_tokens",
                "budget_repetition",
                "first_eos",
            )
            if key in items[0]
        }
    return {"n": len(rows), "labeled": len(eligible), "retrieval": metrics, "generation": answers}


@torch.inference_mode()
def evaluate(backend, dense, key, text, questions, args):
    memory = encode_document(backend, text, args.factor, args.width, args.native)
    if not torch.isfinite(torch.cat(memory.blocks)).all():
        raise ValueError("nonfinite projected memory")
    texts = [text[a:b] for a, b in memory.spans]
    queries = []
    for start in range(0, len(questions), 64):
        queries.extend(
            encode_queries(backend, [q.query for q in questions[start : start + 64]], args.factor)
        )
    rankings = slot_ranks(memory.blocks, queries)
    reference = baselines(texts, questions, dense)
    rows, orders = [], []
    for q, ranks, controls in zip(questions, rankings, reference, strict=True):
        orders.append(ranks | controls)
        hits, centers = evidence_blocks(memory.spans, q.evidence)
        rows.append(
            {
                "id": q.qid,
                "doc": key,
                "category": q.category,
                "query": q.query,
                "centers": centers,
                "overlap": hits,
                "n_blocks": len(texts),
                "memory_slots": sum(map(len, memory.blocks)),
                "tokens": memory.tokens,
                "rank": {name: order[:8] for name, order in (ranks | controls).items()},
            }
        )
    if args.decode:
        chosen = selections(orders, rows, args.decode, args.primary, args.k)
        replay(
            backend,
            memory,
            questions,
            rows,
            chosen,
            args.split == "locomo",
            "full" in args.decode,
            sparse_batch_size=args.sparse_batch_size,
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--method", choices=("sdcc", "lclm", "latentpress"), required=True)
    parser.add_argument("--factor", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--split", choices=("common", "heldout", "guards", "locomo"), required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--width", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--decode", nargs="+", default=[])
    parser.add_argument("--sparse-batch-size", type=int)
    parser.add_argument("--primary", default="fine")
    parser.add_argument("--k", type=int, choices=(1, 2, 4, 8), default=4)
    args = parser.parse_args()
    args.sparse_batch_size = decode_batch_size(args.method, args.sparse_batch_size)
    if args.method == "latentpress" and (not args.native or args.factor != 4):
        parser.error("LatentPress requires --native --factor 4")
    if len(set(args.decode)) != len(args.decode):
        parser.error("duplicate decode conditions")
    if args.split == "guards" and set(args.decode) & {"oracle", "omit"}:
        parser.error("no evidence supervision for guards")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")
    cuda_visible_devices = require_single_gpu()
    targets = list(documents(args.split))[: args.limit]
    base, checkpoint, embedding = model_paths(args.method, args.factor)
    ids = [q.qid for _, _, questions in targets for q in questions]
    plan = {
        **vars(args),
        "question_ids": ids,
        "checkpoint": str(checkpoint),
        "base": None if args.method == "lclm" else str(base),
        "embedding": str(embedding),
        "dtype": "bfloat16",
        "attention": "flash_attention_2",
        "device": torch.cuda.get_device_name(),
        "cuda_visible_devices": cuda_visible_devices,
        "generation_budget": 50 if args.split == "locomo" else 128,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    directory = ROOT / "eval" / args.run
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        plan_path = directory / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"run plan differs in {directory}")
        write_json(plan_path, plan)
        print(
            f"{args.run} | {len(targets)} histories, {len(ids)} questions | {directory}", flush=True
        )
        start = perf_counter()
        backend = load_backend(args.method, base, checkpoint)
        if args.method == "lclm" and backend.adapter.compression_ratio != args.factor:
            raise ValueError("LCLM compression factor differs from checkpoint")
        dense = DenseRetriever(embedding, "cuda")
        rows = []
        for step, (key, text, questions) in enumerate(targets, 1):
            path = parts / f"{key}.json"
            if not path.exists():
                t0 = perf_counter()
                batch = evaluate(backend, dense, key, text, questions, args)
                write_json(path, {"rows": batch, "seconds": perf_counter() - t0})
            record = json.loads(path.read_text())
            rows.extend(record["rows"])
            print(
                f"{step}/{len(targets)} {key} | {len(rows)} QA | {record['seconds']:.2f}s "
                f"| total {perf_counter() - start:.1f}s | {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                flush=True,
            )
        if [r["id"] for r in rows] != ids or len(set(ids)) != len(ids):
            raise ValueError("published questions do not match plan")
        if any(set(row.get("generation", {})) != set(args.decode) for row in rows):
            raise ValueError("missing predictions")
        summary = summarize(rows)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summary)
        print(f"complete: {len(rows)} questions, {summary['labeled']} labeled")
        for name, metrics in summary["generation"].items():
            print(name, {key: round(x, 4) for key, x in metrics.items()})
        for k, m in summary["retrieval"].items():
            if m:
                print(k, *(round(m[f"recall{n}"], 3) for n in (1, 2, 4, 8)))


if __name__ == "__main__":
    main()
