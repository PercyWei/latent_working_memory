"""在完整 MuSiQue-Ans dev 的官方候选段落中检索支撑集合。"""

import argparse
from itertools import batched
import json
import os
from pathlib import Path
import random
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import transformers

from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.musique.data import _iter_samples
from benchmarks.qa_extension.bm25 import BM25Text
from latent_working_memory.baselines.dense_rag.retriever import DenseRetriever

from ..backends import load_backend
from . import ROOT
from .analyze import holm, paired
from .calibration import calibrate, probe_ranks, reference_queries, static_groups
from .memory import _tokenizer, encode_blocks, encode_queries
from .retrieval import slot_ranks
from .run import model_paths


def candidates():
    for sample, raw, spans in _iter_samples("dev", Path("data/benchmarks/musique"), "official"):
        texts = [sample.history[a:b] for a, b in spans.values()]
        gold = [i for i, p in enumerate(raw["paragraphs"]) if p["is_supporting"]]
        yield sample.id, sample.question, texts, gold


def support(row, key, k=4):
    gold = row["support"]
    hit = len(set(gold).intersection(row["rank"][key][:k]))
    return {
        "support_f1": 2 * hit / (len(gold) + k),
        "recall": hit / len(gold),
        "all": hit == len(gold),
    }


def summarize(rows):
    groups = {"all": rows}
    for hops in (2, 3, 4):
        groups[str(hops)] = [r for r in rows if len(r["support"]) == hops]
    result = {}
    for group, items in groups.items():
        measures = {}
        for key in items[0]["rank"]:
            scores = [support(r, key) for r in items]
            measures[key] = {m: fmean(s[m] for s in scores) for m in scores[0]}
        result[group] = {"n": len(items), "methods": measures}
    return result


@torch.inference_mode()
def evaluate(backend, dense, items, directory):
    start = perf_counter()
    vocab = _tokenizer(backend)
    weights, calibration = calibrate(backend)
    references = reference_queries(backend)
    write_json(directory / "calibration.json", calibration)
    print(f"calibration {calibration} · {perf_counter() - start:.1f}s")

    texts = list(dict.fromkeys(p for _, _, ps, _ in items for p in ps))
    ids = vocab(texts, add_special_tokens=False).input_ids
    by_length = sorted(range(len(texts)), key=lambda i: len(ids[i]))
    blocks, static = {}, {}
    for indices in batched(by_length, 32):
        tokens = [ids[i] for i in indices]
        blocks.update(zip(indices, encode_blocks(backend, tokens, 8), strict=True))
        static.update(zip(indices, static_groups(backend, tokens), strict=True))
        if len(blocks) % 2048 == 0 or len(blocks) == len(texts):
            print(f"write {len(blocks)}/{len(texts)} · {perf_counter() - start:.1f}s")
    if any(len(blocks[i]) != len(static[i]) for i in blocks):
        raise ValueError("static features are not aligned to memory slots")
    lookup = {p: i for i, p in enumerate(texts)}
    indices = [[lookup[p] for p in ps] for _, _, ps, _ in items]
    queries = [q for _, q, _, _ in items]
    dense_keys = dense.index([texts[i] for i in by_length])[torch.argsort(torch.tensor(by_length))]
    dense_results = dense.rank_batch([dense_keys[ix] for ix in indices], queries)
    query_ids = vocab(queries, add_special_tokens=False).input_ids
    features = [
        x for batch in batched(queries, 64) for x in encode_queries(backend, list(batch), 8)
    ]
    print(f"query and dense controls · {perf_counter() - start:.1f}s")

    rows = []
    for (qid, q, ps, gold), ix, (order, _), h, tokens in zip(
        items, indices, dense_results, features, query_ids, strict=True
    ):
        memory = [blocks[i] for i in ix]
        ranks = next(slot_ranks(memory, [h], references))
        ranks.update(probe_ranks(backend, memory, [static[i] for i in ix], tokens, weights))
        all_ids = list(range(len(ps)))
        ranks["random"] = random.Random(f"42/{qid}").sample(all_ids, len(ps))
        ranks["bm25"] = list(dict.fromkeys(BM25Text(ps).rank(q) + all_ids))
        ranks["dense"] = order
        if any(sorted(v) != all_ids for v in ranks.values()):
            raise ValueError(f"invalid rank for {qid}")
        rows.append(
            {
                "id": qid,
                "query": q,
                "support": gold,
                "slots": list(map(len, memory)),
                "rank": {key: v[:8] for key, v in ranks.items()},
            }
        )
        if len(rows) % 300 == 0:
            print(f"rank {len(rows)}/{len(items)} · {perf_counter() - start:.1f}s")
    return rows


def compare():
    expected = [(qid, gold) for qid, _, _, gold in candidates()]
    tests = []
    baselines = []
    for method in ("sdcc", "lclm"):
        directory = ROOT / "eval" / f"musique-{method}8"
        with (directory / "details.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        if [(r["id"], r["support"]) for r in rows] != expected:
            raise ValueError(f"incomplete or misaligned MuSiQue for {method}")
        if summarize(rows) != json.loads((directory / "summary.json").read_text()):
            raise ValueError(f"summary differs from per-question scores for {method}")
        baselines.append(
            [(r["rank"]["random"], r["rank"]["bm25"], r["rank"]["dense"]) for r in rows]
        )
        for treatment, control in (("fine", "mean"), ("fine", "pooled"), ("white", "fine")):
            delta = [
                support(r, treatment)["support_f1"] - support(r, control)["support_f1"]
                for r in rows
            ]
            tests.append(
                {
                    "run": directory.name,
                    "treatment": treatment,
                    "control": control,
                    **paired([r["id"] for r in rows], delta),
                }
            )
    if baselines[0] != baselines[1]:
        raise ValueError("common baselines differ between MuSiQue runs")
    holm(tests)
    (ROOT / "report").mkdir(exist_ok=True)
    write_json(ROOT / "report/musique_paired.json", tests)
    for t in tests:
        print(t["run"], t["treatment"], t["control"], f"{t['delta']:+.4f}", t["ci95"], t["holm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sdcc", "lclm", "compare"))
    args = parser.parse_args()
    if args.action == "compare":
        compare()
        return
    method = args.action
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    directory = ROOT / "eval" / f"musique-{method}8"
    directory.mkdir(parents=True, exist_ok=False)
    items = list(candidates())
    if len(items) != 2417 or any(not 2 <= len(g) <= 4 for _, _, _, g in items):
        raise ValueError("expected the complete 2–4 hop MuSiQue-Ans dev evaluation")
    base, checkpoint, embedding = model_paths(method, 8)
    plan = {
        "dataset": "MuSiQue-Ans v1.0 dev",
        "method": method,
        "factor": 8,
        "k": 4,
        "checkpoint": str(checkpoint),
        "base": str(base) if method == "sdcc" else None,
        "embedding": str(embedding),
        "dtype": "bfloat16",
        "attention": "flash_attention_2",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "question_ids": [q for q, _, _, _ in items],
    }
    with run_lock(directory):
        write_json(directory / "plan.json", plan)
        start = perf_counter()
        backend = load_backend(method, base, checkpoint)
        rows = evaluate(backend, DenseRetriever(embedding, "cuda"), items, directory)
        summary = summarize(rows)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summary)
        print(f"complete {directory} | {len(rows)} questions | {perf_counter() - start:.1f}s")
        for key, scores in summary["all"]["methods"].items():
            print(key, {m: round(value, 4) for m, value in scores.items()})


if __name__ == "__main__":
    main()
