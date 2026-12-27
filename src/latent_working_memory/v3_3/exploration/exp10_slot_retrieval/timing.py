"""单题首 token 的同步分段计时。只跑一个排序条件，不构建额外文档索引。"""

import argparse
from itertools import islice
import json
import os
from statistics import median, quantiles
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from benchmarks.io import write_json, write_jsonl
from benchmarks.locomo.reader import read_prefixes

from ..backends import load_backend
from ..probe import prefill
from ..soft_inputs import SoftHistory
from . import ROOT
from .data import documents
from .memory import _tokenizer, encode_document, fine_queries
from .retrieval import maxima_by_block
from .run import model_paths


def measured(fn, *args):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn(*args)
    torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1000


def query_vector(backend, query):
    ids = _tokenizer(backend)([query], add_special_tokens=False).input_ids
    return fine_queries(backend, ids)[0]


def select(slots, blocks, query):
    sizes = torch.tensor([len(block) for block in blocks], device=slots.device)
    index = torch.arange(len(blocks), device=slots.device)
    index = index.repeat_interleave(sizes, output_size=len(slots))
    sim = F.normalize(slots.float()) @ F.normalize(query.float()).T
    scores = maxima_by_block(sim, index, len(blocks)).mean(1)
    order = scores.argsort(descending=True, stable=True)[:4].tolist()
    return order, torch.cat([blocks[i] for i in sorted(order)])


def first(backend, cache, size, embeddings):
    read_prefixes(
        backend.decoder,
        [cache],
        [size],
        [embeddings],
        [1],
        backend.eos_id,
        lambda _i, _item: None,
        vocab_size=backend.vocab_size,
    )


@torch.inference_mode()
def profile(backend, sample, native):
    key, text, (q,) = sample
    memory, write_ms = measured(encode_document, backend, text, 8, 256, native)
    slots = torch.cat(memory.blocks)
    data = SoftHistory(slots, {}, [], {})
    prefix, suffix, _ = backend.prepare(data, q.prompt, 128)
    sink = prefix[: -len(slots)]
    query, query_ms = measured(query_vector, backend, q.query)
    (order, selected), scan_ms = measured(select, slots, memory.blocks, query)
    full, full_ms = measured(prefill, backend.decoder, prefix)
    _, warm_ms = measured(first, backend, full, len(prefix), suffix)
    kv_bytes = sum(t.nbytes for pair in full for t in pair)
    del full
    system, system_ms = measured(prefill, backend.decoder, sink)
    _, short_ms = measured(first, backend, system, len(sink), torch.cat((selected, suffix)))
    return {
        "id": key,
        "order": order,
        "tokens": memory.tokens,
        "slots": len(slots),
        "selected": len(selected),
        "text_bytes": len(text.encode()),
        "slot_bytes": slots.nbytes,
        "full_kv_bytes": kv_bytes,
        "write_ms": write_ms,
        "query_ms": query_ms,
        "scan_ms": scan_ms,
        "full_prefill_ms": full_ms,
        "full_cached_ms": warm_ms,
        "system_prefill_ms": system_ms,
        "short_read_ms": short_ms,
        "full_cold_ms": full_ms + warm_ms,
        "sparse_cold_ms": query_ms + scan_ms + system_ms + short_ms,
        "sparse_system_cached_ms": query_ms + scan_ms + short_ms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sdcc", "lclm"))
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        parser.error("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    directory = ROOT / "timing" / args.method
    directory.mkdir(parents=True, exist_ok=False)
    pilot = ROOT / "eval" / f"pilot-{args.method}8" / "details.jsonl"
    with pilot.open() as stream:
        expected = {r["id"]: r["rank"]["fine"][:4] for r in map(json.loads, stream)}
    base, checkpoint, _ = model_paths(args.method, 8)
    backend = load_backend(args.method, base, checkpoint)
    samples = list(islice(documents("common"), 25))
    native = args.method == "lclm"
    profile(backend, samples[-1], native)
    rows = []
    for i, sample in enumerate(samples[:-1], 1):
        row = profile(backend, sample, native)
        row["rank_match"] = row["order"] == expected[row["id"]]
        rows.append(row)
        print(
            f"{i}/24 {row['id']} | cold {row['full_cold_ms']:.1f}/{row['sparse_cold_ms']:.1f} ms "
            f"| cached {row['full_cached_ms']:.1f} ms"
        )
    stats = {}
    for key, value in rows[0].items():
        if key in ("id", "order", "rank_match"):
            continue
        values = [r[key] for r in rows]
        stats[key] = {
            "median": median(values),
            "p90": quantiles(values, n=10, method="inclusive")[-1],
        }
    result = {
        "method": args.method,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "checkpoint": str(checkpoint),
        "native": native,
        "factor": 8,
        "width": 256,
        "k": 4,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "n": len(rows),
        "rank_matches": sum(r["rank_match"] for r in rows),
        "stats": stats,
    }
    write_jsonl(directory / "details.jsonl", rows)
    write_json(directory / "summary.json", result)
    print(directory, result["rank_matches"], "matching rankings")


if __name__ == "__main__":
    main()
