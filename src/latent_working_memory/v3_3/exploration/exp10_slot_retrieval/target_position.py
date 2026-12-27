"""在同一批 16 个窗口中交换标注证据所在窗口和远端背景窗口。"""

from bisect import bisect_right
from itertools import batched, islice
import json
import os
import random
from statistics import fmean
import subprocess
from time import perf_counter

import torch
from benchmarks.io import run_lock, write_json, write_jsonl

from ..backends import load_backend
from .analyze import ROOT, holm, paired, read_run
from .calibration import reference_queries
from .data import documents
from .memory import _sdcc, encode_queries
from .retrieval import slot_ranks
from .run import model_paths


def windows(tokenizer, text, question):
    document = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = document.input_ids, document.offset_mapping
    a, b = min(question.evidence)
    center = (a + b - 1) // 2
    token = bisect_right([left for left, _ in offsets], center) - 1
    target = min(token // 1024 * 1024, len(ids) - 1024)
    candidates = []
    for start in range(0, len(ids) - 1023, 1024):
        if abs(start - target) < 1024:
            continue
        left, right = offsets[start][0], offsets[start + 1023][1]
        if all(left >= end or right <= begin for begin, end in question.evidence):
            candidates.append(start)
    backgrounds = sorted(random.Random(f"42/{question.qid}").sample(candidates, 15))
    starts = backgrounds[:1] + [target] + backgrounds[1:]
    chunks = [ids[i : i + 1024] for i in starts]
    return starts, chunks, (token - target) // 256


def measurements(order, block):
    rank = order.index(block)
    return {
        "rank": rank + 1,
        "percentile": 1 - rank / 63,
        "hit4": rank < 4,
        "window4": any(idx // 4 == block // 4 for idx in order[:4]),
        "hit1": rank == 0,
        "top4": order[:4],
    }


@torch.inference_mode()
def evaluate(backend, text, question, bank):
    starts, chunks, offset = windows(backend.tokenizer, text, question)
    query = encode_queries(backend, [question.query], 8)
    row = {"id": question.qid, "window_starts": starts, "block_offset": offset}
    for placement, position in (("early", 1), ("late", 14)):
        if placement == "late":
            chunks[1], chunks[14] = chunks[14], chunks[1]
        tokens = [x for piece in chunks for x in piece]
        tokens[-1] = backend.adapter.writer_eos_id
        global_slots = _sdcc(backend, [tokens], 8, append_eos=False)[0].split(32)
        local_slots = _sdcc(backend, list(batched(tokens, 256)), 8, append_eos=False)
        row[placement] = {}
        for source, slots in (("G", global_slots), ("L", local_slots)):
            if len(slots) != 64 or any(len(chunk) != 32 for chunk in slots):
                raise ValueError("expected 64 complete blocks")
            ranks = next(slot_ranks(slots, query, bank))
            row[placement][source] = {
                m: measurements(ranks[m], position * 4 + offset)
                for m in ("fine", "pooled", "white", "fine_null", "white_null")
            }
    return row


def summarize(rows):
    scores = {}
    for placement in ("early", "late"):
        scores[placement] = {
            source: {
                method: {
                    key: fmean(r[placement][source][method][key] for r in rows)
                    for key in ("hit4", "window4", "percentile", "hit1")
                }
                for method in rows[0][placement][source]
            }
            for source in ("G", "L")
        }
    ids = [r["id"] for r in rows]
    tests = []
    for metric in ("hit4", "window4", "percentile"):
        delta = [r["late"]["G"]["fine"][metric] - r["early"]["G"]["fine"][metric] for r in rows]
        tests.append({"contrast": f"late-early_{metric}", **paired(ids, delta)})
    delta = [
        fmean(r[p]["L"]["fine"]["hit4"] - r[p]["G"]["fine"]["hit4"] for p in ("early", "late"))
        for r in rows
    ]
    tests.append({"contrast": "L-G_hit4", **paired(ids, delta)})
    holm(tests)
    return {
        "n": len(rows),
        "scores": scores,
        "tests": tests,
        "local_same_rank": sum(
            r["early"]["L"]["fine"]["rank"] == r["late"]["L"]["fine"]["rank"] for r in rows
        ),
    }


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise ValueError("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    directory = ROOT / "position/target-sdcc"
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    pool = json.loads((ROOT.parent / "pools/common-a120-g30.json").read_text())
    pilot = read_run("pilot-sdcc8")[0]["question_ids"]
    samples = list(islice(documents("common"), 24, None))
    ids = [key for key, _, _ in samples]
    if len(ids) != 96 or set(ids) != set(pool["answerable"]) - set(pilot):
        raise ValueError("expected the 96 common questions outside the pilot")
    base, checkpoint, _ = model_paths("sdcc", 8)
    protocol = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint": str(checkpoint),
        "base": str(base),
        "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "attention": "flash_attention_2",
        "torch": torch.__version__,
        "factor": 8,
        "target_positions": [1, 14],
        "window_tokens": 1024,
        "seed": 42,
        "question_ids": ids,
    }
    with run_lock(directory):
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("position intervention plan changed")
        write_json(path, protocol)
        start = perf_counter()
        backend = load_backend("sdcc", base, checkpoint)
        with torch.inference_mode():
            bank = reference_queries(backend)
        rows = []
        for key, text, (question,) in samples:
            path = parts / f"{key}.json"
            if not path.is_file():
                write_json(path, evaluate(backend, text, question, bank))
            rows.append(json.loads(path.read_text()))
            if len(rows) % 4 == 0:
                print(f"{len(rows)}/96 · {perf_counter() - start:.1f}s")
        report = summarize(rows)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", report)
        for test in report["tests"]:
            print(test["contrast"], test["delta"], test["holm"])


if __name__ == "__main__":
    main()
