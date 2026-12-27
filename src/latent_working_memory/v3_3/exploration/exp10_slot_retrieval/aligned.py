"""保持 SDCC 的池化、EOS 和选块边界不变，交换用于检索与读出的生成槽。"""

from collections import defaultdict
from itertools import batched
import json
import os
from statistics import fmean
import subprocess
from time import perf_counter

import torch
from benchmarks.io import run_lock, write_json, write_jsonl

from ..backends import load_backend
from ..soft_inputs import session_tokenization
from .analyze import ROOT, holm, paired, read_run, recall
from .data import documents
from .memory import Memory, _sdcc, encode_document, encode_queries
from .replay import replay
from .retrieval import slot_ranks
from .run import summarize


SOURCE = "locomo-sdcc8-native"
WINDOWS = (1, 4, 16, 64)


def local_memory(backend, native, ids, width):
    """各窗口独立前向。第一池左补齐，最后一窗包含原本唯一的 EOS。"""
    slots = list(map(len, native.blocks))
    sizes = [8 * n for n in slots]
    sizes[0] -= (-len(ids)) % 8
    parts = []
    start = 0
    groups = defaultdict(list)
    for lengths in batched(sizes, width):
        stop = start + sum(lengths)
        groups[stop - start].append((len(parts), ids[start:stop]))
        parts.append(None)
        start = stop
    if start != len(ids):
        raise ValueError("native pooling is misaligned")
    # 同长度输入一起写入，避免把额外填充或结束标记带进正文。
    for size, items in groups.items():
        for batch in batched(items, max(1, 16384 // size)):
            indices, inputs = zip(*batch, strict=True)
            values = _sdcc(backend, inputs, 8, append_eos=False)
            for i, value in zip(indices, values, strict=True):
                if len(value) != sum(slots[i * width : (i + 1) * width]):
                    raise ValueError("pool boundary moved")
                parts[i] = value
    blocks = torch.cat(parts).split(slots)
    return Memory(list(blocks), native.spans, native.tokens)


@torch.inference_mode()
def evaluate(backend, text, questions, source):
    native = encode_document(backend, text, 8, 256, True)
    ids, _ = session_tokenization(backend.tokenizer, [text], backend.adapter.writer_eos_id)
    if ids[:-1] != backend.tokenizer(text, add_special_tokens=False).input_ids:
        raise ValueError("unexpected special tokens in native SDCC input")
    queries = [
        pair
        for batch in batched(questions, 64)
        for pair in encode_queries(backend, [q.query for q in batch], 8)
    ]
    rows = []
    for q in questions:
        base = source[q.qid]
        if base["n_blocks"] != len(native.blocks) or base["tokens"] != native.tokens:
            raise ValueError(f"block layout differs for {q.qid}")
        rows.append(
            {
                "id": q.qid,
                "doc": base["doc"],
                "centers": base["centers"],
                "n_blocks": base["n_blocks"],
                "memory_slots": base["memory_slots"],
                "rank": {},
                "generation": {},
            }
        )
    windows = {f"w{w}": local_memory(backend, native, ids, w) for w in WINDOWS}
    for name, memory in {"G": native, **windows}.items():
        for r, order in zip(rows, slot_ranks(memory.blocks, queries), strict=True):
            r["rank"][name] = order["fine"][:8]
            r["rank"][name + "_white"] = order["white"][:8]

    choices = [{"G": sorted(r["rank"]["G"][:4]), "L": sorted(r["rank"]["w1"][:4])} for r in rows]
    for value, memory in (("G", native), ("L", windows["w1"])):
        records = [{} for _ in questions]
        replay(backend, memory, questions, records, choices, True, value == "L", 64)
        for r, record in zip(rows, records, strict=True):
            r["reference"] = record["reference"]
            for key, output in record["generation"].items():
                label = "full_L" if key == "full" else key + value
                r["generation"][label] = output
    return rows


def compare(rows, source):
    result = summarize(rows)
    docs = [r["doc"] for r in rows]
    valid = [r for r in rows if r["centers"]]
    tests = [
        {
            "contrast": "recall_w1-G",
            **paired([r["doc"] for r in valid], [recall(r, "w1") - recall(r, "G") for r in valid]),
        }
    ]
    contrasts = defaultdict(list)
    for row in rows:
        y = row["generation"]
        for selector in ("G", "L"):
            a, b = y[selector + "G"], y[selector + "L"]
            if a["blocks"] != b["blocks"] or a["slots"] != b["slots"]:
                raise ValueError("readout comparison did not use identical intervals")
        if y["full_L"]["slots"] != row["memory_slots"]:
            raise ValueError("full aligned read changed length")
        gg, gl, lg, ll = (y[k]["f1"] for k in ("GG", "GL", "LG", "LL"))
        contrasts["LL-GG"].append(ll - gg)
        contrasts["selection"].append(((lg - gg) + (ll - gl)) / 2)
        contrasts["values"].append(((gl - gg) + (ll - lg)) / 2)
        contrasts["interaction"].append(ll - gl - lg + gg)
        contrasts["LL-full_L"].append(ll - y["full_L"]["f1"])
    for key, values in contrasts.items():
        tests.append({"contrast": key, **paired(docs, values)})
    holm(tests)
    same = [r for r in rows if r["rank"]["G"][:4] == source[r["id"]]["rank"]["fine"][:4]]
    result["tests"] = tests
    result["same_rank"] = len(same)
    result["same_answer_given_rank"] = sum(
        r["generation"]["GG"]["prediction"] == source[r["id"]]["generation"]["fine"]["prediction"]
        for r in same
    )
    result["top_depth"] = {
        m: fmean((r["rank"][m][0] + 0.5) / r["n_blocks"] for r in rows) for m in rows[0]["rank"]
    }
    return result


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise ValueError("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    plan, _, old = read_run(SOURCE)
    source = {r["id"]: r for r in old}
    directory = ROOT / "aligned" / SOURCE
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    protocol = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_commit": plan["commit"],
        "source": SOURCE,
        "windows": list(WINDOWS),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "factor": 8,
        "k": 4,
        "sparse_batch_size": 64,
        "question_ids": list(source),
    }
    with run_lock(directory):
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("aligned run plan changed")
        write_json(path, protocol)
        start = perf_counter()
        backend = load_backend("sdcc", plan["base"], plan["checkpoint"])
        rows = []
        for key, text, questions in documents("locomo"):
            path = parts / f"{key}.json"
            if not path.exists():
                write_json(path, evaluate(backend, text, questions, source))
            rows.extend(json.loads(path.read_text()))
            print(f"{key} · {len(rows)}/{len(source)} · {perf_counter() - start:.1f}s")
        if [r["id"] for r in rows] != list(source):
            raise ValueError("unaligned questions")
        report = compare(rows, source)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", report)
        print("recall", {k: v["recall4"] for k, v in report["retrieval"].items()})
        print("f1", {k: v["f1"] for k, v in report["generation"].items()})


if __name__ == "__main__":
    main()
