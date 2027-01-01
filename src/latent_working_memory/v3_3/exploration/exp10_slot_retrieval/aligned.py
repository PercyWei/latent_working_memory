"""保持 SDCC 的池化、EOS 和选块边界不变，交换用于检索与读出的生成槽。"""

import argparse
from collections import defaultdict
from copy import copy
from itertools import batched, combinations
import json
from statistics import fmean
import subprocess
from time import perf_counter

import torch
from benchmarks.io import run_lock, write_json, write_jsonl

from ..backends import LCLMBackend, load_backend
from ..soft_inputs import session_tokenization
from . import decode_batch_size, require_single_gpu
from .analyze import LOCOMO, ROOT, holm, paired, read_run, recall
from .data import documents
from .memory import Memory, _sdcc, encode_document, encode_queries
from .replay import replay
from .retrieval import slot_ranks
from .run import summarize


VIEWS = {"G": "G", "N": "w4", "L": "w1"}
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


def causal_slots(model, ids, width):
    encoder = copy(model.encoder)
    encoder.encoder_window_size = width
    encoder.chunks_per_window = width // encoder.compression_ratio
    return model._project_latent_embeddings_synced(encoder([ids]))[0]


def causal_windows(backend, native, text, widths):
    model = backend.adapter.model
    encoder = model.encoder
    if (
        encoder.encoder_window_size,
        encoder.boundary_overlap,
        encoder.pooling,
        encoder.is_causal,
        model.adapter.adapter_type,
    ) != (1024, 0, "mean", True, "mlp"):
        raise ValueError("unexpected native LCLM configuration")
    ids = backend.adapter.embed_tokenizer(text, add_special_tokens=False).input_ids
    context = encoder.embed_model.config.max_position_embeddings
    if len(ids) > context:
        raise ValueError("document exceeds the encoder context window")
    values = {}
    for name, width in [("G", context), *[(f"w{w}", 256 * w) for w in widths]]:
        if name == "w4":
            values[name] = native
            continue
        slots = causal_slots(model, ids, width)
        if len(slots) != sum(map(len, native.blocks)) or not torch.isfinite(slots).all():
            raise ValueError(f"invalid LCLM memory for {name}")
        values[name] = Memory(list(slots.split(32)), native.spans, native.tokens)
    return values


def causal_tests(rows):
    valid = [r for r in rows if r["centers"]]
    docs = [r["doc"] for r in rows]
    tests = []
    for a, b in combinations("GNL", 2):
        diff = [recall(r, VIEWS[b]) - recall(r, VIEWS[a]) for r in valid]
        tests.append({"contrast": f"recall_{b}-{a}", **paired([r["doc"] for r in valid], diff)})
        diff, interaction = [], []
        for r in rows:
            y = r["generation"]
            aa, ab, ba, bb = [y[k]["f1"] for k in (a + a, a + b, b + a, b + b)]
            diff.append(bb - aa)
            interaction.append(bb - ab - ba + aa)
        tests.append({"contrast": f"{b + b}-{a + a}", **paired(docs, diff)})
        tests.append({"contrast": f"interaction_{b}-{a}", **paired(docs, interaction)})
    return tests


def write_windows(backend, text, widths):
    native = encode_document(backend, text, 8, 256, True)
    if isinstance(backend, LCLMBackend):
        return causal_windows(backend, native, text, widths)
    ids, _ = session_tokenization(backend.tokenizer, [text], backend.adapter.writer_eos_id)
    if ids[:-1] != backend.tokenizer(text, add_special_tokens=False).input_ids:
        raise ValueError("unexpected special tokens in native SDCC input")
    return {"G": native, **{f"w{w}": local_memory(backend, native, ids, w) for w in widths}}


@torch.inference_mode()
def evaluate(backend, text, questions, source, batch_size):
    causal = isinstance(backend, LCLMBackend)
    windows = write_windows(backend, text, WINDOWS)
    native = windows["w4" if causal else "G"]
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
    for name, memory in windows.items():
        for r, order in zip(rows, slot_ranks(memory.blocks, queries), strict=True):
            r["rank"][name] = order["fine"][:8]
            r["rank"][name + "_white"] = order["white"][:8]

    roles = "GNL" if causal else "GL"
    choices = [{k: sorted(r["rank"][VIEWS[k]][:4]) for k in roles} for r in rows]
    for value in roles:
        records = [{} for _ in questions]
        replay(
            backend,
            windows[VIEWS[value]],
            questions,
            records,
            choices,
            True,
            not causal and value == "L",
            batch_size,
        )
        for r, record in zip(rows, records, strict=True):
            r["reference"] = record["reference"]
            for key, output in record["generation"].items():
                label = "full_L" if key == "full" else key + value
                r["generation"][label] = output
    return rows


def sdcc_tests(rows):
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
    return tests


def compare(rows, source, method):
    roles = "GNL" if method == "lclm" else "GL"
    for r in rows:
        for key in roles:
            expected = sorted(r["rank"][VIEWS[key]][:4])
            selected = [r["generation"][key + value] for value in roles]
            if any(y["blocks"] != expected or y["slots"] != selected[0]["slots"] for y in selected):
                raise ValueError(f"crossed intervals differ for {r['id']}/{key}")
    result = summarize(rows)
    tests = causal_tests(rows) if method == "lclm" else sdcc_tests(rows)
    holm(tests)
    native = "N" if method == "lclm" else "G"
    same = [r for r in rows if r["rank"][VIEWS[native]][:4] == source[r["id"]]["rank"]["fine"][:4]]
    result["tests"] = tests
    result["same_rank"] = len(same)
    result["same_answer_given_rank"] = sum(
        r["generation"][native + native]["prediction"]
        == source[r["id"]]["generation"]["fine"]["prediction"]
        for r in same
    )
    result["top_depth"] = {
        m: fmean((r["rank"][m][0] + 0.5) / r["n_blocks"] for r in rows) for m in rows[0]["rank"]
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sdcc", "lclm"), nargs="?", default="sdcc")
    parser.add_argument("--sparse-batch-size", type=int)
    args = parser.parse_args()
    method = args.method
    name = LOCOMO[1] if method == "lclm" else LOCOMO[0]
    batch_size = decode_batch_size(method, args.sparse_batch_size)
    cuda_visible_devices = require_single_gpu()
    plan, _, old = read_run(name)
    source = {r["id"]: r for r in old}
    directory = ROOT / "aligned" / name
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    protocol = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_commit": plan["commit"],
        "source": name,
        "windows": list(WINDOWS),
        "device": torch.cuda.get_device_name(),
        "cuda_visible_devices": cuda_visible_devices,
        "torch": torch.__version__,
        "factor": 8,
        "k": 4,
        "sparse_batch_size": batch_size,
        "question_ids": list(source),
    }
    with run_lock(directory):
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("aligned run plan changed")
        write_json(path, protocol)
        start = perf_counter()
        backend = load_backend(method, plan["base"], plan["checkpoint"])
        rows = []
        for key, text, questions in documents("locomo"):
            path = parts / f"{key}.json"
            if not path.exists():
                write_json(path, evaluate(backend, text, questions, source, batch_size))
            rows.extend(json.loads(path.read_text()))
            print(f"{key} · {len(rows)}/{len(source)} · {perf_counter() - start:.1f}s")
        if [r["id"] for r in rows] != list(source):
            raise ValueError("unaligned questions")
        report = compare(rows, source, method)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", report)
        print("recall", {k: v["recall4"] for k, v in report["retrieval"].items()})
        print("f1", {k: v["f1"] for k, v in report["generation"].items()})


if __name__ == "__main__":
    main()
