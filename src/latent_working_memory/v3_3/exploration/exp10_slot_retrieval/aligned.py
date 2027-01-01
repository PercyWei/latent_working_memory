"""在同一倍率和池化边界上交换 SDCC 或 LCLM 的检索槽与读出槽。"""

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
from .analyze import ROOT, holm, paired, read_run, recall
from .data import documents, evidence_blocks
from .memory import Memory, _sdcc, encode_document, encode_queries
from .replay import replay
from .retrieval import slot_ranks
from .run import model_paths, summarize


VIEWS = {"G": "G", "N": "w4", "L": "w1"}
WINDOWS = (1, 4, 16, 64)


def pooling_layout(length, factor, left_padded):
    """输入长度包含写端所有标记。返回各块覆盖的有效 token 数与槽数。"""
    if factor not in (4, 8, 16) or length < 1:
        raise ValueError("invalid pooling length or factor")
    pad = (-length) % factor if left_padded else 0
    sizes = [min(256, length + pad - i) for i in range(0, length + pad, 256)]
    sizes[0] -= pad
    return sizes, [(size + factor - 1) // factor for size in sizes]


def local_memory(backend, native, ids, width, factor=8, max_batch_size=64):
    """各窗口独立前向。首块左补齐，保持原有的 EOS 位置和数量。"""
    sizes, slots = pooling_layout(len(ids), factor, True)
    if native is not None and slots != list(map(len, native.blocks)):
        raise ValueError("native pooling is misaligned")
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
        for batch in batched(items, min(max_batch_size, max(1, 16384 // size))):
            indices, inputs = zip(*batch, strict=True)
            values = _sdcc(backend, inputs, factor, append_eos=False)
            for i, value in zip(indices, values, strict=True):
                if len(value) != sum(slots[i * width : (i + 1) * width]):
                    raise ValueError("pool boundary moved")
                parts[i] = value
    blocks = list(torch.cat(parts).split(slots))
    if native is None:
        return Memory(blocks, [], len(ids))
    return Memory(blocks, native.spans, native.tokens)


def causal_slots(model, ids, width, max_batch_size=None):
    encoder = copy(model.encoder)
    if max_batch_size is not None:
        encoder.max_encode_batch_size = max_batch_size
    encoder.encoder_window_size = width
    encoder.chunks_per_window = width // encoder.compression_ratio
    return model._project_latent_embeddings_synced(encoder([ids]))[0]


def causal_windows(backend, native, text, widths, factor=8, skip_global_overflow=False):
    model = backend.adapter.model
    encoder = model.encoder
    if (
        backend.adapter.compression_ratio,
        encoder.compression_ratio,
        encoder.encoder_window_size,
        encoder.boundary_overlap,
        encoder.pooling,
        encoder.is_causal,
        model.adapter.adapter_type,
    ) != (factor, factor, 1024, 0, "mean", True, "mlp"):
        raise ValueError("unexpected native LCLM configuration")
    ids = backend.adapter.embed_tokenizer(text, add_special_tokens=False).input_ids
    context = encoder.embed_model.config.max_position_embeddings
    if len(ids) > context and not skip_global_overflow:
        raise ValueError("document exceeds the encoder context window")
    _, counts = pooling_layout(len(ids), factor, False)
    if counts != list(map(len, native.blocks)):
        raise ValueError("native LCLM pooling is misaligned")
    values = {}
    windows = [("G", context)] if len(ids) <= context else []
    for name, width in [*windows, *[(f"w{w}", 256 * w) for w in widths]]:
        if name == "w4":
            values[name] = native
            continue
        slots = causal_slots(model, ids, width)
        if len(slots) != sum(map(len, native.blocks)) or not torch.isfinite(slots).all():
            raise ValueError(f"invalid LCLM memory for {name}")
        values[name] = Memory(list(slots.split(256 // factor)), native.spans, native.tokens)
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


def write_windows(backend, text, widths, factor=8, skip_global_overflow=False):
    if isinstance(backend, LCLMBackend):
        native = encode_document(backend, text, factor, 256, True)
        return causal_windows(backend, native, text, widths, factor, skip_global_overflow)
    ids, _ = session_tokenization(backend.tokenizer, [text], backend.adapter.writer_eos_id)
    raw = backend.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if ids[:-1] != raw.input_ids:
        raise ValueError("unexpected special tokens in native SDCC input")
    native = None
    values = {}
    if len(ids) <= backend.adapter.bridge.encoder.config.max_position_embeddings:
        native = values["G"] = encode_document(backend, text, factor, 256, True)
    elif not skip_global_overflow:
        raise ValueError("document exceeds the encoder context window")
    for w in widths:
        memory = local_memory(backend, native, ids, w, factor)
        if native is None:
            # 无法写整篇时，仍以同一左补齐量恢复每块的原文区间，供 BM25 使用。
            pad = (-len(ids)) % factor
            bounds = [
                0,
                *(raw.offset_mapping[256 * i - pad][0] for i in range(1, len(memory.blocks))),
                len(text),
            ]
            memory = Memory(memory.blocks, list(zip(bounds, bounds[1:])), len(raw.input_ids))
        values[f"w{w}"] = memory
    return values


@torch.inference_mode()
def evaluate(backend, text, questions, source, batch_size, factor=8, doc=None):
    causal = isinstance(backend, LCLMBackend)
    windows = write_windows(backend, text, WINDOWS, factor)
    native = windows["w4" if causal else "G"]
    if any(not torch.isfinite(torch.cat(m.blocks)).all() for m in windows.values()):
        raise ValueError("nonfinite aligned memory")
    count = sum(map(len, native.blocks))
    queries = [
        pair
        for batch in batched(questions, 64)
        for pair in encode_queries(backend, [q.query for q in batch], factor)
    ]
    rows = []
    for q in questions:
        _, centers = evidence_blocks(native.spans, q.evidence)
        if source is not None:
            base = source[q.qid]
            if (
                base["n_blocks"] != len(native.blocks)
                or base["tokens"] != native.tokens
                or base["memory_slots"] != count
                or base["centers"] != centers
            ):
                raise ValueError(f"block layout differs for {q.qid}")
        rows.append(
            {
                "id": q.qid,
                "doc": doc if source is None else base["doc"],
                "centers": centers,
                "n_blocks": len(native.blocks),
                "memory_slots": count,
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
            # 4× 长对话读满时单题 KV 占用约为 8× 的两倍。
            full_batch_size=min(batch_size, 16 if factor == 4 else 32),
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


def compare(rows, source, method, factor=8):
    roles = "GNL" if method == "lclm" else "GL"
    for r in rows:
        size = 256 // factor
        tail = r["memory_slots"] - size * (r["n_blocks"] - 1)
        if not 0 < tail <= size:
            raise ValueError("invalid aligned block sizes")
        for key in roles:
            expected = sorted(r["rank"][VIEWS[key]][:4])
            if len(set(expected)) != 4 or not 0 <= expected[0] <= expected[-1] < r["n_blocks"]:
                raise ValueError("invalid aligned selection")
            slots = sum(tail if i == r["n_blocks"] - 1 else size for i in expected)
            selected = [r["generation"][key + value] for value in roles]
            if any(y["blocks"] != expected or y["slots"] != slots for y in selected):
                raise ValueError(f"crossed intervals differ for {r['id']}/{key}")
    result = summarize(rows)
    tests = causal_tests(rows) if method == "lclm" else sdcc_tests(rows)
    holm(tests)
    result["tests"] = tests
    if source is not None:
        native = "N" if method == "lclm" else "G"
        same = [
            r for r in rows if r["rank"][VIEWS[native]][:4] == source[r["id"]]["rank"]["fine"][:4]
        ]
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
    parser.add_argument("--factor", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--limit", type=int, help="最多评估的对话数")
    args = parser.parse_args()
    method = args.method
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    name = f"locomo-{method}{args.factor}-native"
    batch_size = decode_batch_size(method, args.sparse_batch_size)
    cuda_visible_devices = require_single_gpu()
    targets = list(documents("locomo"))[: args.limit]
    ids = [q.qid for _, _, questions in targets for q in questions]
    base, checkpoint, _ = model_paths(method, args.factor)
    source = None
    provenance = {"base": str(base) if method == "sdcc" else None, "checkpoint": str(checkpoint)}
    if args.factor == 8:
        plan, _, old = read_run(name)
        if (plan["method"], plan["factor"], plan["native"], plan["width"]) != (
            method,
            8,
            True,
            256,
        ):
            raise ValueError("expected 8x native source with 256-token blocks")
        source = {r["id"]: r for r in old}
        if list(source)[: len(ids)] != ids or (args.limit is None and len(source) != len(ids)):
            raise ValueError("unaligned source questions")
        base, checkpoint = plan["base"], plan["checkpoint"]
        provenance = {"source_commit": plan["commit"], "source": name}
    directory = ROOT / "aligned" / name
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    protocol = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        **provenance,
        "method": method,
        "dtype": "bfloat16",
        "attention": "flash_attention_2",
        "block_tokens": 256,
        "windows": list(WINDOWS),
        "device": torch.cuda.get_device_name(),
        "cuda_visible_devices": cuda_visible_devices,
        "torch": torch.__version__,
        "factor": args.factor,
        "k": 4,
        "sparse_batch_size": batch_size,
        "question_ids": ids,
    }
    with run_lock(directory):
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("aligned run plan changed")
        write_json(path, protocol)
        start = perf_counter()
        backend = load_backend(method, base, checkpoint)
        if method == "lclm" and backend.adapter.compression_ratio != args.factor:
            raise ValueError("LCLM compression factor differs from checkpoint")
        rows = []
        for key, text, questions in targets:
            path = parts / f"{key}.json"
            if not path.exists():
                write_json(
                    path, evaluate(backend, text, questions, source, batch_size, args.factor, key)
                )
            rows.extend(json.loads(path.read_text()))
            print(f"{key} · {len(rows)}/{len(ids)} · {perf_counter() - start:.1f}s")
        if [r["id"] for r in rows] != ids or len(set(ids)) != len(ids):
            raise ValueError("unaligned questions")
        report = compare(rows, source, method, args.factor)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", report)
        print("recall", {k: v["recall4"] for k, v in report["retrieval"].items()})
        print("f1", {k: v["f1"] for k, v in report["generation"].items()})


if __name__ == "__main__":
    main()
