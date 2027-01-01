"""PISCO、COCOM 和 ICAE 的生成槽检索与重放。交叉实验用相同正文边界交换两种窗口的槽。"""

import argparse
from hashlib import sha256
from itertools import batched, groupby, islice
import json
from math import ceil
from pathlib import Path
import random
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.qa_extension.bm25 import BM25Text
from benchmarks.scoring import score_locomo
from reproductions.pisco.modeling import n_mem

from .. import validate_name
from ..backends import ICAEBackend, PISCOBackend, load_backend
from ..soft_inputs import SoftHistory
from . import ROOT, decode_batch_size, require_single_gpu
from ._intervention import read_judge_labels
from ._length_windows import _pilot_ids
from .analyze import holm, paired, recall
from .data import documents, evidence_blocks
from .replay import _batch_read, selections
from .retrieval import slot_ranks


BASE = Path.home() / "models/Qwen3-4B-Instruct-2507"
_ICAE = "qwen3-4b-instruct-2507_finetune-e2_mem128-cr4"
CHECKPOINTS = {
    "pisco": Path("artifacts/reproductions/pisco/train/qwen3-0.6b-4b_finetune-e1_cr4"),
    "cocom": Path("artifacts/reproductions/cocom/train/qwen3-4b-instruct-2507_multi-qa-e2_cr16"),
    "icae": Path(f"artifacts/reproductions/icae/train/{_ICAE}/{_ICAE}.safetensors"),
}
CROSSED = ["GG", "GL", "LG", "LL", "BG", "BL"]


def writer_tokenizer(backend):
    if isinstance(backend, PISCOBackend):
        return backend.adapter.compressor_tokenizer
    return backend.tokenizer


def align_pisco(slots, length, window, factor):
    """原生 PISCO 的整除窗多一个尾槽。逐窗去掉该槽，避免后续候选块整体错位。"""
    lengths = [min(length - i, window) for i in range(0, length, window)]
    parts = slots.split([n_mem(n, factor) for n in lengths])
    return torch.cat([x[: ceil(n / factor)] for x, n in zip(parts, lengths, strict=True)])


def aligned_mem_slots(backend, ids, window, max_batch_size=32):
    """正文按压缩率计槽，两种窗口共享从左端开始的同一网格，末块允许短。"""
    model = backend.adapter.model
    if window % backend.factor:
        raise ValueError("encoder window does not align with the compression factor")
    tokens = torch.tensor(ids, device=backend.decoder.device)
    batch_size = min(max_batch_size, max(1, 16384 // window))
    if isinstance(backend, PISCOBackend):
        raw = model.encode_windowed(tokens, window, batch_size)
        slots = align_pisco(raw, len(ids), window, backend.factor)
    else:
        slots = model.encode_windowed(tokens[None], window, batch_size)[0]
        if model.sep:
            stride = window // backend.factor + 1
            slots = slots[torch.arange(len(slots), device=slots.device) % stride != stride - 1]
    if len(slots) != ceil(len(ids) / backend.factor) or not torch.isfinite(slots).all():
        raise ValueError("invalid or misaligned memory slots")
    return slots


def _icae_hidden(backend, tokens):
    model = backend.model
    ids = torch.cat([tokens, model.append_sequence.expand(len(tokens), -1)], dim=1)
    return backend.decoder.model(
        inputs_embeds=model.tokens_to_embeddings(ids), use_cache=False
    ).last_hidden_state


def _icae_blocks(backend, ids):
    # 完整段等长并行；短尾段单独编码，MEM 紧跟最后一个有效 token。
    blocks = []
    for _, segments in groupby(batched(ids, 512), key=len):
        for batch in batched(segments, 16):
            hidden = _icae_hidden(backend, torch.tensor(batch, device=backend.decoder.device))
            blocks.extend(hidden[:, -128:].clone().unbind())
    return blocks


def _queries(backend, questions):
    tokenizer = writer_tokenizer(backend)
    pairs, static = [], []
    for q in questions:
        ids = tokenizer.encode(q.query, add_special_tokens=False)
        tokens = torch.tensor([ids], device=backend.decoder.device)
        if isinstance(backend, ICAEBackend):
            # 因果编码使 MEM 前的问题隐状态与仅输入问题时相同。
            hidden = _icae_hidden(backend, tokens)[0]
            mem, fine = hidden[-128:], hidden[:-128]
            static.append(backend.decoder.get_input_embeddings()(tokens[0]))
        else:
            model = backend.adapter.model
            if isinstance(backend, PISCOBackend):
                mem = model.compress_chunks(tokens)
                hidden = model.compressor.model(input_ids=tokens, use_cache=False)
                fine = model.connector(hidden.last_hidden_state[0])
            else:
                # 原生编码自动加入 ENC、EOS 和 ceil(n / factor) 个 MEM。
                mem = model.encode_windowed(
                    tokens, ceil(len(ids) / backend.factor) * backend.factor
                )[0]
                inputs = tokens.new_tensor([[model.enc_id, *ids]])
                fine = backend.decoder.model(input_ids=inputs, use_cache=False).last_hidden_state[
                    0, 1:
                ]
        dim = backend.decoder.config.hidden_size
        if fine.shape != (len(ids), dim) or mem.ndim != 2 or not len(mem) or mem.size(1) != dim:
            raise ValueError(f"{q.qid}: invalid decoder-space query dimensions")
        pairs.append((mem, fine))
    if not torch.isfinite(torch.cat([x for pair in pairs for x in pair] + static)).all():
        raise ValueError("nonfinite query vectors")
    return pairs, static


def query_ranks(blocks, pairs, static):
    """均值条件使用原生 MEM；逐 token 条件和白化沿用主实验的 MaxSim。"""
    if static:
        means = torch.stack([block.float().mean(0) for block in blocks])
        embeddings = torch.stack([q.float().mean(0) for q in static])
        scores = F.normalize(embeddings) @ F.normalize(means).T
        orders = scores.argsort(dim=1, descending=True, stable=True).tolist()
    ranks = []
    for i, values in enumerate(slot_ranks(blocks, pairs)):
        row = {key: values[key] for key in ("mean", "fine", "white")}
        row["mem"] = values["pooled"]
        if static:
            row["static"] = orders[i]
        ranks.append(row)
    return ranks


def choices(rows, plan):
    k = plan["k"]
    if plan["window_cross"]:
        return [{name: sorted(row["rank"][name[0]][:k]) for name in CROSSED} for row in rows]
    return list(selections([r["rank"] for r in rows], rows, plan["decode"], "fine", k))


def full_overflow(reader_tokens, max_positions, mistral):
    return reader_tokens > (min(max_positions, 32000) if mistral else max_positions)


def _decode(backend, questions, rows, memories, plan):
    locomo = plan["split"] == "locomo"
    budget = plan["generation_budget"]
    first = memories["L"][0]
    # 只用一块构造不依赖正文长度的系统前缀与后缀，超长 full 不影响稀疏条件。
    history = SoftHistory(first, {}, [], {})
    full, sparse = [], []
    for q, row, chosen in zip(questions, rows, choices(rows, plan), strict=True):
        prefix, suffix, _ = backend.prepare(history, q.prompt, budget)
        sink = prefix[: -len(first)]
        result = row["generation"] = {}
        overhead = len(sink) + len(suffix) + budget
        for name, indices in chosen.items():
            blocks = memories[name[1] if plan["window_cross"] else "L"]
            count = sum(len(blocks[i]) for i in indices)
            if count + overhead > plan["max_positions"]:
                raise ValueError(f"{q.qid}/{name}: sparse reader window exceeded")
            sparse.append(
                (q, result, name, [*(blocks[i] for i in indices), suffix], indices, count)
            )
        if "full" in plan["decode"]:
            total = row["full_reader_tokens"] = row["memory_slots"] + overhead
            if full_overflow(total, plan["max_positions"], plan["mistral"]):
                row.update(skipped_window_overflow=True, skipped_condition="full")
            else:
                full.append((q, result, "full", suffix, None, row["memory_slots"]))
    size = plan["sparse_batch_size"]
    # 仅在当前读出批次拼接嵌入，长对话不常驻所有条件的副本。
    requests = (
        (q, result, name, torch.cat(pieces), indices, count)
        for q, result, name, pieces, indices, count in sparse
    )
    _batch_read(backend, sink, requests, budget, locomo, size)
    if full:
        prefix = torch.cat([sink, *memories["L"]])
        _batch_read(backend, prefix, full, budget, locomo, min(size, max(1, 16384 // len(prefix))))


def _slow_icae_bounds(tokenizer, native, native_ids, text, width):
    """Map native slow-tokenizer token boundaries to monotonic character offsets in text."""
    n_chunks = ceil(len(native_ids) / width)
    body_offset = 1 if native_ids and native_ids[0] == tokenizer.bos_token_id else 0
    bounds = [0]
    for i in range(1, n_chunks):
        end = max(0, i * width - body_offset)
        piece = tokenizer.decode(native[:end], skip_special_tokens=True)
        pos = min(len(text) - (n_chunks - i), max(bounds[-1] + 1, len(piece)))
        bounds.append(pos)
    bounds.append(len(text))
    return bounds


@torch.inference_mode()
def evaluate(backend, tokenizer, key, text, questions, plan):
    icae = plan["method"] == "icae"
    encoded = tokenizer(text, add_special_tokens=icae, return_offsets_mapping=True)
    ids = encoded.input_ids
    width = plan["block_tokens"]
    if icae:
        native = backend.tokenizer.encode(text, add_special_tokens=False, truncation=False)
        native_ids = backend.tokenizer.build_inputs_with_special_tokens(native)
        if ids == native_ids:
            bounds = [0, *(a for a, _ in encoded.offset_mapping[width::width]), len(text)]
        else:
            ids = native_ids
            bounds = _slow_icae_bounds(backend.tokenizer, native, native_ids, text, width)
    else:
        bounds = [0, *(a for a, _ in encoded.offset_mapping[width::width]), len(text)]
    spans = list(zip(bounds, bounds[1:]))
    if len(spans) < plan["k"] or any(a >= b for a, b in spans):
        raise ValueError(f"{key}: insufficient or invalid candidate blocks")
    lexical = BM25Text([text[a:b] for a, b in spans])
    pairs, static = _queries(backend, questions)
    if icae:
        memories = {"L": _icae_blocks(backend, ids)}
    else:
        memories = {
            role: aligned_mem_slots(backend, ids, window).split(width // backend.factor)
            for role, window in plan["windows"].items()
        }
    sizes = list(map(len, memories["L"]))
    if len(sizes) != len(spans) or any(
        list(map(len, blocks)) != sizes
        or blocks[0].size(1) != backend.decoder.config.hidden_size
        or not torch.isfinite(torch.cat(blocks)).all()
        for blocks in memories.values()
    ):
        raise ValueError(f"{key}: inconsistent memory layout or nonfinite values")
    ranks = query_ranks(memories["L"], pairs, static)
    if plan["window_cross"]:
        global_ranks = query_ranks(memories["G"], pairs, static)
        ranks = [
            {"G": g["fine"], "L": local["fine"]}
            for g, local in zip(global_ranks, ranks, strict=True)
        ]
    rows = []
    for q, order in zip(questions, ranks, strict=True):
        indices = range(len(spans))
        bm25 = list(dict.fromkeys([*lexical.rank(q.query), *indices]))
        if plan["window_cross"]:
            order["B"] = bm25
        else:
            order["bm25"] = bm25
            order["random"] = random.Random(f"42/{q.qid}").sample(indices, len(spans))
        _, centers = evidence_blocks(spans, q.evidence)
        rows.append(
            {
                "id": q.qid,
                "doc": key,
                "category": q.category,
                "query": q.query,
                "reference": q.reference,
                "tokens": len(ids),
                "n_blocks": len(spans),
                "memory_slots": sum(sizes),
                "centers": centers,
                "rank": order,
            }
        )
    with backend.read_mode():
        _decode(backend, questions, rows, memories, plan)
    return rows


def verify_document(rows, plan):
    """按同一历史重建所有选块，包括错配、证据优先、交叉读出及实际尾块预算。"""
    width, factor = plan["block_tokens"], plan["factor"]
    n = rows[0]["tokens"]
    count = ceil(n / width)
    slots = count * 128 if plan["method"] == "icae" else ceil(n / factor)
    sizes = [width // factor] * count
    sizes[-1] -= sum(sizes) - slots
    expected = set(plan["decode"]) - {"mismatch", "oracle", "full"}
    if plan["window_cross"]:
        expected = {"G", "L", "B"}
    for row, chosen in zip(rows, choices(rows, plan), strict=True):
        if (
            (row["tokens"], row["n_blocks"], row["memory_slots"]) != (n, count, slots)
            or count < plan["k"]
            or row["rank"].keys() != expected
            or any(sorted(order) != list(range(count)) for order in row["rank"].values())
            or any(i not in range(count) for i in row["centers"])
        ):
            raise ValueError("misaligned block layout or rankings")
        overflow = "full" in plan["decode"] and full_overflow(
            row["full_reader_tokens"], plan["max_positions"], plan["mistral"]
        )
        if row.get("skipped_window_overflow", False) != overflow or row.get(
            "skipped_condition"
        ) != ("full" if overflow else None):
            raise ValueError("incorrect full overflow flag")
        if "full" in plan["decode"] and not overflow:
            chosen["full"] = None
        if row["generation"].keys() != chosen.keys():
            raise ValueError("missing or unexpected generation conditions")
        for name, indices in chosen.items():
            output = row["generation"][name]
            wanted = slots if indices is None else sum(sizes[j] for j in indices)
            if (
                output["blocks"] != indices
                or output["slots"] != wanted
                or not isinstance(output["prediction"], str)
            ):
                raise ValueError(f"{row['id']}/{name}: mismatched selection or slot count")
            if plan["split"] == "locomo":
                score = score_locomo(output["prediction"], row["reference"], int(row["category"]))
                if output["f1"] != score:
                    raise ValueError(f"{row['id']}/{name}: incorrect LoCoMo F1")


def summarize(rows, plan):
    ids = [r["id"] for r in rows]
    if not rows or ids != plan["question_ids"] or len(set(ids)) != len(ids):
        raise ValueError("records differ from plan")
    for _, group in groupby(rows, key=lambda r: r["doc"]):
        verify_document(list(group), plan)
    labeled = [r for r in rows if r["centers"]]
    k = plan["k"]
    metric = "f1" if plan["split"] == "locomo" else "token_f1"
    generation = {}
    for name in plan["decode"]:
        items = [r["generation"][name] for r in rows if name in r["generation"]]
        generation[name] = {"n": len(items)}
        if items:
            for field in (metric, "slots"):
                generation[name][field] = fmean(g[field] for g in items)
    return {
        "n": len(rows),
        "labeled": len(labeled),
        "skipped_window_overflow": sum(r.get("skipped_window_overflow", False) for r in rows),
        "retrieval": {
            name: {f"recall{k}": fmean(recall(r, name, k) for r in labeled)}
            for name in rows[0]["rank"]
            if labeled
        },
        "generation": generation,
    }


def compare(runs, out, judge_labels=None):
    start = perf_counter()
    tests, summaries = [], {}
    for run in runs:
        directory = ROOT / "cross_family" / validate_name(run)
        plan = json.loads((directory / "plan.json").read_text())
        details = (directory / "details.jsonl").read_bytes()
        rows = [json.loads(line) for line in details.splitlines()]
        summary = summarize(rows, plan)
        if (
            run in summaries
            or plan["run"] != run
            or summary != json.loads((directory / "summary.json").read_text())
        ):
            raise ValueError(f"{run}: duplicate name or inconsistent summary")
        summaries[run] = summary
        metric = "f1" if plan["split"] == "locomo" else "token_f1"
        if judge_labels is not None and plan["split"] == "lme":
            labels = read_judge_labels(judge_labels / f"{run}.json", details, rows)
            metric = "judge_accuracy"
            for r in rows:
                for name, g in r["generation"].items():
                    g[metric] = labels[r["id"]][f"generation/{name}"]
            for name, item in summary["generation"].items():
                if item["n"]:
                    item[metric] = fmean(
                        r["generation"][name][metric] for r in rows if name in r["generation"]
                    )
        if plan["window_cross"]:
            contrasts = {
                "LL-GG": ("LL", "GG"),
                "BL-BG": ("BL", "BG"),
                "interaction": ("LL", "GL", "LG", "GG"),
            }
        else:
            contrasts = {f"fine-{m}": ("fine", m) for m in plan["decode"] if m != "fine"}
        for contrast, names in contrasts.items():
            pairs = [r for r in rows if all(m in r["generation"] for m in names)]
            if pairs:
                diff = [
                    sum(w * r["generation"][m][metric] for w, m in zip((1, -1, -1, 1), names))
                    for r in pairs
                ]
                tests.append(
                    {
                        "run": run,
                        "contrast": contrast,
                        "metric": metric,
                        **paired([r["doc"] for r in pairs], diff),
                    }
                )
        k = plan["k"]
        labeled = [r for r in rows if r["centers"]]
        primary = "L" if plan["window_cross"] else "fine"
        for name in summary["retrieval"]:
            if name != primary:
                diff = [recall(r, primary, k) - recall(r, name, k) for r in labeled]
                tests.append(
                    {
                        "run": run,
                        "contrast": f"{primary}-{name}",
                        "metric": f"recall{k}",
                        **paired([r["doc"] for r in labeled], diff),
                    }
                )
    holm(tests)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {"runs": summaries, "tests": tests})
    print(f"{len(runs)} runs | {len(tests)} tests | {out} | {perf_counter() - start:.1f}s")


def run(args):
    start = perf_counter()
    visible = require_single_gpu()
    method = args.method
    base = args.base.expanduser().resolve(strict=True)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if args.split == "lme":
        pilot = set(_pilot_ids())
        heldout = (d for d in documents("heldout") if d[0] not in pilot)
        docs = list(islice(heldout, args.n_questions))
        if len(docs) != args.n_questions:
            raise ValueError("not enough non-pilot held-out histories")
    else:
        docs = list(documents("locomo"))
        if len(docs) != 10 or sum(len(qs) for _, _, qs in docs) != 1540:
            raise ValueError("expected the complete LoCoMo split")
    docs = docs[: args.limit]
    ids = [q.qid for _, _, questions in docs for q in questions]
    factor = 16 if method == "cocom" else 4
    icae = method == "icae"
    windows = {"L": 512 if icae else 128}
    decode = ["mean", "mem", "fine", "white", "bm25", "random", "oracle"]
    if icae:
        decode.append("static")
    if args.split == "locomo":
        decode.append("mismatch")
    if not args.skip_full:
        decode.append("full")
    if args.window_cross:
        windows["G"] = 4096
        decode = CROSSED
    name = f"{args.split}-{method}{factor}-k{args.k}"
    if icae:
        name += f"-{base.name}"
    if args.window_cross:
        name += "-cross"
    name = validate_name(args.run or name)
    directory = ROOT / "cross_family" / name
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    print(f"{name} | {len(docs)} histories, {len(ids)} QA | {checkpoint} | {directory}", flush=True)
    with run_lock(directory):
        backend = load_backend(method, base, checkpoint, icae_compression_rate=4 if icae else None)
        tokenizer = writer_tokenizer(backend)
        if icae:
            if (backend.model.mem_size, backend.model.mean_compression_rate) != (128, 4):
                raise ValueError("expected ICAE mem128-cr4")
            # 原生 ICAE 使用慢分词器。字符偏移由同一基座的 fast 版本给出，逐文档核对 ID。
            tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, local_files_only=True)
        elif backend.factor != factor:
            raise ValueError("checkpoint compression factor mismatch")
        plan = {
            "run": name,
            "method": method,
            "base": str(base),
            "checkpoint": str(checkpoint),
            "factor": factor,
            "k": args.k,
            "split": args.split,
            "window_cross": args.window_cross,
            "block_tokens": 512 if icae else 256,
            "windows": windows,
            "decode": decode,
            "seed": 42,
            "generation_budget": 50 if args.split == "locomo" else 128,
            "mistral": backend.decoder.config.model_type == "mistral",
            "max_positions": backend.decoder.config.max_position_embeddings,
            "dtype": "bfloat16",
            "attention": "flash_attention_2",
            "cuda_visible_devices": visible,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "sparse_batch_size": decode_batch_size(method, args.sparse_batch_size),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "question_ids": ids,
            "history_sha256": {key: sha256(text.encode()).hexdigest() for key, text, _ in docs},
        }
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError(f"run plan changed in {directory}")
        write_json(path, plan)
        rows = []
        for step, (key, text, questions) in enumerate(docs, 1):
            path = parts / f"{key}.json"
            if not path.exists():
                write_json(path, evaluate(backend, tokenizer, key, text, questions, plan))
            records = json.loads(path.read_text())
            for q, r in zip(questions, records, strict=True):
                if (key, q.qid, q.query, q.category, q.reference) != (
                    r["doc"],
                    r["id"],
                    r["query"],
                    r["category"],
                    r["reference"],
                ):
                    raise ValueError(f"{q.qid}: mismatched question data")
            rows.extend(records)
            print(
                f"{step}/{len(docs)} {key} | {len(rows)}/{len(ids)} QA | {perf_counter() - start:.1f}s",
                flush=True,
            )
        summary = summarize(rows, plan)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summary)
        print(
            f"{len(rows)} QA | {summary['skipped_window_overflow']} overflows | {directory} | {perf_counter() - start:.1f}s"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="method", required=True)
    for method, checkpoint in CHECKPOINTS.items():
        cmd = sub.add_parser(method)
        cmd.add_argument("--base", type=Path, default=BASE)
        cmd.add_argument("--checkpoint", type=Path, default=checkpoint)
        cmd.add_argument("--run")
        cmd.add_argument("--split", choices=("locomo", "lme"), default="locomo")
        cmd.add_argument("--n-questions", type=int, default=150)
        cmd.add_argument("--k", type=int, default=2 if method == "icae" else 4)
        cmd.add_argument("--limit", type=int, help="最多处理的历史数")
        cmd.add_argument("--sparse-batch-size", type=int)
        cmd.add_argument("--window-cross", action="store_true")
        cmd.add_argument("--skip-full", action="store_true")
    cmd = sub.add_parser("compare")
    cmd.add_argument("--runs", nargs="+", required=True)
    cmd.add_argument("--out", type=Path, default=ROOT / "report/cross_family_paired.json")
    cmd.add_argument("--judge-labels", type=Path, help="包含 <run>.json 官方判分文件的目录")
    args = parser.parse_args()
    if args.method == "compare":
        return compare(args.runs, args.out, args.judge_labels)
    if args.k < 1 or args.n_questions < 1 or (args.limit is not None and args.limit < 1):
        parser.error("expected positive k, n-questions and limit")
    if args.split == "lme" and args.method == "cocom":
        parser.error("lme requires pisco or icae")
    if args.window_cross and (args.method == "icae" or args.split != "locomo"):
        parser.error("--window-cross requires LoCoMo and pisco or cocom")
    run(args)


if __name__ == "__main__":
    main()
