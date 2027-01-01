"""LongBench 英文问答上的对齐写入与交叉读出。全量读出固定使用 L 的全部槽。"""

import argparse
import json
from pathlib import Path
import random
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.longbench_qa.data import (
    SUBSET_QUESTION_FORMATS,
    SYSTEM_PROMPT,
    load_longbench_qa,
    longbench_qa_data_identity,
)
from benchmarks.qa_extension.bm25 import BM25Text
from benchmarks.vendor.longbench import EVALUATOR_REVISION, SUBSET_MAX_NEW_TOKENS, score_answer

from ..soft_inputs import SoftHistory
from . import ROOT, decode_batch_size, require_single_gpu
from .aligned import VIEWS, pooling_layout, write_windows
from .analyze import holm, paired
from .data import Question
from .memory import _tokenizer, fine_queries
from .qasper import qasper_backend
from .replay import _batch_read
from .retrieval import maxima_by_block
from .run import model_paths


DATA = Path("data/benchmarks/longbench_qa")
SUBSETS = ("hotpotqa", "musique", "narrativeqa")
METHODS = ("sdcc", "lclm")
CONTRASTS = {
    "LL-GG": {"LL": 1, "GG": -1},
    "LL-full": {"LL": 1, "full": -1},
    "Interaction": {"LL": 1, "GL": -1, "LG": -1, "GG": 1},
    "BL-BG": {"BL": 1, "BG": -1},
}


def conditions(method, skipped_global_overflow):
    names = ["LL", "BL", "RL"]
    if not skipped_global_overflow:
        names.extend(("GG", "GL", "LG", "BG"))
    if method == "lclm":
        names.append("NN")
    return names


def _rank(blocks, query):
    x = F.normalize(torch.cat(blocks).float())
    sizes = torch.tensor(list(map(len, blocks)), device=x.device)
    ids = torch.arange(len(blocks), device=x.device).repeat_interleave(sizes, output_size=len(x))
    scores = maxima_by_block(x @ query.T, ids, len(blocks)).mean(1)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite block scores")
    return scores.argsort(descending=True, stable=True).tolist()


@torch.inference_mode()
def evaluate(backend, sample, plan):
    method, k = plan["method"], plan["k"]
    windows = write_windows(
        backend, sample.history, (1, 4) if method == "lclm" else (1,), skip_global_overflow=True
    )
    memory = windows["w1"]
    sizes = list(map(len, memory.blocks))
    ids = _tokenizer(backend)(sample.question, add_special_tokens=False).input_ids
    query = F.normalize(fine_queries(backend, [ids])[0].float())
    rank = {}
    for name, view in VIEWS.items():
        if view not in windows:
            continue
        other = windows[view]
        if other.spans != memory.spans or list(map(len, other.blocks)) != sizes:
            raise ValueError(f"{sample.id}: crossed blocks differ")
        rank[name] = _rank(other.blocks, query)
    texts = [sample.history[a:b] for a, b in memory.spans]
    bm25 = BM25Text(texts).rank(sample.question)
    rank["B"] = list(dict.fromkeys([*bm25, *range(len(sizes))]))
    rank["R"] = random.Random(f"42/{sample.id}").sample(range(len(sizes)), len(sizes))
    prompt = SUBSET_QUESTION_FORMATS[sample.dataset].format(question=sample.question)
    budget = SUBSET_MAX_NEW_TOKENS[sample.dataset]
    q = Question(sample.id, sample.dataset, sample.question, prompt, sample.references[0], ())
    history = SoftHistory(memory.blocks[0], {}, [], {})
    prefix, suffix, _ = backend.prepare(history, prompt, budget)
    sink = prefix[: -sizes[0]]
    overhead = len(sink) + len(suffix) + budget
    outputs, sparse = {}, []
    for name in conditions(method, "G" not in windows):
        selected = sorted(rank[name[0]][:k])
        blocks = windows[VIEWS[name[1]]].blocks
        inputs = torch.cat([*(blocks[i] for i in selected), suffix])
        count = len(inputs) - len(suffix)
        if count + overhead > plan["reader_limit"]:
            raise ValueError(f"{sample.id}: sparse input exceeds decoder limit")
        sparse.append((q, outputs, name, inputs, selected, count))
    _batch_read(backend, sink, sparse, budget, False, plan["sparse_batch_size"])
    full_tokens = overhead + sum(sizes)
    if full_tokens <= plan["reader_limit"]:
        full = [(q, outputs, "full", suffix, None, sum(sizes))]
        _batch_read(backend, torch.cat([sink, *memory.blocks]), full, budget, False, 1)
    for out in outputs.values():
        # _batch_read 的单参考诊断分不用于 LongBench。
        del out["token_f1"]
        out["f1"] = score_answer(out["prediction"], sample.references)
    return {
        "id": sample.id,
        "doc": sample.document_id,
        "subset": sample.dataset,
        "query": sample.question,
        "references": list(sample.references),
        "tokens": memory.tokens,
        "n_blocks": len(sizes),
        "memory_slots": sum(sizes),
        "full_reader_tokens": full_tokens,
        "skipped_global_overflow": "G" not in windows,
        "skipped_full_overflow": "full" not in outputs,
        "rank": rank,
        "generation": outputs,
    }


def verify(row, sample, plan):
    method = plan["method"]
    length = row["tokens"] + (method == "sdcc")
    overflow = length > plan["encoder_limit"]
    _, sizes = pooling_layout(length, 8, method == "sdcc")
    full_overflow = row["full_reader_tokens"] > plan["reader_limit"]
    names = conditions(method, overflow)
    rank, outputs = row["rank"], row["generation"]
    if (
        row["id"] != sample.id
        or row["doc"] != sample.document_id
        or row["subset"] != sample.dataset
        or row["query"] != sample.question
        or row["references"] != list(sample.references)
        or row["n_blocks"] != len(sizes)
        or row["memory_slots"] != sum(sizes)
        or row["skipped_global_overflow"] is not overflow
        or row["skipped_full_overflow"] is not full_overflow
        or set(rank) != {name[0] for name in names}
        or any(sorted(order) != list(range(len(sizes))) for order in rank.values())
        or set(outputs) != set(names) | (set() if full_overflow else {"full"})
    ):
        raise ValueError(f"{sample.id}: inconsistent inputs, ranking or overflow")
    for name, out in outputs.items():
        indices = None if name == "full" else sorted(rank[name[0]][: plan["k"]])
        slots = sum(sizes) if indices is None else sum(sizes[i] for i in indices)
        if (
            out["blocks"] != indices
            or out["slots"] != slots
            or out["f1"] != score_answer(out["prediction"], sample.references)
        ):
            raise ValueError(f"{sample.id}/{name}: inconsistent replay or official F1")


def _groups(rows):
    for subset in dict.fromkeys(r["subset"] for r in rows):
        yield subset, [r for r in rows if r["subset"] == subset]
    yield "pooled", rows


def summarize(rows):
    summary = {}
    for subset, group in _groups(rows):
        scores = {}
        for row in group:
            for name, out in row["generation"].items():
                scores.setdefault(name, []).append(out["f1"])
        summary[subset] = {
            "n_total": len(group),
            "n_paired": len(scores.get("GG", [])),
            "generation": {k: {"n": len(v), "f1": fmean(v)} for k, v in scores.items()},
        }
    return summary


def contrasts(rows, method):
    tests = []
    for subset, group in _groups(rows):
        for contrast, weights in CONTRASTS.items():
            matched = [r for r in group if weights.keys() <= r["generation"].keys()]
            if not matched:
                continue
            delta = [
                sum(w * r["generation"][key]["f1"] for key, w in weights.items()) for r in matched
            ]
            tests.append(
                {
                    "method": method,
                    "subset": subset,
                    "contrast": contrast,
                    "n_total": len(group),
                    "n_paired": len(matched),
                    **paired([r["doc"] for r in matched], delta),
                }
            )
    return tests


def compare():
    start = perf_counter()
    groups, tests = {}, []
    first = None
    for method in METHODS:
        directory = ROOT / "longbench_cross" / method
        plan = json.loads((directory / "plan.json").read_text())
        rows = list(map(json.loads, (directory / "details.jsonl").read_text().splitlines()))
        samples = load_longbench_qa(DATA, plan["subsets"])[: plan["limit"]]
        identity = longbench_qa_data_identity(samples, DATA, plan["subsets"])
        # 结果可在另一份检出中复算，数据指纹和文件名必须相同。
        identity["directory"] = plan["data"]["directory"]
        protocol = (identity["fingerprint"], plan["k"], plan["question_ids"])
        if (
            plan["method"] != method
            or not samples
            or plan["k"] not in (4, 8)
            or plan["system_prompt"] != SYSTEM_PROMPT
            or plan["max_new_tokens"] != {s: SUBSET_MAX_NEW_TOKENS[s] for s in plan["subsets"]}
            or plan["question_formats"] != {s: SUBSET_QUESTION_FORMATS[s] for s in plan["subsets"]}
            or (plan["factor"], plan["block_tokens"], plan["full_view"]) != (8, 256, "L")
            or plan["evaluator"] != EVALUATOR_REVISION
            or plan["data"] != identity
            or plan["question_ids"] != [s.id for s in samples]
            or (first is not None and protocol != first)
        ):
            raise ValueError("LongBench plans or samples differ")
        first = protocol
        for row, sample in zip(rows, samples, strict=True):
            verify(row, sample, plan)
        groups[method] = summarize(rows)
        if groups[method] != json.loads((directory / "summary.json").read_text()):
            raise ValueError(f"cannot reproduce {method} summary")
        tests.extend(contrasts(rows, method))
    holm(tests)
    report = {"k": plan["k"], "groups": groups, "tests": tests}
    path = ROOT / "report/longbench_cross_paired.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    print(f"{len(rows)} QA | {len(tests)} tests | {path} | {perf_counter() - start:.1f}s")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*METHODS, "compare"))
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--k", type=int, choices=(4, 8), default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sparse-batch-size", type=int)
    args = parser.parse_args()
    method = args.method
    if method == "compare":
        compare()
        return
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    start = perf_counter()
    visible = require_single_gpu()
    samples = load_longbench_qa(DATA, args.subsets)[: args.limit]
    batch_size = decode_batch_size(method, args.sparse_batch_size)
    base, checkpoint, _ = model_paths(method, 8)
    directory = ROOT / "longbench_cross" / method
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        print(f"{len(samples)} QA | {directory} | loading {checkpoint}", flush=True)
        backend = qasper_backend(method, base, checkpoint, SYSTEM_PROMPT)
        encoder = (
            backend.adapter.bridge.encoder
            if method == "sdcc"
            else backend.adapter.model.encoder.embed_model
        )
        plan = {
            **vars(args),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "base": str(base) if method == "sdcc" else None,
            "checkpoint": str(checkpoint),
            "cuda_visible_devices": visible,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "dtype": "bfloat16",
            "attention": "flash_attention_2",
            "factor": 8,
            "block_tokens": 256,
            "full_view": "L",
            "encoder_limit": encoder.config.max_position_embeddings,
            "reader_limit": backend.decoder.config.max_position_embeddings,
            "sparse_batch_size": batch_size,
            "system_prompt": SYSTEM_PROMPT,
            "question_formats": {s: SUBSET_QUESTION_FORMATS[s] for s in args.subsets},
            "max_new_tokens": {s: SUBSET_MAX_NEW_TOKENS[s] for s in args.subsets},
            "evaluator": EVALUATOR_REVISION,
            "data": longbench_qa_data_identity(samples, DATA, args.subsets),
            "question_ids": [s.id for s in samples],
        }
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError(f"LongBench run plan changed in {directory}")
        write_json(path, plan)
        rows = []
        for i, sample in enumerate(samples):
            path = parts / f"{i}.json"
            row = json.loads(path.read_text()) if path.exists() else evaluate(backend, sample, plan)
            verify(row, sample, plan)
            if not path.exists():
                write_json(path, row)
            rows.append(row)
            print(
                f"{len(rows)}/{len(samples)} {sample.id} | {perf_counter() - start:.1f}s",
                flush=True,
            )
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
