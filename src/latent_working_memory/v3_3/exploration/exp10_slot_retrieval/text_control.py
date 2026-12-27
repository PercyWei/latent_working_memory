"""LoCoMo 原文读出参照。匹配解码器输入长度，或复用 LCLM 选中的原文区间。"""

import os
from statistics import fmean
import subprocess
from time import perf_counter

import torch

from benchmarks.io import write_json, write_jsonl
from benchmarks.qa_extension.bm25 import BM25Text
from ..backends import load_backend
from .analyze import ROOT, paired, read_run
from .data import documents
from .memory import Memory
from .replay import replay
from .run import model_paths


def selected_parts(order, factor, count, size):
    return [
        j for i in sorted(order[:count]) for j in range(factor * i, min(size, factor * (i + 1)))
    ]


@torch.inference_mode()
def evaluate(backend, text, questions, source):
    encoded = backend.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded.input_ids, encoded.offset_mapping
    slots = backend.decoder.get_input_embeddings()(torch.tensor(ids, device=backend.decoder.device))
    blocks = list(slots.split(32))
    cuts = [offsets[i][0] for i in range(0, len(ids), 32)] + [len(text)]
    memory = Memory(blocks, list(zip(cuts, cuts[1:])), len(ids))
    indices = {
        f: BM25Text(
            [text[cuts[i] : cuts[min(i + f, len(blocks))]] for i in range(0, len(blocks), f)]
        )
        for f in (1, 4, 8)
    }
    rows, chosen = [], []
    for q in questions:
        r = source[q.qid]
        rankings = {
            f: list(dict.fromkeys([*index.rank(q.query), *range(len(index.norms))]))
            for f, index in indices.items()
        }
        if r["tokens"] != len(ids) or r["rank"]["bm25"] != rankings[8][:8]:
            raise ValueError(f"raw text blocks differ from LCLM for {q.qid}")
        chosen.append(
            {
                "bm25_1x128": selected_parts(rankings[4], 4, 1, len(blocks)),
                "bm25_4x32": selected_parts(rankings[1], 1, 4, len(blocks)),
                "bm25_4x128": selected_parts(rankings[4], 4, 4, len(blocks)),
                **{
                    key + "_4x256": selected_parts(r["rank"][key], 8, 4, len(blocks))
                    for key in ("bm25", "dense", "fine")
                },
            }
        )
        rows.append({"id": q.qid, "doc": r["doc"], "query": q.query, "category": q.category})
    replay(backend, memory, questions, rows, chosen, True, False, sparse_batch_size=64)
    return rows


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise ValueError("use CUDA_VISIBLE_DEVICES=0 on zcy-memory4")
    directory = ROOT / "text/locomo"
    directory.mkdir(parents=True, exist_ok=False)
    plan, _, old = read_run("locomo-lclm8-native")
    source = {r["id"]: r for r in old}
    model, _, _ = model_paths("lclm", 8)
    write_json(
        directory / "plan.json",
        {
            "model": str(model),
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "dtype": "bfloat16",
            "attention": "flash_attention_2",
            "generation_budget": 50,
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "source": plan["run"],
            "source_commit": plan["commit"],
            "question_ids": list(source),
        },
    )
    start = perf_counter()
    backend = load_backend("full_context", model, None)
    rows = []
    for key, text, questions in documents("locomo"):
        rows.extend(evaluate(backend, text, questions, source))
        print(f"{key} · {len(rows)}/{len(old)} · {perf_counter() - start:.1f}s")
    if [r["id"] for r in rows] != list(source):
        raise ValueError("text and memory questions differ")
    report = {}
    for key in rows[0]["generation"]:
        y = [r["generation"][key] for r in rows]
        delta = [
            r["generation"][key]["f1"] - source[r["id"]]["generation"]["fine"]["f1"] for r in rows
        ]
        report[key] = {
            "text_f1": fmean(t["f1"] for t in y),
            "tokens": fmean(t["slots"] for t in y),
            "text_minus_lclm_fine": paired([r["doc"] for r in rows], delta),
        }
        print(key, report[key]["text_f1"])
    write_jsonl(directory / "details.jsonl", rows)
    write_json(directory / "summary.json", report)


if __name__ == "__main__":
    main()
