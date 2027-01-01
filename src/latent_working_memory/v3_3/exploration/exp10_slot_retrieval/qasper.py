"""在 QASPER test 上复验整篇与局部写入的交叉读出，包含固定 BM25 编号的对照。"""

import argparse
from importlib import import_module
from itertools import batched, product
import json
from pathlib import Path
from statistics import fmean
import subprocess
from time import perf_counter

import torch
import transformers
from benchmarks.io import run_lock, write_json, write_jsonl
from benchmarks.locomo.reader import read_prefixes
from benchmarks.qa_extension.bm25 import BM25Text
from benchmarks.qasper.data import (
    ANSWERABILITY_GROUPS,
    QUESTION_FORMAT,
    SYSTEM_PROMPT,
    answerability_group,
    iter_qasper_papers,
)
from benchmarks.vendor.qasper import EVALUATOR_REVISION, score_answer
from reproductions.sdcc.evaluation.locomo_adapter import sdcc_input_format

from ..backends import LCLMBackend, SDCCBackend
from ..probe import prefill
from ..soft_inputs import SoftHistory
from . import ROOT, decode_batch_size, require_single_gpu
from .aligned import write_windows
from .analyze import holm, paired, read_run, recall, recall_by_half
from .data import evidence_blocks
from .memory import _tokenizer, fine_queries
from .run import model_paths
from .timing import select


DATA = Path("data/benchmarks/qasper/qasper-test-v0.3.json")
METHODS = ("sdcc", "lclm")
CONDITIONS = [a + b for a, b in product("GLB", "GL")]
MAX_TOKENS = 128


def qasper_backend(method, base, checkpoint, system_prompt=SYSTEM_PROMPT):
    # 两个复现环境依赖互斥，沿用各自的加载器，在构造聊天前缀前指定论文问答模板。
    model = import_module(f"reproductions.{method}.evaluation.model")
    if method == "lclm":
        settings = model.checkpoint_settings(checkpoint, "compressed")
        return LCLMBackend(model.load_adapter({**settings, "system_prompt": system_prompt}))
    config = json.loads((checkpoint / "config.json").read_text())
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    settings = {
        "model_path": str(base),
        "checkpoint": str(checkpoint),
        "compress_ratio_scale": 0.0,
        "ratio": 1 / 8,
        "input_format": sdcc_input_format(tokenizer, config["placeholder_token_id"]),
        "system_prompt": system_prompt,
    }
    return SDCCBackend(model.load_adapter(settings))


def evidence(spans, qa):
    paragraphs = {
        x.replace("\n", " ").strip()
        for annotation in qa["answers"]
        for x in annotation["answer"]["evidence"]
        if x.strip()
    }
    matched = sorted(spans[p] for p in paragraphs if spans.get(p) is not None)
    return matched, len(paragraphs) - len(matched)


@torch.inference_mode()
def evaluate(backend, papers, decode_batch=32):
    # 在一个批次中共享不含正文的系统前缀。选块和问题编码仍独立进行。
    sink = None
    rows, requests = [], []
    for paper, spans, raw in papers:
        windows = write_windows(backend, paper.history, (1,))
        memory = windows["G"]
        blocks = {"G": memory.blocks, "L": windows["w1"].blocks}
        slots = {k: torch.cat(v) for k, v in blocks.items()}
        if not all(torch.isfinite(v).all() for v in slots.values()):
            raise ValueError(f"non-finite slots in {paper.id}")
        history = SoftHistory(slots["G"], {}, [], {})
        lexical = BM25Text([paper.history[a:b] for a, b in memory.spans])
        ids = _tokenizer(backend)(
            [q.question for q in paper.questions], add_special_tokens=False
        ).input_ids
        vectors = fine_queries(backend, ids)
        for q, vector, qa in zip(paper.questions, vectors, raw, strict=True):
            rank = {k: select(slots[k], blocks[k], vector)[0] for k in blocks}
            bm25 = lexical.rank(q.question)
            rank["B"] = list(dict.fromkeys([*bm25, *range(len(memory.blocks))]))[:4]
            question = QUESTION_FORMAT.format(question=q.question)
            prefix, suffix, _ = backend.prepare(history, question, MAX_TOKENS)
            frame = prefix[: -len(history.slots)]
            if sink is None:
                sink = frame.clone()
            elif not torch.equal(sink, frame):
                raise ValueError(f"system prefix changed for {q.id}")
            matched, missing = evidence(spans, qa)
            _, centers = evidence_blocks(memory.spans, matched)
            outputs = {}
            rows.append(
                {
                    "id": q.id,
                    "doc": paper.id,
                    "query": q.question,
                    "references": q.references,
                    "group": answerability_group(q.references),
                    "tokens": memory.tokens,
                    "n_blocks": len(memory.blocks),
                    "tail_slots": len(memory.blocks[-1]),
                    "centers": centers,
                    "unmatched": missing,
                    "rank": rank,
                    "generation": outputs,
                }
            )
            for name in CONDITIONS:
                indices = sorted(rank[name[0]])
                inputs = torch.cat([*[blocks[name[1]][i] for i in indices], suffix])
                out = {"blocks": indices, "slots": len(inputs) - len(suffix)}
                outputs[name] = out
                requests.append((inputs, q, out))
    cache = prefill(backend.decoder, sink)
    for batch in batched(requests, decode_batch):

        def complete(i, item):
            _, q, result = batch[i]
            ids = item["generated_token_ids"]
            text = backend.tokenizer.decode(ids, skip_special_tokens=True).strip()
            score, kind = score_answer(text, q.references)
            result.update(
                prediction=text,
                f1=score,
                answer_type=kind,
                generated_tokens=len(ids),
                stop_reason=item["stop_reason"],
            )

        read_prefixes(
            backend.decoder,
            [cache] * len(batch),
            [len(sink)] * len(batch),
            [x[0] for x in batch],
            [MAX_TOKENS] * len(batch),
            backend.eos_id,
            complete,
            vocab_size=backend.vocab_size,
        )
    return rows


def summarize(rows):
    valid = [r for r in rows if r["centers"]]
    scores = {k: fmean(r["generation"][k]["f1"] for r in rows) for k in CONDITIONS}
    return {
        "n": len(rows),
        "papers": len({r["doc"] for r in rows}),
        "labeled": len(valid),
        "recall4": {k: fmean(recall(r, k) for r in valid) for k in "GLB"} if valid else {},
        "f1": scores,
        "interaction": scores["LL"] - scores["GL"] - scores["LG"] + scores["GG"],
        "fixed_bm25": scores["BL"] - scores["BG"],
    }


def compare():
    tests, groups = [], {}
    reference = {q.id: (p.id, q) for p, _, _ in iter_qasper_papers(DATA) for q in p.questions}
    for method in METHODS:
        _, summary, rows = read_run(f"qasper-{method}8")
        if summary != summarize(rows) or [r["id"] for r in rows] != list(reference):
            raise ValueError(f"incomplete test or inconsistent summary: {method}")
        for r in rows:
            paper, q = reference[r["id"]]
            if r["doc"] != paper or r["references"] != list(q.references):
                raise ValueError(f"paper or references disagree for {q.id}")
            for k in CONDITIONS:
                output = r["generation"][k]
                score, kind = score_answer(output["prediction"], q.references)
                indices = sorted(r["rank"][k[0]])
                n = r["n_blocks"]
                slots = sum(r["tail_slots"] if i == n - 1 else 32 for i in indices)
                if (
                    indices != output["blocks"]
                    or len(set(indices)) != min(n, 4)
                    or indices[0] < 0
                    or indices[-1] >= n
                    or slots != output["slots"]
                    or (output["f1"], output["answer_type"]) != (score, kind)
                ):
                    raise ValueError(f"invalid replay or score for {q.id}/{k}")
        valid = [r for r in rows if r["centers"]]
        docs = [r["doc"] for r in rows]
        diff = [recall(r, "L") - recall(r, "G") for r in valid]
        y = [r["generation"] for r in rows]
        gain = [a["LL"]["f1"] - a["GG"]["f1"] for a in y]
        cross = [a["LL"]["f1"] - a["GL"]["f1"] - a["LG"]["f1"] + a["GG"]["f1"] for a in y]
        for key, labels, delta in [
            ("recall_L-G", [r["doc"] for r in valid], diff),
            ("LL-GG", docs, gain),
            ("interaction", docs, cross),
        ]:
            tests.append({"method": method, "contrast": key, **paired(labels, delta)})
        groups[method] = {
            "all": summary,
            **{g: summarize([r for r in rows if r["group"] == g]) for g in ANSWERABILITY_GROUPS},
            "strict128": summarize(
                [r for r in rows if all(r["generation"][k]["slots"] == 128 for k in CONDITIONS[:4])]
            ),
            "matched": summarize([r for r in valid if not r["unmatched"]]),
            "recall_by_half": recall_by_half(rows),
            "short": summarize([r for r in rows if r["tokens"] <= 4096]),
            "long": summarize([r for r in rows if r["tokens"] > 4096]),
        }
    holm(tests)
    write_json(ROOT / "report/qasper_paired.json", {"groups": groups, "tests": tests})
    print(json.dumps(tests, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*METHODS, "compare"))
    parser.add_argument("--decode-batch", type=int)
    args = parser.parse_args()
    method = args.method
    if method == "compare":
        compare()
        return
    cuda_visible_devices = require_single_gpu()
    papers = list(iter_qasper_papers(DATA))
    directory = ROOT / "eval" / f"qasper-{method}8"
    parts = directory / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    base, checkpoint, _ = model_paths(method, 8)
    plan = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "method": method,
        "base": str(base) if method == "sdcc" else None,
        "checkpoint": str(checkpoint),
        "device": torch.cuda.get_device_name(),
        "cuda_visible_devices": cuda_visible_devices,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": "bfloat16",
        "attention": "flash_attention_2",
        "factor": 8,
        "width": 256,
        "k": 4,
        "conditions": CONDITIONS,
        "paper_batch": 32,
        "decode_batch": decode_batch_size(method, args.decode_batch),
        "max_new_tokens": MAX_TOKENS,
        "system_prompt": SYSTEM_PROMPT,
        "question_format": QUESTION_FORMAT,
        "split": "test",
        "evaluator": EVALUATOR_REVISION,
        "question_ids": [q.id for p, _, _ in papers for q in p.questions],
    }
    with run_lock(directory):
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("QASPER run plan changed")
        write_json(path, plan)
        start = perf_counter()
        backend = qasper_backend(method, base, checkpoint)
        rows = []
        for i, batch in enumerate(batched(papers, plan["paper_batch"])):
            path = parts / f"{i:02}.json"
            if not path.exists():
                write_json(path, evaluate(backend, batch, plan["decode_batch"]))
            rows.extend(json.loads(path.read_text()))
            print(f"{len(rows)}/{len(plan['question_ids'])} · {perf_counter() - start:.1f}s")
        if [r["id"] for r in rows] != plan["question_ids"]:
            raise ValueError("unaligned QASPER test")
        summary = summarize(rows)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summary)
        print(summary)


if __name__ == "__main__":
    main()
