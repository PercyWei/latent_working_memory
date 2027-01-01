"""仅用 SQuAD 训练段落的槽几何预测可用写窗。下游结果仅在 summarize 时读取。"""

import argparse
from hashlib import sha256
from itertools import batched
import json
import math
from pathlib import Path
import random
from statistics import correlation, fmean
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from benchmarks.io import run_lock, write_json

from ..backends import load_backend
from . import ROOT, decode_batch_size, require_single_gpu
from .aligned import causal_slots, local_memory
from .cross_family import BASE, CHECKPOINTS, aligned_mem_slots, writer_tokenizer
from .geometry import _rank, _variance_shares, inter_block_cosine, pair_alignment
from .memory import _tokenizer
from .run import model_paths


SQUAD = Path("data/raw/squad/train-v1.1.json")
N_DOCS = 8
LENGTH = 16384
FACTORS = {"sdcc": 8, "lclm": 8, "pisco": 4, "cocom": 16}
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30)
METRICS = (
    "drift_slot",
    "drift_block",
    "norm_ratio_vs_min",
    "inter_block_cos",
    "cm_top1",
    "cm_top4",
    "erank",
    "pos_norm_cv",
    "pos_cos_std",
)


def corpus(tokenizer):
    """只拼接 context，每段后接两个换行。固定顺序按写端 token 连续切成八篇。"""
    data = json.loads(SQUAD.read_text())["data"]
    paragraphs = [p["context"] for article in data for p in article["paragraphs"]]
    random.Random(42).shuffle(paragraphs)
    ids = []
    for group in batched(paragraphs, 128):
        pieces = tokenizer([p + "\n\n" for p in group], add_special_tokens=False).input_ids
        ids.extend(i for piece in pieces for i in piece)
        if len(ids) >= N_DOCS * LENGTH:
            return [ids[i : i + LENGTH] for i in range(0, N_DOCS * LENGTH, LENGTH)]
    raise ValueError("insufficient SQuAD training paragraphs")


def window_metrics(blocks, reference):
    """谱基于中心化的全部槽。位置统计基于各块的槽均值，使用总体标准差。"""
    match = pair_alignment(blocks, reference, list(range(len(blocks))))
    x = torch.cat(blocks).float()
    shares = _variance_shares(x)
    means = torch.stack([b.float().mean(0) for b in blocks])
    original = torch.stack([b.float().mean(0) for b in reference])
    norms = means.norm(dim=1)
    cos = F.cosine_similarity(means, x.mean(0), dim=1)
    return {
        "drift_slot": 1 - match["cos"],
        "drift_block": 1 - F.cosine_similarity(means, original, dim=1).mean().item(),
        "norm_ratio_vs_min": match["norm_ratio"],
        "inter_block_cos": inter_block_cosine(blocks),
        "cm_top1": shares[0].item(),
        "cm_top4": shares[:4].sum().item(),
        "erank": _rank(shares),
        "pos_norm_cv": (norms.std(correction=0) / norms.mean().clamp_min(1e-12)).item(),
        "pos_cos_std": cos.std(correction=0).item(),
    }


def safe_windows(drift):
    """允许非单调漂移，选择所有满足条件的窗长中的最大值。"""
    return {
        f"{tau:.2f}": max(int(w) for w, value in drift.items() if value <= tau)
        for tau in THRESHOLDS
    }


@torch.inference_mode()
def evaluate(backend, ids, plan):
    factor = plan["factor"]
    size = plan["sparse_batch_size"]
    results = {}
    reference = None
    for w in plan["windows"]:
        if plan["method"] == "sdcc":
            blocks = local_memory(backend, None, ids, w // 256, factor, size).blocks
        else:
            if plan["method"] == "lclm":
                slots = causal_slots(backend.adapter.model, ids, w, size)
            else:
                slots = aligned_mem_slots(backend, ids, w, size)
            blocks = slots.split(256 // factor)
        if (
            len(blocks) != LENGTH // 256
            or any(len(b) != 256 // factor for b in blocks)
            or not torch.isfinite(torch.cat(blocks)).all()
        ):
            raise ValueError(f"invalid aligned memory at W={w}")
        if reference is None:
            reference = blocks
        results[str(w)] = window_metrics(blocks, reference)
    return results


def summarize(rows, plan):
    windows = list(map(str, plan["windows"]))
    if not rows or [r["sha256"] for r in rows] != plan["document_sha256"]:
        raise ValueError("documents differ from predictor plan")
    for r in rows:
        if list(r["windows"]) != windows or any(
            set(m) != set(METRICS) or not all(map(math.isfinite, m.values()))
            for m in r["windows"].values()
        ):
            raise ValueError("missing or invalid window statistics")
    means = {
        w: {key: fmean(r["windows"][w][key] for r in rows) for key in METRICS} for w in windows
    }
    return {
        "method": plan["method"],
        "factor": plan["factor"],
        "n": len(rows),
        "windows": means,
        "safe_windows": safe_windows({w: m["drift_block"] for w, m in means.items()}),
    }


def _downstream(summaries):
    """同窗匹配 R@4。整篇 G 与合成文档的最大窗只作端点对照，单独标记。"""
    matched, endpoints = [], []
    for experiment in ("aligned", "cross_family"):
        for path in sorted((ROOT / experiment).glob("*/summary.json")):
            directory = path.parent
            plan = json.loads((directory / "plan.json").read_text())
            if plan["k"] != 4:
                continue
            aligned = experiment == "aligned"
            if aligned:
                method = directory.name.split("-")[1].removesuffix(str(plan["factor"]))
            elif plan["window_cross"] and plan["split"] == "locomo":
                method = plan["method"]
            else:
                continue
            key = f"{method}{plan['factor']}"
            if key not in summaries:
                continue
            summary = json.loads(path.read_text())
            metrics = summaries[key]["windows"]
            retrieval, generation = summary["retrieval"], summary["generation"]
            lo, hi = ("w1", "G") if aligned else ("L", "G")
            name = f"{experiment}/{directory.name}"
            for w, m in metrics.items():
                condition = f"w{int(w) // 256}" if aligned else {"128": "L", "4096": "G"}.get(w)
                if condition in retrieval:
                    matched.append(
                        {
                            "run": name,
                            "window": int(w),
                            "drift_block": m["drift_block"],
                            "recall4_drop": retrieval[lo]["recall4"]
                            - retrieval[condition]["recall4"],
                        }
                    )
            maximum = max(metrics, key=int)
            endpoints.append(
                {
                    "run": name,
                    "n": summary["n"],
                    "window": int(maximum),
                    "downstream_window": "global" if aligned else plan["windows"]["G"],
                    "drift_block": metrics[maximum]["drift_block"],
                    "LL-GG": generation["LL"]["f1"] - generation["GG"]["f1"],
                    "recall4_drop": retrieval[lo]["recall4"] - retrieval[hi]["recall4"],
                }
            )

    def pearson(items, key):
        x = [r["drift_block"] for r in items]
        y = [r[key] for r in items]
        return correlation(x, y) if len(set(x)) > 1 and len(set(y)) > 1 else None

    return {
        "matched_windows": matched,
        "endpoints": endpoints,
        "pearson": {
            "matched_recall4_drop": pearson(matched, "recall4_drop"),
            "endpoint_recall4_drop": pearson(endpoints, "recall4_drop"),
            "endpoint_LL-GG": pearson(endpoints, "LL-GG"),
        },
    }


def report():
    start = perf_counter()
    summaries = {}
    corpus_hashes = None
    for path in sorted((ROOT / "write_predictor").glob("*/summary.json")):
        directory = path.parent
        plan = json.loads((directory / "plan.json").read_text())
        hashes = plan["document_sha256"]
        if corpus_hashes is not None and corpus_hashes != hashes:
            raise ValueError("predictor runs used different corpora")
        corpus_hashes = hashes
        rows = [json.loads((directory / f"docs/{i}.json").read_text()) for i in range(len(hashes))]
        summary = summarize(rows, plan)
        if (
            summary != json.loads(path.read_text())
            or directory.name != f"{plan['method']}{plan['factor']}"
        ):
            raise ValueError(f"inconsistent predictor run in {directory}")
        summaries[directory.name] = summary
    if not summaries:
        raise ValueError("no completed predictor runs")
    output = {"runs": summaries, "downstream": _downstream(summaries)}
    path = ROOT / "report/write_predictor_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, output)
    print(f"{len(summaries)} runs | {path} | {perf_counter() - start:.1f}s")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*FACTORS, "summarize"))
    parser.add_argument("--factor", type=int, choices=(4, 8, 16))
    parser.add_argument("--limit", type=int, choices=range(1, N_DOCS + 1))
    parser.add_argument("--sparse-batch-size", type=int, help="写入批次的窗口数上限")
    args = parser.parse_args()
    method = args.method
    if method == "summarize":
        report()
        return
    start = perf_counter()
    visible = require_single_gpu()
    factor = args.factor or FACTORS[method]
    size = decode_batch_size(method, args.sparse_batch_size)
    grouped = method in ("pisco", "cocom")
    if grouped:
        base = BASE
        checkpoint = CHECKPOINTS[method].with_name(
            CHECKPOINTS[method].name.rsplit("_cr", 1)[0] + f"_cr{factor}"
        )
        windows = [128, 256, 512, 1024, 2048, 4096]
    else:
        base, checkpoint, _ = model_paths(method, factor)
        windows = [256, 512, 1024, 2048, 4096, 8192, 16384]
    directory = ROOT / "write_predictor" / f"{method}{factor}"
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        print(f"{directory} | loading {checkpoint}", flush=True)
        backend = load_backend(method, base, checkpoint)
        if grouped and backend.factor != factor:
            raise ValueError("checkpoint compression ratio mismatch")
        if method == "lclm" and backend.adapter.compression_ratio != factor:
            raise ValueError("LCLM checkpoint compression ratio mismatch")
        docs = corpus(writer_tokenizer(backend) if grouped else _tokenizer(backend))[: args.limit]
        plan = {
            "method": method,
            "factor": factor,
            "base": str(base) if method != "lclm" else None,
            "checkpoint": str(checkpoint),
            "windows": windows,
            "block_tokens": 256,
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "device": torch.cuda.get_device_name(),
            "cuda_visible_devices": visible,
            "torch": torch.__version__,
            "dtype": "bfloat16",
            "attention": "flash_attention_2",
            "sparse_batch_size": size,
            "seed": 42,
            "source": str(SQUAD),
            "tokens": LENGTH,
            "document_sha256": [sha256(json.dumps(ids).encode()).hexdigest() for ids in docs],
        }
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError(f"predictor run plan changed in {directory}")
        write_json(path, plan)
        rows = []
        for i, ids in enumerate(docs):
            path = parts / f"{i}.json"
            if not path.exists():
                write_json(
                    path,
                    {"sha256": plan["document_sha256"][i], "windows": evaluate(backend, ids, plan)},
                )
            rows.append(json.loads(path.read_text()))
            print(
                f"{i + 1}/{len(docs)} docs | {len(windows)} windows | {perf_counter() - start:.1f}s",
                flush=True,
            )
        summary = summarize(rows, plan)
        write_json(directory / "summary.json", summary)
        print(f"{len(rows)} docs | {summary['safe_windows']} | {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
