"""长度和位置干预共用的等长写入、交叉读出、逐题断点及配对核验。"""

import argparse
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch
import torch.nn.functional as F
from benchmarks.io import run_lock, write_json, write_jsonl
from latent_working_memory.benchmark_defaults import JUDGE_MODEL

from ..backends import LCLMBackend, load_backend
from ..soft_inputs import SoftHistory
from . import ROOT, decode_batch_size, require_single_gpu
from .aligned import causal_slots
from .analyze import _predictions
from .memory import _sdcc, _tokenizer, fine_queries
from .replay import _batch_read
from .run import model_paths


def encode(backend, tokens, query):
    """G、L、N 都从同一串已替换末尾 EOS 的 token 创建 32 槽块。"""
    n = len(tokens)
    if n % 1024 or tokens[-1] != _tokenizer(backend).eos_token_id:
        raise ValueError("expected complete windows ending in writer EOS")
    if isinstance(backend, LCLMBackend):
        model = backend.adapter.model
        encoder = model.encoder
        config = (
            encoder.compression_ratio,
            encoder.encoder_window_size,
            encoder.boundary_overlap,
            encoder.pooling,
            encoder.is_causal,
            model.adapter.adapter_type,
        )
        if config != (8, 1024, 0, "mean", True, "mlp"):
            raise ValueError("unexpected native LCLM configuration")
        if n > encoder.embed_model.config.max_position_embeddings:
            raise ValueError("document exceeds LCLM context length")
        memories = {
            "G": causal_slots(model, tokens, n).split(32),
            "L": causal_slots(model, tokens, 256).split(32),
            "N": backend.adapter.encode_history_ids(tokens).split(32),
        }
    else:
        if n > backend.adapter.bridge.encoder.config.max_position_embeddings:
            raise ValueError("document exceeds SDCC context length")
        memories = {
            "G": _sdcc(backend, [tokens], 8, append_eos=False)[0].split(32),
            "L": _sdcc(backend, list(batched(tokens, 256)), 8, append_eos=False),
        }
    # 与 slot_ranks 的 fine 分数相同，仅计算逐问题 token 在块内的最大余弦。
    scores, ranks = {}, {}
    for key, blocks in memories.items():
        if len(blocks) != n // 256 or any(len(block) != 32 for block in blocks):
            raise ValueError(f"{key}: misaligned 8-token pooling")
        similarity = F.normalize(torch.cat(blocks).float()) @ query.T
        values = similarity.view(len(blocks), 32, -1).amax(dim=1).mean(dim=1)
        if not torch.isfinite(values).all():
            raise ValueError(f"{key}: nonfinite MaxSim")
        scores[key] = values
        ranks[key] = values.argsort(descending=True, stable=True).tolist()
    return memories, scores, ranks


def choices(trial):
    """每一对读端用相同的块号，按文档顺序读出。"""
    ranks = trial["rank"]
    chosen = {"OG": trial["evidence_block_indices"], "OL": trial["evidence_block_indices"]}
    for source in ranks:
        if source == "B" and "N" in ranks:
            continue
        selected = sorted(ranks[source][:4])
        if source == "N":
            chosen["NN"] = selected
            chosen["ON"] = trial["evidence_block_indices"]
        else:
            for reader in "GL":
                chosen[source + reader] = selected
    for source, order in trial.get("fixed16_pool", {}).items():
        for reader in "GL":
            chosen[source + reader + "_fix"] = sorted(order[:4])
    return chosen


def decode(backend, question, memories, trial, batch_size):
    """统一预填不含记忆的前缀，一次提交各条件的 128 槽和相同问题后缀。"""
    requests, result = [], {}
    for name, selected in choices(trial).items():
        values = torch.cat([memories[name[1]][j] for j in selected])
        if len(values) != 128:
            raise ValueError(f"{question.qid}/{name}: expected 128 slots")
        if not requests:
            history = SoftHistory(values, {}, [], {})
            prefix, suffix, _ = backend.prepare(history, question.prompt, 128)
        inputs = torch.cat((values, suffix))
        requests.append((question, result, name, inputs, selected, len(values)))
    _batch_read(backend, prefix[:-128], requests, 128, False, batch_size)
    trial["generation"] = result


def verify_trial(trial, sources, length):
    count = length // 256
    if (
        trial["n_blocks"] != count
        or trial["memory_slots"] != count * 32
        or set(trial["rank"]) != set(sources)
        or any(sorted(order) != list(range(count)) for order in trial["rank"].values())
    ):
        raise ValueError("incomplete or misaligned block ranking")
    expected = choices(trial)
    outputs = trial["generation"]
    if outputs.keys() != expected.keys():
        raise ValueError("generation conditions differ from plan")
    for name, blocks in expected.items():
        output = outputs[name]
        if (
            output["slots"] != 128
            or output["blocks"] != blocks
            or not isinstance(output["prediction"], str)
        ):
            raise ValueError(f"{name}: selection/readout mismatch")


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("method", choices=("sdcc", "lclm", "compare"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sparse-batch-size", type=int)
    parser.add_argument(
        "--judge-labels", type=Path, help="compare 读取目录内 sdcc.json 和 lclm.json"
    )
    return parser


def run(args, experiment, settings, samples, evaluate, summarize):
    start = perf_counter()
    visible = require_single_gpu()
    method = args.method
    if args.judge_labels is not None or (args.limit is not None and args.limit < 1):
        raise ValueError("expected a positive limit and --judge-labels only for compare")
    batch_size = decode_batch_size(method, args.sparse_batch_size)
    base, checkpoint, _ = model_paths(method, 8)
    directory = ROOT / experiment / method
    parts = directory / "docs"
    parts.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        print(f"{experiment}/{method} | loading {checkpoint}", flush=True)
        backend = load_backend(method, base, checkpoint)
        tokenizer = _tokenizer(backend)
        items = samples(tokenizer, args)
        ids = [q.qid for q, *_ in items]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("expected nonempty unique question IDs")
        plan = {
            **settings,
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "method": method,
            "checkpoint": str(checkpoint),
            "base": str(base) if method == "sdcc" else None,
            "cuda_visible_devices": visible,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "dtype": "bfloat16",
            "attention": "flash_attention_2",
            "factor": 8,
            "writer_eos_id": tokenizer.eos_token_id,
            "block_tokens": 256,
            "window_tokens": 1024,
            "k": 4,
            "seed": 42,
            "generation_budget": 128,
            "sparse_batch_size": batch_size,
            "question_ids": ids,
        }
        path = directory / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError(f"run plan changed in {directory}")
        write_json(path, plan)
        rows = []
        print(f"{len(ids)} questions | {directory} | {perf_counter() - start:.1f}s", flush=True)
        for q, inputs, spec in items:
            path = parts / f"{q.qid}.json"
            header = {
                "id": q.qid,
                "category": q.category,
                "query": q.query,
                "prompt": q.prompt,
                "reference": q.reference,
                "spec": spec,
            }
            if not path.exists():
                with torch.inference_mode():
                    tokens = tokenizer(q.query, add_special_tokens=False).input_ids
                    query = F.normalize(fine_queries(backend, [tokens])[0].float())
                    result = evaluate(backend, q, query, inputs, spec, settings, batch_size)
                    write_json(path, {**header, **result})
            row = json.loads(path.read_text())
            if any(row[k] != v for k, v in header.items()):
                raise ValueError(f"question or window inputs changed for {q.qid}")
            rows.append(row)
            print(f"{len(rows)}/{len(ids)} {q.qid} | {perf_counter() - start:.1f}s", flush=True)
        summary = summarize(rows, plan)
        write_jsonl(directory / "details.jsonl", rows)
        write_json(directory / "summary.json", summary)


def read_judge_labels(path, details, rows):
    """按 judge-file 的完整条件路径逐题绑定判分，拒绝不同输入或不完整标签。"""
    data = json.loads(path.read_text())
    labels = data["labels"]
    if (
        data["details_sha256"] != sha256(details).hexdigest()
        or data["judge_model"] != JUDGE_MODEL
        or data["coverage"] != 1
        or data["n_errors"] != 0
        or len(labels) != len(rows)
        or set(labels) != {r["id"] for r in rows}
    ):
        raise ValueError(f"{path}: incomplete or mismatched judge file")
    for row in rows:
        answers = labels[row["id"]]
        paths = {key for key, _ in _predictions(row)}
        if (
            not paths
            or paths != answers.keys()
            or any(type(v) is not bool for v in answers.values())
        ):
            raise ValueError(f"{path}/{row['id']}: incorrect label coverage")
    return labels


def read_pair(experiment, axis, summarize, label_dir):
    """重算两份汇总。判分按源文件指纹、题号和完整条件路径核对。"""
    runs, labels = {}, {}
    for method in ("sdcc", "lclm"):
        directory = ROOT / experiment / method
        plan = json.loads((directory / "plan.json").read_text())
        details = (directory / "details.jsonl").read_bytes()
        rows = [json.loads(line) for line in details.splitlines()]
        ids = [r["id"] for r in rows]
        if (
            plan["method"] != method
            or not ids
            or ids != plan["question_ids"]
            or len(ids) != len(set(ids))
            or (plan["factor"], plan["block_tokens"], plan["window_tokens"], plan["k"])
            != (8, 256, 1024, 4)
        ):
            raise ValueError(f"{method}: records differ from plan")
        if summarize(rows, plan) != json.loads((directory / "summary.json").read_text()):
            raise ValueError(f"{method}: cannot reproduce summary")
        if label_dir is not None:
            labels[method] = read_judge_labels(label_dir / f"{method}.json", details, rows)
        runs[method] = rows
    for a, b in zip(*runs.values(), strict=True):
        if {k: v for k, v in a.items() if k != axis} != {k: v for k, v in b.items() if k != axis}:
            raise ValueError(f"unmatched inputs for {a['id']}")
        if list(a[axis]) != list(b[axis]):
            raise ValueError(f"unmatched {axis} for {a['id']}")
    return runs, labels


def publish(experiment, report, start):
    path = ROOT / "report" / f"{experiment}_paired.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    print(
        f"{report['n']} pairs | {len(report['tests'])} tests | {path} | {perf_counter() - start:.1f}s"
    )
