"""按 exp7 设置补采 D=all 原始输入的 L0 末位查询对全部可见干扰 token 的注意力分布。"""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import torch
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval.data import format_history, format_question

from ... import REGIONS
from ...backends import load_backend
from ...exp7_unified_xray_probe.run import (
    _session_assembler,
    _wait_workers,
    resolve_devices,
    shard_questions,
)
from ...probe import _lm, _region_map
from . import DEFAULT_L0_HIST_ROOT
from .hist_spec import ATTN_HIST_SCHEMES


@torch.inference_mode()
def compute_l0_attention_hist(decoder, prefix, suffix, regions, chunk_size=8192) -> dict:
    """只投影末位 Q 和可见 K，按各头在干扰区的注意力质量加权汇总。"""
    lm = _lm(decoder)
    if lm.config.model_type not in {"mistral", "qwen3"} or lm.training:
        raise ValueError("expected a Mistral or Qwen3 decoder in evaluation mode")
    if not len(suffix) or chunk_size < 1:
        raise ValueError("expected a nonempty suffix and a positive chunk size")
    layer = lm.model.layers[0]
    attn = layer.self_attn
    rotary = lm.model.rotary_emb
    qwen3 = lm.config.model_type == "qwen3"
    heads, kv_heads = lm.config.num_attention_heads, lm.config.num_key_value_heads
    dim, device = attn.head_dim, suffix.device
    ids = _region_map(regions, len(prefix), len(suffix))
    end = len(ids)
    window = getattr(attn, "sliding_window", lm.config.sliding_window)
    left = max(0, end - window) if window is not None else 0
    distractor = ids == REGIONS.index("distractor_soft")

    # 动态 RoPE 可能更新频率缓存。只在副本上按完整可见序列确定一次频率。
    cos, sin = deepcopy(rotary)(suffix, torch.arange(left, end, device=device)[None])
    q = attn.q_proj(layer.input_layernorm(suffix[-1:])).view(1, -1, dim)
    if qwen3:
        q = attn.q_norm(q)
    # 另一路传入 0 个头，避免重复旋转当前张量。
    q, _ = apply_rotary_pos_emb(
        q[None], q[None, :, :0], cos[:, -1:], sin[:, -1:], unsqueeze_dim=2,
    )
    q_last = q.float().reshape(kv_heads, heads // kv_heads, dim)

    lse_all = torch.full((heads,), -math.inf, dtype=torch.float64, device=device)
    lse_di = torch.full_like(lse_all, -math.inf)
    chunks = []
    for offset, sequence in ((0, prefix), (len(prefix), suffix)):
        for start in range(max(0, left - offset), len(sequence), chunk_size):
            block = sequence[start:start + chunk_size]
            lo = offset + start
            hi = lo + len(block)
            k = attn.k_proj(layer.input_layernorm(block)).view(len(block), kv_heads, dim)
            if qwen3:
                k = attn.k_norm(k)
            sl = slice(lo - left, hi - left)
            _, k = apply_rotary_pos_emb(
                k[None, :, :0], k[None], cos[:, sl], sin[:, sl], unsqueeze_dim=2,
            )
            scores = torch.bmm(q_last, k[0].float().permute(1, 2, 0)).view(heads, len(block))
            scores.mul_(attn.scaling)
            lse_all = torch.logaddexp(lse_all, scores.double().logsumexp(-1))
            indices = torch.where(distractor[lo:hi])[0]
            if len(indices):
                logits = scores.index_select(1, indices.to(device))
                chunks.append(logits)
                lse_di = torch.logaddexp(lse_di, logits.double().logsumexp(-1))

    n_di = sum(block.shape[1] for block in chunks)
    a = torch.exp(lse_di - lse_all)
    total = a.sum()
    if not n_di or total <= 0:
        return {
            "eligible_tokens": n_di, "prob_counts": None, "prob_masses": None,
            "ratio_counts": None, "ratio_masses": None,
        }
    w = a / total
    di_logits = torch.cat(chunks, dim=1)
    log_p = di_logits.double() - lse_di[:, None]
    probs = torch.exp(log_p)
    log_ratio = log_p + math.log(n_di)
    result = {"eligible_tokens": n_di}
    for name, log_vals in (("prob", log_p), ("ratio", log_ratio)):
        scheme = ATTN_HIST_SCHEMES[name]
        bins = len(scheme["fine_labels"])
        log_edges = log_vals.new_tensor(scheme["fine_edges"]).log()
        # 每头独占一段连续的桶号，一次 bincount 即可覆盖所有头。
        indices = torch.bucketize(log_vals, log_edges, right=True)
        indices.add_(torch.arange(heads, device=device)[:, None] * bins)
        flat = indices.flatten()
        counts = torch.bincount(flat, minlength=heads * bins).view(heads, bins).double()
        masses = torch.bincount(flat, weights=probs.flatten(), minlength=heads * bins)
        result[f"{name}_counts"] = (w @ counts).tolist()
        result[f"{name}_masses"] = (w @ masses.view(heads, bins)).tolist()
    return result


def _records(job, question_ids, started):
    questions = {qid: job["questions"][qid] for qid in question_ids}
    assemble = _session_assembler(job["benchmark_data"], questions, job["source"])
    backend = load_backend(
        job["method"], job["model_path"], job["checkpoint"], job["lclm_mode"], job["enc_window"],
    )
    decoder = backend.decoder
    embed = decoder.get_input_embeddings()
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    for n, qid in enumerate(question_ids, 1):
        item, order = assemble(qid, "all")
        texts = {
            idx: format_history(replace(item, sessions=(session,)))
            for idx, session in zip(order, item.sessions, strict=True)
        }
        history = backend.encode(texts, order, set(questions[qid]["core"]), {}, job["ratio"])
        history = replace(history, slots=history.slots.to(embed.weight))
        prefix, suffix, regions = backend.prepare(history, format_question(item), 0)
        with backend.read_mode():
            hist = compute_l0_attention_hist(decoder, prefix, suffix, regions, job["chunk_size"])
        yield {
            "question_id": qid, "cohort": job["cohorts"][qid],
            "distractor_tokens": hist.pop("eligible_tokens"), **hist,
        }
        del history, prefix, suffix
        print(f"[GPU {device} | {n}/{len(question_ids)}] {qid} | {perf_counter() - started:.1f}s",
              flush=True)


def _run_parallel(output_path, job, question_ids, devices):
    directory = output_path.parent / ".shards"
    with ExitStack() as stack:
        directory.mkdir()
        stack.callback(shutil.rmtree, directory)
        shards = shard_questions(question_ids, len(devices))
        write_json(directory / "job.json", {**job, "shards": shards})
        workers = []
        try:
            for rank, device in enumerate(devices):
                command = [
                    sys.executable, "-u", "-m", f"{__package__}.collect_l0_hist",
                    "--worker-dir", str(directory), "--worker-rank", str(rank),
                ]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
                workers.append(stack.enter_context(subprocess.Popen(command, env=env)))
            _wait_workers(workers)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()

        rows = {}
        for rank, shard in enumerate(shards):
            path = directory / f"records_{rank}.jsonl"
            with path.open(encoding="utf-8") as stream:
                for qid, row in zip(shard, map(json.loads, stream), strict=True):
                    if row["question_id"] != qid:
                        raise ValueError(f"{path}: expected question {qid}")
                    rows[qid] = row
        write_jsonl(output_path, (rows[qid] for qid in question_ids))


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args):
    started = perf_counter()
    if args.worker_dir is not None:
        job = json.loads((args.worker_dir / "job.json").read_text(encoding="utf-8"))
        rank = args.worker_rank
        path = args.worker_dir / f"records_{rank}.jsonl"
        write_jsonl(path, _records(job, job["shards"][rank], started))
        return path

    plan = json.loads((args.run_dir / "plan.json").read_text(encoding="utf-8"))
    run_relpath = (
        Path(plan["benchmark"]) / plan["method"] / plan["checkpoint"]
        / f"{plan['compression']}_{plan['source']}"
    )
    output_path = args.output_root / run_relpath / "l0_attn_hist.jsonl"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} already exists, use --overwrite to replace it")
    defaults = plan["args"]
    chunk_size = defaults["chunk_size"] if args.chunk_size is None else args.chunk_size
    if chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    question_ids = plan["question_ids"]
    alignment = Path(args.alignment or defaults["alignment"]).expanduser()
    questions = json.loads(alignment.read_text(encoding="utf-8"))["questions"]
    job = {
        "method": plan["method"], "source": plan["source"],
        "model_path": str(args.model_path) if args.model_path else defaults.get("model_path"),
        "checkpoint": str(args.checkpoint) if args.checkpoint else defaults.get("checkpoint"),
        "lclm_mode": plan.get("lclm_mode") or "compressed",
        "ratio": plan.get("ratio"), "enc_window": plan.get("enc_window"),
        "benchmark_data": str(args.benchmark_data or defaults["benchmark_data"]),
        "chunk_size": chunk_size, "cohorts": plan["cohorts"],
        "questions": {qid: questions[qid] for qid in question_ids},
    }
    print(f"L0 | {run_relpath} | {len(question_ids)} 题 | 输出 {output_path}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    devices = resolve_devices()[:min(2, len(question_ids))]
    if len(devices) > 1:
        _run_parallel(output_path, job, question_ids, devices)
    else:
        write_jsonl(output_path, _records(job, question_ids, started))
    print(f"完成 | {len(question_ids)} 题 | {perf_counter() - started:.1f}s | {output_path}",
          flush=True)
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, help="包含 plan.json 的 exp7 设置目录")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_L0_HIST_ROOT)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--benchmark-data", type=Path)
    parser.add_argument("--alignment", type=Path)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--worker-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.worker_dir is None) != (args.worker_rank is None):
        parser.error("--worker-dir and --worker-rank must be provided together")
    if args.worker_dir is None:
        if args.run_dir is None:
            parser.error("--run-dir is required")
        if not (args.run_dir / "plan.json").is_file():
            parser.error(f"--run-dir must contain plan.json: {args.run_dir}")
    return run(args)


if __name__ == "__main__":
    main()
