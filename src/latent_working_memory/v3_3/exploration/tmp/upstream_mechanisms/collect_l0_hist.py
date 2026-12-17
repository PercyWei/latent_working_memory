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
        job["method"], job["model_path"], job["checkpoint_path"], job["lclm_mode"], job["enc_window"],
    )
    targets = job["targets"]
    decoder = backend.decoder
    embed = decoder.get_input_embeddings()
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    for n, qid in enumerate(question_ids, 1):
        item, order = assemble(qid, "all")
        texts = {
            idx: format_history(replace(item, sessions=(session,)))
            for idx, session in zip(order, item.sessions, strict=True)
        }
        core = set(questions[qid]["core"])
        active = job["active_by_qid"][qid]
        if len(active) > 1 and job["method"] == "sdcc":
            histories = backend.encode_ratios(texts, order, core, [targets[i]["ratio"] for i in active])
        else:
            histories = [backend.encode(texts, order, core, {}, targets[active[0]]["ratio"])]
        prompt = format_question(item)
        for i, history in zip(active, histories, strict=True):
            history = replace(history, slots=history.slots.to(embed.weight))
            prefix, suffix, regions = backend.prepare(history, prompt, 0)
            with backend.read_mode():
                hist = compute_l0_attention_hist(decoder, prefix, suffix, regions, job["chunk_size"])
            del history, prefix, suffix
            yield i, {
                "question_id": qid, "cohort": job["cohorts"][qid],
                "distractor_tokens": hist.pop("eligible_tokens"), **hist,
            }
        del histories
        print(f"[GPU {device} | {n}/{len(question_ids)}] {qid} | {len(active)} 个目标 | "
              f"{perf_counter() - started:.1f}s", flush=True)


def _run_parallel(output_dir, job, all_qids, devices):
    directory = output_dir / ".shards"
    with ExitStack() as stack:
        directory.mkdir()
        stack.callback(shutil.rmtree, directory)
        shards = shard_questions(all_qids, len(devices))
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

        for rank, shard in enumerate(shards):
            path = directory / f"records_{rank}.jsonl"
            expected = ((i, qid) for qid in shard for i in job["active_by_qid"][qid])
            with path.open(encoding="utf-8") as stream:
                for (i, qid), entry in zip(expected, map(json.loads, stream), strict=True):
                    row = entry["record"]
                    if entry["target"] != i or row["question_id"] != qid:
                        raise ValueError(f"{path}: expected target {i}, question {qid}")
                    yield i, row


def _settings(plan, args):
    defaults = plan["args"]
    chunk_size = defaults["chunk_size"] if args.chunk_size is None else args.chunk_size
    if chunk_size < 1:
        raise ValueError("--chunk-size must be positive")

    def resolved(path):
        return str(Path(path).expanduser().resolve()) if path is not None else None

    return {
        "benchmark": plan["benchmark"], "method": plan["method"],
        "checkpoint": plan["checkpoint"], "source": plan["source"],
        "model_path": resolved(args.model_path or defaults.get("model_path")),
        "checkpoint_path": resolved(args.checkpoint or defaults.get("checkpoint")),
        "alignment": resolved(args.alignment or defaults["alignment"]),
        "benchmark_data": resolved(args.benchmark_data or defaults["benchmark_data"]),
        "chunk_size": chunk_size, "lclm_mode": plan.get("lclm_mode") or "compressed",
        "enc_window": plan.get("enc_window"),
    }


def _prepare_job(args):
    targets, output_paths = [], []
    cohorts, active_by_qid = {}, {}
    for i, run_dir in enumerate(args.run_dir):
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        if len(args.run_dir) > 1 and plan["method"] != "sdcc":
            raise ValueError(f"multiple --run-dir targets require method=sdcc, got {plan['method']} in {run_dir}")
        run_relpath = (
            Path(plan["benchmark"]) / plan["method"] / plan["checkpoint"]
            / f"{plan['compression']}_{plan['source']}"
        )
        output_paths.append(args.output_root / run_relpath / "l0_attn_hist.jsonl")
        settings = _settings(plan, args)
        if i == 0:
            job = settings
        elif settings != job:
            different = [key for key in settings if settings[key] != job[key]]
            hint = ""
            if "checkpoint" in different:
                hint = "; checkpoint names must match even with a --checkpoint path override"
            elif "model_path" in different or "checkpoint_path" in different:
                hint = "; use --model-path / --checkpoint to override the paths"
            raise ValueError(f"{run_dir}: SDCC targets differ in {', '.join(different)}{hint}")
        targets.append({"ratio": plan.get("ratio"), "question_ids": plan["question_ids"]})
        for qid in dict.fromkeys(plan["question_ids"]):
            cohort = plan["cohorts"][qid]
            if cohorts.setdefault(qid, cohort) != cohort:
                raise ValueError(f"{run_dir}: conflicting cohort for question {qid}")
            active_by_qid.setdefault(qid, []).append(i)

    if len({path.resolve() for path in output_paths}) != len(output_paths):
        raise ValueError("duplicate output path for --run-dir targets")
    if not args.overwrite:
        for path in output_paths:
            if path.exists():
                raise FileExistsError(f"{path} already exists, use --overwrite to replace it")
    questions = json.loads(Path(job["alignment"]).read_text(encoding="utf-8"))["questions"]
    job.update(targets=targets, cohorts=cohorts, active_by_qid=active_by_qid,
               questions={qid: questions[qid] for qid in active_by_qid})
    return job, output_paths


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def run(args):
    started = perf_counter()
    if args.worker_dir is not None:
        job = json.loads((args.worker_dir / "job.json").read_text(encoding="utf-8"))
        rank = args.worker_rank
        path = args.worker_dir / f"records_{rank}.jsonl"
        records = _records(job, job["shards"][rank], started)
        write_jsonl(path, ({"target": i, "record": row} for i, row in records))
        return path

    job, output_paths = _prepare_job(args)
    all_qids = list(job["active_by_qid"])
    summary = f"{len(output_paths)} 个目标 | {len(all_qids)} 题"
    outputs = "\n".join(f"  {path}" for path in output_paths)
    print(f"L0 开始 | {summary} | 输出\n{outputs}", flush=True)
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    devices = resolve_devices()[:min(2, len(all_qids))]
    if len(devices) > 1:
        records = _run_parallel(output_paths[0].parent, job, all_qids, devices)
    else:
        records = _records(job, all_qids, started)
    rows = [{} for _ in output_paths]
    for i, row in records:
        rows[i][row["question_id"]] = row
    for path, target, by_qid in zip(output_paths, job["targets"], rows, strict=True):
        write_jsonl(path, (by_qid[qid] for qid in target["question_ids"]))
    print(f"完成 | {summary} | {perf_counter() - started:.1f}s | 输出\n{outputs}", flush=True)
    return output_paths[0] if len(output_paths) == 1 else output_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, action="extend", nargs="+",
                        help="包含 plan.json 的 exp7 设置目录，多个 SDCC 设置可共用编码")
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
        for run_dir in args.run_dir:
            if not (run_dir / "plan.json").is_file():
                parser.error(f"--run-dir must contain plan.json: {run_dir}")
    return run(args)


if __name__ == "__main__":
    main()
