"""按 exp7 设置补采 L0 全量干扰注意力分布与相对距离剖面，用对侧折的 RoPE 前 K 均值回填归因。"""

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
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, rotate_half

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval.data import format_history, format_question

from ... import REGIONS
from ...backends import load_backend
from ...exp3_soft_token_geometry.probe import assign_disjoint_session_spans
from ...exp3_soft_token_geometry.run import _session_hash
from ...exp7_unified_xray_probe.run import (
    _session_assembler,
    _wait_workers,
    resolve_devices,
    shard_questions,
)
from ...probe import _lm, _region_map
from . import DEFAULT_L0_HIST_ROOT
from .hist_spec import ATTN_HIST_SCHEMES, DIST_PROFILE_BIN_SIZE


def _rope_sums(angles, positions, probs, indices, bins, chunk_size, center_masses):
    """按头和桶累计加权旋转因子，只有直方图需要减去全区均值项。"""
    dim = angles.shape[-1]
    heads = probs.shape[0]
    sums = probs.new_zeros(heads * bins, dim)
    total = probs.new_zeros(dim)
    for start in range(0, len(positions), chunk_size):
        sl = slice(start, start + chunk_size)
        values = angles[0].index_select(0, positions[sl]).double()
        if center_masses is not None:
            total.add_(values.sum(0))
        sums.index_add_(
            0, indices[:, sl].flatten(), (probs[:, sl, None] * values).flatten(0, 1),
        )
    sums = sums.view(heads, bins, dim)
    if center_masses is not None:
        sums -= center_masses[:, :, None] * (total / len(positions))
    return sums


@torch.inference_mode()
def compute_l0_attention_stats(
    decoder, prefix, suffix, regions, chunk_size=8192, fit_mask=None,
    dist_bin_size=DIST_PROFILE_BIN_SIZE,
):
    """一次投影得到直方图、距离剖面、拟合用 K 统计及每桶关于对侧折 K 均值的线性系数。"""
    if type(dist_bin_size) is not int or dist_bin_size < 1:
        raise ValueError("dist_bin_size must be a positive integer")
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
    k_sum = lse_all.new_zeros(kv_heads, dim)
    k_count = 0
    chunks = []
    for offset, sequence in ((0, prefix), (len(prefix), suffix)):
        first = max(0, left - offset)
        if offset == 0 and fit_mask is not None and left > 0 and fit_mask[:left].any():
            first = 0
        for start in range(first, len(sequence), chunk_size):
            block = sequence[start:start + chunk_size]
            lo = offset + start
            hi = lo + len(block)
            fit = None
            if offset == 0 and fit_mask is not None:
                fit = torch.where(fit_mask[lo:hi])[0]
            if hi <= left and (fit is None or not len(fit)):
                continue
            k = attn.k_proj(layer.input_layernorm(block)).view(len(block), kv_heads, dim)
            if qwen3:
                k = attn.k_norm(k)
            # 拟合覆盖整个前缀，只有可见部分参与末位注意力打分。
            if fit is not None and len(fit):
                k_sum.add_(k.index_select(0, fit.to(device)).sum(0, dtype=torch.float64))
                k_count += len(fit)
            if hi <= left:
                continue
            if lo < left:
                k = k[left - lo:]
                lo = left
            sl = slice(lo - left, hi - left)
            _, k = apply_rotary_pos_emb(
                k[None, :, :0], k[None], cos[:, sl], sin[:, sl], unsqueeze_dim=2,
            )
            scores = torch.bmm(q_last, k[0].float().permute(1, 2, 0)).view(heads, hi - lo)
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
    state = {"k_sum": k_sum.cpu(), "k_count": k_count, "prob_u": None, "ratio_u": None}
    if not n_di or total <= 0:
        state.update(
            dist_counts=None, dist_masses=None, dist_max=None, dist_total_sum=None,
            dist_total_attn_sum=None, dist_u_mean=None, dist_u_attn=None,
        )
        return {
            "eligible_tokens": n_di, "prob_counts": None, "prob_masses": None,
            "ratio_counts": None, "ratio_masses": None,
        }, state
    w = a / total
    di_logits = torch.cat(chunks, dim=1).double()
    log_p = di_logits - lse_di[:, None]
    probs = torch.exp(log_p)
    log_ratio = log_p + math.log(n_di)
    weighted_scores = probs * (di_logits - di_logits.mean(dim=1, keepdim=True))
    positions = torch.where(distractor[left:])[0].to(device)
    q_scaled = q.reshape(heads, 1, dim).double() * attn.scaling

    def weighted_u(indices, bins, center_masses=None):
        # 把位置旋转移到 Q 一侧，再按 GQA 的 KV 头合并。回填时只需与均值做内积。
        c = _rope_sums(cos, positions, probs, indices, bins, chunk_size, center_masses)
        s = _rope_sums(sin, positions, probs, indices, bins, chunk_size, center_masses)
        u = (q_scaled * c - rotate_half(q_scaled) * s) * w[:, None, None]
        u = u.view(kv_heads, heads // kv_heads, bins, dim).sum(dim=1)
        return u.transpose(0, 1).cpu()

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
        masses = torch.bincount(flat, weights=probs.flatten(), minlength=heads * bins).view(heads, bins)
        result[f"{name}_counts"] = (w @ counts).tolist()
        result[f"{name}_masses"] = (w @ masses).tolist()
        totals = torch.bincount(flat, weights=weighted_scores.flatten(), minlength=heads * bins)
        state[f"{name}_total_num"] = (w @ totals.view(heads, bins)).tolist()
        state[f"{name}_masses"] = result[f"{name}_masses"]
        state[f"{name}_u"] = weighted_u(indices, bins, masses)

    # positions 相对可见窗口左界。距离桶对各头相同，保留原始打分以便跨长度对齐。
    dists = (end - 1 - left) - positions
    max_dist = int(dists.max().item())
    n_bins = max_dist // dist_bin_size + 1
    dist_bins = torch.div(dists, dist_bin_size, rounding_mode="floor")
    state["dist_max"] = max_dist
    state["dist_counts"] = torch.bincount(dist_bins, minlength=n_bins).tolist()
    state["dist_masses"] = torch.bincount(dist_bins, weights=w @ probs, minlength=n_bins).tolist()
    state["dist_total_sum"] = torch.bincount(
        dist_bins, weights=w @ di_logits, minlength=n_bins,
    ).tolist()
    state["dist_total_attn_sum"] = torch.bincount(
        dist_bins, weights=w @ (probs * di_logits), minlength=n_bins,
    ).tolist()

    c_mean = probs.new_zeros(n_bins, dim)
    s_mean = probs.new_zeros(n_bins, dim)
    for start in range(0, n_di, chunk_size):
        sl = slice(start, start + chunk_size)
        c_mean.index_add_(0, dist_bins[sl], cos[0].index_select(0, positions[sl]).double())
        s_mean.index_add_(0, dist_bins[sl], sin[0].index_select(0, positions[sl]).double())
    q_bar = (q_scaled[:, 0, :] * w[:, None]).view(kv_heads, heads // kv_heads, dim).sum(dim=1)
    state["dist_u_mean"] = (
        q_bar[None] * c_mean[:, None, :] - rotate_half(q_bar)[None] * s_mean[:, None, :]
    ).cpu()
    indices = dist_bins[None, :] + torch.arange(heads, device=device)[:, None] * n_bins
    state["dist_u_attn"] = weighted_u(indices, n_bins)
    return result, state


def compute_l0_attention_hist(decoder, prefix, suffix, regions, chunk_size=8192) -> dict:
    hist, _ = compute_l0_attention_stats(decoder, prefix, suffix, regions, chunk_size)
    return hist


def finalize_l0_attention_attr(qid, cohort, distractor_tokens, attr_state, mu_k):
    row = {"question_id": qid, "cohort": cohort, "distractor_tokens": distractor_tokens}
    if mu_k is None or attr_state["prob_u"] is None:
        for name in ATTN_HIST_SCHEMES:
            row.update(dict.fromkeys((f"{name}_masses", f"{name}_bias_num", f"{name}_total_num")))
        return {**row, "all_bias_lift": None, "all_res_lift": None, "all_total_lift": None}
    for name in ATTN_HIST_SCHEMES:
        u = attr_state[f"{name}_u"]
        row[f"{name}_masses"] = attr_state[f"{name}_masses"]
        row[f"{name}_bias_num"] = (u * mu_k[None].double()).sum(dim=(-2, -1)).tolist()
        row[f"{name}_total_num"] = attr_state[f"{name}_total_num"]
    bias = float(sum(row["prob_bias_num"]))
    total = float(sum(row["prob_total_num"]))
    return {**row, "all_bias_lift": bias, "all_res_lift": total - bias, "all_total_lift": total}


def finalize_l0_dist_profile(
    qid, cohort, distractor_tokens, attr_state, mu_k, dist_bin_size=DIST_PROFILE_BIN_SIZE,
):
    row = {
        "question_id": qid, "cohort": cohort, "distractor_tokens": distractor_tokens,
        "bin_size": dist_bin_size, "max_dist": attr_state["dist_max"],
        "counts": attr_state["dist_counts"], "masses": attr_state["dist_masses"],
        "total_sum": attr_state["dist_total_sum"], "bias_sum": None,
        "total_attn_sum": attr_state["dist_total_attn_sum"], "bias_attn_sum": None,
    }
    if row["counts"] is not None and mu_k is not None:
        mu = mu_k[None].double()
        row["bias_sum"] = (attr_state["dist_u_mean"] * mu).sum(dim=(-2, -1)).tolist()
        row["bias_attn_sum"] = (attr_state["dist_u_attn"] * mu).sum(dim=(-2, -1)).tolist()
    return row


def _records(job, question_ids, started):
    questions = {qid: job["questions"][qid] for qid in question_ids}
    assemble = _session_assembler(job["benchmark_data"], questions, job["source"])
    backend = load_backend(
        job["method"], job["model_path"], job["checkpoint_path"], job["lclm_mode"], job["enc_window"],
    )
    targets = job["targets"]
    overlaps = [set(target["overlap_hashes"]) for target in targets]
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
        hashes = {}
        if any(overlaps[i] for i in active):
            hashes = {
                idx: _session_hash(session)
                for idx, session in zip(order, item.sessions, strict=True) if idx not in core
            }
        if len(active) > 1 and job["method"] == "sdcc":
            histories = backend.encode_ratios(texts, order, core, [targets[i]["ratio"] for i in active])
        else:
            histories = [backend.encode(texts, order, core, {}, targets[active[0]]["ratio"])]
        prompt = format_question(item)
        for i, history in zip(active, histories, strict=True):
            history = replace(history, slots=history.slots.to(embed.weight))
            prefix, suffix, regions = backend.prepare(history, prompt, 0)
            fit_mask = torch.zeros(len(prefix), dtype=torch.bool)
            for lo, hi in regions["distractor_soft"]:
                fit_mask[lo:hi] = True
            excluded = [idx for idx, digest in hashes.items() if digest in overlaps[i]]
            if excluded:
                spans = assign_disjoint_session_spans(history, order, core, regions)
                for idx in excluded:
                    fit_mask[spans[idx].positions] = False
            with backend.read_mode():
                hist, state = compute_l0_attention_stats(
                    decoder, prefix, suffix, regions, job["chunk_size"], fit_mask,
                )
            del history, prefix, suffix
            yield i, {
                "question_id": qid, "cohort": job["cohorts"][qid],
                "distractor_tokens": hist.pop("eligible_tokens"), **hist,
            }, state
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
            states = torch.load(directory / f"attr_{rank}.pt", map_location="cpu", weights_only=True)
            expected = ((i, qid) for qid in shard for i in job["active_by_qid"][qid])
            with path.open(encoding="utf-8") as stream:
                for (i, qid), entry, state in zip(expected, map(json.loads, stream), states, strict=True):
                    row = entry["record"]
                    if entry["target"] != i or row["question_id"] != qid:
                        raise ValueError(f"{path}: expected target {i}, question {qid}")
                    yield i, row, state


def _fold_means(target, by_qid):
    """各设置独立跨分片汇总，按拟合 token 数计算对侧折均值。"""
    mu_by_qid = {}
    for fold, qids in enumerate(target["folds"]):
        states = [by_qid[qid][1] for qid in qids]
        count = sum(state["k_count"] for state in states)
        mu_k = sum(state["k_sum"] for state in states) / count if count else None
        for qid in target["folds"][1 - fold]:
            mu_by_qid[qid] = mu_k
    return mu_by_qid


def _attr_records(target, by_qid):
    mu_by_qid = _fold_means(target, by_qid)
    for qid in target["question_ids"]:
        row, state = by_qid[qid]
        yield finalize_l0_attention_attr(
            qid, row["cohort"], row["distractor_tokens"], state, mu_by_qid[qid],
        )


def _dist_profile_records(target, by_qid):
    mu_by_qid = _fold_means(target, by_qid)
    for qid in target["question_ids"]:
        row, state = by_qid[qid]
        yield finalize_l0_dist_profile(
            qid, row["cohort"], row["distractor_tokens"], state, mu_by_qid[qid],
        )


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
        folds = plan.get("folds")
        if (
            not isinstance(folds, list) or len(folds) != 2
            or not all(isinstance(fold, list) for fold in folds)
            or not all(isinstance(qid, str) for fold in folds for qid in fold)
            or sorted(folds[0] + folds[1]) != sorted(set(plan["question_ids"]))
        ):
            raise ValueError(f"{run_dir}: folds must partition question_ids into two disjoint lists")
        overlap = plan.get("overlap_hashes")
        if not isinstance(overlap, list) or not all(isinstance(h, str) for h in overlap):
            raise ValueError(f"{run_dir}: expected overlap_hashes to be a list of session hashes")
        targets.append({
            "ratio": plan.get("ratio"), "question_ids": plan["question_ids"],
            "folds": folds, "overlap_hashes": overlap,
        })
        for qid in dict.fromkeys(plan["question_ids"]):
            cohort = plan["cohorts"][qid]
            if cohorts.setdefault(qid, cohort) != cohort:
                raise ValueError(f"{run_dir}: conflicting cohort for question {qid}")
            active_by_qid.setdefault(qid, []).append(i)

    if len({path.resolve() for path in output_paths}) != len(output_paths):
        raise ValueError("duplicate output path for --run-dir targets")
    if not args.overwrite:
        for hist_path in output_paths:
            for path in (
                hist_path, hist_path.with_name("l0_attn_attr.jsonl"),
                hist_path.with_name("l0_dist_profile.jsonl"),
            ):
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
        records = list(_records(job, job["shards"][rank], started))
        write_jsonl(path, ({"target": i, "record": row} for i, row, _ in records))
        torch.save([state for _, _, state in records], args.worker_dir / f"attr_{rank}.pt")
        return path

    job, output_paths = _prepare_job(args)
    all_qids = list(job["active_by_qid"])
    summary = f"{len(output_paths)} 个目标 | {len(all_qids)} 题"
    outputs = "\n".join(
        f"  {path} + l0_attn_attr.jsonl + l0_dist_profile.jsonl" for path in output_paths
    )
    print(f"L0 开始 | {summary} | 输出\n{outputs}", flush=True)
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    devices = resolve_devices()[:min(2, len(all_qids))]
    if len(devices) > 1:
        records = _run_parallel(output_paths[0].parent, job, all_qids, devices)
    else:
        records = _records(job, all_qids, started)
    rows = [{} for _ in output_paths]
    for i, row, state in records:
        rows[i][row["question_id"]] = row, state
    for path, target, by_qid in zip(output_paths, job["targets"], rows, strict=True):
        write_jsonl(path, (by_qid[qid][0] for qid in target["question_ids"]))
        write_jsonl(path.with_name("l0_attn_attr.jsonl"), _attr_records(target, by_qid))
        write_jsonl(path.with_name("l0_dist_profile.jsonl"), _dist_profile_records(target, by_qid))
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
