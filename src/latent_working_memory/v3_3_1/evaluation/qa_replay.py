"""按原始题号重建 QA 输入和预填记忆，复用已保存的轨迹。"""

import argparse
from itertools import islice
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.io import write_json, write_jsonl
from benchmarks.qa_extension import read_qa_rows

from ..config import ComputeConfig, EncodingConfig, ExpansionConfig, WrappingConfig, config_from_dict
from ._common import load_eval_model
from .qa import musique_batches, with_fine_prefill, with_router_rel_threshold
from .qa_documents import DOCUMENT_FILES, document_batches


def checkpoint_config(summary):
    checkpoint = summary["checkpoint"]
    state = torch.load(checkpoint["path"], map_location="cpu", weights_only=False, mmap=True)
    config = config_from_dict(state["config"])
    inputs = summary.get("inputs", {})
    config = with_fine_prefill(
        config, loop=inputs.get("fine_prefill_loop"), answer=inputs.get("fine_prefill_answer"),
    )
    threshold = inputs.get("router_rel_threshold")
    if threshold is not None:
        config = with_router_rel_threshold(config, threshold)
    saved = summary["config"]
    expansion = saved.get("expansion")
    if expansion is not None:
        if config.stage == "stage_b_explicit":
            expansion = {"router_aggregation": None, **expansion}
        expansion = ExpansionConfig(**expansion)
    loop = saved.get("fine_prefill_loop", None if config.stage in ("stage0", "stage_a") else "independent")
    answer = saved.get("fine_prefill_answer", None if config.stage == "stage0" else "independent")
    if (state["step"] != checkpoint["step"] or config.stage != checkpoint["stage"]
            or config.seed != saved["seed"] or config.model_name_or_path != saved["model_name_or_path"]
            or config.model.encoding != EncodingConfig(**saved["encoding"])
            or config.model.wrapping != WrappingConfig(**saved["wrapping"])
            or config.model.fine_prefill_loop != loop or config.model.fine_prefill_answer != answer
            or config.model.expansion != expansion):
        raise ValueError(f"checkpoint and evaluation config differ: {checkpoint['path']}")
    return config


def musique_replay_batches(args, path, config, tokenizer, indices=None, rank=0, world=1):
    # 扩长版排段使用 seed + 原始行号，不能在筛题或分卡后重新编号。
    items = enumerate(islice(read_qa_rows(path), args.max_samples))
    if indices is not None:
        items = ((i, row) for i, row in items if i in indices)
    return musique_batches(islice(items, rank, None, world), args, tokenizer, config)


def check_sample(detail, row, sample):
    references = row["references"] if "references" in row else [row["answer"], *row.get("answer_aliases", [])]
    fields = ("id", "source", "question")
    if "document_id" in detail:
        fields += ("document_id", "group")
    if (any(detail[k] != row[k] for k in fields)
            or detail["references"] != list(references) or detail["num_chunks"] != len(sample["chunks"])
            or detail["evidence_sets"] != sample["evidence_sets"]
            or detail["evidence_chunks"] != sorted(sample["evidence"])):
        raise ValueError(f"input changed for {detail['id']}")


def replay_batches(summary, details, indices, batch_size, device):
    """在原始全量题号空间分卡，仅编码指定样本，文档问答共享预填结果。"""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    inputs = summary["inputs"]
    args = argparse.Namespace(benchmark=summary["benchmark"], **inputs)
    args.batch_size = batch_size
    checkpoint = summary["checkpoint"]
    dat = summary["task"] == "qa_dat"
    compute = ComputeConfig(**summary["compute"]) if dat else None
    model, tokenizer, config, step = load_eval_model(checkpoint["path"], device, (checkpoint["stage"],), compute)
    if step != checkpoint["step"]:
        raise ValueError("QA checkpoint step changed")
    # DAT 沿用 Stage B 的轨迹和评估输入，Stage A 只执行作答。
    config = with_fine_prefill(
        config, loop=None if dat else inputs.get("fine_prefill_loop"), answer=inputs.get("fine_prefill_answer"),
    )
    if model._has_latent_controller and "router_rel_threshold" in inputs:
        config = with_router_rel_threshold(config, args.router_rel_threshold)
    model.config = config
    prefill = summary["task"] in ("qa_block_prefill", "qa_sink_prefill")
    strict_runtime = prefill or dat or summary["task"] in ("qa_auto_p1", "qa_router_cap")
    if prefill and (not config.training.continuous_gain or step != config.training.loop.total_steps):
        raise ValueError("expected the final continuous-gain Stage B checkpoint")
    if strict_runtime:
        if (config.compute.dtype != summary["config"]["dtype"]
                or model.decoder.config._attn_implementation != summary["config"]["attention_implementation"]):
            raise ValueError("replay precision or attention backend differs from the QA run")
    # 正式 gold_expand 先按完整题集分卡、分批，再在批内排除无标注题。P4 和 P4S 还需复用原始粗向量。
    subset = None if prefill or dat else indices
    path = Path(args.data)
    if args.benchmark in DOCUMENT_FILES:
        work = document_batches(args, path, model, tokenizer, rank, world, subset, keep_coarse=prefill)
    else:
        work = (
            (batch, None)
            for batch in musique_replay_batches(args, path, config, tokenizer, subset, rank, world)
        )
    for batch, memories in work:
        if prefill or dat:
            keep = [k for k, (i, _, _) in enumerate(batch) if i in indices]
            if not keep:
                continue
            batch = [batch[k] for k in keep]
            if memories is not None:
                memories = [memories[k] for k in keep]
        for i, row, sample in batch:
            check_sample(details[i], row, sample)
        if memories is None:
            samples = [sample for _, _, sample in batch]
            coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
            memories = model.prefill_memory_batch(samples, coarse, keep_coarse=prefill)
            del coarse
        yield model, tokenizer, batch, memories
        del memories


def extend_stopped_batch(model, batch, memories, details):
    """保留原 M9 停机点及之前的轨迹，补算放宽阈值后可达的选择，不作答。"""
    limit = model.config.model.expansion.max_rounds - 1
    rows = []
    for i, _, _ in batch:
        detail = details[i]
        rows.append({
            "index": i, "expansions": list(detail["adaptive_expand_expansions"]),
            "halt_probs": detail["adaptive_expand_halt_probs"].copy(),
            "stop_reason": "m9", "extra_ecr": [],
        })
    prefixes, expanded = model._replay_prefixes(
        memories, [sample for _, _, sample in batch], [row["expansions"] for row in rows],
    )
    active = list(range(len(rows)))
    while active:
        z, scores, probs, _ = model._decision_batch(
            [memories[i] for i in active], [expanded[i] for i in active], [prefixes[i] for i in active],
        )
        continuing = []
        for k, i in enumerate(active):
            row, memory = rows[i], memories[i]
            if row["extra_ecr"]:
                row["halt_probs"].append(probs[k].item())
            elif not math.isclose(model._ecr(memory, expanded[i]), details[row["index"]]["adaptive_expand_ecr"]):
                raise ValueError(f"original ECR differs for question {row['index']}")
            added = model._select(memory, expanded[i], scores[k])
            if not added:
                row["stop_reason"] = "no_selection"
                continue
            # 硬预算终止优先记 no_selection。有可选块时，p=1 对所有阈值都停机。
            if row["halt_probs"][-1] == 1:
                continue
            expanded[i].update(added)
            row["expansions"].append(added)
            row["extra_ecr"].append(model._ecr(memory, expanded[i]))
            if len(expanded[i]) == len(memory.token_ids):
                row["stop_reason"] = "all_expanded"
            elif len(row["expansions"]) == limit:
                row["stop_reason"] = "round_limit"
            else:
                prefixes[i] = model._latent_prefix(prefixes[i], z[k:k + 1])
                continuing.append(i)
        active = continuing
    return rows


def paired_question(base, index):
    data = {k: base[k] for k in ("id", "source", "question", "references", "document_id", "group",
                                 "num_chunks", "evidence_chunks", "evidence_sets") if k in base}
    data.update(index=index, source_index=base["index"])
    return data


def _completed(directory):
    records = {}
    for path in (directory / "batches").glob("[0-9]*.jsonl"):
        for update in read_qa_rows(path):
            i = update.pop("index")
            if i in records:
                raise ValueError(f"duplicate replay index {i}")
            records[i] = update
    return records


def copy_answer(target, dst, row, src):
    for metric in ("prediction", "f1", "em", "answer_type", "confidence", "margin"):
        key = f"{src}_{metric}"
        if key in row:
            target[f"{dst}_{metric}"] = row[key]


def collect_replay(directory, plan, required, resume, replay, summary):
    """按原题号断点续跑。所有条件完成的整批记录才可参与汇总。"""
    plan_path = directory / "plan.json"
    if resume:
        previous = json.loads(plan_path.read_text())
        if any(previous[k] != v for k, v in plan.items() if k != "batch_size"):
            raise ValueError("source or plan changed since replay")
    (directory / "batches").mkdir(exist_ok=True)
    saved = _completed(directory)
    if not saved.keys() <= required:
        raise ValueError("unexpected replay indices")
    plan["pending"] = sorted(required - saved.keys())
    write_json(plan_path, plan)
    print(f"[qa-replay] {plan['selection']} pending={len(plan['pending'])}", flush=True)
    if plan["pending"]:
        checkpoint_config(summary)
        replay()
        saved = _completed(directory)
    if saved.keys() != required:
        raise ValueError("incomplete replay")
    return saved


def publish_replay(directory, details, result):
    write_jsonl(directory / "details.jsonl", details)
    write_json(directory / "summary.json", result)
    for pattern in ("[0-9]*.jsonl", "[0-9]*.jsonl.tmp"):
        for path in (directory / "batches").glob(pattern):
            path.unlink()
    (directory / "batches").rmdir()
