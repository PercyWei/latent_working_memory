"""分片验证：闭环贪心作答、逐跳路由探针以及写入、停机与读取诊断。"""

from collections import defaultdict
import random

import torch
import torch.distributed as dist

from latent_working_memory.runtime import capture_rng, restore_rng

from ..losses import coarse_effective_rank, inter_chunk_cosine_similarity
from ..model import _ACTION
from ..scoring import score_answer
from .continuous_gain import gain_diagnostics
from .data import context_cap, load_pools
from .samples import (
    continuation_sample, instruct_ids, interleaved_lm_sample, lm_chunks, ntp_span_indices, pack_qa,
    reconstruction_sample,
)


def _write_metrics(coarse, add):
    add("write/coarse_effective_rank", coarse_effective_rank(coarse), len(coarse))
    if len(coarse) > 1:
        add("write/inter_chunk_cos", inter_chunk_cosine_similarity(coarse))


def _route_metrics(model, memory, sample, first, ordered, add):
    # 教师展开先前真值跳，分别测量首跳与读后桥接能力，避免 M9 提前停机删去难跳。
    prefix, z, scores, _ = first
    expanded = set()
    hops = sample["evidence_hops"]
    for hop, target in enumerate(hops[: model.config.model.expansion.max_rounds]):
        remaining = set(target) - expanded
        if not remaining:
            continue
        if expanded:
            prefix, z, scores, _ = model._decision(memory, expanded, prefix, z)
        top = scores.argsort(descending=True, stable=True)[: min(4, len(scores) - len(expanded))]
        positives = remaining if ordered else set(sample["evidence"]) - expanded
        hit = len(positives.intersection(top.tolist())) / len(positives)
        add("route/recall_at_1", int(int(top[0]) in positives) / len(positives))
        add("route/recall_at_k", hit)
        if ordered or len(hops) == 1:
            add("route/hop1_recall_at_k" if hop == 0 else "route/bridge_recall_at_k", hit)
        expanded.update(remaining)


def _qa_metrics(model, row, sample, add, is_no_expand):
    stage, tok = model.config.stage, model.tokenizer
    max_new_tokens = model.config.training.dev.max_new_tokens
    explicit = stage == "stage_b_explicit"
    chunks = sample["chunks"]
    coarse = model.encode_chunks(chunks)
    _write_metrics(coarse, add)
    memory = model.prefill_memory(chunks, sample["system_ids"], coarse=coarse, explicit=explicit)
    prefix = model._question(sample["question_ids"])
    references = [row["answer"], *row.get("answer_aliases", [])]
    direct = model._generate(model._view(memory, set()), prefix, max_new_tokens, action=explicit)
    if explicit:
        action = _ACTION.fullmatch(tok.decode(direct, skip_special_tokens=False))
        coarse_text = action[2] if action else None
    else:
        coarse_text = tok.decode(direct, skip_special_tokens=True)
    coarse_f1, coarse_em = score_answer(coarse_text, references) if coarse_text is not None else (0.0, 0)
    add("read/zero_expand_coarse_acc", coarse_em)
    if model.config.training.online_gain:
        add("read/zero_expand_f1", coarse_f1)

    if stage in {"stage_b", "stage_c"}:
        # 教师探针与自主展开只共享尚未展开任何块的首轮决策。
        first = model._decision(memory, set(), prefix, None)
        _route_metrics(model, memory, sample, first, bool(row.get("hop_order")), add)
        result = model._read_from_decision(memory, first, max_new_tokens)
        prediction = tok.decode(result["token_ids"], skip_special_tokens=True)
    elif explicit:
        result = model._read_from_action(memory, prefix, direct, max_new_tokens)
        prediction = result["answer"]
    else:
        expanded = set(sample["evidence"]) if stage == "stage_a" else set()
        prediction = coarse_text
        if expanded:
            ids = model._generate(model._view(memory, expanded), prefix, max_new_tokens)
            prediction = tok.decode(ids, skip_special_tokens=True)
        result = {"ecr": model._ecr(memory, expanded)}
    if "expansions" in result:
        rounds = len(result["expansions"])
        r0 = rounds == 0 and prediction is not None
        if model.config.training.online_gain:
            expanded = {j for step in result["expansions"] for j in step}
            evidence = set(sample["evidence"])
            add("route/evidence_recall", len(evidence & expanded) / len(evidence))
            add("route/all_evidence_recall", evidence <= expanded)
            add(f"halt/r0_rate_{sample['qa_length']}", r0)
            add("halt/r0_rate", r0)
            add("halt/avg_rounds", rounds)
        else:
            if "qa_length" in sample:
                group = "no_expand" if is_no_expand else "need_expand"
                add(f"halt/{group}_r0_rate_{sample['qa_length']}", r0)
            if is_no_expand:
                add("halt/no_expand_r0_rate", r0)
            else:
                add("halt/need_expand_r0_rate", r0)
                add("halt/avg_rounds", rounds)
    add("read/ecr", result["ecr"])
    f1, em = score_answer(prediction, references) if prediction is not None else (0.0, 0)
    add("dev/em", em)
    add("dev/f1", f1)
    return memory


@torch.no_grad()
def validate(model, completed_steps, pools=None):
    cfg, tok = model.config, model.tokenizer
    owns_pools = pools is None
    if owns_pools:
        pools = load_pools(cfg, dev=True, tokenizer=tok)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    totals = defaultdict(lambda: [0.0, 0])
    trajectories = []
    state = capture_rng(model.device)
    training = model.training
    stage = cfg.stage
    if stage == "stage0":
        lm_cap = context_cap(cfg, max(0, completed_steps - 1))
    else:
        # 多长度 QA 使用固定的段号顺序，其余 QA 固定使用最终档预算。
        data = cfg.training.data
        qa_cap = data.length_curriculum[-1] if stage == "stage_a" else data.max_context_tokens
        lm_cap = min(qa_cap, 8192)

    def add(key, value, weight=1):
        totals[key][0] += float(value) * weight
        totals[key][1] += weight

    def add_qa(key, value, weight=1):
        value = float(value)
        add(key, value, weight)
        if not cfg.training.continuous_gain or key not in {
            "dev/em", "dev/f1", "read/ecr", "halt/avg_rounds", "halt/r0_rate", "halt/r0_quality",
            "halt/covered_stop_rate", "halt/premature_stop_rate", "halt/unprofitable_expand_rate",
        }:
            return
        metric = key.split("/")[1]
        for group in (qa_type, sample["qa_length"]):
            add(f"qa_group/{group}/{metric}", value, weight)

    model.eval()
    error = None
    try:
        for name, pool in pools.items():
            for i in range(rank, len(pool.offsets), world):
                row = pool[i]
                coarse, memory = None, None
                if name in ("qa", "qa_singlehop"):
                    qa_type = "singlehop" if name == "qa_singlehop" else "multihop"
                    sample = pack_qa(row, tok, cfg, qa_cap, i, cfg.seed)
                    is_no_expand = i in pool.no_expand_indices
                    memory = _qa_metrics(model, row, sample, add_qa, is_no_expand=is_no_expand)
                    if cfg.training.online_gain:
                        # 验证用模型自身的硬路由走完整轨迹，按发生决策的轮次汇总。
                        sample["self_expand"] = True
                        details = {}
                        add("dev/loss", model(sample, details, memory=memory))
                        if cfg.training.continuous_gain:
                            trajectories.append((
                                qa_type, sample["qa_length"], details["quality"], details.get("covered_stop_rate"),
                            ))
                            add_qa("halt/r0_quality", details["r0_quality"])
                            if "covered_stop_rate" in details:
                                add_qa("halt/covered_stop_rate", details["covered_stop_rate"])
                        if "gains" in details:
                            gains = details["gains"].tolist()
                            stops = details["stops"].tolist()
                            for t, (gain, stop) in enumerate(zip(gains, stops, strict=True)):
                                add(f"halt/r{t}_gain", gain)
                                add(f"halt/r{t}_positive_gain", gain > 0)
                                if stop:
                                    add_qa("halt/premature_stop_rate", gain > 0)
                                else:
                                    add_qa("halt/unprofitable_expand_rate", gain <= 0)
                        continue
                    b2 = (
                        stage in {"stage_b", "stage_b_explicit"}
                        and completed_steps / cfg.training.loop.total_steps
                        > cfg.training.objective.b1_ratio
                    )
                    if is_no_expand and ("qa_length" in sample or b2 or stage == "stage_c"):
                        sample["evidence"] = []
                        if "actions" in sample:
                            sample["actions"] = sample["actions"][-1:]
                elif name == "instruct":
                    sample = {"kind": "general_instruct", **instruct_ids(row, tok)}
                    model._activate("decoder")
                    prompt = model._ids(sample["system_ids"] + sample["question_ids"])[None]
                    generated = model.backbone.generate(
                        input_ids=prompt,
                        attention_mask=torch.ones_like(prompt),
                        do_sample=False,
                        max_new_tokens=cfg.training.dev.max_new_tokens,
                        pad_token_id=tok.eos_token_id,
                    )
                    text = tok.decode(
                        generated[0, prompt.size(1) :].tolist(), skip_special_tokens=True
                    )
                    refs = [row["answer"], *row.get("answer_aliases", [])]
                    add("read/uncompressed_instruct_acc", score_answer(text, refs)[1])
                else:
                    chunks = lm_chunks(row, tok, cfg, lm_cap)
                    coarse = model.encode_chunks(chunks)
                    _write_metrics(coarse, add)
                    if stage == "stage0":
                        sample_rng = random.Random(cfg.seed + i)
                        ae = reconstruction_sample(chunks, tok, sample_rng)
                        ntp = interleaved_lm_sample(chunks, sample_rng)
                        comp_indices, _ = ntp_span_indices(chunks, ntp["spans"])
                        start = next(j for j, chunk in enumerate(chunks) if chunk is ae["chunks"][0])
                        # 独立重构的首块在 contextualized 模式下没有文档前缀。
                        ae_coarse = (
                            None
                            if start and cfg.model.encoding.mask_type == "chunk_contextualized"
                            else coarse[start : start + len(ae["chunks"])]
                        )
                        for sample, encoded in ((ntp, coarse[list(comp_indices)]), (ae, ae_coarse)):
                            add(
                                sample["kind"],
                                model(sample, coarse=encoded),
                                model.stage0_token_count(sample),
                            )
                        continue
                    sample = continuation_sample(chunks, tok)
                    coarse = coarse[:-1]
                if stage != "stage0":
                    add("dev/loss", model(sample, coarse=coarse, memory=memory))
    except Exception as exc:
        error = exc
    finally:
        if owns_pools:
            for pool in pools.values():
                pool.close()
        model.train(training)
        restore_rng(state, model.device)

    if world > 1:
        metadata = [None] * world
        dist.all_gather_object(metadata, (tuple(totals), str(error) if error else None))
        errors = [msg for _, msg in metadata if msg is not None]
        if errors:
            raise RuntimeError(f"distributed validation failed: {errors}") from error
        keys = sorted({key for names, _ in metadata for key in names})
        if keys:
            values = torch.tensor(
                [totals[k] for k in keys], dtype=torch.float64, device=model.device
            )
            dist.all_reduce(values)
            totals = dict(zip(keys, values.tolist(), strict=True))
    elif error is not None:
        raise error

    result = {}
    grouped = defaultdict(dict)
    for name, (total, count) in totals.items():
        if name.startswith("qa_group/"):
            if rank == 0:
                _, group, metric = name.split("/")
                grouped[group][metric] = total / count
        else:
            result[name] = total / count
    if cfg.training.continuous_gain:
        capacity = sum(len(p.offsets) for k, p in pools.items() if k in ("qa", "qa_singlehop"))
        if capacity:
            diagnostics = gain_diagnostics(
                trajectories, capacity, cfg.model.expansion.max_rounds, model.device,
            )
            if rank == 0:
                diagnostics["by_group"] = dict(grouped)
                result["gain_diagnostics"] = diagnostics
    if "ntp" in result:
        ntp_share = cfg.training.objective.ntp_token_share
        result["dev/loss"] = ntp_share * result.pop("ntp") + (1 - ntp_share) * result.pop("ae")
    return result
