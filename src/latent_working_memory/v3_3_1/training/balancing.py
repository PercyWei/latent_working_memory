"""按整步计算量或同一微批内的对应位置分配多卡训练样本。"""

import torch.distributed as dist
from verl.utils.seqlen_balancing import greedy_partition

from .samples import ntp_span_indices


def sample_work(model, sample) -> int:
    """估计全局批次的单样本成本。Stage 0 单独计入压缩块、原文跨度和阶段冻结范围。"""
    cfg = model.config
    if cfg.stage != "stage0":
        return (
            sum(len(c.token_ids) for c in sample.get("chunks", ()))
            + len(sample.get("system_ids", ()))
            + len(sample.get("question_ids", ()))
            + len(sample.get("answer_ids", ()))
        )
    chunks = sample["chunks"]
    enc = cfg.model.encoding
    compute = cfg.compute
    gist = enc.num_coarse_tokens if enc.pooling_type == "gist" else 0
    is_ntp = sample["kind"] == "ntp"
    comp_indices = ntp_span_indices(chunks, sample["spans"])[0] if is_ntp else range(len(chunks))
    enc_chunks = [chunks[i] for i in comp_indices]
    if enc.mask_type == "chunk_contextualized" and enc_chunks:
        enc_tokens = sum(len(c.token_ids) for c in chunks[: comp_indices[-1] + 1]) + len(enc_chunks) * gist
    else:
        enc_tokens = len(enc_chunks) * (max((len(c.token_ids) for c in enc_chunks), default=0) + gist)
    wrap_mem = 2 * int(cfg.model.wrapping.wrap_memory)
    dec_tokens = len(enc_chunks) * cfg.model.coarse_unit_tokens
    if is_ntp:
        dec_tokens += len(sample["spans"]) * wrap_mem + model.stage0_token_count(sample)
    else:
        dec_tokens += (
            wrap_mem * bool(enc_chunks) + len(sample.get("system_ids", ()))
            + len(sample["question_ids"]) + len(sample["answer_ids"])
        )
    enc_mult = (3 if compute.checkpoint_encoder else 2) if (model.stage0_phase == 2 or gist) else 1
    dec_mult = 3 if compute.checkpoint_decoder else 2
    return enc_mult * enc_tokens + dec_mult * dec_tokens


def _continuous_work(model, sample, self_probability) -> int:
    """估计连续收益版每道题的编码、预填和多轮读取工作量。"""
    cfg, compute = model.config.model, model.config.compute
    stage_c = model.config.stage == "stage_c"
    lengths = [len(c.token_ids) for c in sample.get("chunks", ())]
    n = len(lengths)
    width = compute.encode_batch_size
    encoder = sum(
        min(width, n - i) * max(lengths[i:i + width]) for i in range(0, n, width)
    )
    if stage_c:
        # Dense Hard 对所有块反传，开启检查点时还需重算编码器。
        encoder *= 3 if compute.checkpoint_encoder else 2
    coarse = n * cfg.coarse_unit_tokens
    suffix = len(sample["question_ids"]) + len(sample["answer_ids"])
    decoder = len(sample.get("system_ids", ())) + coarse + suffix
    if sample["kind"] == "qa_collab":
        expansion = cfg.expansion
        limit = expansion.max_total_expanded
        blocks = min(n, limit) if limit is not None else n
        rounds = min(expansion.max_rounds - 1, blocks)
        gold = sample["evidence"][:rounds]
        # 教师每轮只展开一个证据块。自主轨迹用轮次和每轮选块上限近似。
        if stage_c:
            # C 的整条轨迹已由采样器决定，教师预填按批内最长证据块计。
            p = float(sample["self_expand"])
            teacher_tokens = len(gold) * max((lengths[j] for j in gold), default=0)
        else:
            p = sample.get("self_probability", self_probability)
            teacher_tokens = sum(lengths[j] for j in gold)
        reads = (1 - p) * len(gold) + p * rounds
        selected = min(blocks, rounds * model._round_expand_cap(n))
        fine = (1 - p) * teacher_tokens + p * selected * max(lengths)
        # 每轮还要读取可见 KV，短后缀按至少一次单块前向估算调度开销。
        decoder += fine + reads * (max(suffix, cfg.encoding.max_chunk_tokens) + coarse / 16)
    return encoder + round((3 if compute.checkpoint_decoder else 2) * decoder)


def _balanced_shard(shards, rank, model, self_probability):
    """只在微批的同一槽位交换各卡样本，优先分配卡间差距最大的槽位。"""
    rows = list(zip(*shards, strict=True))
    costs = [[_continuous_work(model, sample, self_probability) for sample in row] for row in rows]
    ranks = range(len(shards))
    loads = [0] * len(shards)
    local = list(shards[rank])
    for i in sorted(range(len(rows)), key=lambda i: max(costs[i]) - min(costs[i]), reverse=True):
        targets = sorted(ranks, key=loads.__getitem__)
        # 等成本样本沿用目标卡顺序，避免在同质微批内做无效交换。
        sources = sorted(targets, key=costs[i].__getitem__, reverse=True)
        for target, source in zip(targets, sources, strict=True):
            loads[target] += costs[i][source]
            if target == rank:
                local[i] = rows[i][source]
    original_peak = max(map(sum, zip(*costs, strict=True)))
    return local if max(loads) < original_peak else shards[rank]


def local_samples(model, batches, rank, world_size, self_probability=None):
    """按原始顺序返回本卡样本。连续收益版只在同一微批的对应位置换卡。"""
    if world_size == 1:
        return [s for batch in batches for s in batch]
    balance_slots = model.config.training.continuous_gain and all(
        len(batch) % world_size == 0 for batch in batches
    )
    if any(s is None for batch in batches for s in batch):
        local = [s for batch in batches for s in batch[rank::world_size]]
        if not balance_slots:
            return local
        # 游标只在所属 rank 打包样本，连续收益版每个优化步汇集一次。
        shards = [None] * world_size
        dist.all_gather_object(shards, local)
    elif balance_slots:
        shards = [[s for batch in batches for s in batch[r::world_size]] for r in range(world_size)]
    else:
        samples = [s for batch in batches for s in batch]
        costs = [sample_work(model, s) for s in samples]
        # verl 按输入次序贪心分配。稳定降序保留同成本顺序，分配后还原本卡的样本顺序。
        order = sorted(range(len(samples)), key=costs.__getitem__, reverse=True)
        partitions = greedy_partition([costs[i] for i in order], world_size, equal_size=False)
        return [samples[i] for i in sorted(order[j] for j in partitions[rank])]
    return _balanced_shard(shards, rank, model, self_probability)
