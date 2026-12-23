"""各阶段的分组、配额和采样策略。所有 rank 按相同顺序推进共享的采样随机流。"""

import math
import random

from benchmarks.qa_extension.bm25 import BM25Text
from benchmarks.qa_extension.ordering import (
    ContextBudgetError, select_qa_paragraphs, supporting_lengths,
)

from ..config import QA_LENGTHS, QA_SOURCES, SINGLEHOP_SOURCES
from .samples import (
    compressed_instruct_sample, continuation_sample, draw_reconstruction,
    interleaved_lm_sample, lm_chunks,
    ntp_layout, pack_qa, pack_reconstruction, qa_length_orders,
)
from .schedule import stage_b_schedule


def sampling_groups(config, pools, rng):
    """按固定插入顺序为每组建立独立的洗牌序列。"""
    groups = {}
    for name, pool in pools.items():
        if config.training.online_gain and name in ("qa", "qa_singlehop"):
            for source, indices in pool.groups.items():
                for length in QA_LENGTHS:
                    groups[f"{source}/{length}"] = indices.copy()
        elif pool.views:
            # 正则只从短上下文取样，独立洗牌，不推进主 QA 的配额和游标。
            short = [i for i in pool.groups["no_expand"] if pool.views[i][1] <= 8192]
            if short:
                groups["no_expand"] = short
            for group, indices in pool.groups.items():
                for i in indices:
                    length = pool.views[i][0]
                    groups.setdefault(f"{length}/{group}", []).append(i)
                for length in QA_LENGTHS:
                    if config.training.objective.qa_ratio and f"{length}/{group}" not in groups:
                        raise ValueError(f"empty QA stratum: {length}/{group} in {pool.path}")
        elif name == "qa":
            groups.update({k: v.copy() for k, v in pool.groups.items() if v})
        else:
            groups[name] = list(range(len(pool.offsets)))
        if (
            config.stage != "stage0" and not config.training.online_gain
            and name == "instruct" and pool.contextual
        ):
            groups["instruct_ctx"] = pool.contextual.copy()
    if config.training.continuous_gain:
        for source in QA_SOURCES:
            if f"{source}/original" not in groups:
                raise ValueError(f"empty QA training source: {source}")
    for order in groups.values():
        rng.shuffle(order)
    _validate_groups(config, pools, groups)
    return groups


def _validate_groups(config, pools, groups):
    objective = config.training.objective
    if config.stage == "stage0":
        if "lm" not in groups:
            raise ValueError("stage0 requires lm_path")
    else:
        if objective.qa_ratio and config.training.data.dispersion_ratio < 0.90:
            raise ValueError("QA training requires at least 90% multihop dispersion")
        if objective.qa_ratio and "qa" not in pools:
            raise ValueError("QA sampling requires qa_path")
        if config.training.online_gain and objective.zero_expand_ratio and "lm" not in groups:
            raise ValueError("online_gain requires lm_path for zero-expand continuation")
        if (
            objective.zero_expand_ratio
            and "lm" not in groups
            and "no_expand" not in groups
            and "instruct_ctx" not in groups
        ):
            raise ValueError("zero-expand sampling requires LM data, contextual instruct, or no_expand QA")
        if objective.instruct_ratio and "instruct" not in groups:
            raise ValueError("general instruct sampling requires instruct_path")


def sample_stage0(cursor, cap):
    cfg, tok, rng = cursor.config, cursor.tokenizer, cursor.rng
    objective = cfg.training.objective
    chunks = lm_chunks(cursor._take("lm"), tok, cfg, cap)
    segment, prompt = draw_reconstruction(chunks, rng)
    count = sum(len(c.token_ids) for c in segment) + int(tok.eos_token_id is not None)
    # 每次分配后保证 AE 占累计监督 token 的比例不超过设定值。
    if (cursor.tokens["ae"] + count) > (1 - objective.ntp_token_share) * (
        cursor.tokens.total() + count
    ):
        sample = interleaved_lm_sample(chunks, rng)
        count = ntp_layout(sample).token_count
    else:
        sample = pack_reconstruction(tok, segment, prompt)
    cursor.tokens[sample["kind"]] += count
    return sample


def sample_online_qa(cursor, materialize):
    cfg = cursor.config
    data = cfg.training.data
    counts = cursor.qa_counts()
    n = sum(counts.values()) + 1
    source = "qa"
    if cfg.training.continuous_gain:
        totals = {s: sum(counts[f"{s}/{k}"] for k in QA_LENGTHS) for s in QA_SOURCES}
        source = max(QA_SOURCES, key=lambda s: n * data.qa_source_ratios[s] - totals[s])
        n = totals[source] + 1
    length = max(QA_LENGTHS, key=lambda k: n * data.qa_length_ratios[k] - counts[f"{source}/{k}"])
    key = f"{source}/{length}"
    index = cursor._take_index(key)
    self_expand = cfg.stage == "stage_c" and cursor.rng.random() < cfg.training.objective.self_expand_prob
    if not materialize:
        return None

    pool = cursor.train_pools["qa_singlehop" if source in SINGLEHOP_SOURCES else "qa"]
    row = pool[index]
    orders = qa_length_orders(row, cursor.tokenizer, cfg, index, length)
    if length not in orders:
        # 短档容不下原题或无法补足时，从同档洗牌序列的随机位置开始查找。
        # 只使用局部随机流，避免其他 rank 重复分词或改变全局进度。
        order = cursor.order[key]
        start = random.Random(f"{cfg.seed}:{length}:{n}").randrange(len(order))
        for offset in range(len(order)):
            other = order[(start + offset) % len(order)]
            row = pool[other]
            orders = qa_length_orders(row, cursor.tokenizer, cfg, other, length)
            if length in orders:
                break
        else:
            raise ValueError(f"no question fits {length} in {pool.path}")
    row["qa_view"] = (length, None, orders[length])
    sample = pack_qa(row, cursor.tokenizer, cfg, data.max_context_tokens)
    if cfg.training.continuous_gain:
        sample["qa_type"] = "singlehop" if source in SINGLEHOP_SOURCES else "multihop"
    if cfg.stage == "stage_c":
        sample["self_expand"] = self_expand
    return sample


def _sample_qa_view(cursor, zero, materialize):
    data = cursor.config.training.data
    if zero:
        key = group = "no_expand"
    else:
        counts = cursor.qa_counts()
        totals = {
            name: counts[f"{name}/need_expand"] + counts[f"{name}/no_expand"]
            for name in QA_LENGTHS
        }
        # 先补累计长度配额，再将该档的累计停机数取到最近整数。
        n = sum(totals.values()) + 1
        length = max(QA_LENGTHS, key=lambda k: n * data.qa_length_ratios[k] - totals[k])
        quota = math.floor((totals[length] + 1) * data.qa_no_expand_ratio + 0.5)
        group = "no_expand" if counts[f"{length}/no_expand"] < quota else "need_expand"
        key = f"{length}/{group}"
    index = cursor._take_index(key)
    self_expand = (
        cursor.config.stage == "stage_c" and group == "need_expand"
        and cursor.rng.random() < cursor.config.training.objective.self_expand_prob
    )
    if not materialize:
        return None
    row = cursor.train_pools["qa"][index]
    sample = pack_qa(row, cursor.tokenizer, cursor.config, 8192 if zero else data.max_context_tokens)
    if zero:
        sample.update(kind="zero_expand_reg", evidence=[])
    elif group == "no_expand":
        sample["evidence"] = []
    elif cursor.config.stage == "stage_c":
        sample["self_expand"] = self_expand
    return sample


def sample_coverage(cursor, kind, cap, materialize):
    """离线分组和 Stage A 共用的采样路径，零展开可取续写、上下文指令或 QA。"""
    cfg, tok, rng = cursor.config, cursor.tokenizer, cursor.rng
    stage = cfg.stage
    zero = kind == "zero_expand_reg"
    if zero:
        cap = min(cap, 8192)
        has_instruct_ctx = "instruct_ctx" in cursor.order
        has_no_expand = "no_expand" in cursor.order
        has_zero_qa = has_instruct_ctx or has_no_expand
        if "lm" in cursor.order and (not has_zero_qa or rng.random() < 0.5):
            row = cursor._take("lm", materialize)
            if materialize:
                sample = continuation_sample(lm_chunks(row, tok, cfg, cap), tok)
                if stage == "stage_c":
                    sample["is_continuation"] = True
                return sample
            return None
        if has_instruct_ctx and (not has_no_expand or rng.random() < 0.5):
            row = cursor._take("instruct_ctx", materialize)
            if materialize:
                return compressed_instruct_sample(row, tok, cfg, cap)
            return None
    if cfg.training.data.qa_length_ratios is not None:
        return _sample_qa_view(cursor, zero, materialize)
    return _sample_qa(cursor, kind, cap, materialize)


def _coverage_group(cursor, kind, b2):
    """单长度 QA 分组。Stage B 后半程按自然占比限制零展开样本的上采样倍率。"""
    stage = cursor.config.stage
    objective = cursor.config.training.objective
    rng = cursor.rng
    if kind == "zero_expand_reg":
        group = "no_expand"
    elif "no_expand" not in cursor.order:
        group = "need_expand"
    elif stage in {"stage_b", "stage_b_explicit"}:
        group = "need_expand"
        if b2:
            count = len(cursor.order["no_expand"])
            natural = count / (count + len(cursor.order.get("need_expand", ())))
            effective_ratio = min(
                objective.no_expand_ratio_b2, objective.no_expand_max_upsample * natural,
            )
            if rng.random() < effective_ratio:
                group = "no_expand"
    else:
        groups = ("no_expand", "need_expand")
        group = rng.choices(groups, [len(cursor.order.get(k, ())) for k in groups])[0]
    if group not in cursor.order:
        raise ValueError(f"{stage} {kind} sampling requires a {group} QA sample")
    return group


def dat_extra_limit(n, gold_count):
    """连续收益 Stage B 四次展开后，扣除标注块的剩余预算。"""
    budget = min(n, 4 * min(3, math.ceil(0.2 * n)))
    return max(0, budget - gold_count)


def _dat_extra_count(n, gold_count, rng):
    limit = dat_extra_limit(n, gold_count)
    tiers = [(0, 0), (1, 2), (3, 5), (6, limit)]
    available = [(low, min(high, limit)) for low, high in tiers if low <= limit]
    low, high = rng.choices(available, weights=(2, 2, 1, 1)[:len(available)])[0]
    return rng.randint(low, high)


def _stage_a_extras(sample, question, tokenizer, strategy, sample_seed):
    chunks, evidence = sample["chunks"], sample["evidence"]
    other = sorted(set(range(len(chunks))) - set(evidence))
    rng = random.Random(sample_seed + 1)
    if strategy == "baseline":
        return rng.sample(other, rng.randint(0, min(len(other), 2)))

    k = _dat_extra_count(len(chunks), len(evidence), rng)
    # 来源单独掷一次硬币。Mixed 的均匀分支与 Random 逐题取到相同的块。
    if not k or strategy == "random" or random.Random(sample_seed + 2).random() < 0.5:
        return rng.sample(other, k)

    return dat_bm25_extras(chunks, other, question, tokenizer, k, rng)


def dat_bm25_extras(chunks, other, question, tokenizer, k, rng):
    """先洗牌打破同分，再在本题非标注块的前 2k 个正命中中无放回抽样。"""
    rng.shuffle(other)
    index = BM25Text(tokenizer.decode(chunks[i].token_ids) for i in other)
    hits = [other[i] for i in index.rank(question, limit=2 * k)]
    if len(hits) >= k:
        return rng.sample(hits, k)
    remaining = [i for i in other if i not in hits]
    return hits + rng.sample(remaining, k - len(hits))


def _sample_qa(cursor, kind, cap, materialize):
    cfg, tok, rng = cursor.config, cursor.tokenizer, cursor.rng
    stage = cfg.stage
    objective = cfg.training.objective
    zero = kind == "zero_expand_reg"
    b2, _ = stage_b_schedule(cfg, cursor.step)
    group = _coverage_group(cursor, kind, b2)
    # 当前轮剩余部分和一次完整重排覆盖组内每个样本，允许超窗证据递延到下一档课程。
    size = len(cursor.order[group])
    defer = stage == "stage_a" and cap < cfg.training.data.length_curriculum[-1]
    pool = cursor.train_pools["qa"]
    for _ in range(2 * size - cursor.offsets[group]):
        index = cursor._take_index(group)
        sample_seed = rng.getrandbits(63)
        # 短窗口课程需要所有卡判定同一题是否递延，其余情况只读本卡样本。
        if not materialize and not defer:
            break
        row = pool[index]
        try:
            if materialize:
                sample = pack_qa(row, tok, cfg, cap, cursor.multihop_index, sample_seed)
            elif row["supporting_indices"]:
                supporting_lengths(row, tok, cap)
            else:
                # 无支撑标注时，至少一个完整段落能否放入决定是否递延。
                select_qa_paragraphs(row, tok, cap, sample_seed + cursor.multihop_index)
            break
        except ContextBudgetError:
            if not defer:
                raise
    else:
        raise ValueError(f"no eligible {group} QA sample fits the {cap}-token curriculum")
    cursor.multihop_index += pool.multihop[index]
    if not materialize:
        return None
    sample["kind"] = kind
    if zero or (group == "no_expand" and (b2 or stage == "stage_c")):
        sample["evidence"] = []
        if "actions" in sample:
            sample["actions"] = sample["actions"][-1:]
    elif stage == "stage_c":
        # 每次抽样只决定一次整条硬轨迹的策略，不消耗分片游标的随机流。
        sample["self_expand"] = random.Random(sample_seed + 1).random() < objective.self_expand_prob
    elif stage == "stage_a":
        extra = _stage_a_extras(sample, row["question"], tok, objective.dat_strategy, sample_seed)
        sample["expanded"] = [*sample["evidence"], *extra]
    return sample
