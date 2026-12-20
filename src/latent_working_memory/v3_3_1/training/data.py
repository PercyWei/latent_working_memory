"""按 JSONL 字节偏移读取样本，在运行时分块并调度各阶段的监督任务。"""

from array import array
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from hashlib import blake2b
import json
import math
from pathlib import Path
import random

from ..config import MULTIHOP_SOURCES, QA_LENGTHS, QA_SOURCES, SINGLEHOP_SOURCES
from .samples import (
    ContextBudgetError, _select_qa_paragraphs, _supporting_lengths, compressed_instruct_sample,
    continuation_sample, draw_reconstruction, instruct_ids, interleaved_lm_sample, lm_chunks,
    ntp_layout, pack_qa, pack_reconstruction, qa_length_orders,
)


def qa_group(score, min_prob, max_gain):
    if math.exp(score["zero_expand_ll"]) >= min_prob and score["expand_gain"] <= max_gain:
        return "no_expand"
    return "need_expand"


def _select_stratified(records, limit):
    by_group = {}
    for index, (_, _, source, group, _, view) in enumerate(records):
        by_group.setdefault((source, group, view[0] if view else None), []).append(index)
    groups = sorted(by_group)
    # 多长度验证保留各层自然占比，不为每个稀有层强制分配一个名额。
    minimum = int(records[0][-1] is None)
    if limit < minimum * len(groups):
        largest = sorted(groups, key=lambda key: (-len(by_group[key]), key))
        quotas = dict.fromkeys(largest[:limit], 1)
    else:
        extra = limit - minimum * len(groups)
        capacity = len(records) - minimum * len(groups)
        shares = {
            key: divmod(extra * (len(by_group[key]) - minimum), capacity) for key in groups
        }
        quotas = {key: minimum + shares[key][0] for key in groups}
        order = sorted(groups, key=lambda key: (-shares[key][1], key))
        for key in order[:limit - sum(quotas.values())]:
            quotas[key] += 1

    selected = []
    for key, quota in quotas.items():
        group = by_group[key]
        selected.extend(group[int((i + 0.5) * len(group) / quota)] for i in range(quota))
    return sorted(selected)


def _source_quotas(limit, ratios):
    """按来源分摊训练样本上限，每个来源至少保留一题。"""
    target = {s: limit * ratios[s] for s in QA_SOURCES}
    counts = {s: max(1, math.floor(n)) for s, n in target.items()}
    while sum(counts.values()) < limit:
        counts[max(QA_SOURCES, key=lambda s: target[s] - counts[s])] += 1
    while sum(counts.values()) > limit:
        counts[max((s for s in QA_SOURCES if counts[s] > 1), key=lambda s: counts[s] - target[s])] -= 1
    return counts


class _Pool:
    """常驻行偏移、分组与段号索引，恢复时校验已选行与展开评分。"""

    def __init__(
        self, path, name, limit, dev, *,
        gain_path=None, no_expand_min_prob=None, no_expand_max_gain=None, multi_length=False, online_config=None, tokenizer=None,
    ):
        self.path = Path(path).expanduser().resolve()
        self.offsets = []
        self.ids = set()
        self.groups = {} if online_config else {"no_expand": [], "need_expand": []}
        self.contextual = []
        self.views = []
        if multi_length and not gain_path:
            raise ValueError(f"multi-length QA requires a gain sidecar for {self.path}")
        digest = blake2b(digest_size=16)
        stratify = dev and limit is not None
        mixed = online_config is not None and online_config.training.continuous_gain
        sources = SINGLEHOP_SOURCES if name == "qa_singlehop" else MULTIHOP_SOURCES
        if mixed and not dev and limit is not None:
            # 限量训练也按来源保留样本，不能直接截取按来源拼接的文件头。
            quotas = _source_quotas(limit, online_config.training.data.qa_source_ratios)
        records = []
        use_gain = name == "qa" and gain_path is not None
        gain_digest = blake2b(digest_size=16) if use_gain else None
        with (
            self.path.open("rb") as stream,
            (Path(gain_path).expanduser().open("rb") if use_gain else nullcontext()) as gain_stream,
        ):
            for raw_index, line in enumerate(iter(stream.readline, b"")):
                capped = not mixed and not stratify and limit is not None and raw_index >= limit
                if capped and gain_stream is None:
                    break
                row = json.loads(line)
                if mixed:
                    source = row["source"]
                    if source not in sources:
                        raise ValueError(f"{self.path}: unexpected QA source {source!r}")
                    if not dev and limit is not None:
                        if not any(quotas[s] for s in sources):
                            break
                        if not quotas[source]:
                            continue
                        quotas[source] -= 1
                if online_config and dev:
                    # 验证集按来源和长度分层。训练仅索引原始行，在负责该样本的 rank 上构造输入。
                    views = [
                        ("qa", (length, None, array("I", order)))
                        for length, order in qa_length_orders(
                            row, tokenizer, online_config, raw_index
                        ).items()
                    ]
                else:
                    views = [("qa" if online_config else "need_expand", None)]
                if gain_stream is not None:
                    gain_line = gain_stream.readline()
                    if not gain_line:
                        raise ValueError(
                            f"QA gain sidecar {gain_path} has different line count from {self.path}"
                        )
                    gain_row = json.loads(gain_line)
                    if gain_row["index"] != raw_index or str(gain_row["id"]) != str(row["id"]):
                        raise ValueError(
                            f"QA gain sidecar {gain_path} index or id mismatch at row {raw_index}"
                        )
                    if multi_length:
                        if "lengths" not in gain_row:
                            raise ValueError(f"{gain_path} requires scoring with --multi-length")
                        scores = gain_row["lengths"]
                        if (
                            gain_row["source"] != row["source"] or scores.keys() - set(QA_LENGTHS)
                            or not {"original", "16k-32k"} <= scores.keys()
                        ):
                            raise ValueError(f"invalid multi-length gains at {gain_path}:{raw_index}")
                        views = [
                            (qa_group(score, no_expand_min_prob, no_expand_max_gain),
                             (length, score["tokens"], array("I", score["order"])))
                            for length, score in scores.items()
                        ]
                    else:
                        views = [(qa_group(gain_row, no_expand_min_prob, no_expand_max_gain), None)]
                    gain_digest.update(gain_line)
                if capped:
                    continue
                offset = stream.tell() - len(line)
                if row["split"] not in ({"train", "dev"} if dev else {"train"}):
                    raise ValueError(f"ineligible split in {self.path}: {row['split']!r}")
                source = row.get("source", "")
                if stratify and not isinstance(source, str):
                    raise ValueError(f"invalid source in {self.path}: {source!r}")
                if not dev and source == "musique-dev-ext":
                    raise ValueError("MuSiQue-dev-ext belongs exclusively to validation")
                if "id" in row:
                    identifier = str(row["id"])
                    if name == "lm" and identifier.startswith(f"{source}:"):
                        # 一个原始文档的不同 part 必须属于同一划分。
                        identifier = identifier.rsplit(":", 1)[0]
                    self.ids.add((source.removesuffix("-dev-ext"), identifier))
                elif name == "instruct":
                    self.ids.add(("instruct", (row.get("context", ""), row["question"], row["answer"])))
                contextual = name == "instruct" and bool((row.get("context") or "").strip())
                for group, view in views:
                    if mixed:
                        group = source
                    if stratify:
                        records.append((offset, line, source, group, contextual, view))
                    else:
                        self._add(offset, group, contextual, view)
                if not stratify:
                    digest.update(line)
            if gain_stream is not None and gain_stream.readline():
                raise ValueError(f"QA gain sidecar {gain_path} has different line count from {self.path}")
        if stratify:
            selected = (
                _select_stratified(records, limit) if len(records) > limit else range(len(records))
            )
            for original in selected:
                offset, line, _, group, contextual, view = records[original]
                self._add(offset, group, contextual, view)
                digest.update(line)
        self.no_expand_indices: set[int] = set(self.groups.get("no_expand", ()))
        if gain_digest is not None:
            digest.update(gain_digest.digest())
            digest.update(repr((no_expand_min_prob, no_expand_max_gain)).encode())
        self.identity = digest.hexdigest()
        if not self.offsets:
            raise ValueError(f"empty sample pool: {self.path}")
        self._stream = None

    def _add(self, offset, group, contextual, view):
        index = len(self.offsets)
        if contextual:
            self.contextual.append(index)
        if view is not None:
            self.views.append(view)
        self.groups.setdefault(group, []).append(index)
        self.offsets.append(offset)

    def __getitem__(self, index):
        if self._stream is None:
            self._stream = self.path.open("rb")
        self._stream.seek(self.offsets[index])
        row = json.loads(self._stream.readline())
        if self.views:
            row["qa_view"] = self.views[index]
        return row

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None


def load_pools(config, dev=False, tokenizer=None):
    data = config.training.data
    limit = data.max_dev_samples if dev else data.max_train_samples
    prefix = "dev_" if dev else ""
    pools = {}
    names = ["lm", "qa", "instruct"]
    if config.training.continuous_gain:
        names.append("qa_singlehop")
    for name in names:
        path = getattr(data, f"{prefix}{name}_path")
        if not path:
            continue
        if name in ("qa", "qa_singlehop") and config.training.online_gain:
            qa_limit = limit
            if dev and config.training.continuous_gain and limit is not None:
                single = round(limit * sum(data.qa_source_ratios[k] for k in SINGLEHOP_SOURCES))
                qa_limit = single if name == "qa_singlehop" else limit - single
                if not qa_limit:
                    continue
            pools[name] = _Pool(path, name, qa_limit, dev, online_config=config, tokenizer=tokenizer)
        elif name == "qa" and config.stage in {"stage_b", "stage_b_explicit", "stage_c"}:
            objective = config.training.objective
            pools[name] = _Pool(
                path, name, limit, dev, gain_path=getattr(data, f"{prefix}qa_gain_path"),
                no_expand_min_prob=objective.no_expand_min_prob,
                no_expand_max_gain=objective.no_expand_max_gain,
                multi_length=data.qa_length_ratios is not None,
            )
        else:
            pools[name] = _Pool(path, name, limit, dev)
    return pools


def context_cap(config, step):
    training = config.training
    total_steps = training.loop.total_steps
    if config.stage == "stage0":
        objective = training.objective
        return (
            objective.phase1_max_tokens
            if step < objective.warmup_steps(total_steps)
            else objective.phase2_max_tokens
        )
    if config.stage == "stage_a":
        levels = training.data.length_curriculum
        return levels[min(len(levels) - 1, step * len(levels) // total_steps)]
    return training.data.max_context_tokens


class MixedSampleCursor:
    def __init__(self, config, tokenizer):
        self.config, self.tokenizer = config, tokenizer
        self.rng = random.Random(config.seed)
        self.train_pools = load_pools(config, tokenizer=tokenizer)
        self.dev_pools = load_pools(config, dev=True, tokenizer=tokenizer)
        for train in self.train_pools.values():
            for dev in self.dev_pools.values():
                if train.path == dev.path or train.ids & dev.ids:
                    raise ValueError("training and dev pools must be disjoint")
        self.identity = {k: p.identity for k, p in self.train_pools.items()}
        self.identity.update({f"dev_{k}": p.identity for k, p in self.dev_pools.items()})
        self.order = {}
        for name, pool in self.train_pools.items():
            if config.training.online_gain and name in ("qa", "qa_singlehop"):
                for source, indices in pool.groups.items():
                    for length in QA_LENGTHS:
                        self.order[f"{source}/{length}"] = indices.copy()
            elif pool.views:
                # 正则只从短上下文取样，独立洗牌，不推进主 QA 的配额和游标。
                short = [i for i in pool.groups["no_expand"] if pool.views[i][1] <= 8192]
                if short:
                    self.order["no_expand"] = short
                for group, indices in pool.groups.items():
                    for i in indices:
                        length = pool.views[i][0]
                        self.order.setdefault(f"{length}/{group}", []).append(i)
                    for length in QA_LENGTHS:
                        if config.training.objective.qa_ratio and f"{length}/{group}" not in self.order:
                            raise ValueError(f"empty QA stratum: {length}/{group} in {pool.path}")
            elif name == "qa":
                self.order.update({k: v.copy() for k, v in pool.groups.items() if v})
            else:
                self.order[name] = list(range(len(pool.offsets)))
            if (
                config.stage != "stage0" and not config.training.online_gain
                and name == "instruct" and pool.contextual
            ):
                self.order["instruct_ctx"] = pool.contextual.copy()
        if config.training.continuous_gain:
            for source in QA_SOURCES:
                if f"{source}/original" not in self.order:
                    raise ValueError(f"empty QA training source: {source}")
        for order in self.order.values():
            self.rng.shuffle(order)
        objective = config.training.objective
        if config.stage == "stage0":
            if "lm" not in self.order:
                raise ValueError("stage0 requires lm_path")
        else:
            if objective.qa_ratio and config.training.data.dispersion_ratio < 0.90:
                raise ValueError("QA training requires at least 90% multihop dispersion")
            if objective.qa_ratio and "qa" not in self.train_pools:
                raise ValueError("QA sampling requires qa_path")
            if config.training.online_gain and objective.zero_expand_ratio and "lm" not in self.order:
                raise ValueError("online_gain requires lm_path for zero-expand continuation")
            if (
                objective.zero_expand_ratio
                and "lm" not in self.order
                and "no_expand" not in self.order
                and "instruct_ctx" not in self.order
            ):
                raise ValueError("zero-expand sampling requires LM data, contextual instruct, or no_expand QA")
            if objective.instruct_ratio and "instruct" not in self.order:
                raise ValueError("general instruct sampling requires instruct_path")
        self.step = self.multihop_index = 0
        self.epoch = dict.fromkeys(self.order, 0)
        self.offsets = dict.fromkeys(self.order, 0)
        self.task_counts = Counter()
        self.tokens = Counter()

    def close(self):
        for pool in (*self.train_pools.values(), *self.dev_pools.values()):
            pool.close()

    def state_dict(self):
        return {
            "identity": self.identity.copy(),
            "step": self.step,
            "epoch": self.epoch.copy(),
            "offsets": self.offsets.copy(),
            "order": deepcopy(self.order),
            "rng": self.rng.getstate(),
            "multihop_index": self.multihop_index,
            "task_counts": dict(self.task_counts),
            "tokens": dict(self.tokens),
        }

    def load_state_dict(self, state):
        if state["identity"] != self.identity:
            raise ValueError("cursor checkpoint belongs to different training data")
        if state["order"].keys() != self.order.keys():
            raise ValueError("cursor checkpoint uses different sampling groups")
        self.step, self.multihop_index = state["step"], state["multihop_index"]
        self.offsets, self.epoch = state["offsets"].copy(), state["epoch"].copy()
        self.order = deepcopy(state["order"])
        self.rng.setstate(state["rng"])
        self.task_counts = Counter(state["task_counts"])
        self.tokens = Counter(state["tokens"])

    def _take_index(self, name):
        order = self.order[name]
        if self.offsets[name] == len(order):
            self.rng.shuffle(order)
            self.epoch[name] += 1
            self.offsets[name] = 0
        index = order[self.offsets[name]]
        self.offsets[name] += 1
        return index

    def _take(self, name):
        pool = self.train_pools[
            "qa" if name in {"no_expand", "need_expand"} else ("instruct" if name == "instruct_ctx" else name)
        ]
        return pool[self._take_index(name)]

    def qa_counts(self):
        """已取主 QA 的全局样本数。直接从可恢复的分组游标读取，不计正则。"""
        return {
            key: self.epoch[key] * len(order) + self.offsets[key]
            for key, order in self.order.items() if "/" in key
        }

    def _sample_online_qa(self, materialize):
        cfg = self.config
        data = cfg.training.data
        counts = self.qa_counts()
        n = sum(counts.values()) + 1
        source = "qa"
        if cfg.training.continuous_gain:
            totals = {s: sum(counts[f"{s}/{k}"] for k in QA_LENGTHS) for s in QA_SOURCES}
            source = max(QA_SOURCES, key=lambda s: n * data.qa_source_ratios[s] - totals[s])
            n = totals[source] + 1
        length = max(QA_LENGTHS, key=lambda k: n * data.qa_length_ratios[k] - counts[f"{source}/{k}"])
        key = f"{source}/{length}"
        index = self._take_index(key)
        self_expand = cfg.stage == "stage_c" and self.rng.random() < cfg.training.objective.self_expand_prob
        if not materialize:
            return None

        pool = self.train_pools["qa_singlehop" if source in SINGLEHOP_SOURCES else "qa"]
        row = pool[index]
        orders = qa_length_orders(row, self.tokenizer, cfg, index, length)
        if length not in orders:
            # 短档容不下原题或无法补足时，从同档洗牌序列的随机位置开始查找。
            # 只使用局部随机流，避免其他 rank 重复分词或改变全局进度。
            order = self.order[key]
            start = random.Random(f"{cfg.seed}:{length}:{n}").randrange(len(order))
            for offset in range(len(order)):
                other = order[(start + offset) % len(order)]
                row = pool[other]
                orders = qa_length_orders(row, self.tokenizer, cfg, other, length)
                if length in orders:
                    break
            else:
                raise ValueError(f"no question fits {length} in {pool.path}")
        row["qa_view"] = (length, None, orders[length])
        sample = pack_qa(row, self.tokenizer, cfg, data.max_context_tokens)
        if cfg.training.continuous_gain:
            sample["qa_type"] = "singlehop" if source in SINGLEHOP_SOURCES else "multihop"
        if cfg.stage == "stage_c":
            sample["self_expand"] = self_expand
        return sample

    def _sample_qa_view(self, zero, materialize):
        data = self.config.training.data
        if zero:
            key = group = "no_expand"
        else:
            counts = self.qa_counts()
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
        index = self._take_index(key)
        self_expand = (
            self.config.stage == "stage_c" and group == "need_expand"
            and self.rng.random() < self.config.training.objective.self_expand_prob
        )
        if not materialize:
            return None
        row = self.train_pools["qa"][index]
        sample = pack_qa(row, self.tokenizer, self.config, 8192 if zero else data.max_context_tokens)
        if zero:
            sample.update(kind="zero_expand_reg", evidence=[])
        elif group == "no_expand":
            sample["evidence"] = []
        elif self.config.stage == "stage_c":
            sample["self_expand"] = self_expand
        return sample

    def _kind(self):
        objective = self.config.training.objective
        ratios = {
            "qa_collab": objective.qa_ratio,
            "zero_expand_reg": objective.zero_expand_ratio,
            "general_instruct": objective.instruct_ratio,
        }
        n = 1 + self.task_counts.total()
        kind = max(
            (k for k in ratios if ratios[k]), key=lambda k: n * ratios[k] - self.task_counts[k]
        )
        self.task_counts[kind] += 1
        return kind

    def _sample(self, kind, cap, materialize=True):
        cfg, tok, rng = self.config, self.tokenizer, self.rng
        stage = cfg.stage
        objective = cfg.training.objective
        if stage == "stage0":
            chunks = lm_chunks(self._take("lm"), tok, cfg, cap)
            segment, prompt = draw_reconstruction(chunks, rng)
            count = sum(len(c.token_ids) for c in segment) + int(tok.eos_token_id is not None)
            # 每次分配后保证 AE 占累计监督 token 的比例不超过设定值。
            if (self.tokens["ae"] + count) > (1 - objective.ntp_token_share) * (
                self.tokens.total() + count
            ):
                sample = interleaved_lm_sample(chunks, rng)
                count = ntp_layout(sample).token_count
            else:
                sample = pack_reconstruction(tok, segment, prompt)
            self.tokens[sample["kind"]] += count
            return sample
        if kind == "general_instruct":
            row = self._take("instruct")
            return {"kind": kind, **instruct_ids(row, tok)} if materialize else None
        zero = kind == "zero_expand_reg"
        if cfg.training.online_gain:
            if not zero:
                return self._sample_online_qa(materialize)
            index = self._take_index("lm")
            if not materialize:
                return None
            row = self.train_pools["lm"][index]
            return continuation_sample(lm_chunks(row, tok, cfg, min(cap, 8192)), tok)
        if zero:
            cap = min(cap, 8192)
            has_instruct_ctx = "instruct_ctx" in self.order
            has_no_expand = "no_expand" in self.order
            has_zero_qa = has_instruct_ctx or has_no_expand
            if "lm" in self.order and (not has_zero_qa or rng.random() < 0.5):
                row = self._take("lm")
                if materialize:
                    sample = continuation_sample(lm_chunks(row, tok, cfg, cap), tok)
                    if stage == "stage_c":
                        sample["is_continuation"] = True
                    return sample
                return None
            if has_instruct_ctx and (not has_no_expand or rng.random() < 0.5):
                row = self._take("instruct_ctx")
                if materialize:
                    return compressed_instruct_sample(row, tok, cfg, cap)
                return None
        if cfg.training.data.qa_length_ratios is not None:
            return self._sample_qa_view(zero, materialize)
        b_stage = stage in {"stage_b", "stage_b_explicit"}
        b2 = b_stage and (self.step + 1) / cfg.training.loop.total_steps > objective.b1_ratio
        if zero:
            group = "no_expand"
        elif "no_expand" not in self.order:
            group = "need_expand"
        elif b_stage:
            group = "need_expand"
            if b2:
                count = len(self.order["no_expand"])
                natural = count / (count + len(self.order.get("need_expand", ())))
                effective_ratio = min(
                    objective.no_expand_ratio_b2, objective.no_expand_max_upsample * natural,
                )
                if rng.random() < effective_ratio:
                    group = "no_expand"
        else:
            groups = ("no_expand", "need_expand")
            group = rng.choices(groups, [len(self.order.get(k, ())) for k in groups])[0]
        if group not in self.order:
            raise ValueError(f"{stage} {kind} sampling requires a {group} QA sample")
        # 当前轮剩余部分和一次完整重排覆盖组内每个样本，允许超窗证据递延到下一档课程。
        size = len(self.order[group])
        defer = stage == "stage_a" and cap < cfg.training.data.length_curriculum[-1]
        for _ in range(2 * size - self.offsets[group]):
            row = self._take(group)
            sample_seed = rng.getrandbits(63)
            try:
                if materialize:
                    sample = pack_qa(row, tok, cfg, cap, self.multihop_index, sample_seed)
                elif defer:
                    if row["supporting_indices"]:
                        _supporting_lengths(row, tok, cap)
                    else:
                        # 无支撑标注时，至少一个完整段落能否放入决定是否递延。
                        _select_qa_paragraphs(row, tok, cap, sample_seed + self.multihop_index)
                break
            except ContextBudgetError:
                if not defer:
                    raise
        else:
            raise ValueError(f"no eligible {group} QA sample fits the {cap}-token curriculum")
        self.multihop_index += len(set(row["supporting_indices"])) > 1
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
            other = sorted(set(range(len(sample["chunks"]))) - set(sample["evidence"]))
            extra_rng = random.Random(sample_seed + 1)
            extra = extra_rng.sample(other, extra_rng.randint(0, min(len(other), 2)))
            sample["expanded"] = [*sample["evidence"], *extra]
        return sample

    def next_step(self, world_size=1, rank: int | None = None):
        loop = self.config.training.loop
        cap = context_cap(self.config, self.step)
        if self.config.stage == "stage0":
            rank = None
        batches = []
        for _ in range(loop.gradient_accumulation_steps):
            kind = None if self.config.stage == "stage0" else self._kind()
            slots = list(range(loop.micro_batch_size * world_size))
            if kind == "qa_collab" and self.config.training.data.qa_length_ratios is not None:
                # 消除固定配额周期与 rank 编号的相关性。全局和各分片使用同一个排列。
                self.rng.shuffle(slots)
            batch = [None] * len(slots)
            for slot in slots:
                batch[slot] = self._sample(kind, cap, materialize=rank is None or slot % world_size == rank)
            batches.append(batch)
        self.step += 1
        return batches
