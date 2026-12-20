"""可恢复的混合采样游标，按全局微批顺序分配各卡样本。"""

from collections import Counter
from copy import deepcopy
import random

from . import sampling
from .pools import load_pools
from .samples import continuation_sample, instruct_ids, lm_chunks
from .schedule import context_cap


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
        self.order = sampling.sampling_groups(config, self.train_pools, self.rng)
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

    def _take(self, name, materialize=True):
        # 各卡同步推进游标和洗牌随机流，只在负责该样本的卡上读取原始行。
        index = self._take_index(name)
        if not materialize:
            return None
        pool = self.train_pools["instruct" if name == "instruct_ctx" else name]
        return pool[index]

    def qa_counts(self):
        """已取主 QA 的全局样本数。直接从可恢复的分组游标读取，不计正则。"""
        return {
            key: self.epoch[key] * len(order) + self.offsets[key]
            for key, order in self.order.items() if "/" in key
        }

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
        cfg, tok = self.config, self.tokenizer
        if cfg.stage == "stage0":
            return sampling.sample_stage0(self, cap)
        if kind == "general_instruct":
            row = self._take("instruct", materialize)
            return {"kind": kind, **instruct_ids(row, tok)} if materialize else None
        if not cfg.training.online_gain:
            return sampling.sample_coverage(self, kind, cap, materialize)
        if kind != "zero_expand_reg":
            return sampling.sample_online_qa(self, materialize)
        row = self._take("lm", materialize)
        if not materialize:
            return None
        return continuation_sample(lm_chunks(row, tok, cfg, min(cap, 8192)), tok)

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
