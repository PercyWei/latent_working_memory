"""按字节偏移索引 JSONL 数据，记录分组、长度视图和续训所需的数据标识。"""

from array import array
from contextlib import nullcontext
from hashlib import blake2b
import json
import math
from pathlib import Path

from ..config import MULTIHOP_SOURCES, QA_LENGTHS, QA_SOURCES, SINGLEHOP_SOURCES
from .samples import qa_length_orders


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


def _gain_views(row, raw_index, gain, gain_path, multi_length, min_prob, max_gain):
    """校验离线评分与原题逐行对齐，按旁表原有顺序恢复各档的段落索引。"""
    if gain["index"] != raw_index or str(gain["id"]) != str(row["id"]):
        raise ValueError(
            f"QA gain sidecar {gain_path} index or id mismatch at row {raw_index}"
        )
    if not multi_length:
        return [(qa_group(gain, min_prob, max_gain), None)]
    if "lengths" not in gain:
        raise ValueError(f"{gain_path} requires scoring with --multi-length")
    scores = gain["lengths"]
    if (
        gain["source"] != row["source"] or scores.keys() - set(QA_LENGTHS)
        or not {"original", "16k-32k"} <= scores.keys()
    ):
        raise ValueError(f"invalid multi-length gains at {gain_path}:{raw_index}")
    return [
        (qa_group(score, min_prob, max_gain),
         (length, score["tokens"], array("I", score["order"])))
        for length, score in scores.items()
    ]


class SamplePool:
    """常驻行偏移、分组与段号索引，恢复时校验已选行与展开评分。"""

    def __init__(
        self, path, name, limit, dev, *,
        gain_path=None, no_expand_min_prob=None, no_expand_max_gain=None,
        multi_length=False, online_config=None, tokenizer=None,
    ):
        self.path = Path(path).expanduser().resolve()
        self.offsets = []
        self.ids = set()
        self.groups = {} if online_config else {"no_expand": [], "need_expand": []}
        self.contextual = []
        self.views = []
        self.multihop = bytearray()
        index_hops = name == "qa" and not dev and not multi_length and online_config is None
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
                    views = _gain_views(
                        row, raw_index, json.loads(gain_line), gain_path, multi_length,
                        no_expand_min_prob, no_expand_max_gain,
                    )
                    gain_digest.update(gain_line)
                # 训练池达到上限后，仍逐行检查旁表并将完整评分计入续训标识。
                if capped:
                    continue
                offset = stream.tell() - len(line)
                source = self._record_source(row, name, dev, stratify)
                if index_hops:
                    # 单长度 QA 用多跳题序号控制证据分散，其他卡只需知道是否推进序号。
                    self.multihop.append(len(set(row.get("supporting_indices", ()))) > 1)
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

    def _record_source(self, row, name, dev, stratify):
        """在验证集分层抽样前登记全部文档，用于检查训练与验证是否重叠。"""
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
        return source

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
            pools[name] = SamplePool(path, name, qa_limit, dev, online_config=config, tokenizer=tokenizer)
        elif name == "qa" and config.stage in {"stage_b", "stage_b_explicit", "stage_c"}:
            objective = config.training.objective
            pools[name] = SamplePool(
                path, name, limit, dev, gain_path=getattr(data, f"{prefix}qa_gain_path"),
                no_expand_min_prob=objective.no_expand_min_prob,
                no_expand_max_gain=objective.no_expand_max_gain,
                multi_length=data.qa_length_ratios is not None,
            )
        else:
            pools[name] = SamplePool(path, name, limit, dev)
    return pools
