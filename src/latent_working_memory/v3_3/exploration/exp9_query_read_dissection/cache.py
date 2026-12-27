"""按题缓存 SDCC 多倍率历史，用对侧折的物理槽拟合分层 K/V 统计量。"""

from collections import defaultdict
from dataclasses import replace
from time import perf_counter

import torch
from transformers.models.mistral.modeling_mistral import rotate_half

from .. import REGIONS
from ..exp1p_behavior_eval.benchmarks import get_benchmark
from ..exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
    prepare_session_aligned_text_control,
)
from ..probe import _lm, _region_map, prefill
from ..runtime import save_state
from ..soft_inputs import SoftHistory
from .read_engine import prepare_rotary_prefix


def _strata(alignment, question_ids):
    groups = defaultdict(list)
    for qid in question_ids:
        groups[alignment["questions"][qid]["question_type"]].append(qid)
    return groups


def select_stratified_ids(alignment, answerable_ids, n):
    total = len(answerable_ids)
    if n is None or n >= total:
        return list(answerable_ids)
    if n < 0:
        raise ValueError("subset size must be nonnegative")
    groups = _strata(alignment, answerable_ids)
    quotas, remainders = {}, {}
    for kind, qs in groups.items():
        quotas[kind], remainders[kind] = divmod(n * len(qs), total)
    # 余数相同时按题型首次出现的顺序分配。
    ranked = sorted(groups, key=remainders.get, reverse=True)
    for kind in ranked[:n - sum(quotas.values())]:
        quotas[kind] += 1
    selected = set()
    for kind, qs in groups.items():
        k = quotas[kind]
        selected.update(qs[i * len(qs) // k] for i in range(k))
    return [qid for qid in answerable_ids if qid in selected]


def assign_stratified_folds(alignment, question_ids):
    folds = {}
    for qs in _strata(alignment, question_ids).values():
        # 奇数组多出的一题轮流分到两折，保证每类及总数之差均不超过 1。
        start = len(folds) % 2
        for i, qid in enumerate(qs):
            folds[qid] = (start + i) % 2
    return folds


def log_progress(stage, index, total, qid, device, started):
    peak = torch.cuda.max_memory_allocated(device) / (1 << 30) if device.type == "cuda" else 0
    print(f"[{index}/{total}] {stage} | {qid} | elapsed={perf_counter() - started:.1f}s "
          f"| peak_mem={peak:.2f}GiB", flush=True)


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def cache_sdcc_histories(args, backend, items, ratios, cache_dir):
    started = perf_counter()
    directories = {r: cache_dir / f"ratio{r:g}" for r in ratios}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    load = None
    for index, item in enumerate(items, 1):
        qid = item.question_id
        missing = [r for r, path in directories.items() if not (path / f"{qid}.pt").exists()]
        if not missing:
            continue
        if load is None:
            load = get_benchmark("longmemeval").build_loader({"args": vars(args), "items": items})
        sample = load(item, "all")
        histories = backend.encode_ratios(sample.texts, sample.order, sample.core, missing)
        for ratio, history in zip(missing, histories, strict=True):
            save_state(directories[ratio] / f"{qid}.pt", {
                "slots": history.slots.to("cpu", torch.bfloat16),
                "evidence_spans": history.evidence_spans,
                "distractor_ids": history.distractor_ids,
                "metadata": history.metadata,
                "order": list(sample.order), "core": sorted(sample.core), "texts": sample.texts,
                "question_prompt": sample.question_prompt, "reference": item.reference,
                "question_type": item.data["question_type"], "cohort": item.cohort,
            })
        ratios_label = ",".join(f"{r:g}" for r in missing)
        log_progress(f"cache ratio={ratios_label}", index, len(items), qid,
                     history.slots.device, started)
        del history, histories


def load_cached_history(cache_dir, ratio, qid, device="cpu"):
    path = cache_dir / f"ratio{ratio:g}" / f"{qid}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    slots = payload["slots"]
    if slots.ndim != 2 or slots.dtype != torch.bfloat16:
        raise ValueError(f"{path}: expected bfloat16 slots [N, D]")
    return SoftHistory(slots.to(device), payload["evidence_spans"], payload["distractor_ids"],
                       payload["metadata"]), payload


def prepare_prefixes(backend, history, payload, max_new_tokens, need_text):
    embed = backend.decoder.get_input_embeddings()
    history = replace(history, slots=history.slots.to(embed.weight))
    full, suffix, regions = backend.prepare(history, payload["question_prompt"], max_new_tokens)
    text = None
    if need_text:
        order, core = payload["order"], set(payload["core"])
        spans = assign_disjoint_session_spans(history, order, core, regions)
        text, _, _ = prepare_session_aligned_text_control(
            history, payload["texts"], order, core, backend.tokenizer, backend.special_ids,
            embed, full[:regions["sink_or_system"][0][1]], suffix, spans,
        )
    return full, text, suffix, regions


class _FoldMoments:
    """同一折内按位置加权，所有层和 KV 头共享区域计数。"""

    def __init__(self, lm, device):
        layers = lm.model.layers
        shape = (len(layers), lm.config.num_key_value_heads, layers[0].self_attn.head_dim)
        self.count = {"soft": 0, "text": 0}
        self.k = {kind: torch.zeros(shape, device=device, dtype=torch.float64) for kind in self.count}
        self.v = {kind: torch.zeros_like(self.k[kind]) for kind in self.count}
        self.gram = self.k["soft"].new_zeros(*shape, shape[-1])

    def update(self, kind, cache, positions, rotary, chunk_size):
        self.count[kind] += len(positions)
        for pos in positions.split(chunk_size):
            cos, sin = (angle.index_select(0, pos).double() for angle in rotary)
            for index, layer in enumerate(cache.layers):
                k = layer.keys[0].index_select(1, pos).double()
                pre = k * cos - rotate_half(k) * sin
                self.k[kind][index].add_(pre.sum(dim=1))
                if kind == "soft":
                    self.gram[index].baddbmm_(pre.mT, pre)
                del k, pre
                v = layer.values[0].index_select(1, pos)
                self.v[kind][index].add_(v.sum(dim=1, dtype=torch.float64))

    def basis(self):
        result = {}
        for kind, n in self.count.items():
            if not n:
                raise ValueError(f"cannot fit an OOS basis without {kind} positions")
            mu = self.k[kind] / n
            result[f"k_pre_mean_{kind}"] = mu.cpu().float()
            result[f"v_mean_{kind}"] = (self.v[kind] / n).cpu().float()
            if kind == "soft":
                cov = self.gram / n - mu.unsqueeze(-1) * mu.unsqueeze(-2)
                _, vectors = torch.linalg.eigh(cov.cpu())
                result["k_pre_top4_soft"] = vectors[..., -4:].flip(-1).float()
        return result


@torch.inference_mode()
@torch.autocast("cuda", enabled=False)
def fit_oos_basis(decoder, backend, cache_dir, ratio, question_ids, folds, subset_tag, chunk_size=8192):
    if set(question_ids) != folds.keys() or set(folds.values()) != {0, 1}:
        raise ValueError("expected two nonempty folds covering exactly the selected questions")
    started = perf_counter()
    lm = _lm(decoder)
    device = lm.get_input_embeddings().weight.device
    stats = [_FoldMoments(lm, device) for _ in range(2)]
    with backend.read_mode():
        for index, qid in enumerate(question_ids, 1):
            history, payload = load_cached_history(cache_dir, ratio, qid, device)
            full, text, suffix, regions = prepare_prefixes(backend, history, payload, 0, True)
            labels = _region_map(regions, len(full), len(suffix))[:len(full)]
            di = labels == REGIONS.index("distractor_soft")
            soft = di | (labels == REGIONS.index("evidence_soft"))
            rotary = prepare_rotary_prefix(lm, len(full), device, full.dtype)
            for kind, prefix, mask in (("soft", full, soft), ("text", text, di)):
                cache = prefill(decoder, prefix, chunk_size=chunk_size)
                stats[folds[qid]].update(kind, cache, torch.where(mask)[0].to(device), rotary,
                                         chunk_size)
                del cache
            del history, full, text, prefix
            log_progress(f"basis ratio={ratio:g}", index, len(question_ids), qid, device, started)

    state = {
        "question_ids": list(question_ids), "folds": folds,
        "basis": {fold: stats[1 - fold].basis() for fold in (0, 1)},
    }
    save_state(cache_dir / f"ratio{ratio:g}" / f"oos_basis_{subset_tag}.pt", state)
    return state
