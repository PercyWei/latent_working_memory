"""固定训练样本上的写入端梯度诊断。独立重放，不写入训练的 .grad。"""

from itertools import combinations
import random

import torch
import torch.distributed as dist

from latent_working_memory.runtime import capture_rng, restore_rng
from ..losses import coarse_diagnostics, collaborative_qa_loss
from .coverage import coverage_qa_loss
from .grad_cache import writer_replay_indices
from .samples import continuation_sample, lm_chunks, pack_qa


def validate_writer_probe(config, writer_grad_every):
    if writer_grad_every <= 0:
        raise ValueError("--writer-grad-every must be positive")
    if config.training.online_gain:
        raise ValueError("--writer-grad-every uses the offline Stage C attribution probe")
    if config.compute.use_liger_swiglu:
        raise ValueError("--writer-grad-every needs native SwiGLU for repeated backward passes")
    model = config.model
    if (
        config.stage != "stage_c"
        or config.training.objective.attribution_control not in {
            "full", "c2_no_route_grad", "no_route_kl", "dense", "dense_hard",
        }
        or model.encoding.pooling_type != "mean_pool"
        or model.encoding.mask_type != "chunk_independent"
        or model.lora.encoder.dropout != 0
    ):
        raise ValueError(
            "--writer-grad-every requires Stage C full, c2_no_route_grad, no_route_kl, dense or dense_hard with "
            "mean_pool, chunk_independent and zero encoder dropout"
        )


def writer_probe_samples(cursor, engine):
    """固定教师/自主各一题、零展开 QA / 续写各一条。按全局索引分片，不移动游标。"""
    cfg, tok = cursor.config, cursor.tokenizer
    rng = random.Random(cfg.seed)
    qa, lm = cursor.train_pools["qa"], cursor.train_pools["lm"]
    if len(qa.groups["need_expand"]) < 2 or "no_expand" not in cursor.order:
        raise ValueError("writer diagnostics need two need_expand and one no_expand training questions")
    indices = rng.sample(qa.groups["need_expand"], 2)
    indices.extend([rng.choice(sorted(cursor.order["no_expand"])), rng.randrange(len(lm.offsets))])
    cap = cfg.training.data.max_context_tokens
    samples = []
    for i in range(engine.rank, len(indices), engine.world_size):
        pool = lm if i == 3 else qa
        row = pool[indices[i]]
        seed = cfg.seed + i
        if i == 3:
            sample = continuation_sample(lm_chunks(row, tok, cfg, min(cap, 8192)), tok)
            sample["is_continuation"] = True
        else:
            sample = pack_qa(row, tok, cfg, cap if i < 2 else min(cap, 8192), i, seed)
            if i == 2:
                sample.update(kind="zero_expand_reg", evidence=[])
            else:
                sample["self_expand"] = bool(i)
        samples.append((i, indices[i], sample))
    return samples


def writer_gradients(engine, samples):
    """在更新后的参数上做固定随机流的探针，保留训练模式、adapter、梯度和 RNG。"""
    model = engine.model
    state = capture_rng(engine.device)
    active = model.backbone.active_adapter
    try:
        with engine.train_mode():
            return _measure(engine, samples)
    finally:
        model._activate(active)
        restore_rng(state, engine.device)


def _coarse_gradients(model, sample, coarse):
    coarse.requires_grad_()
    if sample["kind"] == "zero_expand_reg":
        loss = model.forward_stage_c(sample, coarse)
        key = "zero_lm" if sample.get("is_continuation") else "zero_qa"
        return {key: torch.autograd.grad(loss, coarse)[0]}

    # 把答案对门控和前缀的偏导分别接回原决策图。其余路径只经过未展开块。
    obj = model.config.training.objective
    answer, route, halt, edges = coverage_qa_loss(
        model, sample, coarse, memory=None, metrics=None, probe_writer=True,
    )
    sources, leaves = zip(*edges.values(), strict=True)
    direct, *partials = torch.autograd.grad(
        answer, (coarse, *leaves), retain_graph=True, allow_unused=True,
    )

    def vjp(value, upstream=None):
        if value.requires_grad:
            grad, = torch.autograd.grad(
                value, coarse, upstream, retain_graph=True, allow_unused=True,
            )
            if grad is not None:
                return grad
        return torch.zeros_like(coarse)

    parts = {
        "direct": direct if direct is not None else torch.zeros_like(coarse),
        "route": vjp(obj.route_weight * route),
        "halt": vjp(obj.halt_weight * halt),
    }
    for name, source, partial in zip(edges, sources, partials, strict=True):
        parts[name] = vjp(source, partial)
    # 两个联合梯度保留相同的作答视图和跨轮路径，均按 Full 的难负例重算。
    loss = collaborative_qa_loss(answer, route, halt, obj)
    upstream = (torch.ones_like(loss), *partials)
    parts["no_route_kl"], = torch.autograd.grad(
        (answer + obj.halt_weight * halt, *sources), coarse, upstream, retain_graph=True,
    )
    parts["full"], = torch.autograd.grad((loss, *sources), coarse, upstream)
    return parts


def _replay(model, chunks, indices, upstream, params, buffers, weight):
    """同一重算图上的分项 VJP，共用块集合。一次仅保留一份参数梯度。"""
    width = model.config.compute.encode_batch_size
    if "full_dense" in upstream:
        # 探针保留多组参数梯度，单独限制 Full 遗漏块的补算批宽。
        width = min(width, 16)
    for start in range(0, len(indices), width):
        batch = indices[start : start + width]
        out = model.encode_chunks([chunks[j] for j in batch])
        for i, (key, grad) in enumerate(upstream.items()):
            grads = torch.autograd.grad(out, params, grad[batch], retain_graph=i + 1 < len(upstream))
            torch._foreach_add_(buffers[key], grads, alpha=weight)
            del grads


def _sample_gradients(model, sample, params, buffers):
    obj = model.config.training.objective
    chunks = sample["chunks"]
    pooled = []
    with torch.no_grad():
        coarse = model.encode_chunks(chunks, pooled=pooled)
    info = {
        "kind": sample["kind"],
        "chunks": len(chunks),
        "pre_m3": coarse_diagnostics(torch.cat(pooled)),
        "post_m3": coarse_diagnostics(coarse),
    }
    del pooled
    grads = _coarse_gradients(model, sample, coarse)
    all_ids = list(range(len(chunks)))
    if sample["kind"] == "zero_expand_reg":
        _replay(model, chunks, all_ids, grads, params, buffers, obj.zero_expand_ratio / 2)
        info["kind"] = next(iter(grads))
        return info

    full = writer_replay_indices(sample, grads["full"], obj)
    c2 = writer_replay_indices(sample, grads["direct"], obj)
    info.update(self_expand=sample["self_expand"], full_blocks=full, c2_blocks=c2)
    weight = obj.qa_ratio * (obj.self_expand_prob if sample["self_expand"] else 1 - obj.self_expand_prob)
    _replay(model, chunks, full, grads, params, buffers, weight)
    _replay(model, chunks, c2, {"c2": grads["direct"]}, params, buffers, weight)
    # 独立编码允许只补算未选块。汇总时加回已选块得到全块梯度。
    omitted = [j for j in all_ids if j not in full]
    _replay(model, chunks, omitted, {"full_dense": grads["full"]}, params, buffers, weight)
    return info


def _statistics(rows, parts):
    """以参数梯度向量的内积统计方向，任一向量为零时夹角无定义。"""
    norms = torch.stack([v.norm() for v in rows.values()]).tolist()
    norms = dict(zip(rows, norms, strict=True))
    pairs = list(combinations(rows, 2))
    dots = torch.stack([torch.dot(rows[a], rows[b]) for a, b in pairs]).tolist()
    cosines = {}
    for (a, b), dot in zip(pairs, dots, strict=True):
        denom = norms[a] * norms[b]
        cosines[f"{a}/{b}"] = max(-1.0, min(1.0, dot / denom)) if denom else None
    delta = rows["full"].clone()
    for name in parts:
        delta.sub_(rows[name])
    return {
        "norm": norms,
        "cosine": cosines,
        "relative_sum_error": delta.norm().item() / norms["full"] if norms["full"] else None,
    }


def _measure(engine, samples):
    model = engine.model
    objective = engine.config.training.objective
    parts = ("direct", "gate") if objective.use_soft_gate else ("direct",)
    parts += ("latent", "route", "halt", "zero_qa", "zero_lm")
    names = parts + ("full", "c2", "no_route_kl", "full_dense")
    groups = model.module_parameters()
    params = groups["m1"] + groups["m3"]
    sizes = [p.numel() for p in params]
    rows = {k: torch.zeros(sum(sizes), device=engine.device, dtype=torch.float32) for k in names}
    buffers = {
        k: [v.view_as(p) for v, p in zip(row.split(sizes), params, strict=True)]
        for k, row in rows.items()
    }
    details = []
    for i, index, sample in samples:
        seed = engine.config.seed + i
        torch.random.default_generator.manual_seed(seed)
        if engine.device.type == "cuda":
            torch.cuda.manual_seed(seed)
        info = _sample_gradients(model, sample, params, buffers)
        details.append({"slot": i, "pool_index": index, **info})

    if engine.world_size > 1:
        for row in rows.values():
            dist.all_reduce(row)
        gathered = [None] * engine.world_size
        dist.all_gather_object(gathered, details)
        details = sorted((x for rank in gathered for x in rank), key=lambda x: x["slot"])

    for name in ("full", "c2", "no_route_kl"):
        rows[name].add_(rows["zero_qa"]).add_(rows["zero_lm"])
    rows["full_dense"].add_(rows["full"])
    split = sum(p.numel() for p in groups["m1"])
    result = {
        "control": objective.attribution_control,
        "samples": details,
        "m1": _statistics({k: row[:split] for k, row in rows.items()}, parts),
        "m3": _statistics({k: row[split:] for k, row in rows.items()}, parts),
    }
    if objective.use_soft_gate:
        result["gate_temperature"] = model.gate_temperature
    return result
