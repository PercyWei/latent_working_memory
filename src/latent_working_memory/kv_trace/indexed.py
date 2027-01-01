"""同一篇论文中两个请求的私有后缀与按投影去重的前缀。"""

import argparse
import gc
import json
from pathlib import Path
import random
from statistics import median
import time

from flash_attn import flash_attn_varlen_func
import torch
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .decoding import position_ids
from .demand import gather_heads
from .joint import paired_entries, prepare_masks
from .paper_questions import BUDGET
from .runtime import start, finish
from .shared_storage import storage_solver
from .short_read import capture_step, compact_indices, step_attention
from .statistics import MODELS, completed

STEPS = 16
SEED = 881191
SAMPLES = 64
POLICIES = ("native", "sum", "global16", "global64")


def deduplicate(dense, indices, expected_union):
    # 连续布局 [层, K/V, 题, 位置, 头, 维]。索引布局中同层同头同位置只留一对。
    layers, _, batch, capacity, heads, dim = dense.shape
    width = indices.size(-1)
    left, right = (x.contiguous() for x in indices.unbind(1))
    rank = torch.searchsorted(left, right).clamp_max_(width - 1)
    novel = left.gather(-1, rank) != right
    if int(novel.sum()) != round((expected_union - 1) * layers * heads * BUDGET):
        raise ValueError("实存投影和双题并集率不一致")
    first = torch.arange(left.numel(), device=left.device, dtype=torch.int32).view_as(left)
    extra = novel.flatten().cumsum(0, dtype=torch.int32).view_as(left) + left.numel() - 1
    second = torch.where(novel, extra, first.gather(-1, rank))
    prefix = torch.stack((first, second), 1).transpose(2, 3)
    shared = int(novel.sum()) + left.numel()
    private = layers * batch * (capacity - width) * heads
    suffix = torch.arange(shared, shared + private, device=left.device, dtype=torch.int32).view(
        layers, batch, capacity - width, heads
    )
    table = torch.cat((prefix, suffix), 2).contiguous()
    bank = dense.new_empty((2, shared + private, dim))
    doc = dense[:, :, :, :width].permute(1, 0, 2, 4, 3, 5)
    bank[:, : left.numel()] = doc[:, :, 0].reshape(2, -1, dim)
    bank[:, left.numel() : shared] = doc[:, :, 1][:, novel]
    bank[:, shared:] = dense[:, :, :, width:].transpose(0, 1).reshape(2, private, dim)
    restored = bank.index_select(1, table.flatten()).view(2, layers, batch, capacity, heads, dim)
    if not torch.equal(dense, restored.transpose(0, 1)):
        raise ValueError("共享投影未逐项复现连续缓存")
    return bank, table, shared


def prepare(model, entry, pair, solve, ref):
    paper, tokens, _ = entry
    q, qm, lengths, states, _, _, choices, _, prefix = prepare_masks(
        model, tokens, [pair], solve, True
    )
    positions = lengths[:, None] + position_ids(qm)
    visible = torch.cat((qm.new_ones((len(q), prefix.size(-1) + BUDGET)), qm), 1)
    selected = torch.tensor(pair, device=q.device)
    result = {}
    for policy in POLICIES:
        refs = [ref[paper.questions[i].id]["results"][policy] for i in pair]
        keep = torch.cat((prefix, choices[policy]), -1)
        cache = DynamicCache(gather_heads(states, keep))
        first = (
            model(
                input_ids=q,
                attention_mask=visible,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .argmax(-1)
        )
        first = first.index_select(0, selected)
        if (
            first.tolist() != [r["first_token"] for r in refs]
            or refs[0]["union"] != refs[1]["union"]
        ):
            raise ValueError("读取问题后的首个词元或题对存储量不一致")
        n = visible.size(1)
        heads, dim = keep.size(2), cache.layers[0].keys.size(-1)
        dense = torch.zeros(
            (len(states), 2, 2, n + STEPS, heads, dim), dtype=torch.bfloat16, device=q.device
        )
        for i, layer in enumerate(cache.layers):
            for t, x in enumerate((layer.keys, layer.values)):
                dense[i, t, :, :n] = x.index_select(0, selected).transpose(1, 2)
        bank, table, shared = deduplicate(dense, keep.index_select(1, selected), refs[0]["union"])
        # 实测单一布局前移出完整预填和其他策略的 GPU 存储。
        result[policy] = (dense.cpu(), bank.cpu(), table.cpu(), shared, first.cpu())
        del cache, dense, bank, table
    return result, visible.index_select(0, selected), positions.index_select(0, selected)[:, -1:]


def indexed_read(module, query, key, value, bank, table, tail, slot, idx, cu_q, cu_k, bound):
    h, d = key.shape[1], key.shape[-1]
    tail[0].index_copy_(1, slot, key.transpose(1, 2))
    tail[1].index_copy_(1, slot, value.transpose(1, 2))
    address = table.flatten(0, 1).index_select(0, idx).flatten()
    return flash_attn_varlen_func(
        query.squeeze(2),
        bank[0].index_select(0, address).view(-1, h, d),
        bank[1].index_select(0, address).view(-1, h, d),
        cu_q,
        cu_k,
        1,
        bound,
        softmax_scale=module.scaling,
        causal=True,
    ).unsqueeze(1)


def measure(model, source, visible, origin, indexed):
    dense, bank, table, shared, first = source
    layers, _, batch, capacity, heads, dim = dense.shape
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    if indexed:
        state = bank.cuda()
        mapping = table.cuda()
        tail = state[:, shared:].view(2, layers, batch, -1, heads, dim).transpose(0, 1)
        offset = tail.size(3) - STEPS
        index_bytes = mapping.untyped_storage().nbytes()
    else:
        state = dense.cuda()
        offset = capacity - STEPS
        index_bytes = 0
    kv_bytes = state.untyped_storage().nbytes()
    if kv_bytes != state.numel() * 2 or state.dtype != torch.bfloat16:
        raise ValueError("缓存有额外底层存储或精度不符")
    resident = torch.cuda.memory_allocated() - baseline
    if resident < kv_bytes + index_bytes:
        raise ValueError("分配量小于实际张量存储")
    torch.cuda.reset_peak_memory_stats()
    device = state.device
    initial = first.cuda()
    ids = torch.zeros((batch, STEPS + 1), device=device, dtype=torch.long)
    token = torch.empty_like(origin)
    pos = torch.empty_like(origin)
    step = torch.zeros(1, dtype=torch.long, device=device)
    slot = torch.zeros_like(step)
    end, columns = compact_indices(visible, capacity, STEPS + 1)
    cu_k_all = torch.zeros(STEPS, batch + 1, dtype=torch.int32, device=device)
    cu_k_all[:, 1:] = end
    cu_q = torch.arange(batch + 1, device=device, dtype=torch.int32)
    bound = ((int(visible.sum(1).max()) + STEPS + 127) // 128) * 128
    mask = torch.ones(1, 1, 1, 1, device=device, dtype=torch.bool)

    def reset():
        token[:, 0].copy_(initial)
        pos.copy_(origin)
        pos.add_(1)
        step.zero_()
        slot.fill_(offset)
        ids[:, 0].copy_(initial)

    def advance():
        idx = columns.index_select(0, step)[0]
        cu_k = cu_k_all.index_select(0, step)[0]

        def attend(module, query, key, value, attention_mask, **kwargs):
            i = module.layer_idx
            if indexed:
                out = indexed_read(
                    module,
                    query,
                    key,
                    value,
                    state,
                    mapping[i],
                    tail[i],
                    slot,
                    idx,
                    cu_q,
                    cu_k,
                    bound,
                )
            else:
                out = step_attention(
                    query, key, value, state[i], slot, idx, cu_q, cu_k, module.scaling, bound
                )
            return out, None

        name = "flash_attention_2"
        original = ALL_ATTENTION_FUNCTIONS[name]
        ALL_ATTENTION_FUNCTIONS[name] = attend
        try:
            logits = model(
                input_ids=token,
                position_ids=pos,
                attention_mask=mask,
                use_cache=False,
                logits_to_keep=1,
            ).logits
        finally:
            ALL_ATTENTION_FUNCTIONS[name] = original
        token.copy_(logits.argmax(-1))
        pos.add_(1)
        step.add_(1)
        slot.add_(1)
        ids.index_copy_(1, step, token)

    reset()
    graph = capture_step(advance)
    torch.cuda.synchronize()
    capture_peak = torch.cuda.max_memory_allocated() - baseline
    torch.cuda.reset_peak_memory_stats()
    times = []
    for rep in range(6):
        reset()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(STEPS):
            graph.replay()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) * 1000
        if rep:
            times.append(dt)
        if not rep:
            expected = ids.tolist()
        elif ids.tolist() != expected:
            raise ValueError("同一图重复解码的词元发生改变")
    return dict(
        kv_bytes=kv_bytes,
        index_bytes=index_bytes,
        storage_bytes=kv_bytes + index_bytes,
        resident_bytes=resident,
        capture_peak_bytes=capture_peak,
        decode_peak_bytes=torch.cuda.max_memory_allocated() - baseline,
        ms=median(times),
        rounds=times,
        tokens=expected,
    )


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS[:2], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve = storage_solver(args.solver)
    refs = {r["id"]: r for r in completed(args.reference)}
    tok, model = start(
        args.output,
        dict(
            study="indexed",
            model=args.model,
            source=str(args.source.resolve()),
            reference=str(args.reference.resolve()),
            solver=args.solver,
            split="test",
            seed=SEED,
            steps=STEPS,
            pairs=SAMPLES,
            repeats=5,
            budget=BUDGET,
        ),
    )
    rng = random.Random(SEED)
    population = sorted(paired_entries(tok, args.source), key=lambda e: e[0].id)
    selected = [(entry, rng.choice(entry[2])) for entry in rng.sample(population, SAMPLES)]
    rows = []
    with (args.output / "details.jsonl").open("x") as out:
        for entry, pair in selected:
            paper = entry[0]
            torch.cuda.reset_peak_memory_stats()
            buffers, visible, origin = prepare(model, entry, pair, solve, refs)
            batch_peak = torch.cuda.max_memory_allocated()
            results = {}
            order = [(p, b) for p in POLICIES for b in ("dense", "indexed")]
            rng.shuffle(order)
            for policy, layout in order:
                results[policy + "_" + layout] = measure(
                    model, buffers[policy], visible, origin, layout == "indexed"
                )
                batch_peak = max(batch_peak, torch.cuda.max_memory_allocated())
            for policy in POLICIES:
                if results[policy + "_dense"]["tokens"] != results[policy + "_indexed"]["tokens"]:
                    raise ValueError(f"按索引读取和连续读取的贪心词元不同 {policy} {paper.id}")
            row = dict(
                batch_peak_bytes=batch_peak,
                id=paper.id,
                questions=[paper.questions[i].id for i in pair],
                results=results,
            )
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            del buffers, visible, origin
            if len(rows) == 1 or len(rows) % 4 == 0:
                print(f"{len(rows)}/{SAMPLES} pairs, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, SAMPLES, t0)


if __name__ == "__main__":
    main()
