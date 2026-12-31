"""把样本和 KV 头组成变长批次。每层一次 FA2 调用，问题和生成原地追加到预留页。"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from statistics import median
import time

from flash_attn import flash_attn_with_kvcache
import numpy as np
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .musique import record
from .packed import replay_batches
from .runtime import finish, plan_run
from .soft import assemble_view
from .soft_heads import attend, finish_layer, project
from .statistics import completed, pair

PAGE = 256


@dataclass
class Pages:
    keys: torch.Tensor
    values: torch.Tensor
    table: torch.Tensor
    lengths: torch.Tensor
    rotary_rows: torch.Tensor
    question_dest: torch.Tensor | None


def build(model, prompts, memories, expanded, chosen):
    heads = model.decoder.config.num_key_value_heads
    views = {}
    for raw in (True, False):
        active = [i for i, ids in enumerate(chosen) if (len(ids) if raw else heads - len(ids))]
        if active:
            groups = expanded if raw else [set() for _ in prompts]
            prompt, views[raw], _ = assemble_view(model, prompts, memories, groups, active)
    lengths = {raw: view[1] for raw, view in views.items()}
    state, useful, stored = allocate(model, prompts, prompt, lengths, chosen)
    for i, use in enumerate(chosen):
        for raw, view in views.items():
            if view[0][i] is None:
                continue
            ks, vs = view[0][i]
            for j, length in enumerate(view[1]):
                place(state[1][i], j, use, raw, ks[j, :, -length:], vs[j, :, -length:])
    return state, views, useful, stored


def place(pages, sample, selected, raw, keys, values):
    heads, length, dim = keys.shape
    ids = [h for h in range(heads) if (h in selected) == raw]
    if not ids:
        return
    head_index = torch.tensor(ids, device=keys.device)
    # 页号按样本和头连续分配，左侧填充不进入页。
    begin = (
        pages.table[sample * heads : (sample + 1) * heads, 0].index_select(0, head_index).long()
        * PAGE
    )
    target = (begin[:, None] + torch.arange(length, device=keys.device)).flatten()
    for dst, source in ((pages.keys, keys), (pages.values, values)):
        picked = source.index_select(0, head_index)
        dst.view(-1, dim).index_copy_(0, target, picked.reshape(-1, dim))


def allocate(model, prompts, prompt, lengths, chosen):
    layers = len(chosen)
    heads = model.decoder.config.num_key_value_heads
    dim = model.decoder.layers[0].self_attn.head_dim
    b = len(prompts)
    device = prompt.device
    width = prompt.size(1)
    qlen = np.asarray([len(q) for q in prompts])
    qflat = np.repeat(qlen, heads)
    layout = np.array([[h in selected for h in range(heads)] for selected in chosen])
    if int(layout.sum()) != sum(map(len, chosen)):
        raise ValueError("头号超界或重复")
    # 旋转角只按两种前缀长度计算，相同来源的所有头共用一组坐标。
    raw_lengths = lengths[True]
    soft_lengths = lengths[False] if False in lengths else raw_lengths
    seq = np.concatenate([raw_lengths, soft_lengths])
    first = seq + np.tile(qlen, 2) - width
    positions = torch.as_tensor(first[:, None] + np.arange(width + 31), device=device)
    rotary = model.decoder.rotary_emb(prompt, positions)
    valid = np.arange(width) >= width - qflat[:, None]
    qsrc = torch.as_tensor(np.flatnonzero(valid), device=device)
    cache = []
    stored = 0
    useful = 0
    # 每个样本只给真实前缀、有效问题和生成分配页，最后一页允许有空槽。
    for use in layout:
        src = np.arange(b)[:, None] + (~use[None, :]) * b
        n = seq[src].reshape(-1)
        prefill = n + qflat
        counts = (prefill + 32 + PAGE - 1) // PAGE
        offsets = np.cumsum(counts) - counts
        table = offsets[:, None] + np.arange(counts.max())
        table[table >= counts.sum()] = 0
        starts = PAGE * offsets
        qdest = starts[:, None] + prefill[:, None] - width + np.arange(width)
        size = (int(counts.sum()), PAGE, 1, dim)
        keys = prompt.new_empty(size)
        values = torch.empty_like(keys)
        stored += 2 * keys.untyped_storage().nbytes()
        useful += 2 * n.sum() * dim * keys.element_size()
        cache.append(
            Pages(
                keys,
                values,
                torch.as_tensor(table, device=device, dtype=torch.int32),
                torch.as_tensor(prefill, device=device, dtype=torch.int32),
                torch.as_tensor(src.flatten(), device=device),
                torch.as_tensor(qdest[valid], device=device),
            )
        )
    if (
        len(cache) != layers
        or len({t.data_ptr() for p in cache for t in (p.keys, p.values)}) != 2 * layers
    ):
        raise ValueError("页缓存有缺失或重复")
    return (prompt, cache, rotary, qsrc), int(useful), stored


def grouped(layer, projections, pages, rotary, qsrc, offset):
    q, k, v = projections
    b, heads, w, dim = k.shape
    g = q.size(1) // heads
    q = q.reshape(b * heads, g, w, dim)
    k = k.reshape(b * heads, 1, w, dim)
    v = v.reshape(b * heads, 1, w, dim).transpose(1, 2)
    angles = [x.index_select(0, pages.rotary_rows) for x in rotary]
    q, k = apply_rotary_pos_emb(q, k, *angles)
    k = k.transpose(1, 2)
    if offset is None:
        for dest, data in ((pages.keys, k), (pages.values, v)):
            dest.view(-1, dim).index_copy_(
                0, pages.question_dest, data.reshape(-1, dim).index_select(0, qsrc)
            )
        k = v = None
        lengths = pages.lengths
    else:
        lengths = pages.lengths + offset
    # FA2 的因果掩码右下对齐。问题无效的左填充行不占 K/V，也不参与最终读出。
    out = flash_attn_with_kvcache(
        q.transpose(1, 2),
        pages.keys,
        pages.values,
        k=k,
        v=v,
        cache_seqlens=lengths,
        block_table=pages.table,
        causal=True,
        softmax_scale=layer.self_attn.scaling,
        num_splits=1,
    )
    return out.view(b, heads, w, g, dim).transpose(1, 2).reshape(b, w, heads * g, dim)


def decode(model, state, limit, eos, verify=None):
    prompt, cache, rotary, qsrc = state
    d = model.decoder
    width = prompt.size(1)
    hidden = prompt
    done = torch.zeros(len(prompt), device=prompt.device, dtype=torch.bool)
    answers = []
    errors = []
    for step in range(limit):
        a = 0 if step == 0 else width + step - 1
        angles = tuple(x[:, a : a + hidden.size(1)] for x in rotary)
        for i, (layer, pages) in enumerate(zip(d.layers, cache, strict=True)):
            projections = project(layer, hidden)
            output = grouped(layer, projections, pages, angles, qsrc, step - 1 if step else None)
            if verify is not None and step == 0:
                views, chosen = verify
                h = projections[1].size(1)
                expected = torch.empty_like(output)
                for raw, view in views.items():
                    if view[0][i] is None:
                        continue
                    inputs = (view[2], d.rotary_emb(prompt, view[4]))
                    ref = attend(layer, projections, view[0][i], inputs)[0]
                    ids = [j for j in range(h) if (j in chosen[i]) == raw]
                    for j in ids:
                        g = output.size(2) // h
                        expected[:, :, j * g : (j + 1) * g] = ref[:, :, j * g : (j + 1) * g]
                delta = (
                    (output.float() - expected.float())
                    .reshape(len(output), width, h, -1)
                    .transpose(1, 2)
                )
                ref = expected.float().reshape(len(output), width, h, -1).transpose(1, 2)
                rel = (
                    delta.flatten(0, 2).index_select(0, qsrc).norm()
                    / ref.flatten(0, 2).index_select(0, qsrc).norm()
                )
                errors.append(rel)
            hidden = finish_layer(layer, hidden, output)
        token = model.lm_head(d.norm(hidden)[:, -1]).argmax(-1).masked_fill(done, eos[0])
        answers.append(token)
        done |= torch.isin(token, eos)
        if done.all():
            break
        hidden = d.embed_tokens(token[:, None])
    if errors:
        err = float(torch.stack(errors).max())
        print(f"分页与同一输入的分组注意力，最大相对 RMS {err:.6g}", flush=True)
        if not err <= 0.015:
            raise ValueError("分页注意力误差过大")
    return torch.stack(answers, 1), done


def measure(model, tok, prompts, memories, expanded, refs, policy, chosen, warm):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    state, views, useful, stored = build(model, prompts, memories, expanded, chosen)
    checks = (views, chosen) if warm else None
    del views
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) * 1000
    ready = torch.cuda.memory_allocated() - base
    peak = torch.cuda.max_memory_allocated() - base
    expected = sum(r["results"][policy]["prefix_mib"] for r in refs)
    if abs(useful / 2**20 - expected) > 1e-6:
        raise ValueError("页前缀与正式实验的有效预算不同")
    eos = torch.tensor(sorted(model._stop_token_ids()), device=model.device)
    tokens, done = decode(model, state, 32, eos, checks)
    text = [s.strip() for s in tok.batch_decode(tokens.tolist(), skip_special_tokens=True)]
    examples = [dict(r, results={}) for r in refs]
    source = [r["results"][policy] for r in refs]
    record(examples, policy, text, done.tolist(), [r["slots"] for r in source])
    new = [x["results"][policy] for x in examples]
    original_f1 = sum(x["f1"] for x in source) / len(refs)
    mean = sum(x["f1"] for x in new) / len(refs)
    matches = sum(x["prediction"] == y["prediction"] for x, y in zip(new, source, strict=True))
    stops = sum(x["done"] == y["done"] for x, y in zip(new, source, strict=True))
    del tokens, done, checks
    times = []
    no_eos = torch.tensor([-1], device=model.device)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(1 if warm else 3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        ids, ended = decode(model, state, 16, no_eos)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t))
        if ids.size(1) != 16:
            raise ValueError("固定长度的读出提前终止")
        del ids, ended
    return dict(
        answers=new,
        matches=matches,
        stops=stops,
        f1=mean,
        original_f1=original_f1,
        effective_mib=useful / 2**20,
        stored_mib=stored / 2**20,
        ready_mib=ready / 2**20,
        prepare_peak_mib=peak / 2**20,
        decode_peak_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
        base_mib=base / 2**20,
        prepare_ms=ms,
        decode_ms=median(times),
        timings_ms=times,
    )


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--subset", choices=("musique_dev", "hotpotqa"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    soft, heads, packed = [
        args.input / f"{key}-{args.subset}" for key in ("soft", "heads", "packed")
    ]
    plan, head_plan = [json.loads((p / "plan.json").read_text()) for p in (soft, heads)]
    ref, head_ref = completed(soft), completed(heads)
    pair(ref, head_ref)
    groups = [r["id"] for r in completed(packed)]
    if len(groups) != 32 or plan["checkpoint"] != head_plan["checkpoint"]:
        raise ValueError("需要同一读者的 32 个完整计时批次")
    size = plan["batch"]
    settings = {
        k: [list(range(8)) if i in plan["raw_layers"][k] else [] for i in range(36)]
        for k in ("routed", "sensitive")
    }
    settings.update({k: head_plan["policies"][k] for k in ("global", "quarter")})
    rng = random.Random(341909)
    orders = {g: rng.sample(list(settings), len(settings)) for g in groups}
    plan_run(
        args.output,
        dict(
            study="paged",
            model=plan["model"],
            checkpoint=plan["checkpoint"],
            subset=args.subset,
            batch=size,
            groups=groups,
            seed=341909,
            settings=settings,
            page_size=PAGE,
            decode_steps=16,
            repeats=3,
            source=str(args.input.resolve()),
            soft_commit=plan["commit"],
            head_commit=head_plan["commit"],
        ),
    )
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    seen = {r["id"] for r in rows}
    warm = True
    with path.open("a") as out:
        for g, model, tok, prompts, memories, expanded, refs in replay_batches(
            plan, ref, groups, seen
        ):
            row = {"id": g, "order": orders[g], "questions": [r["id"] for r in refs], "results": {}}
            for warming in [True, False] if warm else [False]:
                for policy in orders[g]:
                    targets = (
                        head_ref[g * size : (g + 1) * size]
                        if policy in ("global", "quarter")
                        else refs
                    )
                    result = measure(
                        model,
                        tok,
                        prompts,
                        memories,
                        expanded,
                        targets,
                        policy,
                        settings[policy],
                        warming,
                    )
                    if not warming:
                        row["results"][policy] = result
                warm = False
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            rows.append(row)
            print(f"{len(rows)}/{len(groups)} batches, {time.monotonic() - t0:.1f}s", flush=True)
            if len(rows) == len(groups):
                break
    finish(args.output, rows, len(groups), t0)


if __name__ == "__main__":
    main()
