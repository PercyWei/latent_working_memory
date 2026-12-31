"""按请求顺序装满给定的 KV 页，计量同一批问题的固定步数解码吞吐。"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from statistics import median
import time

import torch

from .graph import advance, capture, direct
from .packed import replay_batches
from .paged import PAGE, Pages, decode
from .runtime import finish, plan_run
from .statistics import completed


@dataclass
class Request:
    question: str
    tokens: list
    rotary: tuple
    # 每层依次为本题所有头的 KV 页以及含问题的长度。不同题可能共用主机底层存储。
    cache: list
    size: int = 0


def offload(model, prompts, memories, expanded, chosen, reference, questions):
    state, _, stored = direct(model, prompts, memories, expanded, chosen)
    stop = torch.tensor([-1], device=model.device)
    first = decode(model, state, 1, stop)[0].flatten().tolist()
    prompt, cache, rotary, _ = state
    b = len(questions)
    heads = model.decoder.config.num_key_value_heads
    if first != [ids[0] for ids in reference["tokens"]]:
        raise ValueError("原批次首词不同")
    angle = tuple(x[:, prompt.size(1) :].cpu() for x in rotary)
    rows = [
        Request(q, ids, tuple(x[[i, i + b]] for x in angle), [])
        for i, (q, ids) in enumerate(zip(questions, reference["tokens"], strict=True))
    ]
    for pages in cache:
        k, v = pages.keys.cpu(), pages.values.cpu()
        lengths = pages.lengths.cpu().view(b, heads)
        starts = pages.table[::heads, 0].tolist() + [len(k)]
        for i, row in enumerate(rows):
            lo, hi = starts[i], starts[i + 1]
            row.cache.append((k[lo:hi], v[lo:hi], lengths[i]))
            row.size += 2 * k[lo:hi].nbytes
    if sum(row.size for row in rows) != stored or stored != reference["stored_mib"] * 2**20:
        raise ValueError("逐题切分后页数与原批次不一致")
    return rows


def assemble(rows, chosen, device):
    # 题干已写入。只需回答阶段的旋转角与长度，初始位置由首词决定。
    ids = torch.tensor([r.tokens for r in rows], device=device)
    rotary = tuple(
        torch.cat(part).to(device) for part in zip(*(r.rotary for r in rows), strict=True)
    )
    heads = len(rows[0].cache[0][2])
    cache = []
    stored = 0
    for i, high in enumerate(chosen):
        k, v, lengths = [torch.cat(part) for part in zip(*(r.cache[i] for r in rows), strict=True)]
        counts = (lengths + 32 + PAGE - 1) // PAGE
        slots = torch.arange(int(counts.max()))
        offsets = counts.cumsum(0) - counts
        table = (offsets[:, None] + slots).masked_fill(slots >= counts[:, None], 0)
        if int(counts.sum()) != len(k) or k.shape != v.shape:
            raise ValueError("按长度还原的 KV 页数错误")
        sel = torch.tensor([int(h not in high) for h in range(heads)])
        angles = 2 * torch.arange(len(rows))[:, None] + sel
        batch = Pages(
            k.to(device),
            v.to(device),
            table.to(device=device, dtype=torch.int32),
            lengths.to(device),
            angles.flatten().to(device),
            None,
        )
        cache.append(batch)
        stored += batch.keys.untyped_storage().nbytes() + batch.values.untyped_storage().nbytes()
    if stored != sum(r.size for r in rows):
        raise ValueError("实存页与装入预算不一致")
    return (ids[:, :0], cache, rotary, None), ids, stored


def measure(model, rows, chosen):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    t = time.perf_counter()
    state, previous, stored = assemble(rows, chosen, model.device)
    torch.cuda.synchronize()
    load_ms = 1000 * (time.perf_counter() - t)
    ids = torch.empty_like(previous)
    ids[:, 0].copy_(previous[:, 0])
    offset = torch.zeros(1, device=model.device, dtype=torch.int32)
    for _ in range(15):
        advance(model, state, ids, offset)
    expected = ids.clone()
    matched = int((expected == previous).all(1).sum())
    offset.zero_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    graph = capture(model, state, ids, offset)
    torch.cuda.synchronize()
    capture_ms = 1000 * (time.perf_counter() - t)
    capture_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(6):
        offset.zero_()
        ids[:, 1:].zero_()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(15):
            graph.replay()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t))
        if offset.item() != 15 or not torch.equal(ids, expected):
            raise ValueError("当前波次的逐步解码与图重放不同")
    peak = torch.cuda.max_memory_allocated()
    del graph
    return dict(
        questions=[r.question for r in rows],
        matched=matched,
        stored_mib=stored / 2**20,
        resident_mib=base / 2**20,
        capture_peak_mib=(capture_peak - base) / 2**20,
        decode_peak_mib=(peak - base) / 2**20,
        total_peak_mib=peak / 2**20,
        load_ms=load_ms,
        capture_ms=capture_ms,
        cold_ms=times[0],
        replay_ms=median(times[1:]),
        timings_ms=times[1:],
        tokens=expected.tolist(),
    )


def summarize(waves, questions, gib, batch):
    if questions != [q for w in waves for q in w["questions"]]:
        raise ValueError("排队顺序或处理数量有误")
    if gib and any(w["stored_mib"] > gib * 1024 for w in waves):
        raise ValueError("超出本次页预算")
    if not gib and any(len(w["questions"]) != batch for w in waves):
        raise ValueError("同请求数对照的批次发生改变")
    ms = sum(w["replay_ms"] for w in waves)
    once = sum(w["capture_ms"] + w["cold_ms"] for w in waves)
    return dict(
        waves=waves,
        count=len(waves),
        matched=sum(w["matched"] for w in waves),
        requests=len(questions) / len(waves),
        peak_mib=max(w["decode_peak_mib"] for w in waves),
        stored_mib=max(w["stored_mib"] for w in waves),
        load_ms=sum(w["load_ms"] for w in waves),
        total_ms=ms,
        one_use_ms=once,
        throughput=15000 * len(questions) / ms,
        one_use_throughput=15000 * len(questions) / once,
    )


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads((args.graph / "plan.json").read_text())
    groups = ref["groups"]
    prior = {r["id"]: r for r in completed(args.graph)}
    if (
        ref["study"] != "graph"
        or ref["page_size"] != PAGE
        or set(groups) != prior.keys()
        or len(groups) != 32
    ):
        raise ValueError("需要 32 个完整的图重放批次")
    soft = args.graph.parent / ("soft-" + ref["subset"])
    plan = json.loads((soft / "plan.json").read_text())
    source = completed(soft)
    if plan["checkpoint"] != ref["checkpoint"]:
        raise ValueError("读者权重不符")
    policies = {k: ref["settings"][k] for k in ("routed", "global")}
    sizes = (4, 8, 12, 0)
    fixed = ref["batch"] * 4
    plan_run(
        args.output,
        dict(
            study="capacity",
            model=ref["model"],
            checkpoint=ref["checkpoint"],
            seed=432717,
            source=str(args.graph.resolve()),
            source_commit=ref["commit"],
            subset=ref["subset"],
            settings=policies,
            cap_gib=list(sizes[:-1]),
            fixed_batch=fixed,
            page_size=PAGE,
            steps=15,
            repeats=5,
        ),
    )
    rng = random.Random(432717)
    # 同一请求在各个上限的队列中只引用一份主机页。
    pending = {(k, g): [] for k in policies for g in sizes}
    recorded = {key: [] for key in pending}
    questions = []
    for g, model, _, prompts, memories, expanded, refs in replay_batches(
        plan, source, groups, set()
    ):
        ids = [r["id"] for r in refs]
        if ids != prior[g]["questions"]:
            raise ValueError("原始批次不一致")
        questions.extend(ids)
        for k in rng.sample(list(policies), len(policies)):
            rows = offload(
                model, prompts, memories, expanded, policies[k], prior[g]["results"][k], ids
            )
            for cap in rng.sample(sizes, len(sizes)):
                q = pending[k, cap]
                for row in rows:
                    full = (
                        (row.size + sum(r.size for r in q) > cap * 2**30)
                        if cap
                        else (len(q) == fixed)
                    )
                    if full:
                        recorded[k, cap].append(measure(model, q, policies[k]))
                        q.clear()
                    q.append(row)
            del rows
        del memories
        print(
            f"{len(questions)} questions, {sum(map(len, recorded.values()))} waves, {time.monotonic() - t0:.1f}s",
            flush=True,
        )
    if len(questions) != len(groups) * ref["batch"] or len(set(questions)) != len(questions):
        raise ValueError("固定解码集合有误")
    for k, cap in rng.sample(list(pending), len(pending)):
        recorded[k, cap].append(measure(model, pending.pop((k, cap)), policies[k]))
    records = []
    with (args.output / "details.jsonl").open("x") as out:
        for cap in sizes:
            results = {k: summarize(recorded[k, cap], questions, cap, fixed) for k in policies}
            record = {
                "id": f"{cap}GiB" if cap else "fixed",
                "questions": questions,
                "results": results,
            }
            out.write(json.dumps(record) + "\n")
            records.append(record)
    finish(args.output, records, len(sizes), t0)


if __name__ == "__main__":
    main()
