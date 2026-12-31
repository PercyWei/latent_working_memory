"""将每题的原文和软槽直接写入分页缓存，用一张 CUDA 图重复单步解码。"""

import argparse
import json
from pathlib import Path
import random
from statistics import median
import time

import torch

from latent_working_memory.v3_3_1.attention import prepare_context_kv
from .packed import replay_batches
from .paged import PAGE, allocate, decode, grouped, place
from .runtime import finish, plan_run
from .soft_heads import finish_layer, project
from .statistics import completed


def direct(model, prompts, memories, expanded, chosen):
    # s_chain 按原模型跨块预填，沿用原始样本顺序和每批最多 32 个展开块的调度。
    contexts = {True: model._prefill_views([m.without_expanded() for m in memories], expanded)}
    if any(len(use) < model.decoder.config.num_key_value_heads for use in chosen):
        contexts[False] = model._prefill_views(
            [m.without_expanded() for m in memories], [set() for _ in memories]
        )
    lengths = {
        raw: [sum(unit[0][0].size(2) for unit in view.units) for view in views]
        for raw, views in contexts.items()
    }
    prompt, _ = model._pad_prompts(prompts, lengths[True])
    state, useful, stored = allocate(model, prompts, prompt, lengths, chosen)
    for raw, views in contexts.items():
        for j, view in enumerate(views):
            # 一次只对一题合并并旋转，写入后立即释放本题的原文块。
            cache = prepare_context_kv(model.decoder, view.units)
            view.units.clear()
            for pages, use, (k, v) in zip(state[1], chosen, cache, strict=True):
                place(pages, j, use, raw, k[0], v[0])
            del k, v, cache
    return state, useful, stored


def advance(model, state, ids, offset):
    prompt, cache, rotary, qsrc = state
    # offset 等于已追加的回答 KV 数。图中所有索引只从设备读取。
    step = offset.long()
    previous = ids.index_select(1, step)
    angles = tuple(x.index_select(1, step + prompt.size(1)) for x in rotary)
    d = model.decoder
    hidden = d.embed_tokens(previous)
    for layer, pages in zip(d.layers, cache, strict=True):
        output = grouped(layer, project(layer, hidden), pages, angles, qsrc, offset)
        hidden = finish_layer(layer, hidden, output)
    ids.index_copy_(1, step + 1, model.lm_head(d.norm(hidden)).argmax(-1))
    offset.add_(1)


def capture(model, state, ids, offset):
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            advance(model, state, ids, offset)
        offset.zero_()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(g, stream=stream):
        advance(model, state, ids, offset)
    return g


def measure(model, tok, prompts, memories, expanded, chosen, ref):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    state, useful, stored = direct(model, prompts, memories, expanded, chosen)
    torch.cuda.synchronize()
    prepare_ms = 1000 * (time.perf_counter() - start)
    ready = torch.cuda.memory_allocated() - base
    prepare_peak = torch.cuda.max_memory_allocated() - base
    if stored / 2**20 != ref["stored_mib"] or useful / 2**20 != ref["effective_mib"]:
        raise ValueError("页存储或有效预算与原实现不一致")
    eos = torch.tensor(sorted(model._stop_token_ids()), device=model.device)
    ids, done = decode(model, state, 32, eos)
    pred = tok.batch_decode(ids.tolist(), skip_special_tokens=True)
    for text, end, item in zip(pred, done.tolist(), ref["answers"], strict=True):
        if text.strip() != item["prediction"] or end != item["done"]:
            raise ValueError("从分块写页与原分页答案不符")
    del ids, done
    stop = torch.tensor([-1], device=model.device)
    expected = decode(model, state, 16, stop)[0]
    ids = torch.empty_like(expected)
    ids[:, :1].copy_(expected[:, :1])
    offset = torch.zeros(1, dtype=torch.int32, device=model.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    graph = capture(model, state, ids, offset)
    torch.cuda.synchronize()
    capture_ms = 1000 * (time.perf_counter() - t)
    capture_peak = torch.cuda.max_memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for rep in range(6):
        torch.cuda.synchronize()
        t = time.perf_counter()
        first = decode(model, state, 1, stop)[0]
        ids[:, :1].copy_(first)
        offset.zero_()
        torch.cuda.synchronize()
        mid = time.perf_counter()
        for _ in range(15):
            graph.replay()
        torch.cuda.synchronize()
        end = time.perf_counter()
        if not rep:
            cold_ms = 1000 * (end - t)
        else:
            samples.append([1000 * (mid - t), 1000 * (end - mid), 1000 * (end - t)])
        if offset.item() != 15 or not torch.equal(ids, expected):
            raise ValueError("CUDA 图与逐步解码的词元不同")
        del first
    decode_peak = torch.cuda.max_memory_allocated() - base
    start_ms, replay_ms, decode_ms = map(median, zip(*samples, strict=True))
    del graph
    return dict(
        stored_mib=stored / 2**20,
        effective_mib=useful / 2**20,
        ready_mib=ready / 2**20,
        prepare_peak_mib=prepare_peak / 2**20,
        capture_peak_mib=capture_peak / 2**20,
        decode_peak_mib=decode_peak / 2**20,
        prepare_ms=prepare_ms,
        capture_ms=capture_ms,
        first_ms=start_ms,
        replay_ms=replay_ms,
        decode_ms=decode_ms,
        cold_decode_ms=cold_ms,
        one_use_ms=prepare_ms + capture_ms + cold_ms,
        timings_ms=samples,
        matched=len(prompts),
        tokens=ids.tolist(),
    )


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--paged", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads((args.paged / "plan.json").read_text())
    groups = ref["groups"]
    batches = {r["id"]: r for r in completed(args.paged)}
    if (
        ref["study"] != "paged"
        or ref["page_size"] != PAGE
        or len(groups) != 32
        or set(groups) != batches.keys()
    ):
        raise ValueError("需要同一页表配置下相同的完整批次")
    soft = args.paged.parent / ("soft-" + ref["subset"])
    plan = json.loads((soft / "plan.json").read_text())
    source = completed(soft)
    if ref["soft_commit"] != plan["commit"] or ref["checkpoint"] != plan["checkpoint"]:
        raise ValueError("原始缓存来源不一致")
    settings = {k: ref["settings"][k] for k in ("routed", "global", "quarter")}
    rng = random.Random(392309)
    orders = {g: rng.sample(list(settings), len(settings)) for g in groups}
    plan_run(
        args.output,
        dict(
            study="graph",
            model=ref["model"],
            checkpoint=plan["checkpoint"],
            groups=groups,
            seed=392309,
            settings=settings,
            source=str(args.paged.resolve()),
            source_commit=ref["commit"],
            subset=ref["subset"],
            batch=plan["batch"],
            page_size=PAGE,
            decode_steps=16,
            repeats=5,
        ),
    )
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    seen = {r["id"] for r in rows}
    with path.open("a") as out:
        for g, model, tok, prompts, memories, expanded, refs in replay_batches(
            plan, source, groups, seen
        ):
            questions = [r["id"] for r in refs]
            if questions != batches[g]["questions"]:
                raise ValueError("题目批次发生变化")
            row = {"id": g, "order": orders[g], "questions": questions, "results": {}}
            for policy in orders[g]:
                paired = batches[g]["results"][policy]
                result = measure(model, tok, prompts, memories, expanded, settings[policy], paired)
                row["results"][policy] = result
                print(
                    f"{g} {policy}: {result['stored_mib']:.1f} MiB, {result['replay_ms']:.2f} ms/15 tokens, {result['matched']} matched",
                    flush=True,
                )
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
            del memories, prompts
            print(f"{len(rows)}/32 batches, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, len(groups), t0)


if __name__ == "__main__":
    main()
