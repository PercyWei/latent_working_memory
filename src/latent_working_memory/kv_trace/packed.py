"""逐层选视图后仅物化一份作答前缀，测实际的 storage、分配增量和固定生成时间。"""

import argparse
import json
from pathlib import Path
import random
from statistics import median
import time

import torch
from transformers import DynamicCache

from latent_working_memory.v3_3_1.exploration.loop_and_reader_probe._common import (
    iter_probe_batches,
    load_source,
)
from .runtime import finish, plan_run
from .soft import assemble_view, read, read_layers
from .statistics import completed


def compact(model, prompts, memories, chosen, raw_layers):
    levels = range(len(model.decoder.layers))
    views = {}
    for use_raw in (True, False):
        subset = [i for i in levels if (i in raw_layers) == use_raw]
        if subset:
            expanded = chosen if use_raw else [set() for _ in memories]
            prompt, views[use_raw], _ = assemble_view(model, prompts, memories, expanded, subset)
    return prompt, views


def storage(views, depth):
    pointers = set()
    size = 0
    useful = 0
    seen = set()
    for cache, lengths, *_ in views.values():
        for i, pair in enumerate(cache):
            if pair is None:
                continue
            if i in seen:
                raise ValueError(f"层 {i} 出现多份前缀")
            seen.add(i)
            for z in pair:
                backing = z.untyped_storage()
                ptr = backing.data_ptr()
                if ptr in pointers or backing.nbytes() != z.numel() * z.element_size():
                    raise ValueError("前缀有别名或多余底层存储")
                if z.dtype != torch.bfloat16 or z.size(2) != max(lengths):
                    raise ValueError("预填长度或格式不符")
                pointers.add(ptr)
                size += backing.nbytes()
                useful += sum(lengths) * z.size(1) * z.size(3) * z.element_size()
    if seen != set(range(depth)) or len(pointers) != 2 * depth:
        raise ValueError("前缀层不全")
    return size, useful


def measure(model, tok, prompts, memories, chosen, refs, key, raw_layers, repeats):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    prompt, views = compact(model, prompts, memories, chosen, raw_layers)
    torch.cuda.synchronize()
    prepare_ms = (time.perf_counter() - t0) * 1000
    ready = torch.cuda.memory_allocated() - baseline
    peak = torch.cuda.max_memory_allocated() - baseline
    physical, logical = storage(views, len(model.decoder.layers))
    expected = sum(r["results"][key]["prefix_mib"] for r in refs)
    if abs(logical / 2**20 - expected) > 1e-6:
        raise ValueError("有效 KV 成本与多视图实验不符")
    # 核对正常停止的真实答案，再比较完全相同的解码步数。
    _, tokens, done = read(model, prompt, views, raw_layers, 32)
    pred = tok.batch_decode(tokens.tolist(), skip_special_tokens=True)
    for r, answer, ended in zip(refs, pred, done.tolist(), strict=True):
        ref = r["results"][key]
        if answer.strip() != ref["prediction"] or ended != ref["done"]:
            raise ValueError(f"单缓存读出改变答案 {key} {r['id']}")
    del tokens, done, _
    out = dict(
        prepare_ms=prepare_ms,
        stored_mib=physical / 2**20,
        effective_mib=logical / 2**20,
        ready_mib=ready / 2**20,
        prepare_peak_mib=peak / 2**20,
        base_mib=baseline / 2**20,
    )
    stop = torch.tensor([-1], device=model.device)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        res = read_layers(model.decoder, model.lm_head, stop, prompt, views, raw_layers, 16)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t))
        if res[1].size(1) != 16:
            raise ValueError("未生成指定长度")
        del res
    out.update(
        decode_ms=median(times),
        timings_ms=times,
        decode_peak_mib=(torch.cuda.max_memory_allocated() - baseline) / 2**20,
    )
    if key == "routed":
        native = []
        past, lengths = views[True][:2]
        for _ in range(repeats):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model._greedy_decode_batch(prompts, 16, set(), DynamicCache(past), lengths)
            torch.cuda.synchronize()
            native.append(1000 * (time.perf_counter() - t))
        out.update(native_ms=median(native), native_timings_ms=native)
    return out


def replay_batches(plan, reference, groups, seen):
    size = plan["batch"]
    summary, details, _ = load_source(Path(plan["source"]))
    if plan["checkpoint"] != summary["checkpoint"]:
        raise ValueError("原始读者不符")
    batches = {g: reference[g * size : (g + 1) * size] for g in groups}
    by_id = {v[0]["index"]: k for k, v in batches.items()}
    # MuSiQue 原数据管线在四个批次的窗口内排序。保留完整窗口，预填顺序不变。
    indices = {r["index"] for r in reference}
    if plan["subset"] == "musique_dev":
        windows = {g // 4 for g in groups}
        indices = {r["index"] for j, r in enumerate(reference) if j // (4 * size) in windows}
    for model, tok, batch, memories in iter_probe_batches(
        summary, details, indices, size, torch.device("cuda:0")
    ):
        g = by_id.get(batch[0][0])
        if g is None or g in seen:
            continue
        refs = batches[g]
        if [(j, r["id"]) for j, r, _ in batch] != [(r["index"], r["id"]) for r in refs]:
            raise ValueError("批次与原软记忆评估不一致")
        prompts = [model._question(s["question_ids"]) for _, _, s in batch]
        chosen = [set(r["expanded"]) for r in refs]
        yield g, model, tok, prompts, memories, chosen, refs


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.reference / "plan.json").read_text())
    reference = completed(args.reference)
    if plan["study"] != "soft-depth" or plan["subset"] not in ("musique_dev", "hotpotqa"):
        raise ValueError("需要完整的 #23 软记忆评估")
    size = plan["batch"]
    seed = 241907
    rng = random.Random(seed)
    groups = sorted(rng.sample(range(len(reference) // size), 32))
    settings = {k: plan["raw_layers"][k] for k in ("routed", "three_quarters", "sensitive")}
    orders = {g: rng.sample(list(settings), len(settings)) for g in groups}
    plan_run(
        args.output,
        dict(
            study="packed",
            model=plan["model"],
            checkpoint=plan["checkpoint"],
            subset=plan["subset"],
            batch=size,
            seed=seed,
            groups=groups,
            settings=settings,
            decode_steps=16,
            repeats=3,
            reference=str(args.reference.resolve()),
            reference_commit=plan["commit"],
        ),
    )
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    seen = {r["id"] for r in rows}
    warm = True
    with path.open("a") as out:
        for g, model, tok, prompts, memories, chosen, refs in replay_batches(
            plan, reference, groups, seen
        ):
            row = {"id": g, "order": orders[g], "questions": [r["id"] for r in refs], "results": {}}
            if warm:
                for k in settings:
                    measure(model, tok, prompts, memories, chosen, refs, k, set(settings[k]), 1)
                warm = False
            for k in orders[g]:
                row["results"][k] = measure(
                    model, tok, prompts, memories, chosen, refs, k, set(settings[k]), 3
                )
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
            print(f"{len(rows)}/{len(groups)} batches, {time.monotonic() - t0:.1f}s", flush=True)
            if len(rows) == len(groups):
                break
    finish(args.output, rows, len(groups), t0)


if __name__ == "__main__":
    main()
