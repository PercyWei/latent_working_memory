"""QASPER 的多问题读出。本文档所有问题共享同一批完整的只读页。"""

import argparse
from itertools import groupby
import json
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.documents import group_by_document, shard_groups
from benchmarks.vendor.qasper import normalize_answer, score_answer
from latent_working_memory.v3_3_1.attention import prepare_context_kv
from latent_working_memory.v3_3_1.exploration.loop_and_reader_probe._common import (
    iter_probe_batches,
    load_source,
)
from .cascade import cascade_decode
from .paged import PAGE, Pages, decode
from .paper_selection import hard_views
from .runtime import finish, plan_run
from .soft_heads import pair_policies

LIMIT = 128


def document_pages(model, prompts, sources, chosen, shared, original_length=None):
    """第一问的前缀按头连续存放。其余问题只复制未满页的尾部，每个后缀有私有页。"""
    b = len(prompts)
    d = model.decoder
    lengths = {r: kv[0][0].size(2) for r, kv in sources.items()}
    prompt, _ = model._pad_prompts(prompts, [lengths[True]] * b)
    device = prompt.device
    qlen = np.array([len(q) for q in prompts])
    heads = d.config.num_key_value_heads
    width = prompt.size(1)
    end = np.concatenate(
        [(lengths[r] if original_length is None else original_length) + qlen for r in (True, False)]
    )
    positions = end[:, None] - width + np.arange(width + LIMIT - 1)
    rotary = d.rotary_emb(prompt, torch.as_tensor(positions, device=device))
    valid = np.arange(width) >= width - np.repeat(qlen, heads)[:, None]
    qsrc = torch.as_tensor(np.flatnonzero(valid), device=device)
    cache = []
    stored = private = effective = 0
    for i, high in enumerate(chosen):
        use = np.array([h in high for h in range(heads)])
        n = np.where(use, lengths[True], lengths[False])
        prefill = n[None] + qlen[:, None]
        counts = (prefill + LIMIT + PAGE - 1) // PAGE
        # shared=0 用于同批多份独立页的生成核对。
        skipped = np.zeros_like(counts)
        if shared:
            skipped[1:] = n // PAGE
        own = counts - skipped
        starts = np.cumsum(own).reshape(own.shape) - own
        idx = np.arange(counts.max())
        blocks = np.where(
            idx < skipped[..., None], starts[0, :, None] + idx, (starts - skipped)[..., None] + idx
        )
        blocks[idx >= counts[..., None]] = 0
        base = (starts - skipped) * PAGE
        qdest = base.reshape(-1, 1) + prefill.reshape(-1, 1) - width + np.arange(width)
        if (base + n < starts * PAGE).any() or (
            base + prefill + LIMIT > (starts + own) * PAGE
        ).any():
            raise ValueError("后缀写入区间越过私有页")
        dim = sources[True][i][0].size(-1)
        keys = prompt.new_empty((int(own.sum()), PAGE, 1, dim))
        values = torch.empty_like(keys)
        for raw, source in sources.items():
            selected = np.flatnonzero(use == raw)
            if not len(selected):
                continue
            length = lengths[raw]
            ids = torch.as_tensor(selected, device=device)
            for first, last, offset in ((0, 1, 0), (1, b, int(skipped[-1, selected[0]]) * PAGE)):
                if first == last or offset == length:
                    continue
                dest = torch.as_tensor(starts[first:last, selected] * PAGE, device=device)
                target = (dest[..., None] + torch.arange(length - offset, device=device)).flatten()
                for buf, data in zip((keys, values), source[i], strict=True):
                    src = data[0, :, offset:].index_select(0, ids).expand(last - first, -1, -1, -1)
                    buf.view(-1, dim).index_copy_(0, target, src.reshape(-1, dim))
        size = keys.element_size() * dim * 2
        stored += keys.untyped_storage().nbytes() + values.untyped_storage().nbytes()
        private += int(counts.sum()) * PAGE * size
        effective += int(n.sum()) * size
        rows = np.arange(b)[:, None] + (~use[None, :]) * b
        cache.append(
            Pages(
                keys,
                values,
                torch.as_tensor(blocks.reshape(b * heads, -1), device=device, dtype=torch.int32),
                torch.as_tensor(prefill.flatten(), device=device, dtype=torch.int32),
                torch.as_tensor(rows.flatten(), device=device),
                torch.as_tensor(qdest[valid], device=device),
            )
        )
    return (prompt, cache, rotary, qsrc), dict(
        prefix_mib=effective / 2**20, stored_mib=stored / 2**20, private_mib=private / 2**20
    )


def answer(model, tok, items, mem, settings, verify, study):
    torch.cuda.synchronize()
    start = time.perf_counter()
    sources = {}
    for raw in (True, False):
        expanded = set(range(len(mem.token_ids))) if raw else set()
        (view,) = model._prefill_views([mem.without_expanded()], [expanded])
        sources[raw] = prepare_context_kv(model.decoder, view.units)
        del view
    torch.cuda.synchronize()
    t_ms = 1000 * (time.perf_counter() - start)
    prompts = [model._question(s["question_ids"]) for _, _, s in items]
    rows = [
        dict(
            index=i,
            id=r["id"],
            question=r["question"],
            document_id=r["document_id"],
            references=r["references"],
            group=r["group"],
            chunks=len(s["chunks"]),
            questions=len(items),
            assemble_ms=t_ms,
            results={},
        )
        for i, r, s in items
    ]
    eos = torch.tensor(sorted(model._stop_token_ids()), device=model.device)

    def variants():
        for policy in settings:
            yield policy, sources, None
        if study == "paper-hard":
            n = sources[True][0][0].size(2)
            short = sources[False][0][0].size(2)
            for policy, selected in hard_views(
                model, tok, mem, sources[True], short, settings["global"]
            ):
                yield policy, selected, n
                del selected

    cascade = study == "cascade"
    for policy, selected, n in variants():
        chosen = settings[policy] if n is None else settings["global"]
        if cascade:
            ref = document_pages(model, prompts, sources, chosen, True)[0] if verify else None
            tokens, done, size = cascade_decode(model, prompts, sources, chosen, LIMIT, eos, ref)
            del ref
        else:
            state, size = document_pages(model, prompts, selected, chosen, True, n)
            tokens, done = decode(model, state, LIMIT, eos)
            del state
        if verify and not cascade:
            alone, cost = document_pages(model, prompts, selected, chosen, False, n)
            ids, ended = decode(model, alone, LIMIT, eos)
            if (
                size["private_mib"] != cost["stored_mib"]
                or not torch.equal(ids, tokens)
                or not torch.equal(ended, done)
            ):
                raise ValueError(f"共享页与独立页不一致 {policy}")
            del alone
        if n is not None:
            ref = rows[0]["results"]["global"]
            if size["prefix_mib"] != ref["prefix_mib"]:
                raise ValueError("原文总 KV 不等于 144 头混合预算")
            if (
                policy in ("stride", "short_replay", "short_swap")
                and size["stored_mib"] != ref["stored_mib"]
            ):
                raise ValueError("每头长度相同时分配量不同")
        del selected
        strings = tok.batch_decode(tokens.tolist(), skip_special_tokens=True)
        for text, stop, row in zip(strings, done.tolist(), rows, strict=True):
            text = text.strip()
            f1, kind = score_answer(text, row["references"])
            row["results"][policy] = dict(
                prediction=text,
                f1=f1,
                kind=kind,
                done=stop,
                abstain=normalize_answer(text) == "unanswerable",
                **size,
            )
    return rows


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--cascade", action="store_true")
    control.add_argument("--hard", action="store_true")
    args = parser.parse_args()
    study = "paper-hard" if args.hard else "cascade" if args.cascade else "papers"
    summary, details, _ = load_source(args.source)
    if (
        summary["benchmark"],
        Path(summary["inputs"]["data"]).name,
        summary["inputs"]["max_new_tokens"],
        len(details),
    ) != ("qasper", "qasper-test-v0.3.json", LIMIT, 1451):
        raise ValueError("需要 QASPER test 的完整输入与原生回答预算")
    depth, heads = [
        json.loads((args.input / (k + "-musique_dev") / "plan.json").read_text())
        for k in ("soft", "heads")
    ]
    if any(p["checkpoint"] != summary["checkpoint"] for p in (depth, heads)):
        raise ValueError("校准与评估读者不一致")
    name = heads["model"]
    layers = heads["layers"]
    raw = depth["raw_layers"]["sensitive"]
    settings = {
        "full": [list(range(8)) for _ in range(layers)],
        "soft": [[] for _ in range(layers)],
        **{k: heads["policies"][k] for k in ("global", "mirror", "local", "quarter")},
        "layer": [list(range(8)) if i in raw else [] for i in range(layers)],
        "transfer": pair_policies(args.input / "pair-fit" / name, name, layers)["global"],
    }
    if args.cascade or args.hard:
        settings = {key: settings[key] for key in ("full", "global")}
    plan_run(
        args.output,
        dict(
            study=study,
            model=name,
            source=str(args.source.resolve()),
            checkpoint=summary["checkpoint"],
            subset="qasper_test",
            max_new_tokens=LIMIT,
            questions=len(details),
            policies=settings,
            page_size=None if args.cascade else PAGE,
            calibration=str(args.input.resolve()),
            batch="one paper",
        ),
    )
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    order = shard_groups(group_by_document(details, lambda d: d["document_id"]), 1)[0]
    if [r["id"] for r in rows] != [d["id"] for d in order[: len(rows)]]:
        raise ValueError("已保存题序有误")
    seen = {r["document_id"] for r in rows}
    checked = any(r["questions"] > 1 for r in rows)
    single = any(r["questions"] == 1 for r in rows)
    todo = {d["index"] for d in order[len(rows) :]}
    inputs = iter_probe_batches(summary, details, todo, 1, torch.device("cuda:0"))
    with path.open("a") as out:
        for doc, group in groupby(inputs, lambda x: x[2][0][1]["document_id"]):
            if doc in seen:
                raise ValueError("同一论文的问题必须连续处理")
            seen.add(doc)
            model, tok, batch, caches = next(group)
            items = list(batch)
            for _, _, part, _ in group:
                items.extend(part)
            multi = len(items) > 1
            verify = not checked if multi else args.cascade and not single
            results = answer(model, tok, items, caches[0], settings, verify, study)
            del caches, items
            if verify and not args.cascade:
                print(
                    f"共享页及逐题独立页的 {len(results[0]['results'])} 组输出一致，共 {len(results)} 道题",
                    flush=True,
                )
            checked |= multi
            single |= not multi
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
            out.flush()
            rows.extend(results)
            print(
                f"{len(seen)}/416 documents, {len(rows)}/1451 questions, {time.monotonic() - t0:.1f}s",
                flush=True,
            )
    if len(seen) != 416 or [r["id"] for r in rows] != [d["id"] for d in order]:
        raise ValueError("论文或问题不完整")
    finish(args.output, rows, len(details), t0)


if __name__ == "__main__":
    main()
