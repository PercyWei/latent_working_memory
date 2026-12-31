"""软记忆展开实验的等预算原文基线。所有已有路由、参考与输出只读。"""

import argparse
import json
from pathlib import Path
import time

import torch
from transformers import DynamicCache

from latent_working_memory.v3_3_1.prefill import chunk_view_positions
from .demand import question_scores
from .musique import record
from .runtime import finish, plan_run
from .soft import paired_batches, read
from .statistics import completed


def layout(model, memories, chosen, routed, prompt):
    _, lengths, mask, _, _ = routed
    width = max(lengths)
    valid = torch.arange(width, device=prompt.device)[None] >= width - model._ids(lengths)[:, None]
    eligible = torch.zeros_like(valid)
    wrap = int(model.m4.wrap_fine)
    for i, (memory, expanded, n) in enumerate(zip(memories, chosen, lengths, strict=True)):
        for j, offset in chunk_view_positions(model, memory, expanded).items():
            first = width - n + offset + wrap
            eligible[i, first : first + len(memory.token_ids[j])] = True
    if (eligible & ~valid).any():
        raise ValueError("原文候选位不符合实际前缀")
    qm = mask[:, width:] if mask is not None else valid.new_ones(prompt.shape[:2])
    return valid, eligible, qm


def candidates(model, memories, chosen, routed, prompt):
    valid, eligible, qm = layout(model, memories, chosen, routed, prompt)
    raw, score = question_scores(
        model.decoder, routed[0], valid.long(), qm.long(), eligible, inputs_embeds=prompt
    )
    return valid, eligible, qm, raw, score


def native(model, tokenizer, prompts, views, rows):
    """与逐层实现分开，用原生 HF 解码两个端点，比较相同分批的生成。"""
    stop = model._stop_token_ids()
    for use_raw, name in [(False, "soft"), (True, "routed")]:
        cache, lengths = views[use_raw][:2]
        out = model._greedy_decode_batch(prompts, 32, stop, DynamicCache(cache), lengths)
        ids = [x[0] for x in out]
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in texts], [seq[-1] in stop for seq in ids], lengths)


def select_view(routed, targets, qm, valid, eligible, scores, levels):
    """只物化该视图实际需要的层，所有头共用左侧 padding 数量。"""
    cache, lengths, _, _, ids = routed
    device = valid.device
    cap = max(targets)
    columns = torch.arange(cap, device=device)
    requested = torch.tensor(targets, device=device)
    visible = columns[None, :] >= cap - requested[:, None]
    mask = torch.cat((visible, qm), 1)
    positions = torch.arange(cap, cap + qm.size(1), device=device)
    fixed = valid & ~eligible
    forced = fixed.sum(1)
    count = requested - forced
    pool = eligible.sum(1)
    if ((count < 0) | (count > pool)).any():
        raise ValueError("同预算选位超过可用原文")
    if isinstance(scores, str):
        if scores == "stride":
            c = (eligible.cumsum(1) * count[:, None] + pool[:, None] // 2) // pool.clamp_min(1)[
                :, None
            ]
            keep = torch.diff(c, dim=1, prepend=torch.zeros_like(c[:, :1])).bool()
            if not torch.equal(keep.sum(1), count):
                raise ValueError("等间距预算错误")
            weight = keep.float()
        elif scores == "recent":
            weight = torch.arange(valid.size(1), device=device).float()[None, :].expand_as(valid)
        else:
            raise ValueError(scores)
        scores = weight[None, :, None, :].expand(len(cache), -1, 1, -1)
    chosen = scores[levels].masked_fill(~valid[None, :, None, :], -torch.inf)
    chosen.masked_fill_(fixed[None, :, None, :], torch.inf)
    ranks = chosen.topk(cap, dim=-1).indices
    valid_rank = columns[None, :] < requested[:, None]
    picked = ranks.masked_fill(~valid_rank[None, :, None, :], -1).sort(-1).values
    valid_cells = visible[None, :, None, :]
    if ((picked >= 0) != valid_cells).any():
        raise ValueError("有效选位长度错误")
    picked = picked.clamp_min(0)
    checked = fixed[None, :, None, :].expand(*picked.shape[:-1], -1).gather(-1, picked)
    if ((checked & valid_cells).sum(-1) != forced[None, :, None]).any():
        raise ValueError("系统、软记忆或包装位置丢失")
    result = [None] * len(cache)
    for layer, idx in zip(levels, picked, strict=True):
        result[layer] = tuple(
            z.gather(2, idx[..., None].expand(-1, z.size(1), -1, z.size(-1))) for z in cache[layer]
        )
    return result, targets, None if mask.all() else mask, positions, ids


def score_policies(model, tokenizer, prompt, views, rows, valid, eligible, qm, policies):
    soft, routed = views[False][1], views[True][1]
    total = [a + b for a, b in zip(soft, routed, strict=True)]
    goal = [s / 2 for s in total]
    lower, upper = [s // 2 for s in total], [(s + 1) // 2 for s in total]
    if any(a > b for a, b in zip(soft, routed, strict=True)):
        raise ValueError("原文视图短于全软视图")
    layers = len(model.decoder.layers)
    for method, scores, high in policies:
        mixed = method.startswith("depth_")
        lower_levels = [i for i in range(layers) if i not in high]
        lo = select_view(
            views[True], soft if mixed else lower, qm, valid, eligible, scores, lower_levels
        )
        hi = (
            views[True]
            if mixed
            else select_view(views[True], upper, qm, valid, eligible, scores, high)
        )
        actual = [
            (len(high) * a + len(lower_levels) * b) / layers
            for a, b in zip(hi[1], lo[1], strict=True)
        ]
        if actual != goal:
            raise ValueError(f"{method} 未满足逐题总 KV 预算")
        _, tokens, done = read(model, prompt, {False: lo, True: hi}, set(high), 32)
        pred = tokenizer.batch_decode(tokens.tolist(), skip_special_tokens=True)
        record(rows, method, [s.strip() for s in pred], done.tolist(), actual)
        del hi, lo


@torch.inference_mode()
def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.reference / "plan.json").read_text())
    if plan["study"] != "soft-depth":
        raise ValueError("需要逐层软记忆实验的同一批输入")
    training = plan["subset"] == "train"
    count = plan["questions"]
    paired = completed(args.reference)
    if training:
        scores = json.loads((args.reference / "summary.json").read_text())["means"]
        sensitive = sorted(range(len(scores)), key=lambda i: -scores[str(i)]["damage"])[:18]
    else:
        sensitive = plan["raw_layers"]["sensitive"]
    plan_run(
        args.output,
        {
            "study": "soft-tokens",
            "model": plan["model"],
            "checkpoint": plan["checkpoint"],
            "subset": plan["subset"],
            "questions": count,
            "reference": str(args.reference.resolve()),
            "reference_commit": plan["commit"],
            "batch": plan["batch"],
            "sensitive": sensitive,
            "max_new_tokens": 32,
        },
    )
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != [r["id"] for r in paired[: len(rows)]]:
        raise ValueError("断点与实验不一致")
    with path.open("a") as out:
        for (
            model,
            tokenizer,
            memories,
            selected,
            refs,
            items,
            prompts,
            prompt,
            views,
        ) in paired_batches(plan, paired, len(rows)):
            native(model, tokenizer, prompts, views, items)
            if not training:
                for r, ref in zip(items, refs, strict=True):
                    for mode in ["soft", "routed"]:
                        for k in ["prediction", "done", "slots"]:
                            if r["results"][mode][k] != ref["results"][mode][k]:
                                raise ValueError(f"同批次端点不同 {r['id']} {mode} {k}")
            else:
                _, tokens, done = read(model, prompt, views, set(sensitive), 32)
                answers = tokenizer.batch_decode(tokens.tolist(), skip_special_tokens=True)
                sizes = [(a + b) / 2 for a, b in zip(views[False][1], views[True][1], strict=True)]
                record(items, "sensitive", [s.strip() for s in answers], done.tolist(), sizes)
            fields = candidates(model, memories, selected, views[True], prompt)
            valid, eligible, qm, raw, score = fields
            odd = list(range(1, len(model.decoder.layers), 2))
            policies = [
                ("stride", "stride", odd),
                ("recent", "recent", odd),
                ("head_raw", raw, odd),
                ("head_pool", score, odd),
                ("shared_pool", score.mean(2, keepdim=True), odd),
                ("depth_stride", "stride", sensitive),
                ("depth_pool", score, sensitive),
            ]
            score_policies(model, tokenizer, prompt, views, items, valid, eligible, qm, policies)
            del views, prompts, prompt, memories, fields, raw, score, policies
            for r in items:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(items)
            print(f"{len(rows)}/{count} questions, {time.monotonic() - start:.1f}s", flush=True)
    finish(args.output, rows, count, start)


if __name__ == "__main__":
    main()
