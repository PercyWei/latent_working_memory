"""不用路由的全文记忆。只让部分层读取原文，区分其余层的内容、长度与坐标。"""

import argparse
import json
from pathlib import Path
import time

import torch

from .runtime import finish, plan_run
from .soft import check_reference, evaluate, paired_batches, schedules
from .soft_tokens import layout, select_view
from .statistics import completed


def system_view(memories, soft, qm):
    """仅系统前缀可见。物理长度缩短，提问坐标仍使用原来的软前缀长度。"""
    cache, lengths, _, _, ids = soft
    device = qm.device
    kept = [sum(kv[0][0].size(2) for kv in m.system_kv) for m in memories]
    width = max(kept)
    columns = torch.arange(width, device=device)
    valid = columns[None] >= width - torch.tensor(kept, device=device)[:, None]
    offset = max(lengths) - torch.tensor(lengths, device=device)[:, None]
    src = (columns - width + torch.tensor(kept, device=device)[:, None] + offset).clamp_min(0)
    past = [
        tuple(
            z.gather(2, src[:, None, :, None].expand(-1, z.size(1), -1, z.size(3))) for z in layer
        )
        for layer in cache
    ]
    mask = torch.cat((valid, qm), 1)
    positions = torch.arange(width, width + qm.size(1), device=device)
    return past, kept, None if mask.all() else mask, positions, ids


def assess(model, tokenizer, memories, chosen, rows, prompt, views, settings):
    soft, full = views[False], views[True]
    evaluate(model, tokenizer, prompt, views, rows, settings)
    valid, eligible, qm = layout(model, memories, chosen, full, prompt)
    quarter, half = settings["quarter"], settings["half"]
    system = system_view(memories, soft, qm)
    evaluate(
        model,
        tokenizer,
        prompt,
        {False: system, True: full},
        rows,
        {"no_doc": [], "quarter_empty": quarter, "half_empty": half},
    )
    evaluate(
        model,
        tokenizer,
        prompt,
        {False: (*system[:-1], full[-1]), True: full},
        rows,
        {"quarter_empty_raw_pos": quarter},
    )
    lower = [i for i in settings["full"] if i not in quarter]
    for method in ("stride", "recent"):
        short = select_view(full, soft[1], qm, valid, eligible, method, lower)
        evaluate(
            model,
            tokenizer,
            prompt,
            {False: short, True: full},
            rows,
            {"quarter_" + method: quarter},
        )
        del short
    k = full[0][0][0]
    mib = 2 * len(full[0]) * k.size(1) * k.size(3) * k.element_size() / 2**20
    for i, row in enumerate(rows):
        row["chunks"] = len(chosen[i])
        row["document_tokens"] = sum(map(len, memories[i].token_ids))
        for rec in row["results"].values():
            rec["prefix_mib"] = rec["slots"] * mib


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.reference / "plan.json").read_text())
    reference = completed(args.reference)
    calibration = json.loads((args.calibration / "plan.json").read_text())
    metrics = json.loads((args.calibration / "summary.json").read_text())
    profile = json.loads(args.profile.read_text())
    if (
        source["study"],
        calibration["study"],
        calibration["subset"],
        metrics["pairs"],
        source["checkpoint"],
        profile["model"],
    ) != ("soft-depth", "soft-depth", "train", 256, calibration["checkpoint"], source["model"]):
        raise ValueError("需要 #23 同一读者与配套训练校准")
    ranked = schedules(metrics["means"], profile)
    settings = {
        "soft": [],
        "full": ranked["routed"],
        "quarter": ranked["quarter"],
        "half": ranked["sensitive"],
        "transfer": ranked["head_js"][: len(ranked["quarter"])],
    }
    plan = {k: source[k] for k in ("model", "subset", "checkpoint", "batch", "questions")}
    plan.update(
        study="static-memory",
        reference=str(args.reference.resolve()),
        reference_commit=source["commit"],
        calibration=str(args.calibration.resolve()),
        raw_layers=settings,
        max_new_tokens=32,
    )
    plan_run(args.output, plan)
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if [r["id"] for r in rows] != [r["id"] for r in reference[: len(rows)]]:
        raise ValueError("续跑题目次序改变")
    first = True
    with path.open("a") as out:
        for (
            model,
            tokenizer,
            memories,
            chosen,
            refs,
            items,
            prompts,
            prompt,
            views,
        ) in paired_batches(source, reference, len(rows), expand_all=True):
            if first:
                check_reference(model, prompts, prompt, views)
                first = False
            assess(model, tokenizer, memories, chosen, items, prompt, views, settings)
            del views, prompts, prompt, memories
            for row, ref in zip(items, refs, strict=True):
                if (
                    source["subset"] != "train"
                    and row["results"]["soft"]["prediction"] != ref["results"]["soft"]["prediction"]
                ):
                    raise ValueError("全软端点出现变化")
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(items)
            print(
                f"{len(rows)}/{len(reference)} questions, {time.monotonic() - t0:.1f}s", flush=True
            )
    finish(args.output, rows, len(reference), t0)


if __name__ == "__main__":
    main()
