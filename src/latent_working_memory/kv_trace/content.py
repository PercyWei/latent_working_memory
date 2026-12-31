"""在原文层不变时，用等长的参照块检验软记忆里的文档信息。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import time

import torch

from latent_working_memory.v3_3_1.evaluation.qa_documents import musique_batches
from .musique import examples
from .runtime import finish, plan_run
from .soft import assemble_view, evaluate, paired_batches
from .statistics import completed


def reference_blocks(model, tokenizer, documents, calibration):
    args = argparse.Namespace(batch_size=8, max_tokens=calibration["max_tokens"])
    blocks = []
    for batch in musique_batches(enumerate(documents), args, tokenizer, model.config):
        samples = [sample for _, _, sample in batch]
        slots = model.encode_chunks_batch([s["chunks"] for s in samples])
        memories = model.prefill_memory_batch(samples, slots)
        for memory in memories:
            blocks.extend(memory.coarse_kv)
    average = tuple(
        tuple(
            torch.stack(values).mean(0, dtype=torch.float32).bfloat16()
            for values in zip(*pairs, strict=True)
        )
        for pairs in zip(*blocks, strict=True)
    )
    return blocks, average


def substitute(memory, key, other, average):
    own = memory.coarse_kv
    if key == "donor":
        blocks = other
    elif key == "mean":
        blocks = [average] * len(own)
    elif key == "roll":
        blocks = own[1:] + own[:1]
    else:
        index = {"mean_key": 0, "mean_value": 1}[key]
        blocks = [
            tuple(
                (fixed[0], pair[1]) if index == 0 else (pair[0], fixed[1])
                for pair, fixed in zip(block, average, strict=True)
            )
            for block in own
        ]
    return replace(memory, coarse_kv=blocks)


def assess(model, tokenizer, prompts, prompt, memories, views, rows, settings, bank, seed):
    blocks, average = bank
    donors = []
    for row, memory in zip(rows, memories, strict=True):
        idx = random.Random(seed + row["index"]).sample(range(len(blocks)), len(memory.coarse_kv))
        row["donor_blocks"] = idx
        donors.append([blocks[j] for j in idx])
    evaluate(model, tokenizer, prompt, views, rows, settings)
    low = [i for i in range(len(model.decoder.layers)) if i not in settings["quarter"]]
    for key in ("mean", "donor", "roll", "mean_key", "mean_value"):
        changed = [
            substitute(memory, key, donor, average)
            for memory, donor in zip(memories, donors, strict=True)
        ]
        _, soft, _ = assemble_view(model, prompts, changed, [set() for _ in changed], low)
        if soft[1] != views[False][1] or not torch.equal(soft[-1], views[False][-1]):
            raise ValueError(f"软记忆长度或问题坐标改变 {key}")
        policies = {key: settings["quarter"]}
        if key in ("mean", "donor"):
            policies["half_" + key] = settings["half"]
        evaluate(model, tokenizer, prompt, {True: views[True], False: soft}, rows, policies)
        del soft


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.reference / "plan.json").read_text())
    reference = completed(args.reference)
    if plan["study"] != "static-memory":
        raise ValueError("需要 #23 无路由全文预填的结果")
    path = Path(plan["reference"])
    source = json.loads((path / "plan.json").read_text())
    original = completed(path)
    calibration = Path(plan["calibration"])
    training = json.loads((calibration / "plan.json").read_text())
    exclude = {r["id"] for r in completed(calibration)}
    seed = 252307
    pool = examples(Path(training["source"]), "train", seed, 64)
    docs = [r for r in pool if r["id"] not in exclude][:32]
    if len(docs) != 32 or {r["id"] for r in docs} & {x["id"] for x in reference}:
        raise ValueError("训练参照与当前样本重叠或不足")
    settings = {key: plan["raw_layers"][key] for key in ("quarter", "half")}
    if not set(settings["quarter"]) < set(settings["half"]):
        raise ValueError("两种原文层安排应嵌套")
    plan_run(
        args.output,
        dict(
            study="soft-content",
            model=plan["model"],
            checkpoint=plan["checkpoint"],
            subset=plan["subset"],
            reference=str(args.reference.resolve()),
            reference_commit=plan["commit"],
            batch=plan["batch"],
            questions=len(reference),
            max_new_tokens=32,
            seed=seed,
            raw_layers=settings,
            donor_ids=[d["id"] for d in docs],
        ),
    )
    output = args.output / "details.jsonl"
    rows = [json.loads(s) for s in output.read_text().splitlines()] if output.exists() else []
    if [r["id"] for r in rows] != [r["id"] for r in reference[: len(rows)]]:
        raise ValueError("续跑问题次序改变")
    bank = None
    with output.open("a") as out:
        for model, tok, memories, _, refs, items, prompts, prompt, views in paired_batches(
            source, original, len(rows), expand_all=True
        ):
            if bank is None:
                bank = reference_blocks(model, tok, docs, training)
                print(f"{len(docs)} 个训练文档，{len(bank[0])} 个参照块")
            assess(model, tok, prompts, prompt, memories, views, items, settings, bank, seed)
            del views, prompts, prompt, memories
            for item, ref in zip(items, refs, strict=True):
                old = reference[len(rows)]
                if old["id"] != ref["id"]:
                    raise ValueError("原文预填问题次序改变")
                for name in settings:
                    for k in ("prediction", "done", "slots"):
                        if item["results"][name][k] != old["results"][name][k]:
                            raise ValueError(f"原文预填端点不同 {name} {k} {ref['id']}")
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                rows.append(item)
            out.flush()
            print(
                f"{len(rows)}/{len(reference)} questions, {time.monotonic() - t0:.1f}s", flush=True
            )
    finish(args.output, rows, len(reference), t0)


if __name__ == "__main__":
    main()
