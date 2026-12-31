"""在固定的 v3.3.1 读者中按层选择软记忆或带原文的视图。原始路由只读复用。"""

import argparse
import json
from pathlib import Path
import time

import torch
from transformers import DynamicCache

from latent_working_memory.v3_3_1.evaluation._common import load_eval_model
from latent_working_memory.v3_3_1.evaluation.qa_documents import musique_batches
from latent_working_memory.v3_3_1.exploration.loop_and_reader_probe._common import (
    adaptive_chunks,
    iter_probe_batches,
    load_source,
)
from .decoding import position_ids
from .localize import js_divergence
from .musique import examples, record
from .runtime import finish, plan_run


def assemble_view(model, prompts, memories, expanded, levels):
    """先按层切出需要的预填状态，再对其拼接、旋转和补齐。"""
    contexts = model._prefill_views([m.without_expanded() for m in memories], expanded)
    sizes = [
        [unit[0][0].size(2) for unit in view.units[len(memory.system_kv) :]]
        for view, memory in zip(contexts, memories, strict=True)
    ]
    depth = len(model.decoder.layers)
    if len(levels) < depth:
        for view in contexts:
            view.units[:] = [tuple(unit[i] for i in levels) for unit in view.units]
    cache, lengths = model._pad_contexts(contexts)
    if len(levels) < depth:
        selected = [None] * depth
        for i, pair in zip(levels, cache, strict=True):
            selected[i] = pair
        cache = selected
    prompt, mask = model._pad_prompts(prompts, lengths)
    width = prompt.size(1)
    positions = torch.arange(max(lengths), max(lengths) + width, device=model.device)
    if mask is None or mask.all():
        mask = None
        ids = positions[None]
    else:
        ids = position_ids(mask.long())[:, -width:]
    return prompt, (cache, lengths, mask, positions, ids), sizes


def prepare_views(model, batch, memories, selected):
    prompts = [model._question(sample["question_ids"]) for _, _, sample in batch]
    views = {}
    sizes = {}
    for use_raw, expanded in [(False, [set() for _ in batch]), (True, selected)]:
        prompt, views[use_raw], sizes[use_raw] = assemble_view(
            model, prompts, memories, expanded, range(len(model.decoder.layers))
        )
    growth = [
        [b - a for a, b in zip(soft, raw, strict=True)]
        for soft, raw in zip(sizes[False], sizes[True], strict=True)
    ]
    return prompts, prompt, views, growth


def read(model, prompt, views, raw_layers, limit):
    eos = torch.tensor(sorted(model._stop_token_ids()), device=prompt.device)
    return read_layers(model.decoder, model.lm_head, eos, prompt, views, raw_layers, limit)


def read_layers(decoder, lm_head, eos, prompt, views, raw_layers, limit):
    """两种紧凑前缀长度各自决定每层的 RoPE 位置、padding 和物理缓存长度。"""
    use = [i in raw_layers for i in range(len(decoder.layers))]
    past = DynamicCache(views[raw][0][i] for i, raw in enumerate(use))
    state = {raw: views[raw][2:] for raw in set(use)}
    generated = []
    done = torch.zeros(len(prompt), dtype=torch.bool, device=prompt.device)
    hidden = prompt
    for step in range(limit):
        inputs = {}
        for raw, (mask, positions, ids) in state.items():
            if step:
                if mask is not None:
                    mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                positions = positions[-1:] + 1
                ids = ids[:, -1:] + 1
                state[raw] = (mask, positions, ids)
            inputs[raw] = dict(
                attention_mask=mask,
                position_ids=ids,
                cache_position=positions,
                position_embeddings=decoder.rotary_emb(hidden, ids),
            )
        for layer, raw in zip(decoder.layers, use, strict=True):
            hidden = layer(hidden, past_key_values=past, use_cache=True, **inputs[raw])
        logits = lm_head(decoder.norm(hidden)[:, -1])
        if step == 0:
            first = logits.float().log_softmax(-1)
        next_id = logits.argmax(-1).masked_fill(done, eos[0])
        generated.append(next_id)
        done |= torch.isin(next_id, eos)
        if done.all():
            break
        hidden = decoder.embed_tokens(next_id[:, None])
    return first, torch.stack(generated, 1), done


def check_reference(model, prompts, prompt, views):
    """每次新运行先核对两个端点与原生 reader 的逐 token 结果，防止错用长度或 LoRA。"""
    eos = model._stop_token_ids()
    for raw in (False, True):
        cache, lengths = views[raw][:2]
        standard = model._greedy_decode_batch(prompts, 8, eos, DynamicCache(cache), lengths)
        _, tokens, _ = read(model, prompt, views, range(len(cache)) if raw else (), 8)
        for generated, (expected, _, _) in zip(tokens.tolist(), standard, strict=True):
            if generated[: len(expected)] != expected:
                raise ValueError(f"按层读取与 v3.3.1 的端点不符，展开状态 {raw}")
    print(f"v3.3.1 端点逐 token 一致，首批 {len(prompts)} 题，最多 8 token", flush=True)


def calibrate(model, prompt, views, rows):
    all_layers = set(range(len(model.decoder.layers)))
    full = read(model, prompt, views, all_layers, 1)[0]
    soft = read(model, prompt, views, (), 1)[0]
    original = js_divergence(full, soft)
    scores = []
    for i in range(len(all_layers)):
        remove = read(model, prompt, views, all_layers - {i}, 1)[0]
        add = read(model, prompt, views, {i}, 1)[0]
        scores.append(
            torch.stack((js_divergence(full, remove), original - js_divergence(full, add)), 1)
        )
    metrics = torch.stack(scores, dim=1)
    if not torch.isfinite(metrics).all():
        raise ValueError("换层校准分数非有限")
    for row, stats in zip(rows, metrics.tolist(), strict=True):
        for i, (damage, gain) in enumerate(stats):
            row["results"][str(i)] = {"damage": damage, "gain": gain}


def schedules(calibration, profile):
    layers = len(calibration)
    half = layers // 2
    by_damage = sorted(range(layers), key=lambda i: -calibration[str(i)]["damage"])
    by_gain = sorted(range(layers), key=lambda i: -calibration[str(i)]["gain"])
    return {
        "soft": [],
        "routed": list(range(layers)),
        "sensitive": by_damage[:half],
        "control": by_damage[half:],
        "gain": by_gain[:half],
        "first": list(range(half)),
        "last": list(range(half, layers)),
        "middle": list(range(half // 2, half // 2 + half)),
        "even": list(range(0, layers, 2)),
        "odd": list(range(1, layers, 2)),
        "head_js": profile["shift_js_rank"][:half],
        "head_mass": profile["shift_mass_rank"][:half],
        "quarter": by_damage[: layers // 4],
        "three_quarters": by_damage[: layers * 3 // 4],
    }


def evaluate(model, tokenizer, prompt, views, rows, settings):
    layers = len(model.decoder.layers)
    for name, levels in settings.items():
        if len(set(levels)) != len(levels) or not set(levels) <= set(range(layers)):
            raise ValueError("非法展开层集合")
        _, tokens, done = read(model, prompt, views, set(levels), 32)
        answers = tokenizer.batch_decode(tokens.tolist(), skip_special_tokens=True)
        slots = [
            (a * (layers - len(levels)) + b * len(levels)) / layers
            for a, b in zip(views[False][1], views[True][1], strict=True)
        ]
        record(rows, name, [s.strip() for s in answers], done.tolist(), slots)


def equal_budget_blocks(model, tokenizer, prompts, memories, rows, growth):
    """按原路由顺序保留前若干块。只在跨过目标预算的两个相邻前缀之间做期望配平。"""
    lower, upper = [], []
    for row, delta in zip(rows, growth, strict=True):
        trace = row["activation_order"]
        goal = sum(delta) / 2
        if goal == 0:
            lower.append(set())
            upper.append(set())
            row["upper_probability"] = 0.0
            continue
        running = 0
        for i, j in enumerate(trace):
            after = running + delta[j]
            if min(running, after) <= goal <= max(running, after) and after != running:
                lower.append(set(trace[:i]))
                upper.append(set(trace[: i + 1]))
                row["upper_probability"] = (goal - running) / (after - running)
                break
            running = after
        else:
            raise ValueError("没有覆盖目标预算的路由前缀")
    eos = model._stop_token_ids()
    for name, sets in [("block_before", lower), ("block_after", upper)]:
        contexts = model._prefill_views([m.without_expanded() for m in memories], sets)
        past, lengths = model._pad_contexts(contexts)
        generations = model._greedy_decode_batch(prompts, 32, eos, DynamicCache(past), lengths)
        ids = [x[0] for x in generations]
        pred = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in pred], [x[-1] in eos for x in ids], lengths)
        del past
    for row in rows:
        stats = row["results"]
        p = row["upper_probability"]
        mixture = {
            k: (1 - p) * stats["block_before"][k] + p * stats["block_after"][k]
            for k in ("f1", "em", "done", "slots")
        }
        if abs(mixture["slots"] - stats["sensitive"]["slots"]) > 1e-6:
            raise ValueError("按块与按层的期望预算不符")
        stats["block_matched"] = mixture


def training_batches(args, checkpoint, inputs, device):
    model, tokenizer, config, step = load_eval_model(checkpoint["path"], device, ("stage_b",))
    if step != checkpoint["step"] or config.model.fine_prefill_answer != "s_chain":
        raise ValueError("校准读者配置错误")
    for batch in musique_batches(enumerate(inputs), args, tokenizer, config):
        samples = [s for _, _, s in batch]
        slots = model.encode_chunks_batch([s["chunks"] for s in samples])
        memories = model.prefill_memory_batch(samples, slots)
        yield model, tokenizer, batch, memories
        del slots, memories


def paired_batches(plan, paired, offset, expand_all=False):
    args = argparse.Namespace(batch_size=plan["batch"])
    device = torch.device("cuda:0")
    training = plan["subset"] == "train"
    if training:
        args.max_tokens = plan["max_tokens"]
        data = examples(Path(plan["source"]), "train", plan["seed"], plan["questions"])
        work = training_batches(args, plan["checkpoint"], data, device)
    else:
        summary, details, _ = load_source(Path(plan["source"]))
        if summary["checkpoint"] != plan["checkpoint"]:
            raise ValueError("原始轨迹的读者变更")
        indices = {r["index"] for r in paired}
        work = iter_probe_batches(summary, details, indices, args.batch_size, device)
    cursor = 0
    for model, tokenizer, batch, memories in work:
        refs = paired[cursor : cursor + len(batch)]
        cursor += len(batch)
        if cursor <= offset:
            continue
        selected, items = [], []
        for (i, r, sample), ref in zip(batch, refs, strict=True):
            if (r["id"], i, r["question"]) != (ref["id"], ref["index"], ref["question"]):
                raise ValueError("样本顺序或问题改变")
            if training or expand_all:
                group = set(range(len(sample["chunks"])))
            else:
                group = set(adaptive_chunks(details[i]))
            if not expand_all and sorted(group) != ref["expanded"]:
                raise ValueError("路由改变")
            selected.append(group)
            answers = [r["answer"], *r["answer_aliases"]] if training else ref["references"]
            item = {
                "id": ref["id"],
                "index": i,
                "question": r["question"],
                "references": answers,
                "results": {},
            }
            if "document_id" in ref:
                item.update(document_id=ref["document_id"], longbench_subset=plan["subset"])
            items.append(item)
        prompts, prompt, views, _ = prepare_views(model, batch, memories, selected)
        yield model, tokenizer, memories, selected, refs, items, prompts, prompt, views
        del views, prompts, prompt, memories


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument(
        "--subset",
        choices=["train", "musique_dev", "musique-dev-ext", "hotpotqa", "2wikimqa"],
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    training = args.subset == "train"
    device = torch.device("cuda:0")
    model_name = "Qwen3-4B-Instruct-2507"
    plan = {
        "study": "soft-depth",
        "model": model_name,
        "source": str(args.source.resolve()),
        "subset": args.subset,
        "batch": args.batch_size,
        "max_new_tokens": 1 if training else 32,
    }
    if training:
        if args.checkpoint is None or args.calibration or args.profile:
            raise ValueError("校准需要给定 #23 checkpoint")
        inputs = examples(args.source, "train", 91301, 256)
        args.max_tokens = 32768
        checkpoint = {"path": str(args.checkpoint.resolve()), "step": 1600, "stage": "stage_b"}
        count = len(inputs)
        plan.update(seed=91301, checkpoint=checkpoint, max_tokens=args.max_tokens)
        work = training_batches(args, checkpoint, inputs, device)
    else:
        if args.checkpoint or not args.calibration or not args.profile:
            raise ValueError("评估需要两种校准，checkpoint 从原始路由记录读取")
        summary, details, _ = load_source(args.source)
        source_set = summary["inputs"]["dataset_id"]
        if args.subset in ("hotpotqa", "2wikimqa"):
            if summary["benchmark"] != "longbench_qa":
                raise ValueError("需要 LongBench 的路由记录")
            indices = {r["index"] for r in details if r["group"] == args.subset}
        else:
            if args.subset != source_set or summary["benchmark"] != "musique":
                raise ValueError("MuSiQue 评估输入不符")
            indices = set(range(len(details)))
        count = len(indices)
        if count != (200 if summary["benchmark"] == "longbench_qa" else 2417):
            raise ValueError("需要完整评估集")
        profile = json.loads(args.profile.read_text())
        previous = json.loads((args.calibration / "plan.json").read_text())
        calibration = json.loads((args.calibration / "summary.json").read_text())
        if (
            previous["subset"] != "train"
            or previous["checkpoint"] != summary["checkpoint"]
            or calibration["pairs"] != previous["questions"]
            or profile["model"] != model_name
        ):
            raise ValueError("校准条件与读者不符")
        policies = schedules(calibration["means"], profile)
        plan.update(
            checkpoint=summary["checkpoint"],
            raw_layers=policies,
            calibration=str(args.calibration.resolve()),
            profile=profile,
        )
        work = iter_probe_batches(summary, details, indices, args.batch_size, device)
    plan_run(args.output, {**plan, "questions": count})
    path = args.output / "details.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    seen = {r["index"]: r["id"] for r in rows}
    verified = False
    with path.open("a") as out:
        for model, tokenizer, batch, memories in work:
            if all(seen.get(i) == r["id"] for i, r, _ in batch):
                continue
            if any(i in seen for i, _, _ in batch):
                raise ValueError("断点必须是相同输入的完整批次")
            selected = [
                set(range(len(s["chunks"]))) if training else set(adaptive_chunks(details[i]))
                for i, _, s in batch
            ]
            items = []
            for (i, r, s), expanded in zip(batch, selected, strict=True):
                item = {
                    "index": i,
                    "id": r["id"],
                    "question": r["question"],
                    "chunks": len(s["chunks"]),
                    "expanded": sorted(expanded),
                    "tokens": sum(len(c.token_ids) for c in s["chunks"]),
                    "results": {},
                }
                if not training:
                    item["references"] = details[i]["references"]
                    item["activation_order"] = list(
                        dict.fromkeys(
                            j for group in details[i]["adaptive_expand_expansions"] for j in group
                        )
                    )
                    if summary["benchmark"] == "longbench_qa":
                        item.update(
                            document_id=details[i]["document_id"], longbench_subset=args.subset
                        )
                items.append(item)
            t_prep = time.monotonic()
            prompts, prompt, views, growth = prepare_views(model, batch, memories, selected)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t_prep
            for item in items:
                item["prepare_both_views_s_per_question"] = elapsed / len(items)
            if not verified:
                check_reference(model, prompts, prompt, views)
                verified = True
            if training:
                calibrate(model, prompt, views, items)
            else:
                evaluate(model, tokenizer, prompt, views, items, policies)
                k, v = views[False][0][0]
                bytes_per_slot = sum(
                    z.size(1) * z.size(3) * z.element_size() for z in [k, v]
                ) * len(model.decoder.layers)
                del k, v
            del prompt, views
            if not training:
                equal_budget_blocks(model, tokenizer, prompts, memories, items, growth)
                for item in items:
                    for stat in item["results"].values():
                        stat["prefix_mib"] = stat["slots"] * bytes_per_slot / 2**20
            del prompts, memories
            for item in items:
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(items)
            print(f"{len(rows)}/{count} questions, {time.monotonic() - t0:.1f}s", flush=True)
    finish(args.output, rows, count, t0)


if __name__ == "__main__":
    main()
