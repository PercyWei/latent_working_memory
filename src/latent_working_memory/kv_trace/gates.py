"""冻结原文和软槽两种表示，在每组注意力输出之间插入仅供估计的门。"""

import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from latent_working_memory.v3_3_1.training.samples import _answer_ids
from .decoding import position_ids
from .runtime import finish, plan_run
from .soft import paired_batches, read
from .soft_heads import attend, evaluate_heads, finish_layer, project, schedules
from .statistics import completed, pair


def gated_hidden(decoder, prompt, views):
    """仅在 α=0 求一阶导。软视图的系数为零，无需保留其反向图。"""
    inputs = {k: (v[2], decoder.rotary_emb(prompt, v[4])) for k, v in views.items()}
    groups = decoder.layers[0].self_attn.num_key_value_groups
    gates = torch.zeros(
        len(prompt),
        len(decoder.layers),
        decoder.config.num_key_value_heads,
        device=prompt.device,
        dtype=torch.float32,
        requires_grad=True,
    )
    hidden = prompt
    for i, layer in enumerate(decoder.layers):
        qkv = project(layer, hidden)
        raw = attend(layer, qkv, views[True][0][i], inputs[True])[0]
        with torch.no_grad():
            soft = attend(layer, qkv, views[False][0][i], inputs[False])[0]
            shift = soft.float() - raw.float()
        a = gates[:, i].repeat_interleave(groups, -1)
        output = raw + (a[:, None, :, None] * shift).to(raw.dtype)
        hidden = finish_layer(layer, hidden, output)
    return decoder.norm(hidden), gates


@torch.enable_grad()
def probes(model, prompt, views, generator, reference):
    start = time.perf_counter()
    hidden, gates = gated_hidden(model.decoder, prompt, views)
    logits = model.lm_head(hidden[:, -1]).float()
    if reference is not None and not torch.equal(logits.detach().log_softmax(-1), reference):
        raise ValueError("零门的首词分布和完整原文前向不一致")
    p = logits.detach().softmax(-1)
    gradients = []
    times = []
    for _ in range(4):
        u = torch.empty_like(p).bernoulli_(0.5, generator=generator).mul_(2).sub_(1) * p.sqrt()
        z = u - p * u.sum(-1, keepdim=True)
        gradients.append(torch.autograd.grad(logits, gates, z, retain_graph=True)[0])
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    greedy = F.cross_entropy(logits, logits.detach().argmax(-1), reduction="sum")
    proxy = torch.autograd.grad(greedy, gates)[0]
    g = torch.stack(gradients)
    return [g[0].square(), g.square().mean(0), g[0].abs(), proxy.abs()], times


def teacher_inputs(model, tokenizer, items, prompts, views):
    answers = [_answer_ids(tokenizer, row["references"][0]) for row in items]
    queries = [
        torch.cat((prompt, model._embed(ids[:-1])))
        for prompt, ids in zip(prompts, answers, strict=True)
    ]
    extended = {}
    for raw, (cache, lengths, _, _, _) in views.items():
        prompt, mask = model._pad_prompts(queries, lengths)
        w = prompt.size(1)
        pos = torch.arange(max(lengths), max(lengths) + w, device=prompt.device)
        ids = position_ids(mask.long())[:, -w:] if mask is not None else pos[None]
        extended[raw] = cache, lengths, mask, pos, ids
    return prompt, extended, [model._ids(y) for y in answers]


@torch.enable_grad()
def supervised(model, prompt, views, labels):
    hidden, gates = gated_hidden(model.decoder, prompt, views)
    scores = [row[-len(y) :] for row, y in zip(hidden, labels, strict=True)]
    logits = model.lm_head(torch.cat(scores)).float()
    losses = F.cross_entropy(logits, torch.cat(labels), reduction="none")
    total = sum(v.mean() for v in losses.split([len(y) for y in labels]))
    return torch.autograd.grad(total, gates)[0].abs()


def gate_policies(path, checkpoint, exposure):
    source = json.loads((path / "plan.json").read_text())
    if (source["study"], source["checkpoint"], source["subset"]) != (
        "gate-fit",
        checkpoint,
        "train",
    ):
        raise ValueError("梯度校准对应不同的读者")
    scores = json.loads((path / "summary.json").read_text())
    if scores["pairs"] != 256:
        raise ValueError("梯度校准题数不符")
    old = json.loads((path.parent / "heads-train" / "summary.json").read_text())
    reference = schedules(old["means"], 36, 8)["global"]
    result = {"global": reference}
    for key in ("one", "four", "absolute", "greedy", "gold"):
        heads = range(8)
        values = scores["means"]
        ranked = sorted(
            ((i, j) for i in range(36) for j in heads), key=lambda x: -values[f"{x[0]}_{x[1]}"][key]
        )
        result[key] = [[h for j, h in sorted(ranked[:144]) if i == j] for i in range(36)]
        if key in ("four", "gold"):
            result["fixed_" + key] = [
                sorted([h for j, h in ranked if j == i][: len(active)])
                for i, active in enumerate(reference)
            ]
    # 两个子集取相同题量。直接使用逐题保存的原批次分数，不重新分批。
    single = completed(path.parent / "heads-train")
    probes = completed(path)
    pair(single, probes)
    ids = {r["id"] for r in single}
    seen = {
        qid for group in json.loads(exposure.read_text()).values() for qid in group["calibration"]
    }
    if not seen or not seen < ids:
        raise ValueError("末阶段的监督 QA 暴露应将校准题分成两个非空子集")
    rng = random.Random(528913)
    n = min(len(seen), len(ids - seen))
    samples = {}
    for label, pool in (("seen", seen), ("unseen", ids - seen)):
        selected = set(rng.sample(sorted(pool), n))
        samples[label] = sorted(selected)
        for method, field, rows in (("js", "damage", single), ("fisher", "four", probes)):
            records = [r["results"] for r in rows if r["id"] in selected]
            pairs = [(i, h) for i in range(36) for h in range(8)]
            pairs.sort(key=lambda item: -sum(r[f"{item[0]}_{item[1]}"][field] for r in records))
            result[f"{method}_{label}"] = [
                [h for j, h in sorted(pairs[:144]) if i == j] for i in range(36)
            ]
    return result, samples


@torch.no_grad()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--exposure", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.reference / "plan.json").read_text())
    reference = completed(args.reference)
    fit = source["subset"] == "train"
    if (
        source["study"] != "soft-depth"
        or fit != (args.calibration is None)
        or fit != (args.exposure is None)
    ):
        parser.error("需逐层实验对应的输入，训练题校准，正式题加载校准表")
    plan = {k: source[k] for k in ("model", "subset", "checkpoint", "batch", "questions")}
    plan.update(
        study="gate-fit" if fit else "gate-heads",
        reference=str(args.reference.resolve()),
        reference_commit=source["commit"],
        max_new_tokens=1 if fit else 32,
    )
    if fit:
        plan.update(seed=461503, projections=4)
        generator = torch.Generator(device="cuda").manual_seed(plan["seed"])
    else:
        policies, samples = gate_policies(args.calibration, source["checkpoint"], args.exposure)
        plan.update(
            calibration=str(args.calibration.resolve()), policies=policies, exposure_samples=samples
        )
    plan_run(args.output, plan)
    rows = []
    with (args.output / "details.jsonl").open("x") as out:
        for model, tok, memories, _, _, items, prompts, prompt, views in paired_batches(
            source, reference, 0
        ):
            eos = torch.tensor(sorted(model._stop_token_ids()), device=prompt.device)
            if fit:
                model.requires_grad_(False)
                baseline = read(model, prompt, views, range(len(model.decoder.layers)), 1)[0]
                torch.cuda.synchronize()
                grads, times = probes(model, prompt, views, generator, baseline)
                torch.cuda.synchronize()
                start = time.perf_counter()
                grads.append(supervised(model, *teacher_inputs(model, tok, items, prompts, views)))
                torch.cuda.synchronize()
                gold = time.perf_counter() - start
                stack = torch.stack(grads, -1)
                if not torch.isfinite(stack).all():
                    raise ValueError("非有限的梯度")
                for row, values in zip(items, stack.tolist(), strict=True):
                    row["results"]["seconds"] = {
                        "one": times[0] / len(items),
                        "four": times[-1] / len(items),
                        "gold": gold / len(items),
                    }
                    for i, layer in enumerate(values):
                        for j, entry in enumerate(layer):
                            row["results"][f"{i}_{j}"] = dict(
                                zip(
                                    ("one", "four", "absolute", "greedy", "gold"),
                                    entry,
                                    strict=True,
                                )
                            )
            else:
                evaluate_heads(
                    model.decoder, model.lm_head, eos, tok, prompt, views, items, policies
                )
            del memories, views, prompt, prompts
            for row in items:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            rows.extend(items)
            print(
                f"{len(rows)}/{len(reference)} questions, {time.monotonic() - t0:.1f}s", flush=True
            )
    finish(args.output, rows, len(reference), t0)


if __name__ == "__main__":
    main()
