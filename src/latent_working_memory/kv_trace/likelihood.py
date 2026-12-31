"""冻结选位后，按正确前文测量主参考答案的条件对数概率，不计停止符。"""

from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool1d
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .alignment import policies
from .decoding import padded, position_ids
from .demand import gather_heads, prepare, prefix_attention, question_mask
from .localize import index_sets
from .musique import qa_parser, run_qa
from .phases import instruction_ids


@contextmanager
def observe_read(name, profile):
    selected = set(profile["control"] + profile["sensitive"])
    observations = {}
    backend = "flash_attention_2"
    original = ALL_ATTENTION_FUNCTIONS[backend]

    def observe(module, query, key, value, attention_mask, **settings):
        i = module.layer_idx
        if name == "head" or i in selected:
            observations[i] = (module, query, key)
        return original(module, query, key, value, attention_mask, **settings)

    if name in ("head", "full", "head_swap_sensitive", "head_swap_control"):
        ALL_ATTENTION_FUNCTIONS[backend] = observe
    try:
        yield observations
    finally:
        ALL_ATTENTION_FUNCTIONS[backend] = original


def visible_loss(records, compact, parts, native, rotated, profile):
    """同一原配前向，按查询阶段统计被移出的位置在原文上占多少概率。"""
    result = {}
    for part, valid in parts.items():
        total = 0
        document = {}
        for i, (module, q, k) in records.items():
            weight = prefix_attention(module, q, k, compact, valid)
            document[i] = weight[:, :, -native.size(-1) :]
            total = total + document[i].sum((1, 2))
        for role in ("control", "sensitive"):
            removed = 0
            for i in profile[role]:
                kept = (native[i].unsqueeze(-1) == rotated[i].unsqueeze(-2)).any(-1)
                removed = removed + (document[i] * ~kept).sum((1, 2))
            result[role + "_" + part] = removed / total
    return result


def trace_cost(records, cache, dense, qm, eligible, native, rotated, raw, score, profile):
    if not records:
        return {}
    losses = {}
    for role in ("control", "sensitive"):
        levels = profile[role]
        deltas = []
        for i in levels:
            module, q, k = records[i]
            full = torch.cat((cache[i][0], k[:, :, -qm.size(1) :]), 2)
            weight = prefix_attention(module, q, full, dense, qm).masked_fill_(
                ~eligible[:, None], 0.0
            )
            pooled = avg_pool1d(weight, 5, stride=1, padding=2).masked_fill_(
                ~eligible[:, None], 0.0
            )
            delta = [
                (w.gather(-1, native[i]) - w.gather(-1, rotated[i])).sum((1, 2))
                for w in (weight, pooled)
            ]
            deltas.append(torch.stack(delta))
        a, b = torch.stack(deltas).sum(0)
        losses[role + "_raw"] = a / raw.sum((0, 2, 3))
        losses[role + "_pooled"] = b / score.sum((0, 2, 3))
    return losses


def log_prob(model, past, mask, q, qm, lengths, answers, valid, name, profile):
    cache = DynamicCache(past)
    seen = torch.cat((mask, qm), 1)
    with observe_read(name, profile) as records:
        first = (
            model(
                input_ids=q,
                attention_mask=seen,
                position_ids=lengths[:, None] + position_ids(qm),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )
    # 先按贪心生成的同一前向取得首词分布。首词以后的每个答案词只依赖真实前缀。
    sizes = valid.sum(1)
    targets = answers.gather(1, (answers.size(1) - sizes)[:, None])
    initial = first.log_softmax(-1).gather(1, targets).squeeze(1)
    end = lengths + qm.sum(1)
    hidden = model.model(
        input_ids=answers,
        attention_mask=torch.cat((seen, valid), 1),
        position_ids=end[:, None] + position_ids(valid),
        past_key_values=cache,
        use_cache=True,
    ).last_hidden_state
    pred = valid[:, :-1].bool()
    total = initial.clone()
    if pred.any():
        logits = model.lm_head(hidden[:, :-1][pred]).float()
        later = logits.log_softmax(-1).gather(1, answers[:, 1:][pred][:, None])
        # 用每题位置还原连续答案里的贡献，避免不确定的原子加法。
        terms = torch.zeros_like(valid[:, :-1], dtype=torch.float32)
        terms[pred] = later.flatten()
        total += terms.sum(1)
    if not torch.isfinite(total).all():
        raise ValueError("参考答案概率非有限")
    return (total / sizes, initial, first.argmax(-1) == targets.flatten()), records


def evaluate(tokenizer, model, batch, limit, seed, profile, budget):
    rows, cache, mask, q, qm, lengths, start, eligible, raw, score = prepare(model, batch)
    head, shift, shared = index_sets(score, eligible, budget)
    assignments = {
        k: v
        for k, v in policies(head, shift, shared, profile)
        if k in ("head", "head_swap", "head_swap_sensitive", "head_swap_control", "layer")
    }
    ids = tokenizer([r["references"][0].strip() for r in rows], add_special_tokens=False).input_ids
    answers, valid = padded(ids)
    if not all(0 < len(s) <= limit for s in ids):
        raise ValueError("参考答案长度超出预定范围")
    for row, s in zip(rows, ids, strict=True):
        row["answer_tokens"] = len(s)
    visible = mask.new_ones((len(rows), start.size(-1) + budget))
    dense, compact = question_mask(mask, qm), question_mask(visible, qm)
    tail = torch.tensor(instruction_ids(tokenizer), device=q.device)
    if (q[:, -len(tail) :] != tail).any() or (qm.sum(1) <= len(tail)).any():
        raise ValueError("问题阶段或末尾固定指令与预期不同")
    j = torch.arange(qm.size(1), device=q.device) - qm.size(1)
    parts = {
        "removed": qm,
        "question": qm * (j < -len(tail)),
        "template": qm * ((j >= -len(tail)) & (j < -1)),
        "last": qm * (j == -1),
    }
    for key in ["full", *assignments]:
        past = (
            cache
            if key == "full"
            else gather_heads(cache, torch.cat((start, assignments[key]), -1))
        )
        metrics, observed = log_prob(
            model,
            past,
            mask if key == "full" else visible,
            q,
            qm,
            lengths,
            answers,
            valid,
            key,
            profile,
        )
        for r, x, y, z in zip(rows, *(x.tolist() for x in metrics), strict=True):
            r["results"][key] = {"mean_logp": x, "first_logp": y, "first_correct": z}
        costs = trace_cost(observed, cache, dense, qm, eligible, head, shift, raw, score, profile)
        if key == "head":
            costs.update(visible_loss(observed, compact, parts, head, shift, profile))
        for field, data in costs.items():
            if not torch.isfinite(data).all():
                raise ValueError("反事实评分非有限")
            for r, value in zip(rows, data.tolist(), strict=True):
                r["results"][key][field] = value
        del observed, past
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    args.profile = json.loads(args.profile.read_text())
    if (args.split, args.prompt, args.budget, args.limit, args.model) != (
        "dev",
        "short",
        64,
        32,
        args.profile["model"],
    ):
        raise ValueError("似然实验需沿用完整主实验设置")
    run_qa(args, "likelihood", partial(evaluate, budget=args.budget, profile=args.profile))


if __name__ == "__main__":
    main()
