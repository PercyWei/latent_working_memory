"""冻结选位后，按正确前文测量主参考答案的条件对数概率，不计停止符。"""

from functools import partial
import json
from pathlib import Path

import torch
from transformers import DynamicCache

from .alignment import policies
from .decoding import padded, position_ids
from .demand import gather_heads, prepare
from .localize import index_sets
from .musique import qa_parser, run_qa


def log_prob(model, past, mask, q, qm, lengths, answers, valid):
    cache = DynamicCache(past)
    seen = torch.cat((mask, qm), 1)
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
    return total / sizes, initial, first.argmax(-1) == targets.flatten()


def evaluate(tokenizer, model, batch, limit, seed, profile, budget):
    rows, cache, mask, q, qm, lengths, start, eligible, _, score = prepare(model, batch)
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
    for key in ["full", *assignments]:
        past = (
            cache
            if key == "full"
            else gather_heads(cache, torch.cat((start, assignments[key]), -1))
        )
        metrics = log_prob(
            model, past, mask if key == "full" else visible, q, qm, lengths, answers, valid
        )
        for r, x, y, z in zip(rows, *(x.tolist() for x in metrics), strict=True):
            r["results"][key] = {"mean_logp": x, "first_logp": y, "first_correct": z}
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
