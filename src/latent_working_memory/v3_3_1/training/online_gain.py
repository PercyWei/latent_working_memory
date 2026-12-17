"""Stage B 与 Stage C Dense Hard 的在线展开收益监督。"""

from dataclasses import replace
import random

import torch
from torch.nn import functional as F

from ..losses import answer_loss, routing_kl, stage_b_loss


@torch.no_grad()
def expansion_gains(quality, cost):
    """第 t 轮的最大后续净收益。终止轮只提供回答质量，没有停机标签。"""
    rounds = torch.arange(len(quality), device=quality.device)
    utility = quality.float() - cost * rounds
    best_future = utility[1:].flip(0).cummax(0).values.flip(0)
    return best_future - utility[:-1]


def online_qa_loss(model, sample, coarse, memory, metrics):
    """用同一条硬展开轨迹监督路由、停机和作答。训练和验证均不以 M9 截断轨迹。"""
    cfg = model.config
    objective = cfg.training.objective
    expansion = cfg.model.expansion
    evidence = sample["evidence"]
    if not evidence or len(set(evidence)) != len(evidence) or any(
        j < 0 or j >= len(sample["chunks"]) for j in evidence
    ):
        raise ValueError("online QA requires distinct in-range gold evidence chunks")
    if memory is None:
        memory = model.prefill_memory(sample["chunks"], sample.get("system_ids", ()), coarse)
    else:
        memory = replace(memory, expanded_kv=memory.expanded_kv.copy())

    targets = model._ids(sample["answer_ids"])
    answer_inputs = model._embed(targets[:-1])
    prefix, z = model._question(sample["question_ids"]), None
    expanded = set()
    routes, halts, quality = [], [], []
    p_self = sample.get("self_probability", 0.0)
    for t in range(expansion.max_rounds):
        remaining = [j for j in evidence if j not in expanded]
        terminal = not remaining or t + 1 == expansion.max_rounds
        prefix = model._latent_prefix(prefix, z)
        # 因果注意力。答案仅追加到本轮后缀，跨轮传递的 prefix 和 z 均不含答案。
        suffix = torch.cat((prefix, answer_inputs))
        z, scores, hidden = model._decision_states(
            memory, expanded, suffix, len(prefix), use_latent=True, halt_only=terminal,
        )
        added = ()
        if not terminal:
            if sample.get("self_expand") or (p_self and random.random() < p_self):
                added = model._select(memory, expanded, scores)
            else:
                added = [j for j in remaining if model._permitted(memory, expanded, j)][:1]

        # 最后一个 latent 预测首个答案 token。中间轮只保留严格匹配信号（含 EOS）。
        supervised = t == 0 or not added
        with torch.set_grad_enabled(supervised and torch.is_grad_enabled()):
            logits = model.lm_head(hidden[0, len(prefix) - 1:])
            quality.append(logits.detach().argmax(-1).eq(targets).all())
            if supervised:
                answer = answer_loss(logits, targets)
                if cfg.stage == "stage_c":
                    answer = answer / len(targets)
                if t == 0:
                    r0_answer = answer
            del logits

        if not added:
            break
        routes.append(routing_kl(scores, remaining, sample.get("loo_scores"), objective.loo_temperature))
        halts.append(model.m9(z)[0])
        expanded.update(added)

    if metrics is not None:
        metrics["ans_loss"] = answer.detach()
        metrics["r0_answer_loss"] = r0_answer.detach()
    if not halts:
        return answer

    gains = expansion_gains(torch.stack(quality), objective.halt_expand_cost)
    halt_logits = torch.stack(halts).float()
    halt = F.binary_cross_entropy_with_logits(halt_logits, (gains <= 0).float(), weight=gains.abs())
    route = torch.stack(routes).mean()
    if metrics is not None:
        metrics["route_loss"] = route.detach()
        metrics["halt_loss"] = halt.detach()
        metrics["r0_gain"] = gains[0]
        metrics["r0_positive_gain"] = (gains[0] > 0).float()
        if not model.training:
            metrics["gains"] = gains
            metrics["stops"] = halt_logits.detach().sigmoid() >= expansion.halt_threshold
    return stage_b_loss(answer + objective.r0_answer_weight * r0_answer, route, halt, objective)
