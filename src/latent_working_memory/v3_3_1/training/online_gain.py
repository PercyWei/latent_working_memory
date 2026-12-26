"""Stage B 与 Stage C 的在线展开收益监督。"""

import random

import torch
from torch.nn import functional as F

from ..losses import answer_nll, collaborative_qa_loss, expansion_gains, routing_loss
from .continuous_gain import can_expand_after_coverage, saturated_quality


def _prefill_teacher_evidence(model, memory, evidence, first):
    """R0 后预填教师轨迹能用到的原文块，不推进实际展开状态。"""
    cfg = model.config
    limit = min(len(evidence), cfg.model.expansion.max_rounds - 1, cfg.compute.max_cached_expanded)
    order = [first]
    planned = {first}
    while len(order) < limit:
        added = model._teacher_step(memory, planned, evidence)
        if not added:
            break
        order.extend(added)
        planned.update(added)
    if len(order) > 1:
        model._prefill_expanded(memory, order)


def online_qa_loss(model, sample, coarse, memory, metrics):
    """用同一条硬展开轨迹监督路由、停机和作答。训练和验证均不以 M9 截断轨迹。"""
    if not model._has_latent_controller:
        raise RuntimeError("online_qa_loss requires a latent controller")
    cfg = model.config
    objective = cfg.training.objective
    continuous = cfg.training.continuous_gain
    expansion = cfg.model.expansion
    evidence = sample["evidence"]
    if not evidence or len(set(evidence)) != len(evidence) or any(
        j < 0 or j >= len(sample["chunks"]) for j in evidence
    ):
        raise ValueError("online QA requires distinct in-range gold evidence chunks")
    memory = model._training_memory(sample, coarse, memory)
    loop_mode = model._loop_prefill_mode()
    answer_mode = model._answer_prefill_mode()
    same_mode = loop_mode == answer_mode
    answer_memory = memory if same_mode else memory.without_expanded()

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
        # R0 尚未展开，后续仅在两阶段视图相同时合并决策和答案前向。
        combined = same_mode or t == 0
        suffix = torch.cat((prefix, answer_inputs)) if combined else prefix
        detach_fine = (
            loop_mode == "s_chain" and bool(expanded) and torch.is_grad_enabled()
            and not (same_mode and terminal)
        )
        z, scores, hidden = model._decision_states(
            memory, expanded, suffix, len(prefix), halt_only=terminal,
            detach_fine=detach_fine,
        )
        added = ()
        if not terminal:
            if sample.get("self_expand") or (p_self and random.random() < p_self):
                added = model._select(memory, expanded, scores)
            else:
                added = model._teacher_step(memory, expanded, remaining, scores=scores)

        # 两版共享同一条硬轨迹。中间轮的质量不回传，R0 和终轮复用答案 NLL。
        supervised = t == 0 or not added
        with torch.set_grad_enabled(supervised and torch.is_grad_enabled()):
            if supervised and (not combined or detach_fine):
                # 预算耗尽也会提前结束轨迹，需为终轮作答重建带梯度的原文 KV。
                logits, _ = model._answer_predictions(answer_memory, expanded, prefix, targets)
            elif combined:
                logits = model.lm_head(hidden[0, len(prefix) - 1:])
            else:
                logits = model._predict(model._view(answer_memory, expanded, mode=answer_mode), prefix, targets)
            exact = logits.detach().argmax(-1).eq(targets).all()
            if supervised or continuous:
                nll = answer_nll(logits, targets)
            quality.append(saturated_quality(exact, nll, len(targets)) if continuous else exact)
            if supervised:
                answer = nll / len(targets) if cfg.stage == "stage_c" else nll
                if t == 0:
                    r0_answer = answer
            del logits

        if not added:
            break
        # B 只在纯教师阶段预填，C 在采样时已为整道题确定是否走教师轨迹。
        if (
            t == 0 and continuous and model.training and torch.is_grad_enabled()
            and loop_mode == answer_mode == "independent"
            and not p_self and not sample.get("self_expand")
            and objective.router_teacher_order == "evidence"
        ):
            _prefill_teacher_evidence(model, memory, evidence, added[0])
        routes.append(
            routing_loss(
                scores, remaining, objective.router_loss, sample.get("loo_scores"), objective.loo_temperature,
            )
        )
        halts.append(model.m9(z)[0])
        expanded.update(added)

    quality = torch.stack(quality)
    if metrics is not None:
        metrics["ans_loss"] = answer.detach()
        metrics["r0_answer_loss"] = r0_answer.detach()
        if continuous:
            metrics["quality"] = quality
            metrics["r0_quality"] = quality[0]
            if cfg.stage == "stage_b":
                metrics["qa_expanded_tokens"] = sum(len(sample["chunks"][j].token_ids) for j in expanded)
    if not halts:
        return answer

    cost = objective.halt_expand_cost
    gains = expansion_gains(quality, cost)
    # 虚拟后继保持回答质量不变，故 G_T = -c。强制作答的终点不监督 M9。
    supervised_gains = gains
    if continuous and not remaining and can_expand_after_coverage(model, memory, expanded, t):
        halts.append(model.m9(z)[0])
        supervised_gains = torch.cat((gains, gains.new_tensor([-cost])))
        if metrics is not None:
            metrics["covered_stop_rate"] = halts[-1].detach().float().sigmoid() >= expansion.halt_threshold
    halt_logits = torch.stack(halts).float()
    halt = F.binary_cross_entropy_with_logits(
        halt_logits, (supervised_gains <= 0).float(), weight=supervised_gains.abs(),
    )
    route = torch.stack(routes).mean()
    if metrics is not None:
        metrics["route_loss"] = route.detach()
        metrics["halt_loss"] = halt.detach()
        metrics["r0_gain"] = gains[0]
        metrics["r0_positive_gain"] = (gains[0] > 0).float()
        if not model.training:
            metrics["gains"] = gains
            metrics["stops"] = halt_logits[:len(gains)].detach().sigmoid() >= expansion.halt_threshold
    return collaborative_qa_loss(answer + objective.r0_answer_weight * r0_answer, route, halt, objective)
