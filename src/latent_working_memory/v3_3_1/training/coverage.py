"""证据覆盖版 Stage B/C 的主 QA 监督和归因实验。"""

import random

import torch

from latent_working_memory.runtime import capture_rng, restore_rng

from ..losses import answer_nll, collaborative_qa_loss, halting_loss, routing_loss


def _candidate_pool(scores, available, remaining, label_free, limit):
    ranked = [
        j
        for j in scores.detach().argsort(descending=True, stable=True).tolist()
        if j in available
    ]
    if label_free:
        return ranked[:limit]
    positives = remaining[: min(2, limit)]
    negatives = [j for j in ranked if j not in remaining]
    return (positives + negatives)[:limit]


def coverage_qa_loss(
    model, sample, coarse, memory, metrics, probe_writer=False, split_writer_loss=False,
):
    """沿用证据覆盖轨迹，支持 Stage C 软门控、梯度归因和写入端消融。"""
    stage_c = model.config.stage == "stage_c"
    objective = model.config.training.objective
    expansion = model.config.model.expansion
    control = objective.attribution_control if stage_c else None
    if probe_writer:
        # 探针保留当前作答视图，在同一条轨迹上拆分完整梯度与直接阅读梯度。
        control = "full"
        edges = {}
    label_free_gate = control == "c4_soft_gate_only"
    supervised_halt = "evidence" in sample or not label_free_gate
    evidence = list(sample["evidence"]) if supervised_halt else []
    n = len(sample["chunks"])
    if len(set(evidence)) != len(evidence) or any(j < 0 or j >= n for j in evidence):
        raise ValueError("evidence must contain distinct zero-based chunk indices")
    if coarse is None:
        coarse = model.encode_chunks(sample["chunks"]) if memory is None else memory.coarse
    # C-2 只在决策图的写入边界停止梯度，M5/M8 仍可由路由和软门控训练。
    stop_route = (
        control == "c2_no_route_grad" and coarse is not None
        and coarse.requires_grad and torch.is_grad_enabled()
    )
    replay = stop_route and model.training and model.config.model.lora.decoder.dropout > 0
    before_prefill = capture_rng(model.device) if replay else None
    if stop_route:
        decision = model.prefill_memory(sample["chunks"], sample.get("system_ids", ()), coarse.detach())
    else:
        decision = model._training_memory(sample, coarse, memory)
    single = control == "c3_single_step_q"
    route_only = control == "c4_route_only"
    use_pool = stage_c and objective.use_soft_gate
    self_expand = label_free_gate or (stage_c and sample.get("self_expand", False))
    p_self = 0.0 if stage_c else sample.get("self_probability", 0.0)
    prefix, z = model._question(sample["question_ids"]), None
    expanded, routes, halts, targets = set(), [], [], []
    gates = None
    loop_mode = model._loop_prefill_mode()
    detach_fine = loop_mode == "s_chain" and torch.is_grad_enabled()
    for r in range(expansion.max_rounds):
        remaining = [j for j in evidence if j not in expanded]
        last = r + 1 == expansion.max_rounds
        # 收齐证据或到达决策上限时，Stage C 只读停机头，省去路由注意力切片。
        halt_only = stage_c and not single and (last or (not remaining and not label_free_gate))
        prefix, z, scores, halt = model._decision(
            decision, expanded, prefix, z, use_latent=not single, halt_only=halt_only,
            detach_fine=detach_fine,
        )
        if remaining and not label_free_gate and not halt_only:
            routes.append(
                routing_loss(
                    scores, remaining, objective.router_loss, sample.get("loo_scores"), objective.loo_temperature,
                )
            )
        if single:
            route = routes[0] if routes else scores.new_zeros(())
            if metrics is not None:
                metrics["route_loss"] = route.detach()
            return objective.route_weight * route
        halts.append(halt)
        targets.append(not remaining)
        terminal = (
            (not remaining)
            if not label_free_gate
            else bool(halt.detach().sigmoid() >= expansion.halt_threshold)
        )
        if last or terminal:
            break
        if self_expand or (p_self and random.random() < p_self):
            added = model._select(decision, expanded, scores)
        else:
            added = model._teacher_step(decision, expanded, remaining, scores=scores)
        if not added:
            break
        if use_pool and (
            r + 2 == expansion.max_rounds or (not label_free_gate and len(remaining) == 1)
        ):
            # 软池只影响本轮答案。下一硬态只监督停机，不能把候选池当成已读证据。
            pool = _candidate_pool(
                scores, set(range(n)) - expanded, remaining, label_free_gate, objective.candidate_pool_size,
            )
            log_g = ((scores[pool] / model.gate_temperature).softmax(0) + 1e-8).log()
            if probe_writer:
                edges["gate"] = (log_g, log_g.detach().requires_grad_())
                log_g = edges["gate"][1]
            gates = dict(zip(pool, log_g, strict=True))
            if supervised_halt:
                hard = expanded.union(added)
                _, _, _, next_halt = model._decision(
                    decision, hard, prefix, z, halt_only=True, detach_fine=detach_fine,
                )
                halts.append(next_halt)
                targets.append(hard.issuperset(evidence))
            break
        # 硬展开只读实际选中的块。漏选时继续决策，末轮用更新后的前缀作答。
        expanded.update(added)
    answer_blocks = expanded.union(gates) if gates else expanded
    answer_memory = decision
    if stop_route and len(answer_blocks) < n:
        # 重用同一份 M5 dropout，使 C-2 与 full 的前向值及后续随机流一致。
        after_decision = capture_rng(model.device) if replay else None
        try:
            if replay:
                restore_rng(before_prefill, model.device)
            answer_memory = model.prefill_memory(sample["chunks"], sample.get("system_ids", ()), coarse)
        finally:
            if replay:
                restore_rng(after_decision, model.device)
        if loop_mode == model._answer_prefill_mode() == "independent":
            answer_memory.expanded_kv = decision.expanded_kv.copy()
            answer_memory.expanded_mode = decision.expanded_mode
            answer_memory.expanded_chain = decision.expanded_chain
            answer_memory.expanded_with_grad = decision.expanded_with_grad
    if probe_writer:
        # 只拆开进入答案的边，保留先前轮次经 latent 到门控/路由/停机的原图。
        edges["latent"] = (prefix, prefix.detach().requires_grad_())
        prefix = edges["latent"][1]
    answer = answer_nll(*model._answer_predictions(
        answer_memory, answer_blocks, prefix, sample["answer_ids"], gates,
    ))
    if stage_c:
        answer = answer / len(sample["answer_ids"])
    route = torch.stack(routes).mean() if routes else answer.new_zeros(())
    halt = (
        halting_loss(torch.stack(halts), targets, objective.halt_pos_weight)
        if supervised_halt
        else answer.new_zeros(())
    )
    if probe_writer:
        return answer, route, halt, edges
    if metrics is not None:
        metrics["ans_loss"] = answer.detach()
        if routes:
            metrics["route_loss"] = route.detach()
        if supervised_halt:
            metrics["halt_loss"] = halt.detach()
    loss = collaborative_qa_loss(answer, route, halt, objective)
    if not stage_c:
        return loss
    if split_writer_loss:
        # GradCache 用完整损失选块，另算答案与停机的联合梯度，避免 BF16 分项相减。
        return loss, (answer + objective.halt_weight * halt if routes else None)
    no_route_kl = control == "no_route_kl" and bool(routes)
    if (route_only or (label_free_gate and supervised_halt) or no_route_kl) and (
        coarse is not None and torch.is_grad_enabled() and coarse.requires_grad
    ):
        # 直接反传时保留读端的完整监督，仅消除指定损失项在粗表示边界处的梯度。
        if no_route_kl:
            excluded = objective.route_weight * route
        else:
            excluded = objective.halt_weight * halt + (answer if route_only else 0)
        (grad,) = torch.autograd.grad(excluded, coarse, retain_graph=True, allow_unused=True)
        if grad is not None:
            loss = loss - ((coarse - coarse.detach()) * grad.detach()).sum()
    return loss
