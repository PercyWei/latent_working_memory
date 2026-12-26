"""各阶段训练目标。隐式主 QA 按配置选择证据覆盖或在线收益监督。"""

import random

import torch

from ..generation import ACTION_PATTERN
from ..losses import answer_nll, chunked_cross_entropy, token_cross_entropy
from .coverage import coverage_qa_loss
from .online_gain import online_qa_loss


def native_instruction_loss(model, sample):
    use_ckpt = model.config.compute.checkpoint_decoder and torch.is_grad_enabled()
    hidden, labels = model._native_hidden(sample, use_ckpt)
    if use_ckpt and len(labels) > 512:
        return chunked_cross_entropy(hidden, labels, model.lm_head, reduction="sum")
    return answer_nll(model.lm_head(hidden), labels)


def stage0_loss(model, sample, coarse=None):
    hidden, target = model._stage0_hidden(sample, coarse)
    valid = target != -100
    return chunked_cross_entropy(hidden[0, valid], target[valid], model.lm_head)


def stage_a_loss(model, sample, coarse=None, memory=None):
    if sample["kind"] == "general_instruct":
        return native_instruction_loss(model, sample)
    expanded = set()
    if sample["kind"] != "zero_expand_reg":
        expanded.update(sample.get("expanded", sample.get("evidence", ())))
    skip = ()
    if coarse is None and expanded and model.config.model.encoding.mask_type == "chunk_independent":
        skip = expanded
    memory = model._training_memory(sample, coarse, memory, skip_chunks=skip)
    logits, labels = model._answer_predictions(
        memory, expanded, model._question(sample["question_ids"]), sample["answer_ids"]
    )
    return answer_nll(logits, labels)


def collaborative_loss(model, sample, coarse=None, metrics=None, memory=None):
    """隐式 Stage B/C 共用主 QA 入口。两种在线收益监督共享同一条展开轨迹。"""
    if not model._has_latent_controller:
        raise RuntimeError("collaborative_loss requires a latent controller")
    objective = online_qa_loss if model.config.training.online_gain else coverage_qa_loss
    return objective(model, sample, coarse, memory, metrics)


def stage_b_loss(model, sample, metrics=None, coarse=None, memory=None):
    if sample["kind"] == "general_instruct":
        loss = native_instruction_loss(model, sample)
        if model.config.training.online_gain and metrics is not None:
            metrics["instruct_loss"] = loss.detach()
        return loss
    if sample["kind"] == "zero_expand_reg":
        # 强制仅读粗表示只约束阅读能力，停机标签由主 QA 的展开收益确定。
        loss = stage_a_loss(model, sample, coarse, memory)
        if metrics is not None:
            metrics["reg_loss"] = loss.detach()
        return loss
    return collaborative_loss(model, sample, coarse, metrics, memory)


def stage_c_loss(model, sample, coarse=None, metrics=None, memory=None):
    objective = model.config.training.objective
    kind = sample["kind"]
    if objective.attribution_control == "c3_single_step_q" and (
        kind != "qa_collab" or not sample["evidence"]
    ):
        return model.m6.weight.new_zeros(())
    if kind == "general_instruct":
        answer = native_instruction_loss(model, sample)
        weight = objective.instruct_weight
    else:
        # 连续收益版由 prefill_memory 统一编码，让写入和读取共享同一份预算。
        if coarse is None and memory is None and not model.config.training.continuous_gain:
            coarse = model.encode_chunks(sample["chunks"])
        if objective.attribution_control == "c1_frozen_comp" and coarse is not None:
            coarse = coarse.detach()
        if kind == "qa_collab":
            return collaborative_loss(model, sample, coarse, metrics, memory)
        if kind != "zero_expand_reg":
            raise ValueError(f"unexpected Stage C microbatch {kind!r}")
        answer = stage_a_loss(model, sample, coarse, memory)
        weight = objective.zero_expand_weight
    answer = answer / len(sample["answer_ids"])
    if metrics is not None:
        if not model.config.training.online_gain or kind == "zero_expand_reg":
            metrics["reg_loss"] = answer.detach()
        if kind == "general_instruct":
            metrics["instruct_loss"] = answer.detach()
        elif not model.config.training.online_gain:
            metrics["zero_expand_loss"] = answer.detach()
            key = "zero_expand_lm_loss" if sample.get("is_continuation") else "zero_expand_qa_loss"
            metrics[key] = answer.detach()
    return weight * answer


def stage_b_explicit_loss(model, sample, coarse=None, memory=None):
    if sample["kind"] == "general_instruct":
        return native_instruction_loss(model, sample)
    if sample["kind"] == "zero_expand_reg":
        sample = {**sample, "evidence": (), "actions": None}
    memory = model._training_memory(sample, coarse, memory, explicit=True)
    prefix = model._question(sample["question_ids"])
    expanded, logits, labels = set(), [], []
    scripted = sample.get("actions")
    evidence = sample.get("evidence", ())
    max_rounds = model.config.model.expansion.max_rounds
    if scripted is not None and (not scripted or len(scripted) > max_rounds):
        raise ValueError("explicit trajectory must fit the round budget")
    for r in range(max_rounds):
        if scripted is not None:
            text = scripted[r]
        elif r + 1 < max_rounds and (step := model._teacher_step(memory, expanded, evidence)):
            text = f"<expand>{step[0] + 1}</expand>"
        else:
            answer = model.tokenizer.decode(sample["answer_ids"], skip_special_tokens=True)
            text = f"<answer>{answer}</answer>"
        action = ACTION_PATTERN.fullmatch(text)
        if action is None:
            raise ValueError(f"invalid explicit training action {text!r}")
        ids = model.tokenizer.encode(text, add_special_tokens=False)
        view = model._view(memory, expanded, mode=model._answer_prefill_mode())
        logits.append(model._predict(view, prefix, ids))
        labels.append(model._ids(ids))
        if action[2] is not None:
            if scripted is not None and r != len(scripted) - 1:
                raise ValueError("explicit answer must terminate the trajectory")
            break
        if scripted is not None and r + 1 == len(scripted):
            raise ValueError("explicit trajectory must end with an answer")
        j = int(action[1]) - 1
        if not model._permitted(memory, expanded, j):
            raise ValueError(f"illegal teacher expansion {j + 1}")
        p_self = sample.get("self_probability", 0.0)
        if scripted is None and p_self and random.random() < p_self:
            with torch.no_grad():
                rollin = model._generate(view, prefix, len(ids), action=True)
            parsed = ACTION_PATTERN.fullmatch(model.tokenizer.decode(rollin, skip_special_tokens=False))
            if parsed and parsed[1] and model._permitted(memory, expanded, int(parsed[1]) - 1):
                j, ids = int(parsed[1]) - 1, rollin
        expanded.add(j)
        prefix = torch.cat((prefix, model._embed(ids)))
    return token_cross_entropy(torch.cat(logits), torch.cat(labels))
