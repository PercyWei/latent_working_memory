"""各阶段训练目标。Stage B/C 的主 QA 共用在线展开收益监督。"""

import torch

from ..losses import answer_nll, chunked_cross_entropy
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


def stage_b_loss(model, sample, metrics=None, coarse=None, memory=None):
    if sample["kind"] == "general_instruct":
        loss = native_instruction_loss(model, sample)
        if metrics is not None:
            metrics["instruct_loss"] = loss.detach()
        return loss
    if sample["kind"] == "zero_expand_reg":
        # 强制仅读粗表示只约束阅读能力，停机标签由主 QA 的展开收益确定。
        loss = stage_a_loss(model, sample, coarse, memory)
        if metrics is not None:
            metrics["reg_loss"] = loss.detach()
        return loss
    return online_qa_loss(model, sample, coarse, memory, metrics)


def stage_c_loss(model, sample, coarse=None, metrics=None, memory=None):
    objective = model.config.training.objective
    kind = sample["kind"]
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
            return online_qa_loss(model, sample, coarse, memory, metrics)
        if kind != "zero_expand_reg":
            raise ValueError(f"unexpected Stage C microbatch {kind!r}")
        answer = stage_a_loss(model, sample, coarse, memory)
        weight = objective.zero_expand_weight
    answer = answer / len(sample["answer_ids"])
    if metrics is not None:
        metrics["instruct_loss" if kind == "general_instruct" else "reg_loss"] = answer.detach()
    return weight * answer
