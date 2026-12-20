"""Stage C 的 GradCache 选块重算。Dense 训练直接在首次编码图上反传。"""

import torch

from latent_working_memory.runtime import capture_rng, restore_rng

from .coverage import coverage_qa_loss


def writer_replay_indices(sample, gradients, objective):
    """按合并后的粗表示梯度筛选，所有诊断分项共用这一组块。"""
    indices = list(range(len(gradients)))
    if sample["kind"] != "qa_collab":
        return indices
    label_free = objective.attribution_control == "c4_soft_gate_only"
    positives = set() if label_free else set(sample["evidence"])
    count = objective.num_hard_negatives + (objective.candidate_pool_size if label_free else 0)
    if len(positives) + count >= len(indices):
        return indices
    negatives = [j for j in indices if j not in positives]
    norms = gradients[negatives].float().flatten(1).norm(dim=1)
    top = norms.argsort(descending=True, stable=True)[:count]
    return sorted(positives.union(negatives[i] for i in top.tolist()))


def backward_with_replay(model, sample, metrics):
    """无梯度写入，经过阅读损失选块，再按原 dropout 重算选中块的写入梯度。"""
    objective = model.config.training.objective
    device = model.device
    chunks = sample["chunks"]
    replay = model.config.model.lora.encoder.dropout > 0
    contextualized = model.config.model.encoding.mask_type == "chunk_contextualized"
    batch_size = model.config.compute.encode_batch_size
    states = []
    with torch.no_grad():
        if replay and not contextualized:
            writes = []
            for chunk in chunks:
                states.append(capture_rng(device))
                writes.append(model.encode_chunks([chunk]))
            coarse = torch.cat(writes)
            del writes
        else:
            if replay:
                states.append(capture_rng(device))
            coarse = model.encode_chunks(chunks)
    coarse.requires_grad_(objective.attribution_control != "c1_frozen_comp")
    writer_grad = None
    if sample["kind"] == "qa_collab" and objective.attribution_control == "no_route_kl":
        loss, writer_loss = coverage_qa_loss(
            model, sample, coarse, memory=None, metrics=metrics, split_writer_loss=True,
        )
        if writer_loss is not None:
            # 仅计算到粗表示为止，不累积读端参数梯度。读端仍按原损失更新一次。
            writer_grad, = torch.autograd.grad(writer_loss, coarse, retain_graph=True)
            del writer_loss
    else:
        loss = model.forward_stage_c(sample, coarse, metrics)
    loss.backward()
    value, gradients = loss.detach(), coarse.grad
    del loss, coarse
    if gradients is None:
        return value

    selected = writer_replay_indices(sample, gradients, objective)
    # 难负例始终按本次前向的完整梯度选择，选定后才切换写入端上游。
    if writer_grad is not None:
        gradients = writer_grad

    # 重放只影响重算，下一样本继续使用读取结束时的随机流。
    after_reader = capture_rng(device) if replay else None
    try:
        if contextualized:
            if replay:
                restore_rng(states[0], device)
                outputs = model.encode_chunks(chunks)
                if len(selected) < len(chunks):
                    upstream = torch.zeros_like(gradients)
                    upstream[selected] = gradients[selected]
                else:
                    upstream = gradients
                torch.autograd.backward(outputs, upstream)
            else:
                outputs = model.encode_chunks(chunks, selected)
                torch.autograd.backward(outputs, gradients[selected])
        elif replay:
            for idx in selected:
                restore_rng(states[idx], device)
                out = model.encode_chunks([chunks[idx]])
                torch.autograd.backward(out, gradients[idx : idx + 1])
        else:
            for start in range(0, len(selected), batch_size):
                batch = selected[start : start + batch_size]
                out = model.encode_chunks([chunks[j] for j in batch])
                torch.autograd.backward(out, gradients[batch])
    finally:
        if replay:
            restore_rng(after_reader, device)
    return value
