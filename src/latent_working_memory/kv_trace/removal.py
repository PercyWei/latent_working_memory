"""单个位置移除的注意力输出变化，以及按固定掩码批量移除后的误差。"""

from functools import partial

import torch
import torch.nn.functional as F

from .budgets import assignment_solver
from .demand import prefix_logits, prepare_prefix, question_mask, question_scores
from .localize import index_sets, retained
from .musique import qa_parser, run_qa
from .smoothing import readout, selections


def removal_norms(logits, values):
    """对每一行同时算所有位置的单独删除。最高权重处不作 1-p 相减。"""
    p = logits.softmax(-1)
    y = p @ values
    top = logits.argmax(-1, keepdim=True)
    y_other = logits.scatter(-1, top, -torch.inf).softmax(-1) @ values
    leading = values.gather(-2, top.expand(-1, -1, -1, values.size(-1)))
    largest = (leading - y_other).norm(dim=-1, keepdim=True)
    distance = torch.cdist(y, values, compute_mode="use_mm_for_euclid_dist")
    denominator = (1 - p).scatter_(-1, top, 1.0)
    return distance.div_(denominator).scatter_(-1, top, largest).mul_(p)


def verify_single(logits, values, norms):
    # 末行有效。直接删除前三个最高权重的位置，各自重算 FP64 输出。
    x = logits[0, 0, -1].double()
    v = values[0, 0].double()
    ids = x.topk(3).indices
    ys = x.expand(3, -1).scatter(1, ids[:, None], -torch.inf).softmax(-1) @ v
    exact = (ys - x.softmax(-1) @ v).norm(dim=-1)
    if not torch.allclose(norms[0, 0, -1, ids].double(), exact, rtol=2e-4, atol=1e-5):
        raise ValueError("单位置移除与直接删除不符")


def removal_scores(model, cache, mask, q, qm, eligible, check):
    n = mask.size(1)
    allowed = question_mask(mask, qm)
    traces, scores = [], []

    def audit(i, module, query, key, value):
        # 后续计算冻结查询的批量误差，只另存问题部分。避免保存所有层的注意力矩阵。
        traces.append((module, query, key[:, :, n:].clone(), value[:, :, n:].clone()))
        logits = prefix_logits(module, query, key, allowed)
        b, h, g, t, _ = logits.shape
        flat = logits.flatten(2, 3)
        score = torch.empty((b, h, n), device=value.device, dtype=torch.float32)
        for a in range(0, b, 2):
            sl = slice(a, a + 2)
            v = value[sl].float()
            norms = removal_norms(flat[sl], v)
            if check and a == 0:
                verify_single(flat[sl], v, norms)
            valid = qm[sl, None, None, :, None]
            score[sl] = (norms[..., :n].unflatten(2, (g, t)) * valid).sum((2, 3)) / (
                g * qm[sl].sum(1)[:, None, None]
            )
        scores.append(score.masked_fill_(~eligible[:, None], 0))

    raw, pooled = question_scores(model.model, cache, mask, qm, eligible, audit=audit, input_ids=q)
    values = torch.stack(scores)
    if not torch.isfinite(values).all():
        raise ValueError("非有限单位置误差")
    v = F.avg_pool1d(values.flatten(0, 1), 5, stride=1, padding=2).view_as(values)
    return raw, pooled, v.masked_fill_(~eligible[None, :, None], 0), traces


def frozen_errors(cache, mask, qm, start, traces, choices, check):
    """冻结各层实际问题的 Q、K、V。对所有保留位置重新归一化，直接计算整组删除。"""
    allowed = question_mask(mask, qm)
    n = mask.size(1)
    b, width = qm.shape
    heads = start.size(2)
    suffix = torch.arange(n, n + width, device=mask.device).expand(b, heads, -1)
    groups = traces[0][1].size(1) // heads
    valid = qm[:, None, None, :].expand(-1, 1, groups, -1).flatten(2)
    energy = mask.new_zeros(b, dtype=torch.float64)
    residual = energy.new_zeros((len(choices), b))
    for i, ((k, v), (module, q, qk, qv)) in enumerate(zip(cache, traces, strict=True)):
        x = prefix_logits(module, q, torch.cat((k, qk), 2), allowed).flatten(2, 3)
        values = torch.cat((v, qv), 2).float()
        full = x.softmax(-1) @ values
        energy += (full.square().sum(-1) * valid).sum((1, 2), dtype=torch.float64)
        for j, (_, idx, _) in enumerate(choices):
            pos = torch.cat((start[i], idx[i], suffix), -1)
            scores = x.gather(-1, pos.unsqueeze(2).expand(-1, -1, x.size(2), -1))
            subset = values.gather(2, pos.unsqueeze(-1).expand(-1, -1, -1, values.size(-1)))
            output = scores.softmax(-1) @ subset
            residual[j] += ((output - full).square().sum(-1) * valid).sum(
                (1, 2), dtype=torch.float64
            )
            if check:
                # 在原长矩阵上屏蔽未选的位置，核对压紧后重算的末行。
                selected = torch.zeros_like(x[0, 0, -1], dtype=torch.bool)
                selected[pos[0, 0]] = True
                direct = x[0, 0, -1].double().masked_fill(~selected, -torch.inf)
                ref = direct.softmax(-1) @ values[0, 0].double()
                if not torch.allclose(output[0, 0, -1].double(), ref, rtol=2e-4, atol=1e-5):
                    raise ValueError("批量删除与原长屏蔽不符")
        del x
    error = residual / energy
    if not torch.isfinite(error).all():
        raise ValueError("非有限批量误差")
    return error


def evaluate(tokenizer, model, batch, limit, seed, solve, k, check):
    state = prepare_prefix(model, batch)
    _, cache, mask, q, qm, _, start, eligible = state
    raw, p, v, traces = removal_scores(model, cache, mask, q, qm, eligible, check)
    scores = {"P": p, "V": v}
    native = {s: index_sets(x, eligible, k)[0] for s, x in scores.items()}
    choices = list(selections(native, scores, solve, ("PV", "VP")))
    errors = frozen_errors(cache, mask, qm, start, traces, choices, check)
    del traces
    masks = []
    for (name, idx, stats), error in zip(choices, errors, strict=True):
        attention = retained(raw, idx).sum(0)
        measures = torch.cat((stats, attention[:, None], error[:, None]), -1)
        masks.append((name, idx, measures))
    fields = ("pooled", "removal", "support", "changed", "swaps", "attention", "error")
    return readout(tokenizer, model, state, limit, k, masks, fields)


@torch.inference_mode()
def main():
    parser = qa_parser()
    parser.add_argument("--solver", required=True)
    args = parser.parse_args()
    if args.prompt != "short" or args.limit != 32:
        parser.error("使用 MuSiQue 短回答协议")
    if args.split == "train" and (args.count, args.seed) != (192, 82201):
        parser.error("初筛使用相同的 192 道训练题")
    if torch.get_float32_matmul_precision() != "highest":
        raise ValueError("局部误差需要 FP32 矩阵乘法")
    args.budget = 64
    run_qa(
        args,
        "removal",
        partial(
            evaluate,
            solve=assignment_solver(args.solver),
            k=args.budget,
            check=args.split == "train",
        ),
    )


if __name__ == "__main__":
    main()
