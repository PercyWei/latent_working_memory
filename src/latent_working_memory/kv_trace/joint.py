"""在真实问题同时到达时，给每对问题共建一个定长的文档缓存。"""

import argparse
import json
from pathlib import Path
import time

import torch

from benchmarks.qasper.data import SYSTEM_PROMPT, load_qasper
from latent_working_memory.prompts import QAInputBuilder, qa_input_format

from .budgets import assignment_solver, crossed
from .decoding import greedy_ids as eager_ids, padded
from .demand import gather_heads, question_scores
from .localize import index_sets, retained
from .paper_questions import BUDGET, LIMIT, encode, prediction
from .runtime import finish, prefill, start
from .shared_storage import EXTRA, overlap_masks, storage_solver
from .short_read import CAPACITY, greedy_ids
from .statistics import MODELS, completed

STEPS = 16


def price_masks(a, b):
    # a、b 指一对问题，形状均为 [层, KV 头, 正文位置]，排除指令。
    best_a = a.topk(BUDGET).values.sum()
    best_b = b.topk(BUDGET).values.sum()
    lo, hi = 0.0, 1.0
    lower, upper = 0.0, float("inf")
    settings = {}
    for t in range(STEPS):
        p = (lo + hi) / 2
        # 对任意 p，加权亏空的最小值给出最大亏空最优值的下界。
        selected = (p * a + (1 - p) * b).topk(BUDGET).indices
        if t == 0:
            settings["sum"] = selected
        da, db = torch.stack(
            [best_a - a.gather(-1, selected).sum(), best_b - b.gather(-1, selected).sum()]
        ).tolist()
        lower = max(lower, p * da + (1 - p) * db)
        if max(da, db) < upper:
            upper = max(da, db)
            weight = p
            settings["fair"] = selected
        if da > db:
            lo = p
        else:
            hi = p
    if lower > upper + 1e-12:
        raise ValueError("最大亏空的上下界矛盾")
    settings["max"] = torch.maximum(a, b).topk(BUDGET).indices
    rank = torch.full_like(a, BUDGET, dtype=torch.long)
    at = torch.arange(BUDGET, device=a.device)
    for x in (a, b):
        idx = torch.argsort(x, dim=-1, descending=True, stable=True)[..., :BUDGET]
        rank.scatter_reduce_(-1, idx, at.expand_as(idx), "amin")
    ties = torch.argsort(a + b, dim=-1, descending=True, stable=True)
    order = torch.argsort(rank.gather(-1, ties), dim=-1, stable=True)[..., :BUDGET]
    settings["ranks"] = ties.gather(-1, order)
    depth = rank.scatter(-1, settings["ranks"], BUDGET).amin(-1)
    # 最好的落选名次给出共同前缀长度。多取一名会使并集超过预算。
    if ((rank <= depth.unsqueeze(-1)).sum(-1) <= BUDGET).logical_and(depth < BUDGET).any():
        raise ValueError("题对前缀深度没有达到可行上限")
    return settings, dict(
        lower=lower, upper=upper, weight=weight, depth=depth.double().mean().item()
    )


def masks(score, eligible, header, pairs, solve, storage):
    native = index_sets(score, eligible, BUDGET)[0]
    shared = {}
    bounds = {}
    for i, j in pairs:
        a, b = (score[:, t, :, header:].double() for t in (i, j))
        a = a / a.sum()
        b = b / b.sum()
        if storage:
            choices, bound = overlap_masks(a, b, solve)
        else:
            one, bound = price_masks(a, b)
            choices = {key: (idx, idx) for key, idx in one.items()}
        bounds[i] = bounds[j] = bound
        for name, (left, right) in choices.items():
            if name not in shared:
                shared[name] = native.clone()
            shared[name][:, i] = left.sort(-1).values + header
            shared[name][:, j] = right.sort(-1).values + header
    if storage:
        return {"native": native, **shared}, bounds
    private = index_sets(score, eligible, BUDGET // 2)[0]
    adjusted, _ = crossed(shared["sum"], score, solve)
    if not torch.equal(
        adjusted.flatten(2).sort(-1).values, shared["sum"].flatten(2).sort(-1).values
    ):
        raise ValueError("个性化头分配改变了逐位置副本数")
    return {"native": native, "split": private, **shared, "individual": adjusted}, bounds


def prepare_masks(model, tokens, pairs, solve, storage):
    context, header, queries, _ = tokens
    batch, n = len(queries), len(context)
    q, qm = padded(queries)
    source = prefill(model, torch.tensor([context], device=q.device))
    states = [tuple(x.expand(batch, -1, -1, -1) for x in layer) for layer in source]
    mask = qm.new_ones((batch, n))
    eligible = mask.bool()
    eligible[:, :header] = False
    lengths = mask.sum(1)
    raw, score = question_scores(model.model, states, mask, qm, eligible, input_ids=q)
    choices, bounds = masks(score, eligible, header, pairs, solve, storage)
    layers, _, heads, _ = choices["native"].shape
    prefix = torch.arange(header, device=q.device).expand(layers, batch, heads, -1)
    return q, qm, lengths, states, raw, score, choices, bounds, prefix


def evaluate(model, tokenizer, entry, solve, reference, first, storage):
    paper, tokens, pairs = entry
    donors = tokens[3]
    q, qm, lengths, states, raw, score, choices, bounds, prefix = prepare_masks(
        model, tokens, pairs, solve, storage
    )
    batch = len(q)
    rows = {}
    for i in sorted(bounds):
        item = paper.questions[i]
        original = reference[item.id]
        if (paper.id, item.question, list(item.references), paper.questions[donors[i]].id) != (
            original["document_id"],
            original["question"],
            original["references"],
            original["donor_id"],
        ):
            raise ValueError("同篇配对与原记录不符")
        rows[i] = {
            k: original[k]
            for k in (
                "id",
                "document_id",
                "question",
                "references",
                "query_tokens",
                "group",
                "length",
                "donor_id",
            )
        }
        rows[i].update(results={}, bounds=bounds[i])
    order = torch.tensor(donors, device=q.device)
    own = choices["native"]
    base = score.double()
    best = base.gather(-1, own).sum((0, 2, 3))
    total = base.sum((0, 2, 3))
    for key, indices in choices.items():
        keep = torch.cat((prefix, indices), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError("每头的 KV 位置必须严格递增")
        past = gather_heads(states, keep)
        visible = qm.new_ones((batch, keep.size(-1)))
        args = (model, past, visible, q, qm, lengths, LIMIT)
        ids, done = greedy_ids(*args)
        if first and (ids, done) != eager_ids(*args):
            raise ValueError(f"与原生生成不一致 {key}")
        del past, args
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        incidence = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, indices, True)
        overlap = incidence.gather(-1, indices.index_select(1, order))
        # 两题缓存并集的条目数相对于一份满配文档缓存的比例。
        occupied = 2 * indices.size(-1) - overlap.sum(-1)
        union = occupied.double().mean((0, 2)) / BUDGET
        if storage and key not in ("native", "sum"):
            extra = next(d for d in EXTRA if key.endswith(str(d)))
            bound = (
                occupied.double().mean((0, 2))
                if key.startswith("global")
                else occupied.amax((0, 2))
            )
            active = list(rows)
            if (bound[active] > BUDGET + extra).any():
                raise ValueError("双题投影并集超出预算")
            if key.startswith("global"):
                over = (occupied > BUDGET + extra).double()
                stats = torch.stack((over.mean((0, 2)), over.amax(-1).sum(0)), 1).tolist()
                for i in rows:
                    bounds[i][f"over_heads{extra}"], bounds[i][f"over_layers{extra}"] = stats[i]
        metrics = torch.stack(
            [
                retained(raw, indices).sum(0),
                retained(score, indices).sum(0),
                (best - base.gather(-1, indices).sum((0, 2, 3))) / total,
                union,
                (~incidence.gather(-1, choices["sum"])).double().mean((0, 2, 3)),
            ],
            1,
        ).tolist()
        for i, row in rows.items():
            rec = prediction(texts[i].strip(), done[i], row["references"])
            if storage and key in ("native", "sum"):
                old = reference[row["id"]]["results"][key]
                if any(v != old[k] for k, v in rec.items()) or any(
                    abs(value - old[field]) > 1e-6
                    for field, value in zip(
                        ("attention", "score", "loss", "union", "change"), metrics[i], strict=True
                    )
                ):
                    raise ValueError(f"双题读出与共同端点不符 {key} {row['id']}")
            elif key == "native":
                old = reference[row["id"]]["results"]["QQ"]
                if any(v != old[k] for k, v in rec.items()):
                    raise ValueError(f"逐题原配未复现 {row['id']}")
            att, pool, loss, size, change = metrics[i]
            if key in ("sum", "max", "fair", "ranks") and size != 1:
                raise ValueError(f"共享的缓存位置不一致 {key}")
            row["results"][key] = dict(
                **rec,
                attention=att,
                score=pool,
                loss=loss,
                union=size,
                change=change,
                quota=indices.size(-1),
            )
            if storage:
                row["results"][key]["first_token"] = ids[i][0]
        del incidence
    if not storage:
        check_bounds(rows, pairs, bounds)
    if first:
        print("首篇所有条件的逐词元解码和停止状态一致", flush=True)
    return list(rows.values())


def check_bounds(rows, pairs, bounds):
    for i, j in pairs:
        worst = {
            key: max(rows[h]["results"][key]["loss"] for h in (i, j))
            for key in ("sum", "max", "ranks", "fair")
        }
        if abs(worst["fair"] - bounds[i]["upper"]) > 1e-11 or worst["fair"] > worst["sum"] + 1e-11:
            raise ValueError("最大亏空未复现")
        if min(worst.values()) < bounds[i]["lower"] - 1e-11:
            raise ValueError("共享策略违反下界")


def paired_entries(tok, source):
    builder = QAInputBuilder(tok, qa_input_format(tok), SYSTEM_PROMPT)
    entries = []
    for paper in load_qasper("test", source):
        tokens = encode(builder, paper)
        _, header, queries, perm = tokens
        pairs = [(i, j) for i, j in enumerate(perm) if i < j and perm[j] == i]
        if pairs:
            if header + BUDGET + max(map(len, queries)) + LIMIT - 1 > CAPACITY[LIMIT]:
                raise ValueError(f"短缓存容量不足 {paper.id}")
            entries.append((paper, tokens, pairs))
    entries.sort(key=lambda e: (-len(e[0].questions), -len(e[1][0])))
    if (len(entries), sum(len(e[2]) for e in entries)) != (263, 420):
        raise ValueError("需要 QASPER test 的全部互供题")
    return entries


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS[:2], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--study", choices=("joint", "storage"), default="joint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    storage = args.study == "storage"
    solve = storage_solver(args.solver) if storage else assignment_solver(args.solver)
    reference = {r["id"]: r for r in completed(args.reference)}
    tok, model = start(
        args.output,
        dict(
            study=args.study,
            model=args.model,
            source=str(args.source.resolve()),
            reference=str(args.reference.resolve()),
            solver=args.solver,
            split="test",
            budget=BUDGET,
            max_new_tokens=LIMIT,
            capacity=CAPACITY[LIMIT],
            **({"extra": list(EXTRA)} if storage else {"price_steps": STEPS}),
            documents=263,
            questions=840,
        ),
    )
    entries = paired_entries(tok, args.source)
    rows = []
    with (args.output / "details.jsonl").open("x") as out:
        for n, entry in enumerate(entries, 1):
            result = evaluate(model, tok, entry, solve, reference, n == 1, storage)
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in result)
            out.flush()
            rows.extend(result)
            if n == 1 or n % 5 == 0:
                print(
                    f"{n}/263 papers, {len(rows)}/840 questions, {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    finish(args.output, rows, 840, t0)


if __name__ == "__main__":
    main()
