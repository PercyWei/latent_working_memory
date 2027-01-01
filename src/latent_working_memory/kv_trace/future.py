"""QASPER 同一文档。第一问选择 256 项之后，第二问只读留下的投影。"""

import argparse
from functools import partial
import json
from pathlib import Path
import time

import torch

from benchmarks.qasper.data import QUESTION_FORMAT, SYSTEM_PROMPT, load_qasper, answerability_group
from latent_working_memory.prompts import QAInputBuilder, qa_input_format

from .candidate import score_candidates, select
from .coverage import coverage_solver, frontier, representatives
from .decoding import greedy_ids as eager_ids, padded
from .demand import gather_heads
from .paper_questions import BUDGET, LIMIT, encode, prediction
from .replay import replay_scores
from .runtime import finish, prefill, start
from .short_read import CAPACITY, greedy_ids
from .spare import store_indices
from .statistics import MODELS


def document(tokenizer, model, context, header, keep_scores):
    # 只接收文档。返回时释放完整 KV 和复述状态。
    tokens = torch.tensor([context], device="cuda")
    source = prefill(model, tokens)
    mask = torch.ones_like(tokens)
    eligible = mask.bool()
    eligible[:, :header] = False
    score = replay_scores(tokenizer, model, source, mask, [context], header)
    idx, original, _ = store_indices(score, eligible, BUDGET)
    saved = score.gather(-1, idx)
    if not keep_scores:
        saved = select(saved.masked_fill(~original, -torch.inf), BUDGET // 2)
    prefix = torch.arange(header, device="cuda").expand(*idx.shape[:-1], -1)
    store = gather_heads(source, torch.cat((prefix, idx), -1))
    return store, idx.int(), original, saved


def choose(score, pos, base, half, width, solve):
    free = select(score, BUDGET)
    loose, keep = frontier(score, pos, base, free, [10, 0], solve)
    anchor, old = representatives(score, pos.long(), base, width, BUDGET)
    result = {
        "static": select(base.float(), BUDGET),
        "free": free,
        "half": select(score.scatter(-1, half, torch.inf), BUDGET),
        "anchor": anchor,
        "drop10": loose,
        "drop0": keep,
    }
    return result, selection_stats(result, score, pos, old)


def selection_stats(result, score, pos, old):
    out = {}
    for key, idx in result.items():
        if (idx[..., 1:] <= idx[..., :-1]).any():
            raise ValueError("读取位置顺序不正确")
        stays = torch.zeros_like(old).scatter_(-1, pos.gather(-1, idx).long().flatten(2), True)
        missed = (old & ~stays).sum(-1)
        size = old.sum(-1)
        cap = {"static": 0, "anchor": 0, "drop0": 0, "drop10": 10, "home": 0}.get(key, 100)
        if (100 * missed > cap * size).any():
            raise ValueError(f"旧位置保留未达到要求 {key}")
        metrics = torch.stack(
            (
                (missed / size).mean(0),
                (stays & ~old).float().sum(-1).mean(0),
                score.gather(-1, idx).sum((0, 2, 3)) / score.sum((0, 2, 3)),
            ),
            1,
        ).tolist()
        out[key] = [
            dict(loss=loss, extra=extra, retained=weight) for loss, extra, weight in metrics
        ]
    return out


def respond(tokenizer, model, past, q, qm, lengths, verify):
    visible = qm.new_ones((len(q), past[0][0].size(2)))
    args = model, past, visible, q, qm, lengths, LIMIT
    ids, done = greedy_ids(*args)
    if verify and (ids, done) != eager_ids(*args):
        raise ValueError("生成序列或停止标志与逐步解码不符")
    answers = tokenizer.batch_decode(ids, skip_special_tokens=True)
    return [(text.strip(), stop) for text, stop in zip(answers, done, strict=True)]


def evaluate(tokenizer, model, paper, tokens, select_views, keep_scores, verify):
    context, header, queries, perm = tokens
    b, n = len(queries), len(context)
    store, pos, base, saved = document(tokenizer, model, context, header, keep_scores)
    store_bytes = sum(z.nbytes for layer in store for z in layer)
    states = [tuple(z.expand(b, -1, -1, -1) for z in layer) for layer in store]
    del store
    pos, base, saved = (z.expand(-1, b, -1, -1) for z in (pos, base, saved))
    q, qm = padded(queries)
    lengths = qm.new_full((b,), n)
    # 一行只处理一个第一问。批内没有题间归一化、配对或共用选位。
    raw, score = score_candidates(model, states, pos, q, qm, lengths, header)
    choices, stats = select_views(score, pos, base, saved, n)
    del raw, score
    # 先物化所有被比较的读出，再释放 512 项候选。各条件作答时只传入自己的文档。
    first = torch.arange(header, device=q.device).expand(*base.shape[:-1], -1)
    caches = {
        k: gather_heads(states, torch.cat((first, idx + header), -1)) for k, idx in choices.items()
    }
    del states, pos, base, saved, choices
    rows = []
    for i, item in enumerate(paper.questions):
        rows.append(
            dict(
                id=item.id,
                document_id=paper.id,
                question=item.question,
                references=item.references,
                group=answerability_group(item.references),
                length=n,
                query_tokens=len(queries[i]),
                next_id=paper.questions[perm[i]].id if perm else None,
                store_bytes=store_bytes,
                results={},
                later={},
            )
        )
    for key, past in caches.items():
        size = sum(z.nbytes for layer in past for z in layer) // b
        direct = respond(tokenizer, model, past, q, qm, lengths, verify)
        for row, (text, stop), meta in zip(rows, direct, stats[key], strict=True):
            row["results"][key] = (
                prediction(text, stop, row["references"]) | meta | dict(kv_bytes=size)
            )
        if perm:
            # 后问为另一个独立请求。除文档张量和原长度外，不传入上一请求的任何状态。
            order = torch.tensor(perm, device=q.device)
            later = respond(tokenizer, model, past, q[order], qm[order], lengths, verify)
            for j, (text, stop) in zip(perm, later, strict=True):
                row = rows[j]
                r = prediction(text, stop, row["references"])
                if key == "static" and any(v != row["results"][key][k] for k, v in r.items()):
                    raise ValueError("静态文档的两次作答不一致")
                row["later"][key] = r
    return rows


def paper_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS[:2], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


@torch.inference_mode()
def run(args, study, select_views, settings):
    t0 = time.monotonic()
    papers = load_qasper("test", args.source)
    if (len(papers), sum(len(p.questions) for p in papers)) != (416, 1451):
        raise ValueError("须使用完整 QASPER test")
    tokenizer, model = start(
        args.output,
        dict(
            study=study,
            model=args.model,
            source=str(args.source.resolve()),
            solver=args.solver,
            split="test",
            budget=BUDGET,
            candidates=2 * BUDGET,
            **settings,
            max_new_tokens=LIMIT,
            system_prompt=SYSTEM_PROMPT,
            question_format=QUESTION_FORMAT,
            questions=1451,
            documents=416,
        ),
    )
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer), SYSTEM_PROMPT)
    entries = [(p, encode(builder, p)) for p in papers]
    entries.sort(key=lambda e: (-len(e[0].questions), -len(e[1][0])))
    for paper, (ctx, header, queries, _) in entries:
        if (
            len(ctx) - header < 2 * BUDGET
            or len(ctx) + max(map(len, queries)) + LIMIT > model.config.max_position_embeddings
            or header + BUDGET + max(map(len, queries)) + LIMIT - 1 > CAPACITY[LIMIT]
        ):
            raise ValueError(f"文档或问题超出实验协议 {paper.id}")
    path = args.output / "details.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    ids = [q.id for paper, _ in entries for q in paper.questions]
    if [r["id"] for r in rows] != ids[: len(rows)]:
        raise ValueError("断点题序不一致")
    seen = 0
    with path.open("a") as f:
        for i, (paper, tokens) in enumerate(entries, 1):
            seen += len(paper.questions)
            if seen <= len(rows):
                continue
            if seen - len(rows) != len(paper.questions):
                raise ValueError("断点必须在论文边界")
            batch = evaluate(
                tokenizer, model, paper, tokens, select_views, study == "projection", i == 1
            )
            f.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in batch))
            f.flush()
            rows.extend(batch)
            if i == 1 or i % 5 == 0:
                print(
                    f"{i}/416 documents, {len(rows)}/1451 questions, {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    if sum(bool(r["later"]) for r in rows) != 1419:
        raise ValueError("后问题数不符")
    finish(args.output, rows, 1451, t0)


def main():
    args = paper_parser().parse_args()
    run(args, "future", partial(choose, solve=coverage_solver(args.solver)), dict(limits=[10, 0]))


if __name__ == "__main__":
    main()
