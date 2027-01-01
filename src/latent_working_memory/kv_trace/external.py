"""区分空任务模板、外篇问题、本篇首问以及目标题本身。"""

import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from transformers import DynamicCache

from benchmarks.qasper.data import QUESTION_FORMAT, SYSTEM_PROMPT, answerability_group, load_qasper
from latent_working_memory.prompts import QAInputBuilder, qa_input_format

from .budgets import assignment_solver
from .candidate import score_candidates, select, stored_assignment
from .decoding import greedy, greedy_ids, padded, position_ids
from .demand import gather_heads
from .future import document, paper_parser, respond
from .paper_questions import BUDGET, LIMIT, encode, prediction
from .runtime import finish, start
from .short_read import CAPACITY, capture
from .statistics import completed


def match_external(entries, seed):
    # 匹配仅按首问和外篇问题构造。最后一项是评估请求的顺序，不在此处使用。
    data = sorted(
        (q.id, p.id, q.question.strip().casefold(), ids)
        for p, (_, _, queries, _) in entries
        for q, ids in zip(p.questions, queries, strict=True)
    )
    cols = np.random.default_rng(seed).permutation(len(data))
    docs = np.array([d for _, d, _, _ in data])
    text = np.array([t for _, _, t, _ in data])
    lengths = np.array([len(tokens) for *_, tokens in data])
    cost = abs(lengths[:, None] - lengths[None, :])
    banned = (docs[:, None] == docs[None, :]) | (text[:, None] == text[None, :])
    row, j = linear_sum_assignment(np.where(banned, np.inf, cost)[:, cols])
    other = cols[j]
    print(
        f"external {len(data)} questions, {(cost[row, other] == 0).sum()} equal lengths, total gap {cost[row, other].sum()}",
        flush=True,
    )
    return {data[i][0]: (data[k][0], data[k][3]) for i, k in zip(row, other, strict=True)}


def crossed_views(left, right, first, second, scores, pos, width, solve):
    # first、second 均为各自原生的 256 项，用相对候选的序号表示。
    views = {left * 2: first, right * 2: second}
    for a, b in ((left, right), (right, left)):
        live = views[a * 2]
        w = scores[b]
        choice = stored_assignment(pos, live, w, width, solve)
        own = w.gather(-1, live).double().sum((2, 3))
        opt = w.gather(-1, choice).double().sum((2, 3))
        if (opt < own - 1e-7).any():
            raise ValueError("固定份数后按新评分分配低于可行原配")
        views[a + b] = choice
    return views


def answers_with_alternative(tokenizer, model, past, q, qm, lengths, marker, verify):
    """首步 logits 只计算一次。在完全相同的问答前缀上比较两次贪心决定。"""
    n = past[0][0].size(2)
    mask = qm.new_ones((len(q), n))
    visible = torch.cat((mask, qm), 1)
    positions = lengths[:, None] + position_ids(qm)
    cache = DynamicCache(past)
    logits = (
        model(
            input_ids=q,
            attention_mask=visible,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        .logits[:, -1]
        .float()
    )
    actual = logits.argmax(-1)
    start = logits[:, marker].clone()
    logits[:, marker] = -torch.inf
    best, alt = logits.max(-1)
    gap = start - best
    if not torch.equal(actual == marker, (gap > 0) | ((gap == 0) & (alt > marker))):
        raise ValueError("首词边界与贪心选择不一致")
    generate = capture(model, len(q), LIMIT)

    def decode(first):
        ids, ended = generate(cache, visible, first, positions[:, -1:])
        if verify and (ids, ended) != greedy_ids(model, past, mask, q, qm, lengths, LIMIT, first):
            raise ValueError("首词干预与原生逐步路径不同")
        answers = tokenizer.batch_decode(ids, skip_special_tokens=True)
        return [(s.strip(), stop) for s, stop in zip(answers, ended, strict=True)]

    base = decode(actual)
    other = decode(alt) if verify or (actual == marker).any() else base
    meta = []
    for a, b, t, j, d in zip(base, other, actual.tolist(), alt.tolist(), gap.tolist(), strict=True):
        if t != marker and a != b:
            raise ValueError("无首词变化时答案或停机标志不同")
        meta.append(dict(first=t, alternative=j, margin=d))
    return base, other, meta


def prepare_views(model, store, pos, base, replay, template, queries, external, n, header, solve):
    # RR、TT、RT 和 TR 在提问以前即可一次算好。
    tq, tm = padded([template])
    _, tscore = score_candidates(model, store, pos, tq, tm, tq.new_full((1,), n), header)
    static = crossed_views(
        "R",
        "T",
        select(base.float(), BUDGET),
        select(tscore, BUDGET),
        {"R": replay, "T": tscore},
        pos.long(),
        n,
        solve,
    )
    b = len(queries)
    idx = pos.expand(-1, b, -1, -1)
    states = [tuple(x.expand(b, -1, -1, -1) for x in layer) for layer in store]
    q, qm = padded(queries)
    u, um = padded(external)
    lengths = q.new_full((b,), n)
    _, dscore = score_candidates(model, states, idx, q, qm, lengths, header)
    _, uscore = score_candidates(model, states, idx, u, um, lengths, header)
    live = crossed_views(
        "U",
        "D",
        select(uscore, BUDGET),
        select(dscore, BUDGET),
        {"U": uscore, "D": dscore},
        idx.long(),
        n,
        solve,
    )
    views = {k: v.expand(-1, b, -1, -1) for k, v in static.items()} | live
    prefix = torch.arange(header, device=q.device).expand(*idx.shape[:-1], -1)
    caches = {}
    changed = {}
    for key, v in views.items():
        native = views[key[0] * 2]
        keep = torch.zeros_like(idx, dtype=torch.bool).scatter_(-1, native, True)
        changed[key] = (~keep.gather(-1, v)).float().mean((0, 2, 3)).tolist()
        caches[key] = gather_heads(states, torch.cat((prefix, v + header), -1))
    return states, caches, changed, q, qm, lengths


def evaluate(tokenizer, model, paper, tokens, external, template, solve, marker, verify):
    context, header, queries, perm = tokens
    n = len(context)
    donors = [external[q.id] for q in paper.questions]
    store, pos, base, replay = document(tokenizer, model, context, header, True)
    states, caches, changed, q, qm, lengths = prepare_views(
        model, store, pos, base, replay, template, queries, [x[1] for x in donors], n, header, solve
    )
    store_bytes = sum(x.nbytes for layer in store for x in layer)
    score_bytes = replay.nbytes
    del store, pos, base, replay
    rows = [
        dict(
            id=t.id,
            document_id=paper.id,
            question=t.question,
            references=t.references,
            group=answerability_group(t.references),
            length=n,
            query_tokens=len(ids),
            store_bytes=store_bytes,
            replay_bytes=score_bytes,
            results={},
        )
        for t, ids in zip(paper.questions, queries, strict=True)
    ]
    for i, j in enumerate(perm):
        foreign, ids = donors[i]
        rows[j].update(
            first_id=paper.questions[i].id,
            external_id=foreign,
            first_length=len(queries[i]),
            external_length=len(ids),
        )
    # 512 项只用于这一列。所有其他条件的短缓存已固定。
    text, stops = greedy(
        model,
        tokenizer,
        states,
        qm.new_ones((len(rows), header + 2 * BUDGET)),
        q,
        qm,
        lengths,
        LIMIT,
    )
    for r, s, done in zip(rows, text, stops, strict=True):
        r["results"]["store"] = prediction(s, done, r["references"]) | dict(kv_bytes=store_bytes)
    del states
    order = torch.tensor(perm, device=q.device)
    # QQ 用本题选择。DD 和 QQ 读取完全相同的一批 KV，回答的问题不同。
    for key, past in (caches | {"QQ": caches["DD"]}).items():
        t, tm = (q, qm) if key == "QQ" else (q[order], qm[order])
        targets = range(len(rows)) if key == "QQ" else perm
        size = sum(x.nbytes for layer in past for x in layer) // len(rows)
        if key[0] == key[1]:
            outputs, other, meta = answers_with_alternative(
                tokenizer, model, past, t, tm, lengths, marker, verify
            )
        else:
            outputs = respond(tokenizer, model, past, t, tm, lengths, verify)
        for i, j in enumerate(targets):
            r = rows[j]
            ans = prediction(*outputs[i], r["references"])
            if key[0] == key[1]:
                ans.update(meta[i], blocked=prediction(*other[i], r["references"]))
            else:
                ans["changed"] = changed[key][i]
            r["results"][key] = ans | dict(kv_bytes=size)
    return rows


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = paper_parser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    ref = {r["id"]: r for r in completed(args.reference) if r["later"]}
    papers = [p for p in load_qasper("test", args.source) if len(p.questions) > 1]
    if (len(papers), len(ref)) != (384, 1419):
        raise ValueError("需要完整多题论文与对应的已完成基线")
    solve = assignment_solver(args.solver)
    tokenizer, model = start(
        args.output,
        dict(
            study="external",
            model=args.model,
            source=str(args.source.resolve()),
            solver=args.solver,
            seed=args.seed,
            reference=str(args.reference.resolve()),
            split="test",
            budget=BUDGET,
            candidates=2 * BUDGET,
            max_new_tokens=LIMIT,
            questions=1419,
            documents=384,
            system_prompt=SYSTEM_PROMPT,
            question_format=QUESTION_FORMAT,
            blocked_token=1806,
            penalties=[0, 0.5, 1, 2, 4, 8],
        ),
    )
    if tokenizer.encode("Unanswerable", add_special_tokens=False) != [1806, 9217, 480]:
        raise ValueError("弃答词分词不匹配")
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer), SYSTEM_PROMPT)
    template = tokenizer.encode("Question:" + builder.parts().suffix, add_special_tokens=False)
    entries = [(p, encode(builder, p)) for p in papers]
    entries.sort(key=lambda x: (-len(x[0].questions), -len(x[1][0])))
    external = match_external(entries, args.seed)
    for paper, (ctx, header, queries, _) in entries:
        longest = max(max(map(len, queries)), max(len(external[q.id][1]) for q in paper.questions))
        if (
            len(ctx) - header < 2 * BUDGET
            or len(ctx) + longest + LIMIT > model.config.max_position_embeddings
            or header + BUDGET + max(map(len, queries)) + LIMIT - 1 > CAPACITY[LIMIT]
        ):
            raise ValueError(f"论文或问题越界 {paper.id}")
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    ids = [q.id for p, _ in entries for q in p.questions]
    if set(ids) != ref.keys() or [r["id"] for r in rows] != ids[: len(rows)]:
        raise ValueError("多题论文与首问基线或断点题序不匹配")
    seen = 0
    with path.open("a") as f:
        for i, (paper, tokens) in enumerate(entries, 1):
            seen += len(paper.questions)
            if seen <= len(rows):
                continue
            if seen - len(rows) != len(paper.questions):
                raise ValueError("断点必须在论文边界")
            batch = evaluate(
                tokenizer, model, paper, tokens, external, template, solve, 1806, i == 1
            )
            for r in batch:
                a = ref[r["id"]]
                if ref[r["first_id"]]["next_id"] != r["id"] or a["store_bytes"] != r["store_bytes"]:
                    raise ValueError("后问匹配或预存字节不同")
                for k, old in (
                    ("RR", a["later"]["static"]),
                    ("DD", a["later"]["free"]),
                    ("QQ", a["results"]["free"]),
                ):
                    if any(
                        r["results"][k][field] != old[field]
                        for field in ("prediction", "done", "f1", "kind", "abstain")
                    ):
                        raise ValueError(f"未复现原始问答 {r['id']} {k}")
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            rows.extend(batch)
            if i == 1 or i % 5 == 0:
                print(
                    f"{i}/384 documents, {seen}/1419 questions, {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    finish(args.output, rows, 1419, t0)


if __name__ == "__main__":
    main()
