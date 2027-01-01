"""同一篇科学论文中，让另一道真实问题决定保留位置的各层副本。"""

import argparse
from functools import cache
import json
from pathlib import Path
import time

import torch

from benchmarks.qasper.data import QUESTION_FORMAT, SYSTEM_PROMPT, load_qasper, answerability_group
from benchmarks.vendor.qasper import score_answer, normalize_answer
from latent_working_memory.prompts import QAInputBuilder, qa_input_format

from .budgets import assignment_solver, crossed
from .decoding import greedy, padded
from .demand import gather_heads, question_scores
from .localize import index_sets, retained
from .runtime import finish, prefill, start
from .statistics import MODELS

BUDGET = 256
LIMIT = 128


def match_questions(questions, queries):
    # 每篇最多十道题。已被使用的供体集合既决定下一道题，也决定全部后续候选。
    texts = [q.question.strip().casefold() for q in questions]
    sizes = list(map(len, queries))

    @cache
    def best(used):
        i = used.bit_count()
        if i == len(questions):
            return 0, ()
        options = []
        for j, text in enumerate(texts):
            if texts[i] == text or used & (1 << j):
                continue
            tail = best(used | (1 << j))
            if tail is not None:
                options.append((abs(sizes[i] - sizes[j]) + tail[0], (j, *tail[1])))
        return min(options, default=None)

    plan = best(0)
    if plan is None:
        raise ValueError("不能为每题分配同篇且题面不同的另一题")
    return plan[1]


def encode(builder, paper):
    queries = []
    for i, item in enumerate(paper.questions):
        text = builder.render(paper.history + QUESTION_FORMAT.format(question=item.question))
        enc = builder.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offset = text.index(paper.history)
        begin = enc.char_to_token(offset)
        cut = enc.char_to_token(offset + len(paper.history) + 2)
        if not 0 < begin < cut < len(enc.input_ids) or cut - begin < BUDGET:
            raise ValueError(f"论文或问题分词边界不可用 {paper.id}")
        if i == 0:
            header, context = begin, enc.input_ids[:cut]
        elif begin != header or enc.input_ids[:cut] != context:
            raise ValueError("同文的预填内容不一致")
        queries.append(enc.input_ids[cut:])
    donors = match_questions(paper.questions, queries) if len(queries) > 1 else ()
    return context, header, queries, donors


def prediction(text, done, refs):
    f1, kind = score_answer(text, refs)
    return dict(
        prediction=text,
        done=done,
        f1=f1,
        kind=kind,
        abstain=normalize_answer(text) == "unanswerable",
    )


def evaluate(model, tokenizer, paper, tokens, solve):
    context, header, queries, donors = tokens
    b, n = len(queries), len(context)
    q, qm = padded(queries)
    if n + q.size(1) + LIMIT > model.config.max_position_embeddings:
        raise ValueError(f"超出原生窗口 {paper.id}")
    source = prefill(model, torch.tensor([context], device=q.device))
    states = [tuple(x.expand(b, -1, -1, -1) for x in layer) for layer in source]
    mask = qm.new_ones((b, n))
    eligible = mask.bool()
    eligible[:, :header] = False
    lengths = mask.sum(1)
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
                donor_id=paper.questions[donors[i]].id if donors else None,
                donor_length=len(queries[donors[i]]) if donors else None,
                results={},
                exchange={},
            )
        )
    predictions, done = greedy(model, tokenizer, states, mask, q, qm, lengths, LIMIT)
    for r, text, stop in zip(rows, predictions, done, strict=True):
        r["results"]["full"] = prediction(text, stop, r["references"])

    raw, score = question_scores(model.model, states, mask, qm, eligible, input_ids=q)
    native = index_sets(score, eligible, BUDGET)[0]
    layers, _, heads, _ = native.shape
    prefix = torch.arange(header, device=q.device).expand(layers, b, heads, -1)
    visible = qm.new_ones((b, header + BUDGET))

    def run(key, indices, change):
        keep = torch.cat((prefix, indices), -1)
        if (keep[..., 1:] <= keep[..., :-1]).any():
            raise ValueError("头内顺序或唯一性错误")
        outputs, ends = greedy(
            model, tokenizer, gather_heads(states, keep), visible, q, qm, lengths, LIMIT
        )
        measured = torch.stack(
            (retained(raw, indices).sum(0), retained(score, indices).sum(0), change), 1
        )
        for r, text, stop, metrics in zip(rows, outputs, ends, measured.tolist(), strict=True):
            rec = prediction(text, stop, r["references"])
            rec.update(attention=metrics[0], score=metrics[1], changed=metrics[2])
            r["results" if key == "QQ" else "exchange"][key] = rec

    zero = score.new_zeros(b)
    run("QQ", native, zero)
    if donors:
        order = torch.tensor(donors, device=q.device)
        other = native.index_select(1, order)
        run("DD", other, zero)
        for key, base, w in (("DQ", other, score), ("QD", native, score.index_select(1, order))):
            indices, change = crossed(base, w, solve)
            if not torch.equal(indices.flatten(2).sort(-1).values, base.flatten(2).sort(-1).values):
                raise ValueError("同文重分配改变了逐位置副本")
            run(key, indices, change)
    return rows


@torch.inference_mode()
def main():
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS[:2], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    papers = load_qasper("test", args.source)
    if (len(papers), sum(len(p.questions) for p in papers)) != (416, 1451):
        raise ValueError("需要完整的 QASPER v0.3 test")
    solve = assignment_solver(args.solver)
    tokenizer, model = start(
        args.output,
        dict(
            study="same-paper",
            model=args.model,
            source=str(args.source.resolve()),
            solver=args.solver,
            split="test",
            budget=BUDGET,
            max_new_tokens=LIMIT,
            system_prompt=SYSTEM_PROMPT,
            question_format=QUESTION_FORMAT,
            questions=1451,
            documents=416,
        ),
    )
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer), SYSTEM_PROMPT)
    entries = [(p, encode(builder, p)) for p in papers]
    entries.sort(key=lambda pair: -len(pair[1][0]) * len(pair[0].questions))
    path = args.output / "details.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    ids = [q.id for paper, _ in entries for q in paper.questions]
    if [r["id"] for r in rows] != ids[: len(rows)]:
        raise ValueError("已保存记录的顺序与输入不一致")
    completed = 0
    with path.open("a") as stream:
        for i, (paper, tokens) in enumerate(entries, 1):
            completed += len(paper.questions)
            if completed <= len(rows):
                continue
            if completed - len(rows) != len(paper.questions):
                raise ValueError("断点必须在论文边界")
            result = evaluate(model, tokenizer, paper, tokens, solve)
            stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result))
            stream.flush()
            rows.extend(result)
            if i == 1 or i % 5 == 0:
                print(
                    f"{i}/416 documents, {len(rows)}/1451 questions, {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    finish(args.output, rows, 1451, t0)


if __name__ == "__main__":
    main()
