"""从同一份记忆中选取完整区间。只在评分和明示的诊断对照使用证据标签。"""

from itertools import batched

import torch
from benchmarks.locomo.reader import read_prefixes
from benchmarks.scoring import score_locomo

from ..probe import prefill
from ..results import generation_metrics
from ..soft_inputs import SoftHistory


def selections(rankings, rows, conditions, primary, k):
    """错配在同对话中循环移位，维持整组边际选块分布。"""
    for i, (ranks, row) in enumerate(zip(rankings, rows, strict=True)):
        selected = {}
        for name in conditions:
            if name == "full":
                continue
            if name == "oracle":
                order = list(dict.fromkeys([*row["centers"], *ranks["random"]]))
            elif name == "mismatch":
                if len(rows) < 2:
                    raise ValueError("mismatch requires multiple questions over the same document")
                order = rankings[(i + len(rows) // 2) % len(rows)][primary]
            elif name == "omit":
                excluded = {j for span in row["overlap"] for j in span}
                order = [j for j in ranks[primary] if j not in excluded]
            else:
                order = ranks[name]
            selected[name] = sorted(order[:k])
        yield selected


def _batch_read(backend, prefix, requests, budget, locomo, batch_size):
    decoder = backend.decoder
    cache = prefill(decoder, prefix)
    for batch in batched(requests, batch_size):

        def complete(i, item):
            question, result, name, _, selected, slots = batch[i]
            ids = item["generated_token_ids"]
            prediction = backend.tokenizer.decode(ids, skip_special_tokens=True).strip()
            metrics = generation_metrics(ids, item["stop_reason"], prediction, question.reference)
            if locomo:
                metrics["f1"] = score_locomo(prediction, question.reference, int(question.category))
            result[name] = {
                "blocks": selected,
                "slots": slots,
                "prediction": prediction,
                **metrics,
            }

        read_prefixes(
            decoder,
            [cache] * len(batch),
            [len(prefix)] * len(batch),
            [request[3] for request in batch],
            [budget] * len(batch),
            backend.eos_id,
            complete,
            vocab_size=backend.vocab_size,
        )


def replay(
    backend,
    memory,
    questions,
    rows,
    chosen,
    locomo,
    include_full,
    sparse_batch_size,
    full_batch_size=32,
):
    budget = 50 if locomo else 128
    slots = torch.cat(memory.blocks)
    history = SoftHistory(slots, {}, [], {})
    prefix, _, _ = backend.prepare(history, questions[0].prompt, budget)
    sink = prefix[: -len(slots)]
    full, sparse = [], []
    for q, row, choices in zip(questions, rows, chosen, strict=True):
        _, suffix, _ = backend.prepare(history, q.prompt, budget)
        row["generation"] = result = {}
        row["reference"] = q.reference
        if include_full:
            full.append((q, result, "full", suffix, None, len(slots)))
        for name, indices in choices.items():
            pieces = [memory.blocks[j] for j in indices]
            inputs = torch.cat([*pieces, suffix])
            sparse.append((q, result, name, inputs, indices, len(inputs) - len(suffix)))
    if full:
        _batch_read(backend, prefix, full, budget, locomo, full_batch_size)
    if sparse:
        # 混合预算按块数稳定分组，减少左侧填充。固定预算保留原顺序。
        sparse.sort(key=lambda request: len(request[4]))
        _batch_read(backend, sink, sparse, budget, locomo, sparse_batch_size)
