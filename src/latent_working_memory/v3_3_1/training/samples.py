"""将原生段落与段级证据打包为当前阶段的 Qwen3 监督样本。"""

import random
import re

from ..chunking import Chunk, chunk_document, pack_multihop
from ..preparation.records import paragraph_text


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _encode_batch(tokenizer, texts):
    return tokenizer(texts, add_special_tokens=False)["input_ids"]


def chat_prompt(tokenizer, question):
    # 原文或粗块插在用户消息头与问题之间，位置 0 的系统头同时充当全局 sink。
    system = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    suffix = f"\n{question}<|im_end|>\n<|im_start|>assistant\n"
    return {"system_ids": _encode(tokenizer, system), "question_ids": _encode(tokenizer, suffix)}


def qa_ids(row, tokenizer):
    target = _encode(tokenizer, row["answer"])
    if tokenizer.eos_token_id is not None:
        target.append(tokenizer.eos_token_id)
    return {**chat_prompt(tokenizer, row["question"]), "answer_ids": target}


def _continuation_header(header, width):
    # 长标题的完整版本保留在原文；重复头给正文预留空间。
    limit = min(12, width // 2)
    return header if len(header) <= limit else header[:limit]


class ContextBudgetError(ValueError):
    """完整 QA 证据放不进当前课程窗口。"""


def _paragraph_pieces(paragraphs, indices, tokenizer, width):
    ids_batch = _encode_batch(tokenizer, [paragraph_text(paragraphs[j]) for j in indices])
    for j, ids in zip(indices, ids_batch, strict=True):
        para = paragraphs[j]
        header = _encode(tokenizer, f"[{para['title']}]\n") if len(ids) > width else []
        parts = chunk_document([ids], width, _continuation_header(header, width))
        yield j, parts, sum(len(c.token_ids) for c in parts)


def _supporting_pieces(row, tokenizer, width, max_tokens):
    paragraphs = row["paragraphs"]
    support = row["supporting_indices"]
    if any(type(j) is not int or not 0 <= j < len(paragraphs) for j in support):
        raise ValueError("supporting paragraph index out of range")
    pieces, used = {}, 0
    if support:
        for j, parts, size in _paragraph_pieces(paragraphs, sorted(set(support)), tokenizer, width):
            pieces[j] = parts
            used += size
    if used > max_tokens:
        raise ContextBudgetError("supporting paragraphs exceed the context curriculum budget")
    return pieces, used


def _select_qa_paragraphs(row, tokenizer, width, max_tokens, seed):
    pieces, used = _supporting_pieces(row, tokenizer, width, max_tokens)
    paragraphs = row["paragraphs"]
    distractors = [j for j in range(len(paragraphs)) if j not in pieces]
    random.Random(seed).shuffle(distractors)
    if used < max_tokens and distractors:
        batch_size = len(distractors) if max_tokens == float("inf") else 32
        misses = 0
        for start in range(0, len(distractors), batch_size):
            batch = distractors[start : start + batch_size]
            for j, parts, size in _paragraph_pieces(paragraphs, batch, tokenizer, width):
                if used + size <= max_tokens:
                    pieces[j] = parts
                    used += size
                    misses = 0
                else:
                    misses += 1
                if used >= max_tokens or misses >= 16:
                    break
            if used >= max_tokens or misses >= 16:
                break
    if not pieces:
        raise ContextBudgetError("no complete QA paragraph fits the context budget")
    return pieces


def pack_qa(row, tokenizer, config, max_tokens, multihop_index=0, seed=0, dispersion_ratio=None):
    """优先保留所有支撑段，按完整段落填充剩余预算，映射段级监督至块。"""
    width = config.model.encoding.max_chunk_tokens
    pieces = _select_qa_paragraphs(row, tokenizer, width, max_tokens, seed + multihop_index)
    support = row["supporting_indices"]
    selected = sorted(pieces)
    local = {j: i for i, j in enumerate(selected)}
    mapping = {}
    if dispersion_ratio is None:
        dispersion_ratio = config.training.data.dispersion_ratio
    packed, _ = pack_multihop(
        [pieces[j][0].token_ids for j in selected],
        [local[j] for j in support],
        multihop_index,
        max_chunk_tokens=width,
        dispersion_ratio=dispersion_ratio,
        seed=seed,
        paragraph_to_chunk=mapping,
    )
    # 长段首块已占满，独占一个打包位置。就地接回续块，保持段内顺序。
    long = {mapping[local[j]]: pieces[j] for j in selected if len(pieces[j]) > 1}
    chunks, spans = [], []
    for i, chunk in enumerate(packed):
        start = len(chunks)
        chunks.extend(long.get(i, [chunk]))
        spans.append(tuple(range(start, len(chunks))))
    mapped = {j: spans[mapping[local[j]]] for j in pieces}
    scores = row.get("loo_scores")
    if scores is not None and len(scores) != len(row["paragraphs"]):
        raise ValueError("loo_scores must align with paragraphs")
    order = row.get("hop_order") or (
        sorted(support, key=scores.__getitem__, reverse=True) if scores else support
    )
    evidence = list(dict.fromkeys(i for j in (*order, *support) for i in mapped[j]))
    sample = {
        "kind": "qa_collab",
        "chunks": chunks,
        "evidence": evidence,
        **qa_ids(row, tokenizer),
        "evidence_hops": [mapped[j] for j in dict.fromkeys(order)],
    }
    if scores is not None:
        # 同块有多个贡献时，保留该块最强支撑段的信号。
        block_scores = [float("-inf")] * len(chunks)
        for j in pieces:
            for i in mapped[j]:
                block_scores[i] = max(block_scores[i], scores[j])
        sample["loo_scores"] = block_scores
    if "actions" in row and config.stage == "stage_b_explicit":
        expanded, actions = set(), []
        for action in row["actions"]:
            tag = re.search(r"<expand>\s*(\d+)\s*</expand>\s*$", action)
            if tag:
                prefix = action[: tag.start()]
                for i in mapped[int(tag[1]) - 1]:
                    if i not in expanded:
                        expanded.add(i)
                        actions.append(prefix + f"<expand>{i + 1}</expand>")
                        prefix = ""
            else:
                actions.append(action)
        if len(actions) > config.model.expansion.max_rounds:
            raise ValueError("packed E-CoT actions exceed max_rounds")
        sample["actions"] = actions
    return sample


def lm_chunks(row, tokenizer, config, cap):
    title = row.get("title")
    header = _encode(tokenizer, f"[{title}]\n") if title else []
    paragraphs = []
    remaining = cap
    texts = row["paragraphs"]
    for start in range(0, len(texts), 32):
        if not remaining:
            break
        batch = _encode_batch(tokenizer, [text + "\n\n" for text in texts[start : start + 32]])
        if start == 0:
            batch[0] = header + batch[0]
        for ids in batch:
            paragraphs.append(ids[:remaining])
            remaining -= len(paragraphs[-1])
            if not remaining:
                break
    width = config.model.encoding.max_chunk_tokens
    header = _continuation_header(header, width)
    chunks = chunk_document(paragraphs, width, header)
    result, remaining = [], cap
    for chunk in chunks:
        size = min(len(chunk.token_ids), remaining)
        raw = size - (len(chunk.token_ids) - chunk.raw_token_count)
        if raw <= 0:
            break
        result.append(Chunk(chunk.token_ids[:size], raw))
        remaining -= size
    if len(result) == 1:
        # 短文仍须提供独立的前缀和续写目标。
        ids = result[0].token_ids
        pivot = max(len(header) + 1, len(ids) // 2)
        if pivot >= len(ids):
            raise ValueError("LM sample is too short for continuation supervision")
        body = ids[pivot : cap - len(header)]
        if not body:
            raise ValueError("LM context budget must fit a continuation after its title")
        result = [Chunk(ids[:pivot], pivot), Chunk(tuple(header) + body, len(body))]
    if len(result) < 2:
        raise ValueError("LM sample needs a prefix and a continuation")
    return result


def reconstruction_sample(chunks, tokenizer, rng):
    n = rng.randint(1, min(2, len(chunks)))
    start = rng.randrange(len(chunks) - n + 1)
    segment = chunks[start : start + n]
    answer = [token for c in segment for token in c.token_ids[-c.raw_token_count :]]
    prompt = rng.choice(("Repeat the passage.", "Reproduce the original text."))
    return {
        "kind": "ae",
        "chunks": segment,
        "question_ids": _encode(tokenizer, prompt),
        "answer_ids": answer,
    }


def continuation_sample(chunks, tokenizer):
    return {
        "kind": "zero_expand_reg",
        "chunks": chunks[:-1],
        "evidence": [],
        **chat_prompt(tokenizer, "Continue the passage."),
        "answer_ids": chunks[-1].token_ids[-chunks[-1].raw_token_count :],
    }
