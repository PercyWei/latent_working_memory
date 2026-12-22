"""将原生段落与段级证据打包为当前阶段的 Qwen3 监督样本。"""

from collections.abc import Sequence
import random
import re
from typing import NamedTuple

from benchmarks.qa_extension.ordering import (
    order_qa_paragraphs, paragraph_token_lengths, qa_paragraph_order, render_ordered_paragraphs,
)

from ..chunking import Chunk, chunk_text


DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
QA_SYSTEM_PROMPT = "Answer the question using the provided context. Give only a short answer."
AE_PROMPTS = (
    "Reproduce the above context verbatim.",
    "Repeat the passage word for word.",
    "Reproduce the original text exactly.",
    "Transcribe the provided context verbatim.",
    "Write out the above passage without any changes.",
    "Copy the given context exactly as written.",
    "Repeat the above text verbatim.",
    "Output the original passage word for word.",
)
_CHAT_BOUNDS = {}


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _chat_bounds(tokenizer, system_prompt):
    template = getattr(tokenizer, "chat_template", None)
    template = template if isinstance(template, str) else None
    key = (
        template, getattr(tokenizer, "bos_token", None), getattr(tokenizer, "eos_token", None),
        system_prompt,
    )
    if key not in _CHAT_BOUNDS:
        if template and template.strip() and hasattr(tokenizer, "apply_chat_template"):
            marker = "<|lwm_memory_slot_placeholder|>"
            rendered = tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": marker}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            assert rendered.count(marker) == 1
            bounds = tuple(rendered.split(marker))
        else:
            bounds = (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n",
                "<|im_end|>\n<|im_start|>assistant\n",
            )
        _CHAT_BOUNDS[key] = bounds
    return _CHAT_BOUNDS[key]


def _answer_ids(tokenizer, answer):
    eos = tokenizer.eos_token_id
    return _encode(tokenizer, answer) + ([eos] if eos is not None else [])


def memory_prompt(tokenizer, instruction, *, system_prompt=DEFAULT_SYSTEM_PROMPT):
    # 原文或粗块插在用户消息内，位置 0 的系统头同时充当全局 sink。
    prefix, suffix = _chat_bounds(tokenizer, system_prompt)
    return {
        "system_ids": _encode(tokenizer, f"{prefix}Context:\n"),
        "question_ids": _encode(tokenizer, f"\n\n{instruction}{suffix}"),
    }


def chat_prompt(tokenizer, question):
    return memory_prompt(tokenizer, f"Question: {question}", system_prompt=QA_SYSTEM_PROMPT)


def qa_ids(row, tokenizer):
    return {
        **chat_prompt(tokenizer, row["question"]),
        "answer_ids": _answer_ids(tokenizer, row["answer"]),
    }


def instruct_ids(row, tokenizer):
    context = (row.get("context") or "").strip()
    question = row["question"].lstrip("\n")
    content = f"{context}\n\n{question}" if context else question
    prefix, suffix = _chat_bounds(tokenizer, DEFAULT_SYSTEM_PROMPT)
    return {
        "system_ids": _encode(tokenizer, prefix),
        "question_ids": _encode(tokenizer, f"{content}{suffix}"),
        "answer_ids": _answer_ids(tokenizer, row["answer"]),
    }


def compressed_instruct_sample(row, tokenizer, config, cap):
    context = (row.get("context") or "").strip()
    if not context:
        raise ValueError("compressed instruct sample requires nonempty context")
    enc = config.model.encoding
    chunks = chunk_text(
        context, tokenizer, max_chunk_tokens=enc.max_chunk_tokens,
        min_chunk_tokens=enc.min_chunk_tokens, max_tokens=cap,
    )
    if not chunks:
        raise ValueError("compressed instruct sample requires nonempty context")
    return {"kind": "zero_expand_reg", "chunks": chunks, "evidence": [], **qa_ids(row, tokenizer)}


def qa_length_orders(row, tokenizer, config, index, requested=None):
    """原版按原序读取。扩长档保留全部原生段落，只从本题已有的额外干扰段补足预算。"""
    native = row["native_paragraph_count"]
    paragraphs = row["paragraphs"]
    support = set(row["supporting_indices"])
    if not 0 < native <= len(paragraphs) or not support or not support <= set(range(native)):
        raise ValueError(f"{row['id']}: multi-length QA requires native gold evidence")
    if requested == "original":
        return {"original": list(range(native))}
    sizes = list(paragraph_token_lengths(paragraphs, tokenizer))
    if not 16384 <= sum(sizes) <= 32768:
        raise ValueError(f"{row['id']}: expected a 16K–32K expanded QA pool")
    original = dict(enumerate(sizes[:native]))
    base = sum(original.values())
    seed = config.seed + index
    rng = random.Random(seed)
    orders = {"original": list(original)}
    extras = list(range(native, len(sizes)))
    rng.shuffle(extras)
    for name, cap in (("4k", 4096), ("8k", 8192), ("8k-16k", 16384), ("16k-32k", 32768)):
        if base > cap or (requested is not None and requested != name):
            continue
        selected = original.copy()
        used = base
        # 长档直接复用 QA 池中已按题随机扩至 16K–32K 的完整段落集合。
        target = rng.randint(8193, 16384) if name == "8k-16k" else cap
        for j in extras:
            if used >= target:
                break
            if used + sizes[j] <= cap:
                selected[j] = sizes[j]
                used += sizes[j]
        if name in {"4k", "8k"} and (used < cap - 512 or used == base):
            continue
        if name == "8k-16k" and used <= 8192:
            continue
        orders[name] = order_qa_paragraphs(
            selected, support, index, config.model.encoding.max_chunk_tokens,
            config.training.data.dispersion_ratio, seed,
        )
    return orders


def _pack_actions(actions, paragraph_chunks):
    expanded, packed = set(), []
    for action in actions:
        tag = re.search(r"<expand>\s*(\d+)\s*</expand>\s*$", action)
        if tag:
            prefix = action[: tag.start()]
            for i in paragraph_chunks[int(tag[1]) - 1]:
                if i not in expanded:
                    expanded.add(i)
                    packed.append(prefix + f"<expand>{i + 1}</expand>")
                    prefix = ""
        else:
            packed.append(action)
    return packed


def pack_qa_order(row, tokenizer, config, order):
    """展开增益打分与 B/C 训练共用同一份段号序列。"""
    enc = config.model.encoding
    context, spans, _ = render_ordered_paragraphs(row["paragraphs"], order)
    chunks = chunk_text(
        context, tokenizer, max_chunk_tokens=enc.max_chunk_tokens,
        min_chunk_tokens=enc.min_chunk_tokens,
    )
    return qa_sample_from_chunks(row, tokenizer, config, chunks, spans)


def pack_qa(row, tokenizer, config, max_tokens, multihop_index=0, seed=0, dispersion_ratio=None):
    """按当前阶段的分块设置构造问答样本，映射段级监督至块。"""
    if "qa_view" in row:
        length, tokens, order = row["qa_view"]
        sample = pack_qa_order(row, tokenizer, config, order)
        actual = sum(len(c.token_ids) for c in sample["chunks"])
        if actual > max_tokens or (not config.training.online_gain and tokens != actual):
            raise ValueError(f"{row['id']}: {length} differs from its scored context or exceeds budget")
        sample["qa_length"] = length
        return sample
    if dispersion_ratio is None:
        dispersion_ratio = config.training.data.dispersion_ratio
    order = qa_paragraph_order(
        row, tokenizer, max_tokens, seed, dispersion_ratio, multihop_index,
        config.model.encoding.max_chunk_tokens,
    )
    return pack_qa_order(row, tokenizer, config, order)


def qa_sample_from_chunks(row, tokenizer, config, chunks, spans):
    """正文和分块固定后，将真值段落映射到对应块。"""
    support = row["supporting_indices"]
    overlap_sizes = {
        j: {
            i: overlap for i, chunk in enumerate(chunks)
            if (overlap := min(pe, chunk.char_end) - max(ps, chunk.char_start)) > 0
        }
        for j, (ps, pe) in spans.items()
    }
    mapped = {j: tuple(overlaps) for j, overlaps in overlap_sizes.items()}
    scores = row.get("loo_scores")
    if scores is not None and len(scores) != len(row["paragraphs"]):
        raise ValueError("loo_scores must align with paragraphs")
    # 训练按原始段号升序取块，共享块只取一次。逐跳评估单独保留推理顺序。
    evidence = list(dict.fromkeys(i for j in sorted(support) for i in mapped[j]))
    eval_order = row.get("hop_order") or (
        sorted(support, key=scores.__getitem__, reverse=True) if scores else support
    )
    sample = {
        "kind": "qa_collab",
        "chunks": chunks,
        "evidence": evidence,
        **qa_ids(row, tokenizer),
        "evidence_hops": [mapped[j] for j in dict.fromkeys(eval_order)],
    }
    if scores is not None:
        # 同块有多个贡献时，保留最大的段落分数。
        block_scores = [float("-inf")] * len(chunks)
        for j, indices in mapped.items():
            for i in indices:
                block_scores[i] = max(block_scores[i], scores[j])
        sample["loo_scores"] = block_scores
    if "actions" in row and config.stage == "stage_b_explicit":
        max_rounds = config.model.expansion.max_rounds
        actions = _pack_actions(row["actions"], mapped)
        if len(actions) > max_rounds:
            primary = {
                j: (max(overlaps, key=lambda i: (overlaps[i], -i)),) if overlaps else ()
                for j, overlaps in overlap_sizes.items()
            }
            actions = _pack_actions(row["actions"], primary)
            if len(actions) > max_rounds:
                raise ValueError("packed E-CoT actions exceed max_rounds")
        sample["actions"] = actions
    return sample


def lm_chunks(row, tokenizer, config, cap):
    title = row.get("title")
    prefix = f"[{title}]\n" if title else ""
    text = prefix + "".join(p + "\n\n" for p in row["paragraphs"])
    enc = config.model.encoding
    result = chunk_text(
        text, tokenizer, max_chunk_tokens=enc.max_chunk_tokens,
        min_chunk_tokens=enc.min_chunk_tokens, max_tokens=cap,
    )
    if len(result) == 1:
        # 短文仍须提供独立的前缀和续写目标。
        ids = result[0].token_ids
        if len(ids) < 2:
            raise ValueError("LM sample is too short for continuation supervision")
        pivot = len(ids) // 2
        result = [Chunk(ids[:pivot]), Chunk(ids[pivot:])]
    if len(result) < 2:
        raise ValueError("LM sample needs a prefix and a continuation")
    return result


def draw_reconstruction(chunks, rng):
    """先确定重构片段与提示。即使随后改用 NTP，也保留相同的随机数消耗。"""
    n = rng.randint(1, min(2, len(chunks)))
    start = rng.randrange(len(chunks) - n + 1)
    return chunks[start : start + n], rng.choice(AE_PROMPTS)


def pack_reconstruction(tokenizer, segment, prompt):
    answer = [token for c in segment for token in c.token_ids]
    if tokenizer.eos_token_id is not None:
        answer.append(tokenizer.eos_token_id)
    return {
        "kind": "ae",
        "chunks": segment,
        **memory_prompt(tokenizer, prompt),
        "answer_ids": answer,
    }


def reconstruction_sample(chunks, tokenizer, rng):
    """验证和独立评估每篇文档都要重构，按与训练相同的顺序抽样。"""
    segment, prompt = draw_reconstruction(chunks, rng)
    return pack_reconstruction(tokenizer, segment, prompt)


def _split_positive(total, parts, rng):
    if parts == 1:
        return [total]
    cuts = sorted(rng.sample(range(1, total), parts - 1))
    return [b - a for a, b in zip((0, *cuts), (*cuts, total))]


def interleaved_lm_sample(chunks, rng):
    m = len(chunks)
    if m < 2:
        raise ValueError("LM sample needs a prefix and a continuation")
    pairs = 1 if m <= 3 else rng.randint(1, min(4, m // 2))
    comp_total = min(m - pairs, max(pairs, round(m * rng.uniform(0.5, 0.7))))
    comp_runs = _split_positive(comp_total, pairs, rng)
    raw_runs = _split_positive(m - comp_total, pairs, rng)
    return {"kind": "ntp", "chunks": chunks, "spans": tuple(zip(comp_runs, raw_runs, strict=True))}


class NTPLayout(NamedTuple):
    compressed: tuple[int, ...]
    raw_spans: tuple[tuple[int, int], ...]
    token_count: int


def ntp_layout(sample):
    """NTP 样本构造后分块和跨度固定，采样、分卡、前向和评估共用一次解析。"""
    if "_ntp_layout" not in sample:
        chunks = sample["chunks"]
        compressed, raw_spans = ntp_span_indices(chunks, sample["spans"])
        count = sum(len(chunks[i].token_ids) for start, end in raw_spans for i in range(start, end))
        sample["_ntp_layout"] = NTPLayout(compressed, raw_spans, count)
    return sample["_ntp_layout"]


def ntp_span_indices(chunks, spans):
    if not isinstance(spans, Sequence) or not spans or any(
        not isinstance(span, Sequence) or len(span) != 2
        or any(type(v) is not int or v < 1 for v in span)
        for span in spans
    ):
        raise ValueError("Stage 0 spans must contain positive compressed/raw length pairs")
    if sum(c + r for c, r in spans) != len(chunks):
        raise ValueError("Stage 0 spans do not cover chunks")
    compressed_indices, raw_spans = [], []
    offset = 0
    for comp_len, raw_len in spans:
        raw_start = offset + comp_len
        raw_end = raw_start + raw_len
        compressed_indices.extend(range(offset, raw_start))
        raw_spans.append((raw_start, raw_end))
        offset = raw_end
    return tuple(compressed_indices), tuple(raw_spans)


def continuation_sample(chunks, tokenizer):
    return {
        "kind": "zero_expand_reg",
        "chunks": chunks[:-1],
        "evidence": [],
        **memory_prompt(tokenizer, "Continue the passage."),
        "answer_ids": chunks[-1].token_ids,
    }
