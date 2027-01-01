"""构造 QA 评估和重放批次，按原文分块并映射证据标注。"""

from functools import partial
from itertools import groupby, islice
from pathlib import Path

from benchmarks.data import load_locomo, locomo_history, locomo_question_prompt
from benchmarks.documents import group_by_document, shard_groups
from benchmarks.longbench_qa.data import (
    SUBSET_QUESTION_FORMATS, SYSTEM_PROMPT as LONGBENCH_SYSTEM_PROMPT, load_longbench_qa,
    normalize_subsets as normalize_subsets,
)
from benchmarks.musique.data import official_context
from benchmarks.qa_extension import ContextBudgetError, extract_native_qa
from benchmarks.qa_extension.pool import DISPERSION_RATIO
from benchmarks.qasper.data import (
    QUESTION_FORMAT, SPLIT_FILES, SYSTEM_PROMPT, answerability_group, iter_qasper_papers,
)
from benchmarks.vendor.longbench import SUBSET_MAX_NEW_TOKENS
from latent_working_memory.prompts import QAInputBuilder, QA_SYSTEM_PROMPT, qa_input_format

from ..chunking import chunk_text
from ..preparation.records import batches, prefetch
from ..training.samples import pack_qa, qa_sample_from_chunks


DOCUMENT_FILES = {
    "locomo": Path("data/benchmarks/locomo/locomo10.json"),
    "qasper": Path("data/benchmarks/qasper") / SPLIT_FILES["test"],
    "longbench_qa": Path("data/benchmarks/longbench_qa"),
}


def normalize_musique_row(row):
    if "supporting_indices" in row:
        return row
    paragraphs = row.get("paragraphs")
    if not (
        isinstance(paragraphs, list)
        and paragraphs
        and all(isinstance(p, dict) and "paragraph_text" in p and "is_supporting" in p for p in paragraphs)
    ):
        raise ValueError(f"{row.get('id', '<unknown>')}: unsupported QA row format")
    if row.get("answerable") is False:
        raise ValueError(f"{row.get('id', '<unknown>')}: unanswerable MuSiQue question")
    context = official_context(paragraphs)
    _, supports, hops, _ = extract_native_qa(row, "musique")
    return {
        "id": str(row["id"]),
        "source": str(row.get("source") or "musique"),
        "question": row["question"],
        "answer": row["answer"],
        "answer_aliases": list(row.get("answer_aliases") or []),
        "official_context": context,
        "supporting_indices": supports,
        "hop_order": hops,
    }


def _prepare_musique(item, tokenizer, config, max_tokens):
    index, row = item
    row = normalize_musique_row(row)
    if "official_context" in row:
        text, spans = row["official_context"]
        enc = config.model.encoding
        chunks = chunk_text(
            text, tokenizer, max_chunk_tokens=enc.max_chunk_tokens, min_chunk_tokens=enc.min_chunk_tokens,
        )
        length = sum(len(chunk.token_ids) for chunk in chunks)
        if length > max_tokens:
            raise ContextBudgetError(
                f"{row['id']}: official MuSiQue context ({length}) exceeds --max-tokens {max_tokens}"
            )
        sample = qa_sample_from_chunks(row, tokenizer, chunks, spans)
    else:
        sample = pack_qa(
            row, tokenizer, config, max_tokens,
            seed=config.seed + index, dispersion_ratio=DISPERSION_RATIO,
        )
    if "official_context" in row or row["source"] == "musique-dev-ext":
        # 两种 MuSiQue 输入同一题均只有一组支撑段。
        sample["evidence_sets"] = [sorted(sample["evidence"])] if sample["evidence"] else []
    return index, row, sample


def musique_batches(shard, args, tokenizer, config):
    prepare = partial(_prepare_musique, tokenizer=tokenizer, config=config, max_tokens=args.max_tokens)
    window = max(args.batch_size * 4, 16)
    for packed in batches(prefetch(shard, prepare, window), window):
        yield from batches(sorted(packed, key=lambda item: len(item[2]["chunks"])), args.batch_size)


def _locomo_rows(path):
    previous = None
    for sample in load_locomo(path, with_evidence=True):
        meta = sample.metadata
        if meta["conversation_id"] != previous:
            previous = meta["conversation_id"]
            history = locomo_history(sample)
        spans = meta["evidence_spans"]
        yield {
            "id": sample.id, "source": "locomo", "document_id": meta["conversation_id"],
            "question": meta["question"], "category": meta["category"], "group": meta["category_name"],
            "references": sample.references, "history": history,
            "suffix": locomo_question_prompt(meta["question"], meta["category"]),
            "evidence_spans": [spans] if spans else [],
        }


def _qasper_rows(path):
    for paper, spans, annotations in iter_qasper_papers(path):
        for question, qa in zip(paper.questions, annotations, strict=True):
            alternatives = []
            for annotation in qa["answers"]:
                answer = annotation["answer"]
                if answer["unanswerable"]:
                    continue
                locations = [spans.get(s.replace("\n", " ").strip()) for s in answer["evidence"]]
                if locations and all(locations):
                    alternatives.append(locations)
            # 固定分组独立于预测，官方匹配到的答案类型另按模式记录。
            group = answerability_group(question.references)
            yield {
                "id": question.id, "source": "qasper", "document_id": paper.id,
                "question": question.question, "group": group, "references": question.references,
                "history": paper.history, "suffix": QUESTION_FORMAT.format(question=question.question),
                "evidence_spans": alternatives,
            }


def _longbench_qa_rows(path, subsets=None):
    for sample in load_longbench_qa(path, subsets):
        yield {
            "id": sample.id, "source": "longbench_qa", "dataset": sample.dataset,
            "task_type": sample.task_type, "document_id": sample.document_id, "group": sample.dataset,
            "question": sample.question, "references": list(sample.references), "history": sample.history,
            "suffix": SUBSET_QUESTION_FORMATS[sample.dataset].format(question=sample.question),
            "evidence_spans": [], "max_new_tokens": SUBSET_MAX_NEW_TOKENS[sample.dataset],
        }


def _evidence_sets(chunks, alternatives):
    sets = []
    for locations in alternatives:
        indices = set()
        for start, end in locations:
            overlap = {i for i, c in enumerate(chunks) if c.char_start < end and c.char_end > start}
            if not overlap:
                break
            indices.update(overlap)
        else:
            if indices and sorted(indices) not in sets:
                sets.append(sorted(indices))
    return sets


def document_sample_batches(args, path, config, tokenizer, rank, world, indices=None):
    """按原始题号筛选，再整篇分卡。CPU 匹配与 GPU 推理共享分块和问题提示。"""
    if args.benchmark == "longbench_qa":
        rows = _longbench_qa_rows(path, getattr(args, "subsets", None))
        system = LONGBENCH_SYSTEM_PROMPT
    elif args.benchmark == "locomo":
        rows = _locomo_rows(path)
        system = QA_SYSTEM_PROMPT
    else:
        rows = _qasper_rows(path)
        system = SYSTEM_PROMPT
    items = enumerate(islice(rows, args.max_samples))
    if indices is not None:
        items = ((i, row) for i, row in items if i in indices)
    groups = group_by_document(items, lambda item: item[1]["document_id"])
    shards = shard_groups(groups, world)
    if rank >= len(shards):
        return
    if args.benchmark == "longbench_qa" and args.max_new_tokens is None:
        # 只在相邻题目的预算变化时截断，保留同篇问题的连续性和跨批缓存。
        by_budget = groupby(shards[rank], lambda item: item[1]["max_new_tokens"])
        work = (batch for _, group in by_budget for batch in batches(group, args.batch_size))
    else:
        work = batches(shards[rank], args.batch_size)
    parts = QAInputBuilder(tokenizer, qa_input_format(tokenizer), system).parts()
    system_ids = tokenizer.encode(parts.prefix, add_special_tokens=False)
    enc = config.model.encoding
    previous = None
    for items in work:
        batch = []
        for index, row in items:
            key = row["document_id"]
            if key != previous:
                chunks = chunk_text(row["history"], tokenizer, enc.max_chunk_tokens, enc.min_chunk_tokens)
                length = sum(len(c.token_ids) for c in chunks)
                if length > args.max_tokens:
                    raise ContextBudgetError(f"{key}: context ({length}) exceeds --max-tokens {args.max_tokens}")
                previous = key
            evidence = _evidence_sets(chunks, row["evidence_spans"])
            sample = {
                "chunks": chunks, "system_ids": system_ids,
                "question_ids": tokenizer.encode(row["suffix"] + parts.suffix, add_special_tokens=False),
                "evidence": evidence[0] if evidence else [], "evidence_sets": evidence,
                "max_new_tokens": args.max_new_tokens if args.max_new_tokens is not None else row.get("max_new_tokens"),
            }
            batch.append((index, row, sample))
        yield batch


def document_batches(args, path, model, tokenizer, rank, world, indices=None):
    """只跨批保留末篇的只读粗表示，每题单独持有展开缓存。"""
    contexts = {}
    for batch in document_sample_batches(args, path, model.config, tokenizer, rank, world, indices):
        new = {}
        for _, row, sample in batch:
            key = row["document_id"]
            if key not in contexts:
                new.setdefault(key, sample)
        if new:
            states = model.encode_chunks_batch([s["chunks"] for s in new.values()])
            if model.config.stage != "stage0":
                states = model.prefill_memory_batch(list(new.values()), states)
            contexts.update(zip(new, states, strict=True))
            del states
        prepared = []
        for _, row, _ in batch:
            key = row["document_id"]
            state = contexts[key]
            prepared.append(state if model.config.stage == "stage0" else state.without_expanded())
        contexts = {key: contexts[key]}
        yield batch, prepared
        del prepared
