"""多题共享正文的 QA 评估。先按原文分块，再把标注映射到块。"""

from collections import OrderedDict
from dataclasses import replace
from itertools import islice
from pathlib import Path

from benchmarks.data import load_locomo, locomo_history, locomo_question_prompt
from benchmarks.documents import group_by_document, shard_groups
from benchmarks.qasper.data import QUESTION_FORMAT, SPLIT_FILES, SYSTEM_PROMPT, iter_qasper_papers
from latent_working_memory.prompts import QAInputBuilder, QA_SYSTEM_PROMPT, qa_input_format

from ..chunking import chunk_text
from ..preparation.records import batches
from ..training.samples import ContextBudgetError


DOCUMENT_FILES = {
    "locomo": Path("data/benchmarks/locomo/locomo10.json"),
    "qasper": Path("data/benchmarks/qasper") / SPLIT_FILES["test"],
}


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
            unavailable = sum(ref["type"] == "none" for ref in question.references)
            group = "answerable" if not unavailable else (
                "unanswerable" if unavailable == len(question.references) else "mixed"
            )
            yield {
                "id": question.id, "source": "qasper", "document_id": paper.id,
                "question": question.question, "group": group, "references": question.references,
                "history": paper.history, "suffix": QUESTION_FORMAT.format(question=question.question),
                "evidence_spans": alternatives,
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
    rows = _locomo_rows(path) if args.benchmark == "locomo" else _qasper_rows(path)
    items = enumerate(islice(rows, args.max_samples))
    if indices is not None:
        items = ((i, row) for i, row in items if i in indices)
    groups = group_by_document(items, lambda item: item[1]["document_id"])
    shards = shard_groups(groups, world)
    if rank >= len(shards):
        return
    system = QA_SYSTEM_PROMPT if args.benchmark == "locomo" else SYSTEM_PROMPT
    parts = QAInputBuilder(tokenizer, qa_input_format(tokenizer), system).parts()
    system_ids = tokenizer.encode(parts.prefix, add_special_tokens=False)
    enc = config.model.encoding
    previous = None
    for items in batches(shards[rank], args.batch_size):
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
            }
            batch.append((index, row, sample))
        yield batch


def document_batches(args, path, model, tokenizer, rank, world, indices=None, keep_coarse=False):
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
                states = model.prefill_memory_batch(list(new.values()), states, keep_coarse=keep_coarse)
            contexts.update(zip(new, states, strict=True))
            del states
        prepared = []
        for _, row, _ in batch:
            key = row["document_id"]
            state = contexts[key]
            prepared.append(state if model.config.stage == "stage0" else replace(state, expanded_kv=OrderedDict()))
        contexts = {key: contexts[key]}
        yield batch, prepared
        del prepared
