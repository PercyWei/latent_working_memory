"""七项问答评估共用的文档索引、整块检索预算与原生阅读器。"""

from dataclasses import dataclass
from decimal import Decimal
from statistics import fmean
import time

import torch

from benchmarks.documents import PreparedConversation, PreparedQuestion, skipped_answer
from benchmarks.locomo.reader import prefill_prefixes, read_prefixes
from latent_working_memory.cli import positive_int
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder, qa_input_format
from latent_working_memory.v3_3_1.chunking import Chunk, chunk_text

from .reader import (
    context_ecr, ecr_metrics, generation_metrics, load_model, parse_chat_evaluation,
    resolve_eos_token_ids,
)


def budget_tag(top_k, budget_ratio, max_chunks, max_chunk_tokens):
    if top_k is not None:
        tag = f"k{top_k}"
    else:
        pct = format((Decimal(str(budget_ratio)) * 100).normalize(), "f")
        tag = "r" + pct.replace(".", "p")
        if max_chunks is not None:
            tag += f"_m{max_chunks}"
    if max_chunk_tokens != 512:
        tag += f"_c{max_chunk_tokens}"
    return tag


def parse_rag_evaluation(parser, argv, retrieval_type, context_prefix=""):
    parser.add_argument("--max-chunk-tokens", type=positive_int, default=512)
    parser.add_argument("--min-chunk-tokens", type=positive_int, help="默认取最大块长的 7/8")
    parser.add_argument("--prefill-chunk-size", type=positive_int, default=4096)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--top-k", type=positive_int, help="固定检索块数，默认 8")
    budget.add_argument("--budget-ratio", type=float, help="相对原文长度的完整提示预算，范围 (0, 1]")
    parser.add_argument("--max-chunks", type=positive_int, help="比例预算下的块数上限")
    args, settings = parse_chat_evaluation(parser, argv)
    if args.max_chunk_tokens > 512:
        parser.error("--max-chunk-tokens must be at most 512")
    if args.min_chunk_tokens is not None and args.min_chunk_tokens > args.max_chunk_tokens:
        parser.error("--min-chunk-tokens must not exceed --max-chunk-tokens")
    if args.budget_ratio is None:
        if args.max_chunks is not None:
            parser.error("--max-chunks requires --budget-ratio")
        if args.top_k is None:
            args.top_k = 8
    elif not 0 < args.budget_ratio <= 1:
        parser.error("--budget-ratio must be in (0, 1]")

    settings["prefill_chunk_size"] = args.prefill_chunk_size
    settings["context_prefix"] = context_prefix
    settings["retrieval"] = {
        "type": retrieval_type, "max_chunk_tokens": args.max_chunk_tokens,
        "min_chunk_tokens": args.min_chunk_tokens, "top_k": args.top_k,
        "budget_ratio": args.budget_ratio, "max_chunks": args.max_chunks,
        "budget_tag": budget_tag(
            args.top_k, args.budget_ratio, args.max_chunks, args.max_chunk_tokens,
        ),
    }
    return args, settings


def extract_retrieval_query(suffix: str, sample=None) -> str:
    question = getattr(sample, "metadata", {}).get("question")
    if isinstance(question, str) and question.strip():
        return question
    return suffix.rsplit("Question:", 1)[-1].strip()


def assemble_context(history: str, chunks: list[Chunk], ordered: list[int]) -> str:
    """连续块直接取覆盖区间，保留分词偏移之间的空白。"""
    spans = []
    start = previous = ordered[0]
    for index in ordered[1:]:
        if index != previous + 1:
            spans.append(history[chunks[start].char_start:chunks[previous].char_end])
            start = index
        previous = index
    spans.append(history[chunks[start].char_start:chunks[previous].char_end])
    return "\n\n".join(spans)


@dataclass
class IndexedDocument:
    history: str
    chunks: list[Chunk]
    index: object
    context_tokens: int
    index_seconds_per_question: float


class RAGAdapter:
    def __init__(self, settings, retriever, device):
        self.device = device
        self.retriever = retriever
        self.retrieval = settings["retrieval"]
        self.model_window = settings["model_window"]
        self.prefill_chunk_size = settings["prefill_chunk_size"]
        self.mixed_precision = settings["model"]["mixed_precision"]
        self.tokenizer, self.model, generation = load_model(
            settings["model"], settings["seed"], device,
        )
        if qa_input_format(self.tokenizer) != settings["input_format"]:
            raise ValueError("loaded chat input format differs from the evaluation plan")
        parts = QAInputBuilder(
            self.tokenizer, settings["input_format"], settings.get("system_prompt", QA_SYSTEM_PROMPT),
        ).parts()
        self.prefix = parts.prefix + settings["context_prefix"]
        self.prefix_ids = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix = parts.suffix
        self.musique = settings["context_prefix"] == "Context:\n"
        self.eos_ids = (resolve_eos_token_ids(self.model, self.tokenizer) if self.musique
                        else generation.eos_token_id)

    def prepare_contexts(self, documents):
        prepared = []
        for history, questions in documents:
            started = time.perf_counter()
            chunks = chunk_text(history, self.tokenizer, self.retrieval["max_chunk_tokens"],
                                self.retrieval["min_chunk_tokens"])
            if not chunks:
                raise ValueError(f"{questions[0].id}: empty document")
            index = self.retriever.index([history[c.char_start:c.char_end] for c in chunks])
            seconds = time.perf_counter() - started
            tokens = sum(len(c.token_ids) for c in chunks)
            state = IndexedDocument(history, chunks, index, tokens, seconds / len(questions))
            turns = [PreparedQuestion(q, q.prompt.removeprefix(history)) for q in questions]
            prepared.append(PreparedConversation(state, turns, {
                "context_tokens": tokens, "total_chunks": len(chunks), "index_seconds": seconds,
            }))
        return prepared

    def _select(self, doc, suffix, ranking):
        """预算试装和预填使用同一份 token，首个超出预算的块终止选择。"""
        encode = self.tokenizer.encode
        suffix_text = suffix + self.suffix
        suffix_ids = encode(suffix_text, add_special_tokens=False)
        overhead = len(self.prefix_ids) + len(suffix_ids)
        ratio = self.retrieval["budget_ratio"]
        stats = {}
        if ratio is None:
            sizes = [min(self.retrieval["top_k"], len(ranking))]
        else:
            target = int(doc.context_tokens * ratio)
            stats["budget_tokens"] = target
            limit = self.retrieval["max_chunks"] or len(ranking)
            sizes = range(1, min(limit, len(ranking)) + 1)

        for size in sizes:
            ordered = sorted(ranking[:size])
            context = assemble_context(doc.history, doc.chunks, ordered)
            if self.musique:
                # 与 Stage B 对齐，模板前缀、正文和问题分别分词。
                ids = self.prefix_ids + encode(context, add_special_tokens=False) + suffix_ids
            else:
                # 整段分词，保留正文与提问之间可能跨边界的 BPE token。
                ids = encode(self.prefix + context + suffix_text, add_special_tokens=False)
            if ratio is not None and len(ids) > target:
                if size == 1:
                    return None, None, skipped_answer(
                        "budget_infeasible", **stats, prompt_overhead_tokens=overhead,
                        top1_chunk_tokens=len(encode(context, add_special_tokens=False)),
                    )
                break
            selected, text, prompt = ordered, context, ids

        if ratio is not None:
            stats["unused_budget_tokens"] = target - len(prompt)
        tokens = len(prompt) - overhead if self.musique else len(encode(text, add_special_tokens=False))
        stats.update(prompt_tokens=len(prompt), selected_chunks=len(selected),
                     selected_chunk_indices=selected, selected_context_tokens=tokens,
                     retention_ratio=tokens / doc.context_tokens)
        # 非 MuSiQue 如发生边界合并，只在与独立前缀一致的 token 处切开。
        split = len(prompt) - len(suffix_ids)
        if prompt[split:] != suffix_ids:
            prefix = encode(self.prefix + text, add_special_tokens=False)
            split = next((i for i, (a, b) in enumerate(zip(prefix, prompt)) if a != b),
                         min(len(prefix), len(prompt) - 1))
        return prompt[:split], prompt[split:], stats

    @torch.no_grad()
    def answer_batch(self, states, questions, complete):
        started = time.perf_counter()
        rankings = self.retriever.rank_batch(
            [doc.index for doc in states],
            [extract_retrieval_query(q.inputs, q.sample) for q in questions],
        )
        rank_seconds = (time.perf_counter() - started) / len(questions)
        active = []
        for doc, q, (ranking, hits) in zip(states, questions, rankings, strict=True):
            started = time.perf_counter()
            prefix, suffix, stats = self._select(doc, q.inputs, ranking)
            stats["retrieval_seconds"] = rank_seconds + (time.perf_counter() - started)
            if prefix is None:
                complete(q, stats)
                continue
            if hits is not None:
                positive = min(hits, stats["selected_chunks"])
                stats.update(positive_hit_chunks=positive,
                             zero_score_filled_chunks=stats["selected_chunks"] - positive)
            if stats["prompt_tokens"] + q.sample.max_new_tokens > self.model_window:
                complete(q, skipped_answer("model_window_exceeded", **stats,
                                           model_window=self.model_window,
                                           max_new_tokens=q.sample.max_new_tokens))
                continue
            active.append((q, prefix, suffix, stats, doc.index_seconds_per_question))

        if not active:
            return
        batch, prefix_ids, suffix_ids, statistics, index_times = zip(*active)
        size = len(batch)
        started = time.perf_counter()
        results = [None] * size
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            prefixes = [torch.tensor(ids, device=self.device) for ids in prefix_ids]
            caches = prefill_prefixes(self.model, prefixes, chunk_size=self.prefill_chunk_size)
            embed = self.model.get_input_embeddings()
            suffixes = [embed(torch.tensor(ids, device=self.device)) for ids in suffix_ids]
            read_prefixes(self.model, caches, [len(p) for p in prefixes], suffixes,
                          [q.sample.max_new_tokens for q in batch], self.eos_ids,
                          results.__setitem__, native_logits=True)
        reader_seconds = (time.perf_counter() - started) / size
        for q, stats, index_seconds, result in zip(batch, statistics, index_times, results, strict=True):
            answer = result["generated_token_ids"]
            result.update(**stats, prediction=self.tokenizer.decode(answer, skip_special_tokens=True),
                          generated_tokens=len(answer), decode_batch_size=size,
                          reader_seconds=reader_seconds,
                          generation_seconds=index_seconds + stats["retrieval_seconds"] + reader_seconds)
            complete(q, result)


def summarize_rag_metrics(records, contexts):
    metrics = generation_metrics(records, extra_means=(
        "prompt_tokens", "generation_seconds", "retrieval_seconds", "reader_seconds",
        "selected_chunks", "selected_context_tokens", "retention_ratio",
        "budget_tokens", "unused_budget_tokens", "positive_hit_chunks", "zero_score_filled_chunks",
    ))
    metrics.update(ecr_metrics(
        records, lambda row: context_ecr(row, row.get("selected_context_tokens")),
    ))
    if contexts:
        for field in ("context_tokens", "total_chunks", "index_seconds"):
            metrics[f"mean_{field}"] = fmean(doc[field] for doc in contexts.values())
    hits = [row["positive_hit_chunks"] for row in records
            if row.get("status") != "skipped" and "positive_hit_chunks" in row]
    if hits:
        metrics["zero_hit_query_rate"] = hits.count(0) / len(hits)
    count = sum(row.get("skip_reason") == "budget_infeasible" for row in records)
    metrics.update(budget_infeasible_samples=count,
                   budget_infeasible_rate=count / len(records) if records else 0.0)
    return metrics
