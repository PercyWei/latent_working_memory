"""LCLM 的记忆槽与同一 decoder 的纯文本对照，共享预填缓存和回答协议。"""

from collections import Counter
import math
from statistics import fmean

import torch

from benchmarks.documents import PreparedConversation, PreparedQuestion, skipped_answer
from benchmarks.locomo.reader import prefill_prefixes, read_prefixes
from latent_working_memory.baselines.reader import context_ecr, ecr_metrics, generation_metrics
from latent_working_memory.baselines.vanilla.locomo import _encode_document
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder, qa_input_format


MEMORY_START = "<|memory_start|>"
MEMORY_END = "<|memory_end|>"
MEMORY_PLACEHOLDER = "<|memory|>"
_MEMORY_FRAME = f"{MEMORY_START}{MEMORY_PLACEHOLDER}{MEMORY_END}"


def base_vocab_size(tokenizer):
    """生成时只保留第一个记忆控制 token 之前的词表。"""
    ids = []
    for token in (MEMORY_START, MEMORY_END, MEMORY_PLACEHOLDER):
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is None or tokenizer.encode(token, add_special_tokens=False) != [tid]:
            raise ValueError(f"LCLM tokenizer must encode {token} as one token")
        ids.append(tid)
    return min(ids)


def lclm_input_format(tokenizer, mode="compressed"):
    settings = qa_input_format(tokenizer)
    if mode in ("compressed", "agent"):
        settings.update(
            memory_start_id=tokenizer.convert_tokens_to_ids(MEMORY_START),
            memory_end_id=tokenizer.convert_tokens_to_ids(MEMORY_END),
            memory_placeholder_id=tokenizer.convert_tokens_to_ids(MEMORY_PLACEHOLDER),
        )
    elif mode != "full_context":
        raise ValueError(f"unknown LCLM mode: {mode}")
    settings["base_vocab_size"] = base_vocab_size(tokenizer)
    return settings


class _LCLMReader:
    def __init__(self, decoder, decoder_tokenizer, input_format, prefill_chunk_size=4096,
                 system_prompt=QA_SYSTEM_PROMPT):
        self.decoder = decoder
        self.decoder_tokenizer = decoder_tokenizer
        self.vocab_size = input_format["base_vocab_size"]
        self.prefill_chunk_size = prefill_chunk_size
        self.prompt = QAInputBuilder(decoder_tokenizer, input_format, system_prompt)

    def _mark_overflows(self, turns, prefix_length, **stats):
        window = self.decoder.config.max_position_embeddings
        active = False
        for turn in turns:
            length = prefix_length + len(turn.inputs)
            if length + turn.sample.max_new_tokens > window:
                turn.inputs = skipped_answer(
                    "model_window_exceeded", prompt_tokens=length, **stats,
                    model_window=window, max_new_tokens=turn.sample.max_new_tokens,
                )
            else:
                active = True
        return active

    @torch.inference_mode()
    def answer_batch(self, states, questions, complete):
        active = []
        for state, question in zip(states, questions, strict=True):
            if isinstance(question.inputs, dict):
                complete(question, question.inputs)
            else:
                active.append((state, question))
        if not active:
            return
        states, questions = zip(*active)
        caches, lengths = zip(*states, strict=True)
        embed = self.decoder.get_input_embeddings()
        embeddings = [embed(torch.tensor(q.inputs, device=self.decoder.device)) for q in questions]

        def completed(index, result):
            question = questions[index]
            tokens = result["generated_token_ids"]
            result.update(
                prediction=self.decoder_tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                generated_tokens=len(tokens), decode_batch_size=len(active),
                prompt_tokens=lengths[index] + len(question.inputs),
            )
            complete(question, result)

        read_prefixes(self.decoder, caches, lengths, embeddings,
                      [q.sample.max_new_tokens for q in questions], self.decoder_tokenizer.eos_token_id,
                      completed, vocab_size=self.vocab_size)


class LCLMLoCoMo(_LCLMReader):
    mode = "compressed"

    def __init__(self, model, decoder_tokenizer, embed_tokenizer, input_format, prefill_chunk_size=4096,
                 system_prompt=QA_SYSTEM_PROMPT):
        super().__init__(model.decoder, decoder_tokenizer, input_format, prefill_chunk_size, system_prompt)
        self.model = model
        self.embed_tokenizer = embed_tokenizer
        self.compression_ratio = model.encoder.compression_ratio
        self.encoder_window_size = model.encoder.encoder_window_size

        frame = self.prompt.encode(_MEMORY_FRAME)
        placeholder = input_format["memory_placeholder_id"]
        if frame.count(placeholder) != 1:
            raise ValueError("LCLM chat template must preserve one memory placeholder")
        index = frame.index(placeholder)
        if frame[index - 1:index + 2] != [input_format["memory_start_id"], placeholder,
                                         input_format["memory_end_id"]]:
            raise ValueError("LCLM memory start, placeholder and end must be adjacent")
        self.sink_ids = frame[:index]
        self.end_id = frame[index + 1]
        self.prefix_frame = frame[:index + 2]

    @torch.inference_mode()
    def encode_token_ids(self, token_ids_list):
        if any(not ids for ids in token_ids_list):
            raise ValueError("LCLM requires a nonempty history")
        encoded = self.model.encoder(token_ids_list)
        if hasattr(self.model, "_project_latent_embeddings_synced"):
            projected = self.model._project_latent_embeddings_synced(encoded)
        else:
            projected = [self.model.adapter(row) for row in encoded]
        for ids, slots in zip(token_ids_list, projected, strict=True):
            expected = math.ceil(len(ids) / self.compression_ratio)
            if slots.ndim != 2 or len(slots) != expected:
                raise ValueError(f"LCLM expected {expected} memory slots, got shape {tuple(slots.shape)}")
        return projected

    def encode_history_ids(self, ids):
        return self.encode_token_ids([ids])[0]

    def _plan_history(self, history):
        ids = self.embed_tokenizer.encode(history, add_special_tokens=False)
        if not ids:
            raise ValueError("LCLM requires a nonempty history")
        stats = {
            "context_tokens": len(ids), "encoder_tokens": len(ids),
            "memory_tokens": math.ceil(len(ids) / self.compression_ratio),
            "compression_factor": self.compression_ratio,
        }
        return ids, stats

    @torch.inference_mode()
    def _prefill_memories(self, documents):
        memories = self.encode_token_ids(documents)
        embed = self.decoder.get_input_embeddings()
        sink = embed(torch.tensor(self.sink_ids, device=self.decoder.device))
        end = embed(torch.tensor([self.end_id], device=self.decoder.device))
        prefixes = [torch.cat((sink, slots.to(sink.dtype), end)) for slots in memories]
        caches = prefill_prefixes(self.decoder, prefixes, chunk_size=self.prefill_chunk_size)
        return [(cache, len(prefix)) for cache, prefix in zip(caches, prefixes, strict=True)]

    def encode_histories(self, histories):
        documents, stats = [], []
        for history in histories:
            ids, row = self._plan_history(history)
            length = len(self.sink_ids) + row["memory_tokens"] + 1
            if length >= self.decoder.config.max_position_embeddings:
                raise ValueError(f"LCLM memory prefix fills decoder window: {length} positions")
            documents.append(ids)
            stats.append(row)
        return list(zip(self._prefill_memories(documents), stats, strict=True))

    def _question_suffix(self, prompt):
        ids = self.prompt.encode(_MEMORY_FRAME + prompt)
        if ids[:len(self.prefix_frame)] != self.prefix_frame:
            raise ValueError("question changes LCLM memory prefix")
        return ids[len(self.prefix_frame):]

    def question_ids(self, state, prompt, max_new_tokens):
        suffix = self._question_suffix(prompt)
        length = state[1] + len(suffix) + max_new_tokens
        window = self.decoder.config.max_position_embeddings
        if length > window:
            raise ValueError(f"LCLM reader needs {length} positions (window {window})")
        return suffix

    def prepare_contexts(self, documents):
        contexts, active, token_ids = [], [], []
        for history, questions in documents:
            ids, stats = self._plan_history(history)
            memory_tokens = stats["memory_tokens"]
            prefix_length = len(self.sink_ids) + memory_tokens + 1
            turns = [
                PreparedQuestion(q, self._question_suffix(q.prompt.removeprefix(history)))
                for q in questions
            ]
            context = PreparedConversation(None, turns, stats)
            contexts.append(context)
            if self._mark_overflows(
                turns, prefix_length, context_tokens=len(ids), memory_tokens=memory_tokens,
            ):
                active.append(context)
                token_ids.append(ids)
        if active:
            for context, state in zip(active, self._prefill_memories(token_ids), strict=True):
                context.state = state
        return contexts


class LCLMFullContextLoCoMo(_LCLMReader):
    mode = "full_context"
    compression_ratio = 1

    @torch.inference_mode()
    def prepare_contexts(self, documents):
        # 共享前缀对齐完整聊天模板分词，跨正文与问题边界的 token 留给对应问题。
        contexts, active, prefixes = [], [], []
        for history, questions in documents:
            count = len(self.decoder_tokenizer.encode(history, add_special_tokens=False))
            if not count:
                raise ValueError("LCLM requires a nonempty history")
            prefix, turns = _encode_document(history, questions, self.prompt)
            stats = {"context_tokens": count, "encoder_tokens": count,
                     "memory_tokens": count, "compression_factor": 1}
            context = PreparedConversation(None, turns, stats)
            contexts.append(context)
            if self._mark_overflows(turns, len(prefix), context_tokens=count):
                active.append(context)
                prefixes.append(torch.tensor(prefix, device=self.decoder.device))
        if active:
            caches = prefill_prefixes(self.decoder, prefixes, chunk_size=self.prefill_chunk_size)
            for context, cache, prefix in zip(active, caches, prefixes, strict=True):
                context.state = (cache, len(prefix))
        return contexts


def _row_ecr(row):
    context = row.get("context")
    if not isinstance(context, dict):
        return None
    memory = context.get("memory_tokens")
    if not isinstance(memory, (int, float)) or isinstance(memory, bool) or memory < 0:
        return None
    if "agent_stop_reason" in row:
        expanded = row.get("expanded_tokens")
        if not isinstance(expanded, (int, float)) or isinstance(expanded, bool) or expanded < 0:
            return None
        view = memory + expanded
    else:
        view = memory
    return context_ecr(row, view)


def summarize_metrics(records, conversations):
    metrics = generation_metrics(records)
    metrics.update(ecr_metrics(records, _row_ecr))
    stats = [s for s in conversations.values() if s.get("context_tokens", 0) > 0]
    if stats:
        metrics["mean_memory_tokens"] = fmean(s["memory_tokens"] for s in stats)
        metrics["mean_retention_ratio"] = fmean(
            s["memory_tokens"] / s["context_tokens"] for s in stats
        )
    episodes = [r for r in records if isinstance(r, dict) and "agent_stop_reason" in r
                and r.get("status") != "skipped"]
    if not episodes:
        return metrics

    reasons = Counter(r["agent_stop_reason"] for r in episodes)
    calls = sum(r["tool_calls"] for r in episodes)
    invalid = sum(r["invalid_tool_calls"] for r in episodes)
    effective = []
    for row in episodes:
        context = row.get("context", {})
        if context.get("context_tokens", 0) > 0:
            tokens = context["memory_tokens"] + row["expanded_tokens"]
            effective.append((tokens, tokens / context["context_tokens"]))
    for name in ("agent_turns", "tool_calls", "successful_tool_calls", "invalid_tool_calls",
                 "expanded_tokens", "total_prompt_positions"):
        metrics[f"mean_{name}"] = fmean(r[name] for r in episodes)
    metrics.update(
        invalid_tool_call_rate=invalid / calls if calls else None,
        mean_expanded_segments=fmean(len(r["expanded_segments"]) for r in episodes),
        mean_effective_memory_tokens=fmean(t for t, _ in effective) if effective else None,
        mean_effective_retention_ratio=fmean(r for _, r in effective) if effective else None,
        completion_rate=reasons["final"] / len(episodes),
        incomplete_rate=(len(episodes) - reasons["final"]) / len(episodes),
        forced_final_rate=fmean(r["forced_final"] for r in episodes),
        agent_stop_reasons=dict(reasons),
    )
    return metrics
