"""LCLM 的记忆槽与同一 decoder 的纯文本对照，共享预填缓存和回答协议。"""

import math

import torch

from benchmarks.documents import PreparedConversation, PreparedQuestion
from benchmarks.locomo.reader import prefill_prefixes, read_prefixes
from latent_working_memory.full_context.locomo import _encode_document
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
    if mode == "compressed":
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

    @torch.inference_mode()
    def answer_batch(self, states, questions, complete):
        embed = self.decoder.get_input_embeddings()
        embeddings = [embed(torch.tensor(q.inputs, device=self.decoder.device)) for q in questions]

        def completed(index, result):
            tokens = result["generated_token_ids"]
            result.update(prediction=self.decoder_tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                          generated_tokens=len(tokens), decode_batch_size=len(questions))
            complete(questions[index], result)

        caches, lengths = zip(*states, strict=True)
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

    @torch.inference_mode()
    def encode_histories(self, histories):
        documents = [self.embed_tokenizer.encode(history, add_special_tokens=False) for history in histories]
        memories = self.encode_token_ids(documents)
        embed = self.decoder.get_input_embeddings()
        sink = embed(torch.tensor(self.sink_ids, device=self.decoder.device))
        end = embed(torch.tensor([self.end_id], device=self.decoder.device))
        prefixes = []
        stats = []
        for ids, slots in zip(documents, memories, strict=True):
            length = len(sink) + len(slots) + 1
            if length >= self.decoder.config.max_position_embeddings:
                raise ValueError(f"LCLM memory prefix fills decoder window: {length} positions")
            prefixes.append(torch.cat((sink, slots.to(sink.dtype), end)))
            stats.append({"context_tokens": len(ids), "encoder_tokens": len(ids),
                          "memory_tokens": len(slots), "compression_factor": self.compression_ratio})
        caches = prefill_prefixes(self.decoder, prefixes, chunk_size=self.prefill_chunk_size)
        return [((cache, len(prefix)), row) for cache, prefix, row in zip(caches, prefixes, stats, strict=True)]

    def question_ids(self, state, prompt, max_new_tokens):
        ids = self.prompt.encode(_MEMORY_FRAME + prompt)
        if ids[:len(self.prefix_frame)] != self.prefix_frame:
            raise ValueError("question changes LCLM memory prefix")
        suffix = ids[len(self.prefix_frame):]
        length = state[1] + len(suffix) + max_new_tokens
        window = self.decoder.config.max_position_embeddings
        if length > window:
            raise ValueError(f"LCLM reader needs {length} positions (window {window})")
        return suffix

    def prepare_contexts(self, documents):
        encoded = self.encode_histories([history for history, _ in documents])
        contexts = []
        for (history, questions), (state, stats) in zip(documents, encoded, strict=True):
            prepared = []
            for question in questions:
                task = question.prompt.removeprefix(history)
                ids = self.question_ids(state, task, question.max_new_tokens)
                prepared.append(PreparedQuestion(question, ids))
            contexts.append(PreparedConversation(state, prepared, stats))
        return contexts


class LCLMFullContextLoCoMo(_LCLMReader):
    mode = "full_context"
    compression_ratio = 1

    @torch.inference_mode()
    def prepare_contexts(self, documents):
        # 共享前缀对齐完整聊天模板分词，跨正文与问题边界的 token 留给对应问题。
        window = self.decoder.config.max_position_embeddings
        prefixes, turns, stats = [], [], []
        for history, questions in documents:
            count = len(self.decoder_tokenizer.encode(history, add_special_tokens=False))
            if not count:
                raise ValueError("LCLM requires a nonempty history")
            prefix, prepared = _encode_document(history, questions, self.prompt, window)
            prefixes.append(torch.tensor(prefix, device=self.decoder.device))
            turns.append(prepared)
            stats.append({"context_tokens": count, "encoder_tokens": count,
                          "memory_tokens": count, "compression_factor": 1})
        caches = prefill_prefixes(self.decoder, prefixes, chunk_size=self.prefill_chunk_size)
        return [PreparedConversation((cache, len(prefix)), prepared, row)
                for cache, prefix, prepared, row in zip(caches, prefixes, turns, stats, strict=True)]


def summarize_metrics(records, conversations):
    stats = conversations.values()
    return {
        "mean_memory_tokens": sum(s["memory_tokens"] for s in stats) / len(conversations),
        "mean_retention_ratio": sum(s["memory_tokens"] / s["context_tokens"] for s in stats)
        / len(conversations),
    }
