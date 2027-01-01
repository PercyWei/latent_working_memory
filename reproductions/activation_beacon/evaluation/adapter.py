"""以 Activation Beacon 的只读正文快照逐题独立生成。"""

from copy import copy, deepcopy
from statistics import fmean
import time

import torch

from benchmarks.documents import PreparedConversation, PreparedQuestion, skipped_answer
from latent_working_memory.baselines.reader import context_ecr, ecr_metrics, generation_metrics
from latent_working_memory.baselines.vanilla.locomo import _encode_document
from latent_working_memory.prompts import QAInputBuilder, QA_SYSTEM_PROMPT


def _fork_memory(memory):
    # 上游只替换各层 KV 和输入张量，原地更新的列表与随机数生成器须独立。
    state = copy(memory)
    state.rng = deepcopy(memory.rng)
    state._all_beacon_sizes = memory._all_beacon_sizes.copy()
    state.sink_activations = [tuple(pair) for pair in memory.sink_activations]
    state.beacon_activations = memory.beacon_activations.copy()
    state.raw_activations = memory.raw_activations.copy()
    return state


def _kv_counts(memory):
    sink, beacon, raw = memory.get_memory_size()
    # 未满窗的 raw_activations 同时存有普通 token 和插入的 beacon。
    pending = 0 if memory._is_full_window else int((memory._beacon_indices == 1).sum())
    return {
        "beacon_tokens": beacon + pending, "tail_tokens": raw - pending,
        "sink_tokens": sink, "retained_kv_tokens": sink + beacon + raw,
    }


class ActivationBeaconAdapter:
    def __init__(self, model, tokenizer, input_format, max_context_tokens=None,
                 prefill_chunk_size=None, system_prompt=QA_SYSTEM_PROMPT):
        self.model = model
        self.tokenizer = tokenizer
        self.prompt = QAInputBuilder(tokenizer, input_format, system_prompt)
        self.max_context_tokens = max_context_tokens
        self.window = model.config.beacon_window
        self.ratio, = model.config.beacon_ratio
        self.chunk_size = prefill_chunk_size or self.window
        self.model_window = model.config.max_position_embeddings

    def _peak_positions(self, length, first_chunk):
        # 交错插入时，最后一个满窗在回收普通 KV 前的峰值可能大于最终保留量。
        windows, tail = divmod(length, self.window)
        end = windows * self.window
        sink = self.model.config.beacon_sink_size
        full_peak = self.window + end // self.ratio if windows else 0
        if end > first_chunk:
            full_peak += sink
        last = length // self.ratio + tail
        if length > first_chunk:
            last += sink
        return max(full_peak, last)

    def _prefill(self, prefix):
        self.model.memory.reset()
        try:
            ids = torch.tensor([prefix], device=self.model.device)
            for chunk in ids.split(self.chunk_size, dim=1):
                self.model(input_ids=chunk, logits_to_keep=1)
            return _fork_memory(self.model.memory)
        finally:
            self.model.memory.reset()

    def _prepare_document(self, history, questions):
        count = len(self.tokenizer.encode(history, add_special_tokens=False))
        stats = {
            "context_tokens": count, "beacon_ratio": self.ratio,
            "beacon_window": self.window, "beacon_stride": self.model.config.beacon_stride,
        }
        if self.max_context_tokens is not None and count > self.max_context_tokens:
            turns = [PreparedQuestion(q, skipped_answer(
                "max_context_tokens_exceeded", context_tokens=count,
                max_context_tokens=self.max_context_tokens,
            )) for q in questions]
            return PreparedConversation(None, turns, stats)

        prefix, turns = _encode_document(history, questions, self.prompt)
        first_chunk = min(len(prefix), self.chunk_size, self.window)
        if self._peak_positions(len(prefix), first_chunk) > self.model_window:
            for turn in turns:
                turn.inputs = skipped_answer(
                    "model_window_exceeded", context_tokens=count, model_window=self.model_window,
                    max_new_tokens=turn.sample.max_new_tokens,
                )
            return PreparedConversation(None, turns, stats)

        state = self._prefill(prefix)
        stats.update(_kv_counts(state))
        retained = stats["retained_kv_tokens"]
        stats["retention_ratio"] = retained / count if count else None
        for turn in turns:
            budget = turn.sample.max_new_tokens
            length = retained + len(turn.inputs)
            # 最后一个生成 token 不再送入模型。除读出预算外，检查每个窗口内的临时位置。
            peak = self._peak_positions(len(prefix) + len(turn.inputs) + budget - 1, first_chunk)
            if length + budget > self.model_window or peak > self.model_window:
                turn.inputs = skipped_answer(
                    "model_window_exceeded", prompt_tokens=length, model_window=self.model_window,
                    max_new_tokens=budget,
                )
        return PreparedConversation(state, turns, stats)

    @torch.inference_mode()
    def prepare_contexts(self, documents):
        with torch.autocast(self.model.device.type, enabled=False):
            return [self._prepare_document(history, questions) for history, questions in documents]

    def _answer(self, state, question):
        self.model.memory = _fork_memory(state)
        try:
            suffix = torch.tensor([question.inputs], device=self.model.device)
            started = time.perf_counter()
            output = self.model.generate(
                input_ids=suffix, attention_mask=torch.ones_like(suffix),
                do_sample=False, num_beams=1,
                max_new_tokens=question.sample.max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
            tokens = output[0, suffix.shape[1]:].tolist()
            elapsed = time.perf_counter() - started
        finally:
            self.model.memory.reset()
        return {
            "prediction": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "prompt_tokens": sum(state.get_memory_size()) + len(question.inputs),
            "generated_token_ids": tokens, "generated_tokens": len(tokens),
            "stop_reason": "eos" if tokens[-1] == self.tokenizer.eos_token_id else "max_new_tokens",
            "generation_seconds": elapsed,
        }

    @torch.inference_mode()
    def answer_batch(self, states, questions, complete):
        with torch.autocast(self.model.device.type, enabled=False):
            for state, question in zip(states, questions, strict=True):
                if isinstance(question.inputs, dict):
                    complete(question, question.inputs)
                else:
                    complete(question, self._answer(state, question))


def _row_ecr(row):
    context = row.get("context")
    if isinstance(context, dict):
        return context_ecr(row, context.get("retained_kv_tokens"))
    return None


def summarize_metrics(records, conversations):
    metrics = generation_metrics(records)
    metrics.update(ecr_metrics(records, _row_ecr))
    stats = [row for row in conversations.values() if "retained_kv_tokens" in row]
    for field in ("beacon_tokens", "tail_tokens", "retained_kv_tokens", "retention_ratio"):
        values = [row[field] for row in stats if row[field] is not None]
        if values:
            metrics[f"mean_{field}"] = fmean(values)
    return metrics
