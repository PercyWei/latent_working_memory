"""按正文共享 SeDeM 记忆，按题筛选、解压并独立维护两段解码缓存。"""

from dataclasses import dataclass
from statistics import fmean
import time

import torch

from benchmarks.documents import PreparedConversation, PreparedQuestion, skipped_answer
from latent_working_memory.baselines.reader import context_ecr, ecr_metrics, generation_metrics
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder
from reproductions.sedem.windowing import window_document


@dataclass
class ReaderInputs:
    ids: list[int]
    indices: list[int] | None
    statistics: dict


class SeDeMAdapter:
    def __init__(
        self, model, selector=None, top_k=8, prefill_chunk_size=4096,
        system_prompt=QA_SYSTEM_PROMPT,
    ):
        self.model = model
        self.selector = selector
        self.top_k = top_k
        self.prefill_chunk_size = prefill_chunk_size
        self.tokenizer = model.tokenizer
        self.prompt = QAInputBuilder(self.tokenizer, model.input_format, system_prompt)
        self.window = model.decoder.config.max_position_embeddings

    def _prepare_document(self, history, samples):
        model = self.model
        blocks = window_document(self.tokenizer, {"context": history}, model.segment_length)
        count = len(blocks.lengths)
        stats = {
            "context_tokens": len(blocks.ids), "num_blocks": count,
            "memory_tokens": count * model.memory_slots, "segment_length": model.segment_length,
            "memory_slots": model.memory_slots, "compression_factor": model.compression_factor,
        }
        tasks = [sample.prompt.removeprefix(history) for sample in samples]
        bank = None
        if self.selector is not None:
            query_ids = [self.tokenizer.encode(task.strip(), add_special_tokens=False)
                         for task in tasks]
            bank, _, queries = model.encode_document(blocks, query_ids)
            keys = self.selector.scorer.encode_keys(bank.unsqueeze(0))

        questions = []
        for i, sample in enumerate(samples):
            ids = self.prompt.encode(tasks[i], add_special_tokens=False)
            indices = None
            positions = len(blocks.ids)
            if self.selector is not None:
                scores = self.selector.scorer.score_keys(queries[i], keys)[0]
                # 按原文顺序注入，可能不足一窗的尾块始终位于最后。
                indices = sorted(scores.topk(min(self.top_k, count)).indices.tolist())
                positions = sum(blocks.lengths[i] for i in indices)

            # 上游先注入解压序列，再读一个 FT 嵌入和完整的问答模板。
            length = positions + 1 + len(ids)
            question_stats = {
                "selected_blocks": count if indices is None else len(indices),
                "decompressed_positions": positions, "prompt_tokens": length,
            }
            if length + sample.max_new_tokens > self.window:
                inputs = skipped_answer(
                    "model_window_exceeded", model_window=self.window,
                    max_new_tokens=sample.max_new_tokens, **question_stats,
                )
            else:
                inputs = ReaderInputs(ids, indices, question_stats)
            questions.append(PreparedQuestion(sample, inputs))

        if not any(isinstance(q.inputs, ReaderInputs) for q in questions):
            bank = None
        elif bank is None:
            # 全量读取先检查窗口，有可答题时才编码正文。
            bank = model.encode_document(blocks)[0]
        return PreparedConversation(bank, questions, stats)

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def prepare_contexts(self, documents):
        return [self._prepare_document(history, samples) for history, samples in documents]

    def _generate(self, bank, inputs, budget):
        model = self.model
        started = time.perf_counter()
        memory = bank if inputs.indices is None else bank[inputs.indices]
        hidden = model.decompress(memory, inputs.statistics["decompressed_positions"])
        prompt = model.prompt_embeddings(inputs.ids, token=1)
        logits, first, second = model.forward_with_injection_cached(
            prompt, hidden, model._injection_layer, prefill_chunk_size=self.prefill_chunk_size,
        )
        text_length = prompt.size(1)
        tokens = []
        reason = "max_new_tokens"
        for _ in range(budget):
            token = logits[0, -1].argmax()
            tokens.append(token.item())
            if tokens[-1] == self.tokenizer.eos_token_id:
                reason = "eos"
                break
            if len(tokens) == budget:
                break
            logits, first, second = model.forward_with_injection_cached(
                model._decoder_embed_tokens(token.view(1, 1)), hidden, model._injection_layer,
                past_kv_phase1=first, past_kv_phase2=second, text_pos_past=text_length,
            )
            text_length += 1
        return {
            **inputs.statistics,
            "prediction": self.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "generated_token_ids": tokens, "generated_tokens": len(tokens), "stop_reason": reason,
            "generation_seconds": time.perf_counter() - started,
        }

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def answer_batch(self, states, questions, complete):
        for bank, question in zip(states, questions, strict=True):
            inputs = question.inputs
            if isinstance(inputs, ReaderInputs):
                complete(question, self._generate(bank, inputs, question.sample.max_new_tokens))
            else:
                complete(question, inputs)


def summarize_metrics(records, conversations):
    stats = [s for s in conversations.values() if s.get("context_tokens", 0) > 0]
    return {
        "mean_memory_tokens": fmean(s["memory_tokens"] for s in stats) if stats else None,
        "mean_retention_ratio": (
            fmean(s["memory_tokens"] / s["context_tokens"] for s in stats) if stats else None
        ),
        "mean_selected_blocks": None, "mean_decompressed_positions": None, "mean_ecr": None,
        "mean_generated_tokens": None, "max_new_tokens_samples": 0, "max_new_tokens_rate": None,
        **generation_metrics(records, extra_means=("selected_blocks", "decompressed_positions")),
        **ecr_metrics(records, lambda row: context_ecr(row, row.get("decompressed_positions"))),
    }
