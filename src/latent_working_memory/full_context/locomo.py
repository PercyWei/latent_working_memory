"""为同一段对话或论文共享前缀 KV，再从该前缀独立回答各题。"""

from statistics import fmean
import time

import torch

from benchmarks.documents import PreparedConversation, PreparedQuestion, skipped_answer
from benchmarks.locomo.reader import prefill_prefixes, read_prefixes
from benchmarks.protocol import encode_document_prompt
from latent_working_memory.prompts import QAInputBuilder, QA_SYSTEM_PROMPT, qa_input_format

from .model import load_model


def _encode_document(history, questions, builder, model_window=None):
    """在完整聊天分词的边界切分正文与问题，保留可能跨过边界的 BPE token。"""
    prefix = builder.tokenizer.encode(
        builder.parts().prefix + history, add_special_tokens=not builder.input_format["use_chat_template"],
    )
    if model_window is None:
        prompts = [builder.encode(q.prompt) for q in questions]
    else:
        prompts = [encode_document_prompt(q, builder, model_window) for q in questions]
    length = len(prefix)
    for tokens in prompts:
        limit = min(length, len(tokens) - 1)
        length = next((i for i in range(limit) if tokens[i] != prefix[i]), limit)
    if not length:
        raise ValueError(f"{questions[0].id}: missing shared document prefix")
    return prefix[:length], [PreparedQuestion(q, ids[length:]) for q, ids in zip(questions, prompts, strict=True)]


class FullContextLoCoMo:
    def __init__(self, tokenizer, model, generation, model_window, device, mixed_precision=False,
                 system_prompt=QA_SYSTEM_PROMPT, prefill_chunk_size=None, encode_document=_encode_document):
        self.tokenizer = tokenizer
        self.prompt = QAInputBuilder(tokenizer, qa_input_format(tokenizer), system_prompt)
        self.model = model
        self.generation = generation
        self.model_window = model_window
        self.device = device
        self.mixed_precision = mixed_precision
        self.prefill_chunk_size = prefill_chunk_size
        self.encode_document = encode_document

    @torch.no_grad()
    def prepare_contexts(self, documents):
        prepared, active, ids = [], [], []
        answered = 0
        for history, questions in documents:
            prefix, turns = self.encode_document(history, questions, self.prompt)
            document = PreparedConversation(None, turns)
            prepared.append(document)
            count = 0
            for turn in turns:
                length = len(prefix) + len(turn.inputs)
                if length + turn.sample.max_new_tokens > self.model_window:
                    turn.inputs = skipped_answer(
                        "model_window_exceeded", prompt_tokens=length,
                        model_window=self.model_window, max_new_tokens=turn.sample.max_new_tokens,
                    )
                else:
                    count += 1
            if count:
                answered += count
                active.append(document)
                ids.append(torch.tensor(prefix, device=self.device))
        if not active:
            return prepared
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            caches = prefill_prefixes(self.model, ids, self.prefill_chunk_size)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        prefill_seconds = (time.perf_counter() - started) / answered
        for document, cache, prefix in zip(active, caches, ids, strict=True):
            document.state = (cache, len(prefix), prefill_seconds)
        return prepared

    @torch.no_grad()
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
        caches, lengths, times = zip(*states, strict=True)
        size = len(questions)
        started = time.perf_counter()

        def completed(index, result):
            question = questions[index]
            answer = result["generated_token_ids"]
            result.update(prediction=self.tokenizer.decode(answer, skip_special_tokens=True),
                          generated_tokens=len(answer), prompt_tokens=lengths[index] + len(question.inputs),
                          decode_batch_size=size,
                          generation_seconds=times[index] + (time.perf_counter() - started) / size)
            complete(question, result)

        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            suffixes = [self.model.get_input_embeddings()(torch.tensor(q.inputs, device=self.device))
                        for q in questions]
            read_prefixes(self.model, caches, lengths, suffixes, [q.sample.max_new_tokens for q in questions],
                          self.generation.eos_token_id, completed, native_logits=True)


def load_adapter(settings, prefill_chunk_size=None, encode_document=_encode_document):
    if prefill_chunk_size is None:
        prefill_chunk_size = settings.get("prefill_chunk_size")
    device = torch.device("cuda", 0)
    tokenizer, model, generation = load_model(settings["model"], settings["seed"], device)
    if qa_input_format(tokenizer) != settings["input_format"]:
        raise ValueError("loaded chat input format differs from the evaluation plan")
    return FullContextLoCoMo(tokenizer, model, generation, settings["model_window"], device,
                            mixed_precision=settings["model"]["mixed_precision"],
                            system_prompt=settings.get("system_prompt", QA_SYSTEM_PROMPT),
                            prefill_chunk_size=prefill_chunk_size, encode_document=encode_document)


def generation_metrics(records, extra_means=()):
    """各基线按已回答题目统计生成长度和耗尽回答预算的比例。"""
    answered = [row for row in records if isinstance(row, dict) and row.get("status") != "skipped"]
    metrics = {}
    for field in ("generated_tokens", *extra_means):
        values = [row[field] for row in answered if field in row]
        if values:
            metrics[f"mean_{field}"] = fmean(values)
    reasons = [row["stop_reason"] for row in answered if "stop_reason" in row]
    if reasons:
        count = reasons.count("max_new_tokens")
        metrics["max_new_tokens_samples"] = count
        metrics["max_new_tokens_rate"] = count / len(reasons)
    return metrics


def summarize_metrics(records, contexts):
    return generation_metrics(records, extra_means=("prompt_tokens", "generation_seconds"))
