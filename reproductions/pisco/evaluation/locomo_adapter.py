"""分窗编码 PISCO 记忆，同一正文的各题共享解码器前缀。"""

import torch

from benchmarks.documents import PreparedConversation, PreparedQuestion
from benchmarks.locomo.reader import prefill_prefixes, read_prefixes
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder


class PISCOLoCoMo:
    def __init__(self, model, input_format, enc_window=128, max_encode_batch_size=32,
                 prefill_chunk_size=4096, system_prompt=QA_SYSTEM_PROMPT):
        self.model = model
        # 公共读出器直接访问 HF 隐藏态，保留解码器上的 LoRA 和微调后的词嵌入、输出头。
        self.decoder = model.decoder.get_base_model()
        self.compressor_tokenizer = model.compressor_tokenizer
        self.decoder_tokenizer = model.decoder_tokenizer
        self.vocab_size = model.base_vocab_size
        self.compr_rate = model.compr_rate
        self.enc_window = enc_window
        self.max_encode_batch_size = max_encode_batch_size
        self.prefill_chunk_size = prefill_chunk_size
        self.prompt = QAInputBuilder(self.decoder_tokenizer, input_format, system_prompt)
        self.parts = self.prompt.parts()
        self.prefix_ids = self.decoder_tokenizer.encode(self.parts.prefix, add_special_tokens=False)

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def encode_history_ids(self, ids):
        if not ids:
            raise ValueError("PISCO requires a nonempty history")
        inputs = torch.tensor(ids, device=self.decoder.device)
        return self.model.encode_windowed(inputs, self.enc_window, self.max_encode_batch_size)

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def encode_histories(self, histories):
        embed = self.decoder.get_input_embeddings()
        sink = embed(torch.tensor(self.prefix_ids, dtype=torch.long, device=self.decoder.device))
        prefixes, stats = [], []
        for history in histories:
            ids = self.compressor_tokenizer.encode(history, add_special_tokens=False)
            slots = self.encode_history_ids(ids)
            length = len(sink) + len(slots)
            if length >= self.decoder.config.max_position_embeddings:
                raise ValueError(f"PISCO memory prefix fills decoder window: {length} positions")
            prefixes.append(torch.cat((sink, slots)))
            stats.append({
                "context_tokens": len(ids), "encoder_tokens": len(ids), "memory_tokens": len(slots),
                "compression_factor": self.compr_rate, "enc_window": self.enc_window,
            })
        caches = prefill_prefixes(self.decoder, prefixes, chunk_size=self.prefill_chunk_size)
        return [((cache, len(prefix)), row)
                for cache, prefix, row in zip(caches, prefixes, stats, strict=True)]

    def question_ids(self, prefix_length, task, max_new_tokens):
        suffix = self.decoder_tokenizer.encode(task + self.parts.suffix, add_special_tokens=False)
        length = prefix_length + len(suffix) + max_new_tokens
        window = self.decoder.config.max_position_embeddings
        if length > window:
            raise ValueError(f"PISCO reader needs {length} positions (window {window})")
        return suffix

    def prepare_contexts(self, documents):
        encoded = self.encode_histories([history for history, _ in documents])
        contexts = []
        for (history, questions), (state, stats) in zip(documents, encoded, strict=True):
            prepared = []
            for question in questions:
                task = question.prompt.removeprefix(history)
                ids = self.question_ids(state[1], task, question.max_new_tokens)
                prepared.append(PreparedQuestion(question, ids))
            contexts.append(PreparedConversation(state, prepared, stats))
        return contexts

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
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


def summarize_metrics(records, conversations):
    stats = conversations.values()
    return {
        "mean_memory_tokens": sum(s["memory_tokens"] for s in stats) / len(conversations),
        "mean_retention_ratio": sum(s["memory_tokens"] / s["context_tokens"] for s in stats)
        / len(conversations),
    }
