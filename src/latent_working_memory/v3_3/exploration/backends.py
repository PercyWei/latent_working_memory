"""ICAE-ft、SDCC、LCLM、LatentPress、GMSA、COCOM、PISCO 与原生纯文本的历史编码和读端输入。"""

from contextlib import nullcontext
from importlib import import_module
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder, qa_input_format
from reproductions.cocom.modeling import chunk_session_slot_spans as cocom_slot_spans
from reproductions.pisco.modeling import chunk_session_slot_spans as pisco_slot_spans
from reproductions.sdcc.evaluation.locomo_adapter import sdcc_input_format

from . import METHOD_ORDER
from .soft_inputs import SoftHistory, assemble_input, session_slot_spans, session_tokenization


class ICAEBackend:
    def __init__(self, adapter, whole_document: bool = False):
        self.adapter = adapter
        self.whole_document = whole_document
        self.model = adapter.model
        self.decoder = adapter.decoder
        self.tokenizer = self.model.tokenizer
        self.eos_id = adapter.eos_id
        self.vocab_size = self.model.vocab_size - 1
        self.special_ids = set(self.tokenizer.all_special_ids)

    def read_mode(self):
        return self.model.icae.disable_adapter()

    def _writer_pieces(self, ids):
        count = self.model.compute_num_segments(len(ids))
        width = (len(ids) + count - 1) // count
        pieces = [
            torch.cat((piece, self.model.append_sequence[0]))
            for piece in self.adapter.token_tensor(ids)[0].split(width)
        ]
        return pieces, width

    def _session_pieces(self, text):
        body = self.tokenizer.encode(text, add_special_tokens=False, truncation=False)
        ids = self.tokenizer.build_inputs_with_special_tokens(body)
        pieces, _ = self._writer_pieces(ids)
        return pieces, [i for i in body if i not in self.special_ids], len(ids)

    def _encode_session(self, text):
        pieces, tokens, length = self._session_pieces(text)
        blocks = []
        for piece in pieces:
            hidden = self.decoder.model(
                inputs_embeds=self.model.tokens_to_embeddings(piece.unsqueeze(0)),
                use_cache=False, return_dict=True,
            ).last_hidden_state
            blocks.append(hidden[0, -self.model.mem_size:].clone())
        return torch.cat(blocks), tokens, length

    def _encode_sessions(self, sessions, cache):
        # 自定义逐会话投影器和仅提供逐块调用接口的 writer 沿用各自的编码路径。
        if type(self)._encode_session is not ICAEBackend._encode_session or not isinstance(
            self.decoder.model, torch.nn.Module
        ):
            for key, text in sessions.items():
                cache[key] = self._encode_session(text)
            return

        pending, chunks = {}, []
        for key, text in sessions.items():
            pieces, tokens, length = self._session_pieces(text)
            blocks = [None] * len(pieces)
            pending[key] = blocks, tokens, length
            chunks.extend((blocks, i, piece) for i, piece in enumerate(pieces))
        self._encode_chunks(chunks)
        for key, (blocks, tokens, length) in pending.items():
            slots = blocks[0] if len(blocks) == 1 else torch.cat(blocks)
            cache[key] = slots, tokens, length
            blocks.clear()

    def _encode_chunks(self, chunks):
        # 降序后首块决定整批宽度。记忆槽紧跟正文，右侧填充不改变有效位置。
        chunks.sort(key=lambda row: len(row[2]), reverse=True)
        start = 0
        while start < len(chunks):
            width = len(chunks[start][2])
            batch_size = min(32, 16384 // width)
            if not batch_size:
                raise ValueError(f"ICAE writer block exceeds token budget: {width}")
            rows = chunks[start:start + batch_size]
            writer_ids = [piece for _, _, piece in rows]
            if len(chunks) == 1:
                ids = writer_ids[0].unsqueeze(0)
                mask_args = {}
            else:
                ids = torch.nn.utils.rnn.pad_sequence(writer_ids, batch_first=True)
                positions = torch.arange(width, device=ids.device)[None].expand(len(rows), -1)
                lengths = torch.tensor([len(piece) for piece in writer_ids], device=ids.device)
                mask_args = {
                    "attention_mask": positions < lengths[:, None],
                    "position_ids": positions,
                }
            hidden = self.decoder.model(
                inputs_embeds=self.model.tokens_to_embeddings(ids),
                **mask_args, use_cache=False, return_dict=True,
            ).last_hidden_state
            for row, (blocks, i, piece) in enumerate(rows):
                end = len(piece)
                blocks[i] = hidden[row, end - self.model.mem_size:end].clone()
            del hidden
            start += len(rows)

    def _tokenize_document(self, texts):
        if getattr(self.tokenizer, "is_fast", False):
            return session_tokenization(self.tokenizer, texts)

        # 慢分词器没有 offset_mapping。用整篇前缀定位，避免每段重复计入句首标记。
        full_text = "\n\n".join(texts)
        body = self.tokenizer.encode(full_text, add_special_tokens=False, truncation=False)

        def boundary(offset, right):
            if offset == 0 or offset == len(full_text):
                return 0 if offset == 0 else len(body)
            prefix = self.tokenizer.encode(full_text[:offset], add_special_tokens=False,
                                           truncation=False)
            # 若最后一个 token 跨过边界，正文起点和终点都要包含它。
            if prefix == body[:len(prefix)]:
                return len(prefix)
            for i, (a, b) in enumerate(zip(prefix, body)):
                if a != b:
                    return i + int(right)
            return len(body)

        cursor, bodies = 0, []
        for text in texts:
            end = cursor + len(text)
            a, b = boundary(cursor, False), boundary(end, True)
            if not 0 <= a < b <= len(body):
                raise ValueError("each session must contain at least one body token")
            bodies.append((a, b))
            cursor = end + 2
        return body, bodies

    def _encode_whole_document(self, sessions, order, core):
        body, bodies = self._tokenize_document([sessions[k] for k in order])
        ids = self.tokenizer.build_inputs_with_special_tokens(body)
        for bos_shift in range(len(ids) - len(body) + 1):
            if ids[bos_shift:bos_shift + len(body)] == body:
                break
        else:
            raise ValueError("ICAE special tokens must preserve the contiguous document body")
        shifted_bodies = [(a + bos_shift, b + bos_shift) for a, b in bodies]

        pieces, width = self._writer_pieces(ids)
        blocks = [None] * len(pieces)
        self._encode_chunks([(blocks, i, piece) for i, piece in enumerate(pieces)])
        slots = torch.cat(blocks)
        ranges = session_slot_spans(shifted_bodies, len(ids), width, left_padded=False)
        size = self.model.mem_size
        spans = {k: (a * size, b * size) for k, (a, b) in zip(order, ranges, strict=True)}
        if spans[order[-1]][1] != len(slots):
            raise ValueError("ICAE slot count disagrees with the document segments")
        token_spans = dict(zip(order, bodies, strict=True))
        distractor_ids = [i for k, (a, b) in token_spans.items() if k not in core
                          for i in body[a:b] if i not in self.special_ids]
        metadata = {
            "memory_tokens": len(slots), "encoder_tokens": len(ids),
            "compression_ratio": self.model.mean_compression_rate, "mode": "icae_whole_doc",
            "session_token_spans": token_spans, "session_slot_spans": spans,
        }
        return SoftHistory(slots, {k: spans[k] for k in order if k in core},
                           distractor_ids, metadata)

    @torch.inference_mode()
    def encode(self, sessions, order, core, cache, ratio=None):
        if ratio is not None:
            raise ValueError(
                f"ICAE-ft uses mem={self.model.mem_size}, cr={self.model.mean_compression_rate}"
            )
        if self.whole_document:
            return self._encode_whole_document(sessions, order, core)
        missing = {key: sessions[key] for key in order if key not in cache}
        if missing:
            self._encode_sessions(missing, cache)
        blocks, spans, distractor_ids, encoder_lengths = [], {}, [], {}
        count = 0
        for key in order:
            block, tokens, encoder_lengths[key] = cache[key]
            blocks.append(block)
            spans[key] = (count, count + len(block))
            count += len(block)
            if key not in core:
                distractor_ids.extend(tokens)
        metadata = {
            "memory_tokens": count, "encoder_tokens": sum(encoder_lengths.values()),
            "session_encoder_tokens": encoder_lengths, "session_slot_spans": spans,
        }
        return SoftHistory(torch.cat(blocks), {k: spans[k] for k in order if k in core},
                           distractor_ids, metadata)

    @torch.inference_mode()
    def prepare(self, history, question_prompt, max_new_tokens, control=False):
        adapter = self.adapter
        embed = self.model.tokens_to_embeddings
        sink = embed(adapter.token_tensor(adapter.prefix_ids))[0]
        suffix = embed(adapter.token_tensor(adapter.question_ids(question_prompt)))[0]
        return assemble_input(history, sink, suffix, self.decoder.get_input_embeddings(), control)


class SDCCBackend:
    def __init__(self, adapter):
        self.adapter = adapter
        self.decoder = adapter.decoder  # 基座上的 PEFT Linear 仍挂载 decoder LoRA
        self.tokenizer = adapter.tokenizer
        self.eos_id = self.tokenizer.eos_token_id
        self.vocab_size = None
        self.special_ids = set(self.tokenizer.all_special_ids)
        if adapter.bridge.feature_extract_method != "mean_pooling":
            raise ValueError("SDCC diagnostics require the bidirectional mean-pooling checkpoint")

    def read_mode(self):
        return nullcontext()

    def encode(self, sessions, order, core, cache, ratio=None):
        return self.encode_ratios(sessions, order, core, (ratio,))[0]

    @torch.inference_mode()
    def encode_ratios(self, sessions, order, core, ratios):
        ratios = tuple(ratios)
        if not ratios:
            raise ValueError("SDCC requires at least one ratio")
        if any(ratio is not None and not 0 < ratio <= 1 for ratio in ratios):
            raise ValueError("fixed SDCC retention ratio must be in (0, 1]")
        bridge = self.adapter.bridge
        if None in ratios and not isinstance(bridge.comp_ratio_or_len[0], float):
            raise ValueError("dynamic SDCC requires floating-point comp_ratio_or_len options")
        ids, bodies = session_tokenization(
            self.tokenizer, [sessions[i] for i in order], self.adapter.writer_eos_id,
        )
        length = len(ids)
        if length > bridge.encoder.config.max_position_embeddings:
            raise ValueError(f"SDCC encoder input exceeds its position window: {length}")
        body_spans = dict(zip(order, bodies, strict=True))
        distractor_ids = [token for key, (a, b) in body_spans.items() if key not in core
                          for token in ids[a:b] if token not in self.special_ids]
        inputs = torch.tensor([ids], device=self.decoder.device)
        attn_mask = torch.ones_like(inputs)
        l_per_sample = attn_mask.sum(dim=1)
        last_hidden = bridge._get_context_encoder_last_hidden(inputs, attn_mask)
        ratio_discrete = None
        histories = []
        for ratio in ratios:
            # 官方动态模式从第一个有效 token 开始分桶（末池可短），固定倍率才从右端对齐。
            if ratio is None:
                if ratio_discrete is None:
                    prediction = bridge.compress_ratio_head(last_hidden[:, length - 1, :])
                    ratio_discrete = bridge._discretize_ratio_log(
                        prediction.squeeze(1), list(bridge.comp_ratio_or_len),
                        mode=bridge.discretize_ratio_mode,
                        compare_in_log=bridge.discretize_compare_in_log,
                        values_in_log_space=True,
                    )
                retention = ratio_discrete.item()
                pool_t = torch.round(1.0 / ratio_discrete).long().clamp(min=1)
                m_t = torch.minimum(
                    torch.ceil(l_per_sample.float() / pool_t.float()).long(), l_per_sample,
                ).clamp(min=1)
                features, mask = bridge._extract_context_features_from_last_hidden_mean_pooling(
                    last_hidden, length, l_per_sample, m_t, pool_t, max(m_t.item(), 1), 1, inputs.device,
                )
                pool = int(pool_t.item())
            else:
                retention = float(ratio)
                pool = max(1, round(1 / retention))
                features, mask = bridge._extract_context_features_from_last_hidden_mean_pooling_fixed_pool_size(
                    last_hidden, length, l_per_sample, pool, 1, inputs.device,
                )
            slots = bridge.projector(features)[0, mask[0]]
            del features, mask
            if len(slots) != (length + pool - 1) // pool:
                raise ValueError("SDCC projected slot count disagrees with its pooling geometry")
            ranges = session_slot_spans(bodies, length, pool, ratio is not None)
            spans = dict(zip(order, ranges, strict=True))
            metadata = {
                "memory_tokens": len(slots), "encoder_tokens": length,
                "retention": retention, "pool_size": pool,
                "left_pad": (-length) % pool if ratio is not None else 0,
                "session_token_spans": body_spans,
                "session_slot_spans": spans,
            }
            histories.append(SoftHistory(
                slots, {k: spans[k] for k in order if k in core}, distractor_ids, metadata,
            ))
        return histories

    @torch.inference_mode()
    def prepare(self, history, question_prompt, max_new_tokens, control=False):
        adapter = self.adapter
        # prefix_ids 的末项是唯一的占位符，等价于 replace_placeholder_tokens_expand_one。
        # 在固定倍率下同样直接用投影槽替换它。
        sink_ids = adapter.prefix_ids[:-1]
        prefix_length = len(sink_ids) + len(history.slots)
        suffix_ids = adapter.question_ids((None, prefix_length), question_prompt, max_new_tokens)
        embed = self.decoder.get_input_embeddings()
        sink = embed(torch.tensor(sink_ids, device=self.decoder.device))
        suffix = embed(torch.tensor(suffix_ids, device=self.decoder.device))
        return assemble_input(history, sink, suffix, embed, control)


class LCLMBackend:
    def __init__(self, adapter):
        self.adapter = adapter
        self.decoder = adapter.decoder
        self.tokenizer = adapter.decoder_tokenizer
        self.eos_id = self.tokenizer.eos_token_id
        self.vocab_size = adapter.vocab_size
        self.special_ids = set(self.tokenizer.all_special_ids)

    def read_mode(self):
        return nullcontext()

    def _tokenize(self, sessions, order, ratio):
        if ratio is not None:
            raise ValueError("LCLM compression ratio is fixed by the checkpoint")
        adapter = self.adapter
        tokenizer = adapter.embed_tokenizer if adapter.mode == "compressed" else self.tokenizer
        return session_tokenization(tokenizer, [sessions[i] for i in order])

    @torch.inference_mode()
    def encode(self, sessions, order, core, cache, ratio=None):
        ids, bodies = self._tokenize(sessions, order, ratio)
        slots = self.adapter.encode_history_ids(ids) if self.adapter.mode == "compressed" else None
        return self._history(sessions, order, core, ids, bodies, slots)

    @torch.inference_mode()
    def encode_batch(self, items):
        if self.adapter.mode != "compressed":
            return [
                self.encode(sessions, order, core, {}, ratio)
                for sessions, order, core, ratio in items
            ]
        tokenized = [
            self._tokenize(sessions, order, ratio) for sessions, order, _, ratio in items
        ]
        memories = self.adapter.encode_token_ids([ids for ids, _ in tokenized])
        return [
            self._history(sessions, order, core, ids, bodies, slots)
            for (sessions, order, core, _), (ids, bodies), slots in zip(
                items, tokenized, memories, strict=True
            )
        ]

    def _history(self, sessions, order, core, ids, bodies, slots):
        adapter = self.adapter
        compressed = adapter.mode == "compressed"
        length = len(ids)
        token_spans = dict(zip(order, bodies, strict=True))
        distractor_ids = []
        for key, (start, end) in token_spans.items():
            if key not in core:
                tokens = (self.tokenizer.encode(sessions[key], add_special_tokens=False)
                          if compressed else ids[start:end])
                distractor_ids.extend(i for i in tokens if i < self.vocab_size and i not in self.special_ids)

        pool = adapter.compression_ratio
        if compressed:
            if len(slots) != (length + pool - 1) // pool:
                raise ValueError("LCLM projected slot count disagrees with its pooling geometry")
            # 编码窗宽是池化宽度的整数倍，末窗也从首个有效 token 开始分组。
            ranges = session_slot_spans(bodies, length, pool, left_padded=False)
            spans = dict(zip(order, ranges, strict=True))
        else:
            if length >= self.decoder.config.max_position_embeddings:
                raise ValueError(f"LCLM document fills decoder window: {length} positions")
            slots = self.decoder.get_input_embeddings()(torch.tensor(ids, device=self.decoder.device))
            spans = token_spans

        metadata = {
            "memory_tokens": len(slots), "encoder_tokens": length,
            "compression_ratio": pool, "mode": adapter.mode,
            "session_token_spans": token_spans, "session_slot_spans": spans,
        }
        if compressed:
            metadata["encoder_window_size"] = adapter.encoder_window_size
        return SoftHistory(slots, {k: spans[k] for k in order if k in core},
                           distractor_ids, metadata)

    @torch.inference_mode()
    def prepare(self, history, question_prompt, max_new_tokens, control=False):
        adapter = self.adapter
        if adapter.mode == "compressed":
            sink_ids = adapter.sink_ids
            # 公共评估把 memory_end 一起预填，诊断将它归入问题后缀，绝对位置不变。
            prefix_length = len(sink_ids) + len(history.slots) + 1
            question = adapter.question_ids((None, prefix_length), question_prompt, max_new_tokens)
            suffix_ids = [adapter.end_id, *question]
        else:
            parts = adapter.prompt.parts()
            sink_ids = self.tokenizer.encode(parts.prefix, add_special_tokens=False)
            suffix_ids = self.tokenizer.encode(question_prompt + parts.suffix, add_special_tokens=False)
            length = len(sink_ids) + len(history.slots) + len(suffix_ids) + max_new_tokens
            window = self.decoder.config.max_position_embeddings
            if length > window:
                raise ValueError(f"LCLM reader needs {length} positions (window {window})")
            control = False
        embed = self.decoder.get_input_embeddings()
        sink = embed(torch.tensor(sink_ids, device=self.decoder.device))
        suffix = embed(torch.tensor(suffix_ids, device=self.decoder.device))
        return assemble_input(history, sink, suffix, embed, control)


class _GroupedBackend:
    """整篇分词、从左端固定分组，按各方法的编码单元映射会话区间。"""

    def __init__(self, adapter, factor, mode, vocab_size, tokenizer):
        self.adapter = adapter
        self.factor = factor
        self.mode = mode
        self.decoder = adapter.decoder
        self.tokenizer = tokenizer
        self.eos_id = self.tokenizer.eos_token_id
        self.vocab_size = vocab_size
        self.special_ids = set(self.tokenizer.all_special_ids)

    def read_mode(self):
        return nullcontext()

    def _slot_spans(self, bodies, length):
        return session_slot_spans(bodies, length, self.factor, left_padded=False), {}

    def _tokenize(self, sessions, order, core):
        ids, bodies = session_tokenization(self.tokenizer, [sessions[i] for i in order])
        distractors = [i for key, (a, b) in zip(order, bodies, strict=True) if key not in core
                       for i in ids[a:b] if i not in self.special_ids]
        return ids, bodies, distractors

    @torch.inference_mode()
    def encode(self, sessions, order, core, cache, ratio=None):
        if ratio is not None:
            raise ValueError("fixed compression factor (merge size) does not accept --ratio")
        ids, bodies, distractor_ids = self._tokenize(sessions, order, core)
        slots = self.adapter.encode_history_ids(ids)
        ranges, slot_metadata = self._slot_spans(bodies, len(ids))
        if len(slots) != ranges[-1][1]:
            raise ValueError("slot count disagrees with the session spans")
        spans = dict(zip(order, ranges, strict=True))
        token_spans = dict(zip(order, bodies, strict=True))
        metadata = {
            **slot_metadata,
            "memory_tokens": len(slots), "encoder_tokens": len(ids),
            "compression_ratio": self.factor, "encoder_window_size": self.adapter.enc_window,
            "mode": self.mode, "session_token_spans": token_spans, "session_slot_spans": spans,
        }
        return SoftHistory(slots, {k: spans[k] for k in order if k in core},
                           distractor_ids, metadata)

    @torch.inference_mode()
    def prepare(self, history, question_prompt, max_new_tokens, control=False):
        sink_ids = self.adapter.prefix_ids
        prefix_length = len(sink_ids) + len(history.slots)
        suffix_ids = self.adapter.question_ids(prefix_length, question_prompt, max_new_tokens)
        embed = self.decoder.get_input_embeddings()
        sink = embed(torch.tensor(sink_ids, device=self.decoder.device))
        suffix = embed(torch.tensor(suffix_ids, device=self.decoder.device))
        return assemble_input(history, sink, suffix, embed, control)


class LatentPressBackend(_GroupedBackend):
    def __init__(self, adapter):
        super().__init__(adapter, adapter.factor, "simple", None, adapter.tokenizer)


class GMSABackend(_GroupedBackend):
    def __init__(self, adapter):
        super().__init__(adapter, adapter.merge_size, "gmsa", adapter.vocab_size, adapter.tokenizer)


class COCOMBackend(_GroupedBackend):
    def __init__(self, adapter):
        super().__init__(adapter, adapter.compr_rate, "cocom", adapter.vocab_size, adapter.tokenizer)

    def _slot_spans(self, bodies, length):
        # 每个 MEM 都看到完整窗口，跨会话窗口的所有槽均为共享槽。
        sep = self.adapter.model.sep
        ranges = cocom_slot_spans(bodies, length, self.adapter.enc_window, self.factor, sep)
        return ranges, {"sep": sep}


class PISCOBackend(_GroupedBackend):
    def __init__(self, adapter):
        super().__init__(adapter, adapter.compr_rate, "pisco", adapter.vocab_size,
                         adapter.decoder_tokenizer)

    def _tokenize(self, sessions, order, core):
        ids, bodies = session_tokenization(
            self.adapter.compressor_tokenizer, [sessions[i] for i in order],
        )
        # 会话位置以写端分词为准，文本对照仅使用读端基座词表中的普通 token。
        distractors = [
            token for key in order if key not in core
            for token in self.tokenizer.encode(sessions[key], add_special_tokens=False)
            if token < self.vocab_size and token not in self.special_ids
        ]
        return ids, bodies, distractors

    def _slot_spans(self, bodies, length):
        return pisco_slot_spans(bodies, length, self.adapter.enc_window, self.factor), {}


class FullContextBackend:
    def __init__(self, decoder, tokenizer, system_prompt=QA_SYSTEM_PROMPT):
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.eos_id = tokenizer.eos_token_id
        self.vocab_size = None
        self.special_ids = set(tokenizer.all_special_ids)
        self.prompt = QAInputBuilder(tokenizer, qa_input_format(tokenizer), system_prompt)

    def read_mode(self):
        return nullcontext()

    @torch.inference_mode()
    def encode(self, sessions, order, core, cache, ratio=None):
        if ratio is not None:
            raise ValueError("full_context does not use a compression ratio")
        ids, bodies = session_tokenization(self.tokenizer, [sessions[i] for i in order])
        if len(ids) >= self.decoder.config.max_position_embeddings:
            raise ValueError(f"full_context document fills decoder window: {len(ids)} positions")
        slots = self.decoder.get_input_embeddings()(torch.tensor(ids, device=self.decoder.device))
        spans = dict(zip(order, bodies, strict=True))
        distractor_ids = [i for key, (start, end) in spans.items() if key not in core
                          for i in ids[start:end] if i not in self.special_ids]
        metadata = {
            "memory_tokens": len(slots), "encoder_tokens": len(ids),
            "compression_ratio": 1, "mode": "full_context",
            "session_token_spans": spans, "session_slot_spans": spans,
        }
        return SoftHistory(slots, {k: spans[k] for k in order if k in core},
                           distractor_ids, metadata)

    @torch.inference_mode()
    def prepare(self, history, question_prompt, max_new_tokens, control=False):
        if control:
            raise ValueError("full_context does not support text control")
        parts = self.prompt.parts()
        sink_ids = self.tokenizer.encode(
            parts.prefix, add_special_tokens=not self.prompt.input_format["use_chat_template"],
        )
        suffix_ids = self.tokenizer.encode(question_prompt + parts.suffix, add_special_tokens=False)
        length = len(sink_ids) + len(history.slots) + len(suffix_ids) + max_new_tokens
        window = self.decoder.config.max_position_embeddings
        if length > window:
            raise ValueError(f"full_context reader needs {length} positions (window {window})")
        embed = self.decoder.get_input_embeddings()
        sink = embed(torch.tensor(sink_ids, device=self.decoder.device))
        suffix = embed(torch.tensor(suffix_ids, device=self.decoder.device))
        return assemble_input(history, sink, suffix, embed, control=False)


def backend_kwargs(settings):
    return {
        k: settings[k] for k in ("merge_size", "lora_alpha", "icae_compression_rate") if k in settings
    }


def load_backend(method, model_path, checkpoint, lclm_mode="compressed", enc_window=None, *,
                 merge_size=None, lora_alpha=None, icae_compression_rate=None,
                 system_prompt: str | None = None, whole_document: bool = False):
    if method not in METHOD_ORDER:
        raise ValueError(f"unknown diagnostic method: {method}")
    if method == "full_context":
        if not torch.cuda.is_available():
            raise RuntimeError("full_context evaluation requires CUDA and FlashAttention 2")
        model_path = Path(model_path).expanduser()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        decoder = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", device_map={"": 0},
        ).requires_grad_(False).eval()
        return FullContextBackend(decoder, tokenizer)
    checkpoint = Path(checkpoint).expanduser()
    # 各方法使用独立的 GPU 复现环境，按所选方法加载原生模型。
    model = import_module(f"reproductions.{method}.evaluation.model")

    def load_adapter(settings):
        if system_prompt is not None:
            settings["system_prompt"] = system_prompt
        return model.load_adapter(settings)

    if method == "lclm":
        settings = model.checkpoint_settings(checkpoint, lclm_mode)
        return LCLMBackend(load_adapter(settings))
    model_path = Path(model_path).expanduser()
    if method == "latentpress":
        window = 512 if enc_window is None else enc_window
        settings = model.checkpoint_settings(model_path, checkpoint, window)
        return LatentPressBackend(load_adapter(settings))
    if method == "gmsa":
        settings = model.checkpoint_settings(
            model_path, checkpoint, merge_size=16 if merge_size is None else merge_size,
            enc_window=0 if enc_window is None else enc_window, lora_alpha=lora_alpha,
        )
        return GMSABackend(load_adapter(settings))
    if method in {"cocom", "pisco"}:
        window = 128 if enc_window is None else enc_window
        settings = model.checkpoint_settings(model_path, checkpoint, enc_window=window)
        backend = PISCOBackend if method == "pisco" else COCOMBackend
        return backend(load_adapter(settings))
    if method == "icae":
        rate = 4 if icae_compression_rate is None else icae_compression_rate
        prompt = {} if system_prompt is None else {"system_prompt": system_prompt}
        adapter = model.load_adapter(model_path, checkpoint, "finetuned", rate, 128, **prompt)
        return ICAEBackend(adapter, whole_document=whole_document)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    settings = {
        "model_path": str(model_path), "checkpoint": str(checkpoint), "compress_ratio_scale": 0.0,
        "input_format": sdcc_input_format(tokenizer, config["placeholder_token_id"]),
    }
    return SDCCBackend(load_adapter(settings))
