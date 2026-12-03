"""ICAE-ft 的逐场记忆缓存与 SDCC 的整篇双向编码。"""

from contextlib import nullcontext
from importlib import import_module
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from reproductions.sdcc.evaluation.locomo_adapter import sdcc_input_format

from .soft_inputs import SoftHistory, assemble_input, session_slot_spans, session_tokenization


class ICAEBackend:
    def __init__(self, adapter):
        self.adapter = adapter
        self.model = adapter.model
        self.decoder = adapter.decoder
        self.tokenizer = self.model.tokenizer
        self.eos_id = adapter.eos_id
        self.vocab_size = self.model.vocab_size - 1
        self.special_ids = set(self.tokenizer.all_special_ids)

    def read_mode(self):
        return self.model.icae.disable_adapter()

    def _encode_session(self, text):
        body = self.tokenizer.encode(text, add_special_tokens=False, truncation=False)
        ids = self.tokenizer.build_inputs_with_special_tokens(body)
        count = self.model.compute_num_segments(len(ids))
        width = (len(ids) + count - 1) // count
        inputs = self.adapter.token_tensor(ids)
        blocks = []
        for piece in inputs.split(width, dim=1):
            writer_ids = torch.cat((piece, self.model.append_sequence), dim=1)
            hidden = self.decoder.model(
                inputs_embeds=self.model.tokens_to_embeddings(writer_ids),
                use_cache=False, return_dict=True,
            ).last_hidden_state
            blocks.append(hidden[0, -self.model.mem_size:].clone())
        return torch.cat(blocks), [i for i in body if i not in self.special_ids], len(ids)

    @torch.inference_mode()
    def encode(self, sessions, order, core, cache, ratio=None):
        if ratio is not None:
            raise ValueError("ICAE-ft uses mem=128, cr=4")
        blocks, spans, distractor_ids, encoder_lengths = [], {}, [], {}
        count = 0
        for key in order:
            if key not in cache:
                cache[key] = self._encode_session(sessions[key])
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

    @torch.inference_mode()
    def encode(self, sessions, order, core, cache, ratio=None):
        if ratio is not None and not 0 < ratio <= 1:
            raise ValueError("fixed SDCC retention ratio must be in (0, 1]")
        bridge = self.adapter.bridge
        ids, bodies = session_tokenization(
            self.tokenizer, [sessions[i] for i in order], self.adapter.writer_eos_id,
        )
        length = len(ids)
        if length > bridge.encoder.config.max_position_embeddings:
            raise ValueError(f"SDCC encoder input exceeds its position window: {length}")
        inputs = torch.tensor([ids], device=self.decoder.device)
        features, mask, prediction = bridge.get_context_features(
            context_input_ids=inputs, context_attention_mask=torch.ones_like(inputs),
            comp_ratio_or_len_override=ratio, compress_ratio_scale=0.0,
        )
        slots = bridge.projector(features)[0, mask[0]]
        # 官方动态模式从第一个有效 token 开始分桶（末池可短），固定倍率才从右端对齐。
        retention = ratio if ratio is not None else bridge._discretize_ratio_log(
            prediction, list(bridge.comp_ratio_or_len), bridge.discretize_ratio_mode,
            bridge.discretize_compare_in_log, values_in_log_space=True,
        ).item()
        pool = max(1, round(1 / retention))
        if len(slots) != (length + pool - 1) // pool:
            raise ValueError("SDCC projected slot count disagrees with its pooling geometry")
        ranges = session_slot_spans(bodies, length, pool, ratio is not None)
        spans = dict(zip(order, ranges, strict=True))
        body_spans = dict(zip(order, bodies, strict=True))
        distractor_ids = [token for key, (a, b) in body_spans.items() if key not in core
                          for token in ids[a:b] if token not in self.special_ids]
        metadata = {
            "memory_tokens": len(slots), "encoder_tokens": length,
            "retention": retention, "pool_size": pool,
            "left_pad": (-length) % pool if ratio is not None else 0,
            "session_token_spans": body_spans,
            "session_slot_spans": spans,
        }
        return SoftHistory(slots, {k: spans[k] for k in order if k in core},
                           distractor_ids, metadata)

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


def load_backend(method, model_path, checkpoint):
    model_path, checkpoint = Path(model_path).expanduser(), Path(checkpoint).expanduser()
    if method not in {"icae", "sdcc"}:
        raise ValueError(f"unknown diagnostic method: {method}")
    # ICAE 和 SDCC 使用独立的 GPU 复现环境，按所选方法加载原生模型。
    load_adapter = import_module(f"reproductions.{method}.evaluation.model").load_adapter
    if method == "icae":
        return ICAEBackend(load_adapter(model_path, checkpoint, "finetuned", 4, 128))
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    settings = {
        "model_path": str(model_path), "checkpoint": str(checkpoint), "compress_ratio_scale": 0.0,
        "input_format": sdcc_input_format(tokenizer, config["placeholder_token_id"]),
    }
    return SDCCBackend(load_adapter(settings))
