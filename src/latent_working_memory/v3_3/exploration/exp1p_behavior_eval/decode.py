"""纯行为评测的原生贪心解码，只对最后一个位置计算词表 logits。"""

from dataclasses import dataclass

import torch

from ..probe import _lm, eos_margin, prefill


@dataclass
class DecodeResult:
    token_ids: list[int]  # 与 benchmark 一致，包含实际生成的 EOS。
    stop_reason: str
    delta_eos: float


@torch.inference_mode()
def greedy_decode(decoder, prefix, suffix, eos_id, max_new_tokens, vocab_size=None,
                  chunk_size=8192) -> DecodeResult:
    lm = _lm(decoder)
    if lm.training:
        raise ValueError("greedy decoding requires a decoder in evaluation mode")
    if not len(prefix) or not len(suffix) or max_new_tokens < 1 or chunk_size < 1:
        raise ValueError("prefix, suffix, generation budget and chunk size must be nonempty")
    cache = prefill(decoder, prefix, chunk_size=chunk_size)
    embed, head = lm.get_input_embeddings(), lm.get_output_embeddings()
    inputs = suffix[None]
    token_ids = []
    while True:
        # Qwen3 和 Mistral 均由 DynamicCache 已见长度推导本次输入的绝对位置。
        out = lm.model(inputs_embeds=inputs, past_key_values=cache, use_cache=True, return_dict=True)
        cache = out.past_key_values
        logits = head(out.last_hidden_state[:, -1, :])[0, :vocab_size]
        if not token_ids:
            delta_eos = eos_margin(logits, eos_id)
        token = logits.argmax()
        token_ids.append(token.item())
        if token_ids[-1] == eos_id:
            return DecodeResult(token_ids, "eos", delta_eos)
        if len(token_ids) == max_new_tokens:
            return DecodeResult(token_ids, "max_new_tokens", delta_eos)
        inputs = embed(token.view(1, 1))
