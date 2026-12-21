"""纯行为评测的原生贪心解码，只对最后一个位置计算词表 logits。"""

from dataclasses import dataclass

import torch

from benchmarks.locomo.reader import _slice_cache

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


def _prefill_batch(lm, items, eos_id, max_new_tokens, vocab_size, chunk_size):
    """从短到长完成预填，只为需要续解的行保留独立 KV。"""
    prompts = [torch.cat((prefix, suffix)) for prefix, suffix in items]
    lengths = [len(prompt) for prompt in prompts]
    order = sorted(range(len(items)), key=lengths.__getitem__, reverse=True)
    results = [None] * len(items)
    caches = {}
    head = lm.get_output_embeddings()
    # 块预算小于批大小时，先限制行数，保证每行至少能预填一个 token。
    for offset in range(0, len(order), chunk_size):
        active = order[offset:offset + chunk_size]
        cache = None
        start = 0
        while active:
            step = max(1, chunk_size // len(active))
            end = min(lengths[active[-1]], start + step)
            inputs = torch.stack([prompts[i][start:end] for i in active])
            out = lm.model(
                inputs_embeds=inputs, past_key_values=cache, use_cache=True, return_dict=True,
            )
            cache = out.past_key_values
            keep = len(active)
            while keep and lengths[active[keep - 1]] == end:
                keep -= 1
                i = active[keep]
                prompts[i] = None
                logits = head(out.last_hidden_state[keep, -1])[:vocab_size]
                token = logits.argmax().item()
                reason = "eos" if token == eos_id else "max_new_tokens"
                results[i] = DecodeResult([token], reason, eos_margin(logits, eos_id))
                if token != eos_id and max_new_tokens > 1:
                    caches[i] = (
                        cache if len(active) == 1
                        else _slice_cache(cache, slice(keep, keep + 1), clone=True)
                    )
            if keep < len(active):
                active = active[:keep]
                if keep:
                    cache = _slice_cache(cache, slice(keep))
            del inputs, out
            start = end
    return lengths, results, caches


def _left_pad(tensors):
    width = max(t.size(-2) for t in tensors)
    if all(t.size(-2) == width for t in tensors):
        return torch.cat(tensors)
    first = tensors[0]
    result = first.new_zeros((len(tensors), first.size(1), width, first.size(-1)))
    for row, t in enumerate(tensors):
        result[row, :, -t.size(-2):, :].copy_(t[0])
    return result


def _merge_caches(caches):
    """消耗各行缓存，合并每层后立即解除对该层原张量的引用。"""
    if len(caches) == 1:
        return caches[0]
    if isinstance(caches[0], tuple):
        caches[:] = [list(cache) for cache in caches]
        for i in range(len(caches[0])):
            pairs = zip(*(cache[i] for cache in caches), strict=True)
            caches[0][i] = tuple(_left_pad(tensors) for tensors in pairs)
            for cache in caches[1:]:
                cache[i] = None
        return tuple(caches[0])

    # 滑窗只合并同长行，复用首行容器即可保留正确的累计长度。
    for i, layer in enumerate(caches[0].layers):
        layer.keys = _left_pad([cache.layers[i].keys for cache in caches])
        layer.values = _left_pad([cache.layers[i].values for cache in caches])
        for cache in caches[1:]:
            cache.layers[i].keys = cache.layers[i].values = None
    return caches[0]


def _shrink_cache(cache, rows, trim):
    if isinstance(cache, tuple):
        return tuple(tuple(t[rows, :, trim:] for t in layer) for layer in cache)
    for layer in cache.layers:
        layer.keys = layer.keys[rows, :, trim:]
        layer.values = layer.values[rows, :, trim:]
    return cache


@torch.inference_mode()
def greedy_decode_batch(decoder, items, eos_id, max_new_tokens, vocab_size=None,
                        chunk_size=8192) -> list[DecodeResult]:
    """混长输入无填充并行预填，续解时左填充 KV 并及时移除已完成行。"""
    if len(items) == 1:
        return [greedy_decode(decoder, *items[0], eos_id, max_new_tokens, vocab_size, chunk_size)]
    lm = _lm(decoder)
    if lm.training:
        raise ValueError("greedy decoding requires a decoder in evaluation mode")
    if not items or any(not len(prefix) or not len(suffix) for prefix, suffix in items):
        raise ValueError("items, prefixes and suffixes must be nonempty")
    if max_new_tokens < 1 or chunk_size < 1:
        raise ValueError("generation budget and chunk size must be positive")

    lengths, results, caches = _prefill_batch(
        lm, items, eos_id, max_new_tokens, vocab_size, chunk_size,
    )
    if not caches:
        return results
    pending = list(caches)
    first = caches[pending[0]]
    sliding = getattr(lm.config, "sliding_window", None) is not None or (
        not isinstance(first, tuple)
        and any(getattr(layer, "is_sliding", False) for layer in first.layers)
    )
    del first
    # DynamicSlidingWindowLayer 的 cumulative_length 是整批共享的标量。
    split = sliding and len({lengths[i] for i in pending}) > 1
    groups = [[i] for i in pending] if split else [pending]
    embed, head = lm.get_input_embeddings(), lm.get_output_embeddings()
    device = items[0][0].device
    for active in groups:
        cache = _merge_caches([caches.pop(i) for i in active])
        width = max(lengths[i] for i in active)
        pos = torch.tensor([lengths[i] for i in active], device=device)[:, None]
        mask = torch.arange(width, device=device) >= width - pos
        tokens = torch.tensor([results[i].token_ids[0] for i in active], device=device)
        for step in range(1, max_new_tokens):
            mask = torch.cat((mask, mask.new_ones((len(active), 1))), dim=1)
            out = lm.model(inputs_embeds=embed(tokens[:, None]), past_key_values=cache,
                           attention_mask=mask, position_ids=pos, use_cache=True, return_dict=True)
            cache = out.past_key_values
            tokens = head(out.last_hidden_state[:, -1])[:, :vocab_size].argmax(dim=-1)
            del out
            keep = []
            for row, token in enumerate(tokens.tolist()):
                result = results[active[row]]
                result.token_ids.append(token)
                if token == eos_id:
                    result.stop_reason = "eos"
                elif step + 1 < max_new_tokens:
                    keep.append(row)
            if not keep:
                break
            if len(keep) < len(active):
                active = [active[row] for row in keep]
                # 每条续解步数相同，最大提示长度之差即为全空的前导列数。
                new_width = max(lengths[i] for i in active)
                trim = width - new_width
                width = new_width
                rows = torch.tensor(keep, device=device)
                cache = _shrink_cache(cache, rows, trim)
                mask, pos, tokens = mask[rows, trim:], pos[rows], tokens[rows]
            pos += 1
        del cache
    return results
