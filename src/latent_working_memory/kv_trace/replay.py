"""无问题选位。按 KVzip 的分段复述规则评分，严格固定每层每头的预算。"""

import torch
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .decoding import padded, position_ids


def chunk_scores(model, cache, mask, prompts, indices):
    """前向看完整历史。评分仅对本块原文和复述输入归一化，屏蔽 padding 与未来位置。"""
    ids, valid = padded(prompts)
    source, real = padded(indices)
    b, width = ids.shape
    n, m = mask.size(1), source.size(1)
    histories = mask.sum(1)
    if (histories + valid.sum(1) > model.config.max_position_embeddings).any():
        raise ValueError("复述超出上下文窗口")
    columns = torch.arange(width, device=ids.device)
    scores = []
    backend = "flash_attention_2"
    original = ALL_ATTENTION_FUNCTIONS[backend]

    def observe(module, query, key, value, attention_mask, **settings):
        h, d = key.size(1), key.size(-1)
        g = query.size(1) // h
        chunk = key.gather(2, source[:, None, :, None].expand(-1, h, -1, d))
        keys = torch.cat((chunk, key[:, :, n:]), 2).transpose(-2, -1)
        best = torch.zeros((b, h, m), device=ids.device)
        for a in range(0, width, 256):
            z = min(width, a + 256)
            q = query[:, :, a:z].reshape(b, h, g * (z - a), d)
            logits = (q @ keys).float().view(b, h, g, z - a, m + width)
            past = valid[:, None, :].bool() & (columns <= columns[a:z, None])
            allowed = torch.cat((real[:, None, :].bool().expand(-1, z - a, -1), past), -1)
            logits.mul_(module.scaling).masked_fill_(~allowed[:, None, None], -torch.inf)
            prob = logits.softmax(-1)[..., :m]
            prob.masked_fill_(~valid[:, None, None, a:z, None].bool(), 0.0)
            best = torch.maximum(best, prob.amax((2, 3)))
            del prob, logits
        scores.append(best)
        return original(module, query, key, value, attention_mask, **settings)

    ALL_ATTENTION_FUNCTIONS[backend] = observe
    try:
        model.model(
            input_ids=ids,
            attention_mask=torch.cat((mask, valid), 1),
            position_ids=histories[:, None] + position_ids(valid),
            past_key_values=DynamicCache(cache),
            use_cache=True,
        )
    finally:
        ALL_ATTENTION_FUNCTIONS[backend] = original
    return torch.stack(scores)


def replay_scores(tokenizer, model, cache, mask, contexts, header):
    """只接收原文 token 和原文缓存。按各自正文起点分块，不随 batch 长度移动分界。"""
    head = tokenizer.encode("Repeat the previous context:", add_special_tokens=False)
    more = tokenizer.encode("Repeat the previous context starting with", add_special_tokens=False)
    colon = tokenizer.encode(":", add_special_tokens=False)
    b, n = mask.shape
    scores = torch.zeros((len(cache), b, cache[0][0].size(1), n), device=mask.device)
    for pos in range(header, max(map(len, contexts)), 2048):
        # 输入已按长度排序，最后一块只需处理仍有正文的后缀样本。
        first = next(i for i, c in enumerate(contexts) if len(c) > pos)
        prompts, indices = [], []
        for ctx in contexts[first:]:
            chunk = ctx[pos : pos + 2048]
            intro = head if pos == header else more + ctx[pos - 8 : pos] + colon
            prompts.append(intro + chunk)
            start = n - len(ctx) + pos
            indices.append(list(range(start, start + len(chunk))))
        layers = [(k[first:], v[first:]) for k, v in cache]
        segment = chunk_scores(model, layers, mask[first:], prompts, indices)
        for j, idx in enumerate(indices):
            scores[:, first + j, :, idx[0] : idx[-1] + 1] = segment[:, j, :, -len(idx) :]
    if not torch.isfinite(scores).all() or (scores.amax(-1) <= 0).any():
        raise ValueError("复述分数无效")
    return scores
