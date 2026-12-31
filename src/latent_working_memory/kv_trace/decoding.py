"""长度不等的独立前缀和查询。缓存物理收缩后，查询位置沿用完整上下文长度。"""

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache


def padded(sequences):
    tokens = pad_sequence(
        [torch.tensor(s) for s in sequences],
        batch_first=True,
        padding_value=-1,
        padding_side="left",
    ).cuda()
    mask = (tokens != -1).long()
    return tokens.clamp_min_(0), mask


def position_ids(mask):
    return (mask.cumsum(1) - 1).clamp_min_(0)


def encode_prefix(model, ids, mask, positions):
    output = model.model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
    return [(layer.keys, layer.values) for layer in output.past_key_values.layers]


def greedy_ids(model, past, mask, query, query_mask, original_lengths, limit, first=None):
    eos = model.generation_config.eos_token_id
    stops = torch.tensor(eos if isinstance(eos, list) else [eos], device=query.device)
    positions = original_lengths[:, None] + position_ids(query_mask)
    mask = torch.cat((mask, query_mask), 1)
    cache = DynamicCache(past)
    done = torch.zeros(len(query), device=query.device, dtype=torch.bool)
    generated = []
    for _ in range(limit):
        logits = model(
            input_ids=query,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, -1]
        next_id = first if not generated and first is not None else logits.argmax(-1)
        next_id = next_id.masked_fill(done, stops[0])
        generated.append(next_id)
        done |= torch.isin(next_id, stops)
        if done.all():
            break
        positions = positions[:, -1:] + 1
        query = next_id[:, None]
        mask = torch.cat((mask, torch.ones_like(query)), 1)
    return torch.stack(generated, 1).tolist(), done.tolist()


def greedy(model, tokenizer, past, mask, query, query_mask, original_lengths, limit):
    tokens, done = greedy_ids(model, past, mask, query, query_mask, original_lengths, limit)
    texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
    return [s.strip() for s in texts], done
