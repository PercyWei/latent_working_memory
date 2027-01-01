"""短前缀的重复实验。首个答案词元用原生路径，之后按 FA2 的键分块重放 CUDA 图。"""

from functools import lru_cache
import time

import torch
from flash_attn import flash_attn_varlen_func
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .decoding import greedy_ids as eager_ids, position_ids
from .demand import gather_heads, prepare
from .localize import index_sets
from .musique import qa_parser, record, run_qa


CAPACITY = {32: 256, 128: 512}


def compact_indices(visible, capacity, limit):
    """每一步按原顺序压紧前缀、问题和已写入的生成 KV。"""
    batch, n = visible.shape
    if n + limit - 1 > capacity:
        raise ValueError(f"缓存空间不足，前缀 {n}，回答 {limit}，容量 {capacity}")
    active = torch.zeros((limit - 1, batch, capacity), device="cuda", dtype=torch.bool)
    active[:, :, :n] = visible
    active[:, :, n : n + limit - 1] = torch.ones(
        (limit - 1, limit - 1), device="cuda", dtype=torch.bool
    ).tril_()[:, None]
    ends = active.sum(-1, dtype=torch.int32).cumsum(1, dtype=torch.int32)
    order = torch.arange(batch * capacity, device="cuda")
    columns = torch.where(active.flatten(1), order, batch * capacity).argsort(1)
    return ends, columns


def attention_bounds(visible, limit):
    # FA2 2.8.3 的 128 维头按 ceil(max_seqlen_k / 128) 决定 split-K 的份数。
    # 同一物理容量下，有效 KV 增长跨过边界时必须切换解码图。
    n = int(visible.sum(-1).max())
    return [((n + step + 127) // 128) * 128 for step in range(1, limit)]


def step_attention(query, key, value, state, slot, idx, cu_q, cu_k, scale, bound):
    k, v = state.unbind()
    k.index_copy_(1, slot, key.transpose(1, 2))
    v.index_copy_(1, slot, value.transpose(1, 2))
    output = flash_attn_varlen_func(
        query.squeeze(2),
        k.flatten(0, 1).index_select(0, idx),
        v.flatten(0, 1).index_select(0, idx),
        cu_q,
        cu_k,
        1,
        bound,
        softmax_scale=scale,
        causal=True,
    )
    return output.unsqueeze(1)


def capture_step(advance):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            advance()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        advance()
    return graph


@lru_cache(maxsize=1)
def capture(model, batch, limit):
    capacity = CAPACITY[limit]
    # 每个进程只跑一个模型。批量只有最后一批会改变。
    h = model.config.num_key_value_heads
    d = model.model.layers[0].self_attn.head_dim
    state = torch.zeros(
        (len(model.model.layers), 2, batch, capacity, h, d),
        dtype=torch.bfloat16,
        device="cuda",
    )
    ends = torch.arange(batch + 1, dtype=torch.int32, device="cuda").repeat(limit - 1, 1)
    columns = torch.arange(batch * capacity, device="cuda").repeat(limit - 1, 1)
    token = torch.zeros((batch, 1), device="cuda", dtype=torch.long)
    pos = torch.zeros_like(token)
    step = torch.zeros(1, device="cuda", dtype=torch.long)
    slot = torch.zeros_like(step)
    eos = model.generation_config.eos_token_id
    stops = torch.tensor(eos if isinstance(eos, list) else [eos], device="cuda")
    done = torch.zeros(batch, dtype=torch.bool, device="cuda")
    ids = torch.zeros((batch, limit), device="cuda", dtype=torch.long)

    def advance(bound):
        cu_q = torch.arange(batch + 1, dtype=torch.int32, device="cuda")
        mask = torch.ones(1, 1, 1, 1, device="cuda", dtype=torch.bool)
        idx = columns.index_select(0, step)[0]
        cu_k = ends.index_select(0, step)[0]

        def attend(module, query, key, value, attention_mask, **kwargs):
            return step_attention(
                query,
                key,
                value,
                state[module.layer_idx],
                slot,
                idx,
                cu_q,
                cu_k,
                module.scaling,
                bound,
            ), None

        backend = "flash_attention_2"
        original = ALL_ATTENTION_FUNCTIONS[backend]
        ALL_ATTENTION_FUNCTIONS[backend] = attend
        try:
            logits = model(
                input_ids=token,
                position_ids=pos,
                attention_mask=mask,
                use_cache=False,
                logits_to_keep=1,
            ).logits
        finally:
            ALL_ATTENTION_FUNCTIONS[backend] = original
        token.copy_(torch.where(done[:, None], stops[0], logits.argmax(-1)))
        done.logical_or_((token == stops).any(1))
        step.add_(1)
        ids.index_copy_(1, step, token)
        slot.add_(1)
        pos.add_(1)

    graphs = {
        bound: capture_step(lambda: advance(bound)) for bound in range(128, capacity + 1, 128)
    }

    def generate(cache, visible, first, position):
        n = visible.size(1)
        ends[:, 1:], columns[:] = compact_indices(visible, capacity, limit)
        for i, layer in enumerate(cache.layers):
            state[i, 0, :, :n].copy_(layer.keys.transpose(1, 2))
            state[i, 1, :, :n].copy_(layer.values.transpose(1, 2))

        token[:, 0].copy_(first)
        ids[:, 0].copy_(first)
        pos.copy_(position + 1)
        step.zero_()
        slot.fill_(n)
        done.copy_((token == stops).any(1))
        for length, bound in enumerate(attention_bounds(visible, limit), 1):
            if done.all():
                return ids[:, :length].tolist(), done.tolist()
            graphs[bound].replay()
        return ids.tolist(), done.tolist()

    return generate


def greedy_ids(model, past, mask, query, query_mask, original_lengths, limit):
    positions = original_lengths[:, None] + position_ids(query_mask)
    visible = torch.cat((mask, query_mask), 1)
    cache = DynamicCache(past)
    logits = model(
        input_ids=query,
        attention_mask=visible,
        position_ids=positions,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    ).logits[:, -1]
    return capture(model, len(query), limit)(cache, visible, logits.argmax(-1), positions[:, -1:])


def greedy(model, tokenizer, past, mask, query, query_mask, original_lengths, limit):
    ids, done = greedy_ids(model, past, mask, query, query_mask, original_lengths, limit)
    text = tokenizer.batch_decode(ids, skip_special_tokens=True)
    return [s.strip() for s in text], done


def evaluate(tokenizer, model, batch, limit, seed):
    rows, cache, mask, q, qm, lengths, start, eligible, _, score = prepare(model, batch)
    head, shift, _ = index_sets(score, eligible, 64)
    visible = mask.new_ones((len(rows), start.size(-1) + 64))
    readers = {"eager": eager_ids, "graph": greedy_ids}
    info = capture.cache_info()
    reverse = (info.hits + info.misses) % 4 == 2
    for name, idx in (("head", head), ("swap", shift)):
        past = gather_heads(cache, torch.cat((start, idx), -1))
        outputs = {}
        elapsed = {}
        before = capture.cache_info().misses
        for mode in reversed(readers) if reverse else readers:
            torch.cuda.synchronize()
            t0 = time.monotonic()
            outputs[mode] = readers[mode](model, past, visible, q, qm, lengths, limit)
            torch.cuda.synchronize()
            elapsed[mode] = time.monotonic() - t0
        if outputs["graph"] != outputs["eager"]:
            raise ValueError(f"逐词元结果或终止状态不一致 {name}")
        ids, stopped = outputs["graph"]
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        record(rows, name, [s.strip() for s in texts], stopped, [visible.size(1)] * len(rows))
        rows[0]["results"][name].update(
            cold=capture.cache_info().misses > before,
            steps=len(ids[0]),
            batch=len(rows),
            seconds=elapsed,
            graph_first=reverse,
        )
    return rows


@torch.inference_mode()
def main():
    parser = qa_parser()
    args = parser.parse_args()
    if (args.prompt, args.limit, args.split, args.seed, args.count) != (
        "short",
        32,
        "train",
        82201,
        192,
    ):
        parser.error("沿用训练题的短回答协议")
    args.capacity = CAPACITY[args.limit]
    args.budget = 64
    run_qa(args, "short-read", evaluate)


if __name__ == "__main__":
    main()
