"""固定写端和读端，检索仅接触投影后的解码器输入槽。"""

from copy import copy
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from ..backends import LCLMBackend, LatentPressBackend, SDCCBackend


@dataclass
class Memory:
    blocks: list[torch.Tensor]
    spans: list[tuple[int, int]]
    tokens: int


def _sdcc(backend, rows, factor, append_eos=True):
    """复用官方定长池化逻辑，左填充。对齐原生分块时输入已含文末 EOS。"""
    bridge = backend.adapter.bridge
    eos = backend.adapter.writer_eos_id
    pieces = [
        torch.tensor([*ids, eos] if append_eos else ids, device=backend.decoder.device)
        for ids in rows
    ]
    ids = pad_sequence(pieces, batch_first=True, padding_value=eos, padding_side="left")
    lengths = torch.tensor([len(row) for row in pieces], device=ids.device)
    mask = torch.arange(ids.size(1), device=ids.device) >= ids.size(1) - lengths[:, None]
    hidden = bridge._get_context_encoder_last_hidden(ids, mask.long())
    if factor == 1:
        # 只用于问题，去掉 EOS 的向量。
        return [
            row[-len(piece) : -1]
            for row, piece in zip(bridge.projector(hidden), pieces, strict=True)
        ]
    features, valid = (
        bridge._extract_context_features_from_last_hidden_mean_pooling_fixed_pool_size(
            hidden,
            ids.size(1),
            lengths,
            factor,
            len(rows),
            ids.device,
        )
    )
    return [row[m] for row, m in zip(bridge.projector(features), valid, strict=True)]


def _tokenizer(backend):
    return (
        backend.adapter.embed_tokenizer if isinstance(backend, LCLMBackend) else backend.tokenizer
    )


def encode_blocks(backend, rows, factor):
    if isinstance(backend, LCLMBackend):
        return backend.adapter.encode_token_ids(rows)
    return _sdcc(backend, rows, factor)


def encode_document(backend, text, factor, width, native):
    encoded = _tokenizer(backend)(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded.input_ids, encoded.offset_mapping
    if native:
        ratio = 1 / factor if isinstance(backend, SDCCBackend) else None
        history = backend.encode({0: text}, [0], {0}, {}, ratio)
        blocks = list(history.slots.split(width // factor))
        pad = history.metadata.get("left_pad", 0)
        starts = [0, *(i * width - pad for i in range(1, len(blocks)))]
        # 末块可能只含末尾 EOS。保留它，但不将它作为候选块。
        if starts[-1] == len(ids):
            starts.pop()
            tail = blocks.pop()
            blocks[-1] = torch.cat((blocks[-1], tail))
    else:
        starts = list(range(0, len(ids), width))
        rows = [ids[start : start + width] for start in starts]
        blocks = []
        for start in range(0, len(rows), 16384 // width):
            blocks.extend(encode_blocks(backend, rows[start : start + 16384 // width], factor))
    bounds = [offsets[i][0] for i in starts] + [len(text)]
    return Memory(blocks, list(zip(bounds, bounds[1:])), len(ids))


def encode_queries(backend, queries, factor):
    rows = _tokenizer(backend)(queries, add_special_tokens=False).input_ids
    if isinstance(backend, LatentPressBackend):
        # 临时视图共享所有权重，仅在查询端跳过最后的均值池化。
        unpooled = copy(backend.adapter.compressor)
        unpooled.factor = 1
        pieces = [torch.tensor(row, device=backend.decoder.device) for row in rows]
        ids = pad_sequence(pieces, batch_first=True)
        hidden = unpooled.encode(ids)
        return [
            (backend.adapter.encode_history_ids(row), x[: len(row)])
            for row, x in zip(rows, hidden, strict=True)
        ]
    pooled = encode_blocks(backend, rows, factor)
    return list(zip(pooled, fine_queries(backend, rows), strict=True))


def fine_queries(backend, rows):
    if isinstance(backend, SDCCBackend):
        return _sdcc(backend, rows, 1)
    model = backend.adapter.model
    pieces = [torch.tensor(ids, device=backend.decoder.device) for ids in rows]
    ids = pad_sequence(pieces, batch_first=True, padding_value=model.encoder.pad_token_id)
    lengths = torch.tensor([len(row) for row in rows], device=ids.device)
    mask = torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
    hidden = model.encoder.embed_model(
        input_ids=ids,
        attention_mask=mask.long(),
        use_cache=False,
    ).last_hidden_state
    return model._project_latent_embeddings_synced(
        [x[: len(r)] for x, r in zip(hidden, rows, strict=True)]
    )
