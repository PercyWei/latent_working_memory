"""仅用无标签文本估计从生成槽到词嵌入均值的线性读出。"""

from itertools import batched
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from ..backends import SDCCBackend
from .memory import _tokenizer, encode_blocks, fine_queries
from .retrieval import late_scores


def reference_queries(backend):
    train = json.loads(Path("data/raw/squad/train-v1.1.json").read_text())
    texts = [q["question"] for a in train["data"] for p in a["paragraphs"] for q in p["qas"]]
    bank = random.Random(42).sample(texts, 64)
    ids = _tokenizer(backend)(bank, add_special_tokens=False).input_ids
    return fine_queries(backend, ids)


def _embedding(backend):
    if isinstance(backend, SDCCBackend):
        return backend.adapter.bridge.encoder.get_input_embeddings()
    return backend.adapter.model.encoder.embed_model.get_input_embeddings()


def static_groups(backend, rows):
    """原文分组嵌入对照。与写入槽对齐，填充和额外 EOS 的贡献为零。"""
    embed = _embedding(backend)
    left = isinstance(backend, SDCCBackend)
    indices = []
    lengths = []
    for row in rows:
        padding = (-(len(row) + int(left))) % 8
        ids = [-1] * padding + row + [-1] if left else row + [-1] * padding
        lengths.append(len(ids) // 8)
        indices.extend(ids)
    ids = torch.tensor(indices, device=embed.weight.device)
    target = F.normalize(embed(ids.clamp_min(0)).float())
    target[ids == -1] = 0
    return target.view(sum(lengths), 8, -1).mean(1).split(lengths)


def calibrate(backend):
    train = json.loads(Path("data/raw/squad/train-v1.1.json").read_text())
    paragraphs = [p["context"] + "\n\n" for a in train["data"] for p in a["paragraphs"]]
    random.Random(42).shuffle(paragraphs)
    tokenizer = _tokenizer(backend)
    width = 1023 if isinstance(backend, SDCCBackend) else 1024
    tokens = []
    for part in batched(paragraphs, 512):
        for ids in tokenizer(list(part), add_special_tokens=False).input_ids:
            tokens.extend(ids)
        if len(tokens) >= 512 * width:
            break
    if len(tokens) < 512 * width:
        raise ValueError("insufficient calibration text")
    rows = [tokens[i * width : (i + 1) * width] for i in range(512)]
    samples, targets = [], []
    for batch in batched(rows, 16):
        slots = torch.stack(encode_blocks(backend, batch, 8))
        static = torch.stack(static_groups(backend, batch))
        # 排除含有额外 EOS 的尾槽。
        samples.append(slots[:, : width // 8].flatten(0, 1))
        targets.append(static[:, : width // 8].flatten(0, 1))
    x = F.normalize(torch.cat(samples).float())
    y = torch.cat(targets)
    x -= x.mean(0)
    y -= y.mean(0)
    gram = x.T @ x
    reg = gram.diagonal().mean()
    gram.diagonal().add_(reg)
    shuffled = torch.randperm(len(y), generator=torch.Generator().manual_seed(42), device="cpu")
    lower = torch.linalg.cholesky(gram)
    weights = {
        "ridge": torch.cholesky_solve(x.T @ y, lower),
        "shuffled": torch.cholesky_solve(x.T @ y[shuffled.to(y.device)], lower),
    }
    return weights, {
        "corpus": "SQuAD 1.1 train context",
        "seed": 42,
        "tokens": width * len(rows),
        "slots": len(x),
        "regularizer": reg.item(),
        "shape": list(weights["ridge"].shape),
    }


def probe_ranks(backend, blocks, static, token_ids, weights):
    x = F.normalize(torch.cat(blocks).float())
    lengths = torch.tensor(list(map(len, blocks)), device=x.device)
    index = torch.arange(len(blocks), device=x.device).repeat_interleave(lengths)
    query = F.normalize(_embedding(backend)(torch.tensor(token_ids, device=x.device)).float())
    # 每列分别标准化，回归截距与存储槽的公共中心在相减时抵消。
    sims = {name: x @ (w @ query.T) for name, w in weights.items()}
    sims["static"] = torch.cat(static) @ query.T
    orders = {}
    for name, sim in sims.items():
        _, scores = late_scores(sim, index, len(blocks))
        orders[name] = scores.argsort(descending=True, stable=True).tolist()
    return orders
