"""比较均值、MaxSim、查询分辨率与文档内协方差校正。"""

import random

import torch
import torch.nn.functional as F

from benchmarks.qa_extension.bm25 import BM25Text


def maxima_by_block(sim, block_ids, count):
    maxima = sim.new_full((count, sim.size(1)), -torch.inf)
    return maxima.scatter_reduce_(0, block_ids[:, None].expand_as(sim), sim, "amax")


def late_scores(sim, block_ids, count):
    maxima = maxima_by_block(sim, block_ids, count)
    std, mu = torch.std_mean(sim, dim=0, correction=0)
    z = (maxima - mu) / std.clamp_min(1e-8)
    return maxima.mean(1), (z - 2).relu().sum(1)


def _whiten(x, y):
    # 协方差加平均特征方差乘单位阵。Cholesky 因子在点积中给出相同的逆协方差度量。
    gram = x.T @ x
    gram.diagonal().add_(gram.diagonal().mean())
    lower = torch.linalg.cholesky(gram)
    z = torch.linalg.solve_triangular(lower, torch.cat((x, y)).T, upper=False).T
    return F.normalize(z[: len(x)]), F.normalize(z[len(x) :])


def slot_ranks(blocks, queries, references=()):
    """queries 逐题传入两种分辨率的表示，文档统计量只看自身历史。"""
    x = torch.cat(blocks).float()
    sizes = torch.tensor([len(b) for b in blocks], device=x.device)
    index = torch.arange(len(blocks), device=x.device).repeat_interleave(sizes)
    avg = torch.segment_reduce(x, "mean", lengths=sizes)
    raw = F.normalize(x)
    center = raw.mean(0)
    x = raw - center
    fine = torch.cat([q for _, q in queries] + list(references)).float()
    lengths = [len(q) for _, q in queries]
    unit = F.normalize(fine)
    y = unit - center
    wx, wy = _whiten(x, y)
    prior = {}
    count = sum(lengths)
    if references:
        sizes_ref = list(map(len, references))
        for name, corpus, probes in (("fine", raw, unit), ("white", wx, wy)):
            maxima = maxima_by_block(corpus @ probes[count:].T, index, len(blocks))
            prior[name] = torch.stack([v.mean(1) for v in maxima.split(sizes_ref, dim=1)]).mean(0)
    y, wy = y[:count], wy[:count]
    centered = F.normalize(x)
    centered_means = torch.segment_reduce(x, "mean", lengths=sizes)
    for (pooled, query), cy, wq in zip(queries, y.split(lengths), wy.split(lengths), strict=True):
        pooled = pooled.float()
        q = F.normalize(query.float())
        scores = {
            "mean": F.cosine_similarity(avg, pooled.mean(0), dim=1),
            "fine_mean": F.cosine_similarity(avg, query.float().mean(0), dim=1),
            "center_mean": F.cosine_similarity(centered_means, cy.mean(0), dim=1),
        }
        sims = {
            "pooled": raw @ F.normalize(pooled).T,
            "fine": raw @ q.T,
            "center": centered @ F.normalize(cy).T,
            "white": wx @ wq.T,
        }
        for name, sim in sims.items():
            scores[name], scores[name + "_tail"] = late_scores(sim, index, len(blocks))
        for name, offset in prior.items():
            scores[name + "_null"] = scores[name] - offset
        order = torch.stack(list(scores.values())).argsort(dim=1, descending=True, stable=True)
        yield dict(zip(scores, order.tolist(), strict=True))


def baselines(texts, questions, dense):
    lexical = BM25Text(texts)
    keys = dense.index(texts)
    ranked = dense.rank_batch([keys] * len(questions), [q.query for q in questions])
    for q, (order, _) in zip(questions, ranked, strict=True):
        rng = random.Random(f"42/{q.qid}")
        indices = list(range(len(texts)))
        bm25 = lexical.rank(q.query)
        yield {
            "bm25": list(dict.fromkeys(bm25 + indices)),
            "dense": order,
            "random": rng.sample(indices, len(indices)),
        }
