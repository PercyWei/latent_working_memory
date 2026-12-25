"""写入端汇聚、token 包裹与 ephemeral sink，以及答前循环的可学习模块（M2–M9）。"""

import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveMeanPoolCompressor(nn.Module):
    def __init__(self, num_coarse_tokens):
        super().__init__()
        self.num_coarse_tokens = num_coarse_tokens

    def forward(self, hidden):
        length = hidden.size(-2)
        bounds = torch.arange(self.num_coarse_tokens + 1, device=hidden.device)
        bounds = bounds * length // self.num_coarse_tokens
        start = bounds[:-1]
        # L < m 时空分组复用该位置的原 token，保持输出恰有 m 个位置。
        end = torch.maximum(bounds[1:], start + 1)
        prefix = F.pad(hidden.float().cumsum(dim=-2), (0, 0, 1, 0))
        return (prefix[..., end, :] - prefix[..., start, :]) / (end - start).unsqueeze(-1)


class GistCompressor(nn.Module):
    def __init__(self, num_coarse_tokens, hidden_size):
        super().__init__()
        self.weight = _embeddings(num_coarse_tokens, hidden_size)

    def forward(self, hidden):
        return hidden[..., -self.weight.size(0) :, :]


def _embeddings(length, hidden_size):
    return nn.Parameter(torch.empty(length, hidden_size).normal_(std=0.02))


class CrossSpaceProjector(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.projection = nn.Sequential(
            nn.RMSNorm(hidden_size, eps=1e-6),
            nn.Linear(hidden_size, hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )

    def forward(self, hidden):
        return self.projection(hidden.float())


class TokenWrapping(nn.Module):
    def __init__(self, hidden_size, wrapping):
        super().__init__()
        self.wrap_coarse = wrapping.wrap_coarse
        self.wrap_fine = bool(wrapping.wrap_fine)
        self.wrap_memory = wrapping.wrap_memory
        self.num_sink_tokens = wrapping.num_sink_tokens or 0
        if self.wrap_coarse:
            self.coarse_start = _embeddings(1, hidden_size)
            self.coarse_end = _embeddings(1, hidden_size)
        if self.wrap_fine:
            self.fine_start = _embeddings(1, hidden_size)
            self.fine_end = _embeddings(1, hidden_size)
        if self.wrap_memory:
            self.mem_start = _embeddings(1, hidden_size)
            self.mem_end = _embeddings(1, hidden_size)
        if self.num_sink_tokens:
            self.sink = _embeddings(self.num_sink_tokens, hidden_size)
        self.coarse_drop_prefix = 0 if self.wrap_coarse else self.num_sink_tokens
        self.fine_drop_prefix = 0 if self.wrap_fine else self.num_sink_tokens
        self.content_offset = int(self.wrap_coarse)

    def coarse(self, embeddings):
        if self.wrap_coarse:
            return torch.cat((self.coarse_start, embeddings, self.coarse_end))
        if self.num_sink_tokens:
            return torch.cat((self.sink, embeddings))
        return embeddings

    def fine(self, embeddings):
        if self.wrap_fine:
            return torch.cat((self.fine_start, embeddings, self.fine_end))
        if self.num_sink_tokens:
            return torch.cat((self.sink, embeddings))
        return embeddings


class LatentTokenEmbeddings(nn.Module):
    def __init__(self, num_latent_tokens, hidden_size):
        super().__init__()
        self.weight = _embeddings(num_latent_tokens, hidden_size)


class InterRoundResidual(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        width = max(1, hidden_size // 8)
        self.mlp = nn.Sequential(
            nn.RMSNorm(hidden_size, eps=1e-6),
            nn.Linear(hidden_size, width),
            nn.GELU(),
            nn.Linear(width, hidden_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, previous):
        return self.mlp(previous.float())


class InnerAttentionRouter(nn.Module):
    """按未展开块顺序，聚合各块 m 个内容列的注意力概率或 logits。"""

    def __init__(
        self, router_layers, num_heads, latent_readout, gamma=8.0, aggregation: str = "linear_mass",
    ):
        super().__init__()
        if aggregation not in ("linear_mass", "logsumexp"):
            raise ValueError(f"unknown router aggregation: {aggregation}")
        self.aggregation = aggregation
        self.router_layers = tuple(router_layers)
        self.head_weight = nn.Parameter(torch.zeros(len(router_layers), num_heads))
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))
        self.latent_readout = latent_readout
        self.gamma = gamma

    def forward(self, slices, num_chunks):
        stacked = torch.stack([slices[layer] for layer in self.router_layers])
        if num_chunks == 0:
            return stacked.new_empty((stacked.size(1), 0))
        # [layer, batch, head, readout, chunk, m]
        unflattened = stacked.float().unflatten(-1, (num_chunks, -1))
        if self.aggregation == "linear_mass":
            chunk_vals = unflattened.sum(-1)
        else:
            chunk_vals = unflattened.logsumexp(-1)
        scores = torch.einsum("lbhqn,lh->bqn", chunk_vals, F.softplus(self.head_weight))
        if self.aggregation == "logsumexp":
            scores = scores / (len(self.router_layers) * self.head_weight.size(1))
        if self.latent_readout == "last_token":
            scores = scores[:, -1]
        else:
            scores = (scores * self.gamma).logsumexp(dim=1) / self.gamma
        return scores / self.log_temperature.exp() + self.bias


class SimilarityRouter(nn.Module):
    def __init__(self, hidden_size, latent_readout, gamma=8.0):
        super().__init__()
        width = max(1, hidden_size // 4)
        self.proj_q = nn.Linear(hidden_size, width, bias=False)
        self.proj_k = nn.Linear(hidden_size, width, bias=False)
        self.latent_readout = latent_readout
        self.gamma = gamma

    def forward(self, hidden, coarse):
        if self.latent_readout == "last_token":
            hidden = hidden[:, -1:]
        q = self.proj_q(hidden.float())
        k = self.proj_k(coarse.float())
        matches = torch.einsum("bqd,nmd->bqnm", q, k)
        return ((matches * self.gamma).logsumexp(dim=-1) / self.gamma).mean(dim=1)


class HaltingGateHead(nn.Module):
    """返回 logit，供 BCEWithLogits 监督或 sigmoid 阈值判定。"""

    def __init__(self, hidden_size, latent_readout):
        super().__init__()
        self.latent_readout = latent_readout
        self.weights = (
            nn.Linear(hidden_size, 1, bias=False) if latent_readout == "all_weighted" else None
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, hidden):
        hidden = hidden.float()
        if self.latent_readout == "last_token":
            summary = hidden[:, -1]
        elif self.latent_readout == "all_mean":
            summary = hidden.mean(dim=1)
        else:
            summary = (hidden * self.weights(hidden).softmax(dim=1)).sum(dim=1)
        return self.head(summary).squeeze(-1)
