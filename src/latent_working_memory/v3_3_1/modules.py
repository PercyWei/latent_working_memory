"""写入端汇聚、粗细边界与答前循环的可学习模块（M2–M9）。"""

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


class BoundarySinkEmbeddings(nn.Module):
    def __init__(self, hidden_size, m4_type, num_sink_tokens, drop_coarse_start_kv):
        super().__init__()
        self.private = m4_type == "private_sink"
        self.fine_start = _embeddings(1, hidden_size)
        self.fine_end = _embeddings(1, hidden_size)
        if self.private:
            self.mem_start = _embeddings(1, hidden_size)
            self.mem_end = _embeddings(1, hidden_size)
            self.sink = _embeddings(num_sink_tokens, hidden_size)
            self.drop_prefix = num_sink_tokens
            self.content_offset = 0
        else:
            self.coarse_start = _embeddings(1, hidden_size)
            self.coarse_end = _embeddings(1, hidden_size)
            self.drop_prefix = int(drop_coarse_start_kv)
            # M8-A 的列范围只含内容，永远跳过进入视图的 coarse_start。
            self.content_offset = 1 - self.drop_prefix

    def coarse(self, embeddings):
        if self.private:
            return torch.cat((self.sink, embeddings))
        return torch.cat((self.coarse_start, embeddings, self.coarse_end))

    def fine(self, embeddings):
        return torch.cat((self.fine_start, embeddings, self.fine_end))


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


class AttentionRouter(nn.Module):
    """输入为对全体可见 key 归一化后，按未展开块顺序抽取的 m 个内容列。"""

    def __init__(self, router_layers, num_heads, readout_scope, gamma=8.0):
        super().__init__()
        self.router_layers = tuple(router_layers)
        self.head_weight = nn.Parameter(torch.zeros(len(router_layers), num_heads))
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))
        self.readout_scope = readout_scope
        self.gamma = gamma

    def forward(self, slices, num_chunks):
        # [layer, batch, head, readout, chunk, m]
        masses = torch.stack([slices[layer] for layer in self.router_layers])
        if num_chunks == 0:
            return masses.new_empty((masses.size(1), 0))
        masses = masses.unflatten(-1, (num_chunks, -1)).sum(-1)
        scores = torch.einsum("lbhqn,lh->bqn", masses.float(), F.softplus(self.head_weight))
        if self.readout_scope == "last_token":
            scores = scores[:, -1]
        else:
            scores = (scores * self.gamma).logsumexp(dim=1) / self.gamma
        return scores / self.log_temperature.exp() + self.bias


class DualTowerRouter(nn.Module):
    def __init__(self, hidden_size, readout_scope, gamma=8.0):
        super().__init__()
        width = max(1, hidden_size // 4)
        self.proj_q = nn.Linear(hidden_size, width, bias=False)
        self.proj_k = nn.Linear(hidden_size, width, bias=False)
        self.readout_scope = readout_scope
        self.gamma = gamma

    def forward(self, hidden, coarse):
        if self.readout_scope == "last_token":
            hidden = hidden[:, -1:]
        q = self.proj_q(hidden.float())
        k = self.proj_k(coarse.float())
        matches = torch.einsum("bqd,nmd->bqnm", q, k)
        return ((matches * self.gamma).logsumexp(dim=-1) / self.gamma).mean(dim=1)


class HaltingGateHead(nn.Module):
    """返回 logit，供 BCEWithLogits 监督或 sigmoid 阈值判定。"""

    def __init__(self, hidden_size, readout_scope, halt_pool):
        super().__init__()
        self.readout_scope = readout_scope
        self.pool = None
        if readout_scope == "all_tokens" and halt_pool == "attention":
            self.pool = nn.Linear(hidden_size, 1, bias=False)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, hidden):
        hidden = hidden.float()
        if self.readout_scope == "last_token":
            pooled = hidden[:, -1]
        elif self.pool is None:
            pooled = hidden.mean(dim=1)
        else:
            pooled = (hidden * self.pool(hidden).softmax(dim=1)).sum(dim=1)
        return self.head(pooled).squeeze(-1)
