"""Scale-decoupled projection and cross-document direction regularization."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.nn.functional import all_gather, all_reduce


@dataclass
class ProjectorConfig:
    """Hyperparameters for one projection condition."""

    proj_mode: str
    hidden_size: int
    mem_size: int = 128
    proj_mlp_dim: int = 1024
    proj_mlp_depth: int = 2
    proj_center_granularity: str = "per_slot"
    proj_ema_decay: float = 0.99
    proj_scale_mode: str = "scalar"
    proj_init_scale: float = 135.0
    proj_iso_margin: float = 0.15
    proj_iso_weight: float = 0.1
    proj_queue_size: int = 128
    proj_eps: float = 1e-6

    def __post_init__(self):
        if self.proj_mode not in {
            "plain_mlp",
            "center_scale",
            "center_iso",
            "vocab_align",
            "whiten_scale",
            "whiten_iso",
        }:
            raise ValueError(f"Unknown projection mode: {self.proj_mode}")
        if self.proj_center_granularity not in {"per_slot", "global"}:
            raise ValueError(f"Unknown centering granularity: {self.proj_center_granularity}")
        if self.proj_scale_mode not in {"scalar", "per_slot"}:
            raise ValueError(f"Unknown scale mode: {self.proj_scale_mode}")
        if min(self.hidden_size, self.mem_size, self.proj_mlp_dim, self.proj_queue_size) < 1:
            raise ValueError("Projector dimensions and queue size must be positive")
        if self.proj_mlp_depth < 0:
            raise ValueError("proj_mlp_depth must be nonnegative")
        if not 0 <= self.proj_ema_decay <= 1:
            raise ValueError("proj_ema_decay must be in [0, 1]")
        if not 0 <= self.proj_iso_margin <= 1 or self.proj_iso_weight < 0:
            raise ValueError("proj_iso_margin must be in [0, 1] and proj_iso_weight nonnegative")
        if self.proj_init_scale <= 0 or self.proj_eps <= 0:
            raise ValueError("proj_init_scale and proj_eps must be positive")


def _merge_moments(mean, var, batch_mean, batch_var, weight):
    delta = batch_mean - mean
    mean = mean + weight * delta
    var = (1 - weight) * var + weight * batch_var + weight * (1 - weight) * delta.square()
    return mean, var


@torch.no_grad()
def compute_vocab_direction_stats(
    embed_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 moments of the original vocabulary's unit directions."""
    if embed_weight.ndim != 2 or len(embed_weight) == 0:
        raise ValueError("Expected a nonempty [vocab_size, hidden_size] embedding matrix")
    mean = torch.zeros_like(embed_weight[0], dtype=torch.float32)
    var = torch.zeros_like(mean)
    count = 0
    for embeddings in embed_weight.split(4096):
        directions = F.normalize(embeddings.float(), dim=-1, eps=eps)
        batch_var, batch_mean = torch.var_mean(directions, dim=0, correction=0)
        count += len(directions)
        mean, var = _merge_moments(mean, var, batch_mean, batch_var, len(directions) / count)
    return mean, var.sqrt()


def _inverse_softplus(scale):
    return scale + torch.log(-torch.expm1(-scale))


class DecoupledAntiBiasProjector(nn.Module):
    """Project ICAE slots using batch moments in training and frozen EMA in eval."""

    def __init__(
        self,
        config: ProjectorConfig,
        vocab_dir_mean: torch.Tensor | None = None,
        vocab_dir_std: torch.Tensor | None = None,
    ):
        super().__init__()
        self.config = config
        self.mlp = None
        if config.proj_mlp_depth:
            layers = []
            width = config.hidden_size
            for _ in range(config.proj_mlp_depth - 1):
                layers.extend((nn.Linear(width, config.proj_mlp_dim), nn.GELU()))
                width = config.proj_mlp_dim
            final = nn.Linear(width, config.hidden_size, bias=config.proj_mode == "plain_mlp")
            nn.init.zeros_(final.weight)
            if final.bias is not None:
                nn.init.zeros_(final.bias)
            self.mlp = nn.Sequential(*layers, final)

        shape = (config.hidden_size,)
        if config.proj_center_granularity == "per_slot":
            shape = (config.mem_size, *shape)
        self.register_buffer("ema_mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("ema_std", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("ema_initialized", torch.tensor(False))
        if config.proj_mode != "plain_mlp":
            scale_shape = (config.mem_size, 1) if config.proj_scale_mode == "per_slot" else ()
            scale = torch.full(scale_shape, config.proj_init_scale, dtype=torch.float32)
            self.scale_param = nn.Parameter(_inverse_softplus(scale))
        if config.proj_mode in {"center_iso", "whiten_iso"}:
            size = config.proj_queue_size
            self.register_buffer(
                "doc_queue", torch.zeros(size, config.hidden_size, dtype=torch.float32)
            )
            self.register_buffer("doc_queue_ids", torch.full((size,), -1, dtype=torch.long))
            self.register_buffer("queue_count", torch.zeros((), dtype=torch.long))
            self.register_buffer("queue_ptr", torch.zeros((), dtype=torch.long))
        if config.proj_mode in {"vocab_align", "whiten_scale", "whiten_iso"}:
            if vocab_dir_mean is None or vocab_dir_std is None:
                raise ValueError(
                    f"{config.proj_mode} requires the original vocabulary's direction moments"
                )
            expected_shape = (config.hidden_size,)
            if vocab_dir_mean.shape != expected_shape or vocab_dir_std.shape != expected_shape:
                raise ValueError("Vocabulary direction moments must match hidden_size")
            self.register_buffer("vocab_dir_mean", vocab_dir_mean.detach().float().clone())
            self.register_buffer("vocab_dir_std", vocab_dir_std.detach().float().clone())

    def _residual(self, slots):
        if self.mlp is None:
            return slots
        return slots + self.mlp(slots.to(self.mlp[0].weight.dtype)).to(slots.dtype)

    def _ema_values(self, z):
        return z.flatten(0, 1) if self.config.proj_center_granularity == "global" else z

    @torch.no_grad()
    def warmup_from_samples(self, samples_list: Iterable[torch.Tensor]):
        """Initialize moments and scale from training slots, one encoded batch at a time."""
        if self.config.proj_mode == "plain_mlp":
            return
        mean = torch.zeros_like(self.ema_mean)
        var = torch.zeros_like(mean)
        norm_sum = torch.zeros_like(self.scale_param)
        count = 0
        slot_count = 0
        for slots in samples_list:
            if slots.ndim == 2:
                slots = slots.unsqueeze(0)
            values = self._ema_values(self._residual(slots).float())
            batch_var, batch_mean = torch.var_mean(values, dim=0, correction=0)
            count += len(values)
            mean, var = _merge_moments(mean, var, batch_mean, batch_var, len(values) / count)
            norms = slots.float().norm(dim=-1)
            if self.config.proj_scale_mode == "per_slot":
                norm_sum += norms.sum(dim=0).unsqueeze(-1)
                slot_count += len(norms)
            else:
                norm_sum += norms.sum()
                slot_count += norms.numel()
        if not count:
            raise ValueError("EMA warmup requires at least one encoded training segment")
        self.ema_mean.copy_(mean)
        self.ema_std.copy_(var.sqrt())
        self.ema_initialized.fill_(True)
        scale = (norm_sum / slot_count).clamp_min(self.config.proj_eps)
        self.scale_param.copy_(_inverse_softplus(scale))

    def _normalization_stats(self, values):
        if not self.training:
            return self.ema_mean, self.ema_std

        distributed = dist.is_initialized() and dist.get_world_size() > 1
        count = len(values)
        if distributed:
            count = torch.tensor(count, device=values.device)
            dist.all_reduce(count)
        if count <= 1:
            return self.ema_mean, self.ema_std

        if distributed:
            batch_mean = all_reduce(values.sum(dim=0)) / count
            batch_var = all_reduce((values - batch_mean).square().sum(dim=0)) / count
        else:
            batch_var, batch_mean = torch.var_mean(values, dim=0, correction=0)

        with torch.no_grad():
            weight = torch.where(self.ema_initialized, 1 - self.config.proj_ema_decay, 1.0)
            mean, var = _merge_moments(
                self.ema_mean, self.ema_std.square(), batch_mean.detach(), batch_var.detach(), weight
            )
            self.ema_mean.copy_(mean)
            self.ema_std.copy_(var.sqrt())
            self.ema_initialized.fill_(True)
        return batch_mean, (batch_var + self.config.proj_eps).sqrt()

    def _isotropy(self, directions, segment_doc_ids):
        queued = self.config.proj_mode in {"center_iso", "whiten_iso"}
        if not queued:
            directions = directions.detach()
        segments = directions.mean(dim=1)
        if segment_doc_ids is None:
            docs = segments
            ids = torch.full((len(docs),), -1, dtype=torch.long, device=docs.device)
        else:
            ids, inverse, counts = segment_doc_ids.unique(return_inverse=True, return_counts=True)
            docs = segments.new_zeros((len(ids), segments.size(-1)))
            docs = docs.index_add_(0, inverse, segments) / counts.unsqueeze(-1)
        docs = F.normalize(docs, dim=-1, eps=self.config.proj_eps)

        distributed = (
            queued and self.training and dist.is_initialized() and dist.get_world_size() > 1
        )
        if distributed:
            refs, ref_ids, offset = _gather_documents(docs, ids)
        else:
            refs, ref_ids, offset = docs, ids, 0

        if queued:
            all_refs = torch.cat((refs, self.doc_queue))
            all_ids = torch.cat((ref_ids, self.doc_queue_ids))
        else:
            all_refs, all_ids = refs, ref_ids
        valid = (ids[:, None] != all_ids) | (ids[:, None] < 0)
        valid[:, offset : offset + len(docs)].fill_diagonal_(False)
        if queued:
            queue_positions = torch.arange(len(self.doc_queue), device=docs.device)
            valid[:, len(refs) :] &= queue_positions < self.queue_count

        cos2 = (docs @ all_refs.T).square()
        pair_count = valid.sum()
        cos2_mean = cos2.detach().masked_fill(~valid, 0).sum() / pair_count.clamp_min(1)
        if not queued:
            return directions.new_zeros(()), cos2_mean

        penalty = F.relu(cos2 - self.config.proj_iso_margin**2).masked_fill(~valid, 0).sum()
        if distributed:
            dist.all_reduce(pair_count)
            penalty = penalty * dist.get_world_size()
        if self.training:
            self._enqueue(refs, ref_ids)
        return penalty / pair_count.clamp_min(1), cos2_mean

    @torch.no_grad()
    def _enqueue(self, docs, ids):
        capacity = self.config.proj_queue_size
        count = len(docs)
        start = max(0, count - capacity)
        positions = (torch.arange(start, count, device=docs.device) + self.queue_ptr) % capacity
        self.doc_queue[positions] = docs.detach()[start:]
        self.doc_queue_ids[positions] = ids[start:]
        self.queue_count.add_(count).clamp_(max=capacity)
        self.queue_ptr.add_(count).remainder_(capacity)

    def forward(
        self,
        slots: torch.Tensor,
        segment_doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Project [segment, slot, hidden] states and report direction statistics."""
        config = self.config
        z = self._residual(slots)
        z_fp32 = z.float()
        if config.proj_mode == "plain_mlp":
            projected = z
            directions = F.normalize(z_fp32.detach(), dim=-1, eps=config.proj_eps)
            scale_mean = z_fp32.detach().norm(dim=-1).mean()
        else:
            values = self._ema_values(z_fp32)
            mean_used, std_used = self._normalization_stats(values)
            centered = z_fp32 - mean_used
            if config.proj_mode in {"vocab_align", "whiten_scale", "whiten_iso"}:
                centered = centered / (std_used + config.proj_eps) * self.vocab_dir_std
                if config.proj_mode == "vocab_align":
                    centered = centered + self.vocab_dir_mean
            directions = F.normalize(centered, dim=-1, eps=config.proj_eps)
            scale = F.softplus(self.scale_param)
            projected = (directions * scale).to(slots.dtype)
            scale_mean = scale.detach().mean()

        stats_directions = directions.detach().flatten(0, 1)
        bias = stats_directions.mean(dim=0).norm()
        bias = bias / stats_directions.norm(dim=-1).mean().clamp_min(config.proj_eps)
        iso_loss, cos2 = self._isotropy(directions, segment_doc_ids)
        return (
            projected,
            iso_loss,
            {
                "proj_scale_mean": scale_mean,
                "proj_r_bias": bias,
                "proj_iso_cos2": cos2,
            },
        )


def _gather_documents(docs, ids):
    counts = [
        torch.empty(1, dtype=torch.long, device=docs.device) for _ in range(dist.get_world_size())
    ]
    dist.all_gather(counts, ids.new_tensor([len(ids)]))
    sizes = torch.cat(counts).tolist()
    pad = max(sizes) - len(ids)
    gathered_docs = all_gather(F.pad(docs, (0, 0, 0, pad)))
    gathered_ids = [torch.empty(max(sizes), dtype=torch.long, device=ids.device) for _ in sizes]
    dist.all_gather(gathered_ids, F.pad(ids, (0, pad), value=-1))
    return (
        torch.cat([part[:size] for part, size in zip(gathered_docs, sizes, strict=True)]),
        torch.cat([part[:size] for part, size in zip(gathered_ids, sizes, strict=True)]),
        sum(sizes[: dist.get_rank()]),
    )


def save_projector(directory, projector: DecoupledAntiBiasProjector):
    """Save the projector configuration and full tensor state."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "projector_config.json").write_text(
        json.dumps(asdict(projector.config), indent=2) + "\n",
        encoding="utf-8",
    )
    save_file(projector.state_dict(), directory / "projector.safetensors")


def load_projector(directory, device="cpu") -> DecoupledAntiBiasProjector:
    """Restore the canonical projector checkpoint on the requested device."""
    directory = Path(directory)
    config_data = json.loads((directory / "projector_config.json").read_text(encoding="utf-8"))
    expected_fields = {field.name for field in fields(ProjectorConfig)}
    if not isinstance(config_data, dict) or set(config_data) != expected_fields:
        raise ValueError("Invalid projector_config.json fields")
    config = ProjectorConfig(**config_data)
    state = load_file(directory / "projector.safetensors")
    projector = DecoupledAntiBiasProjector(
        config,
        state.get("vocab_dir_mean"),
        state.get("vocab_dir_std"),
    )
    if projector.mlp is not None:
        projector.mlp.to(dtype=state["mlp.0.weight"].dtype)
    projector.load_state_dict(state, strict=True)
    return projector.to(device)
