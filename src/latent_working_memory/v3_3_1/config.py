"""路线二的模型、分块、读取与分阶段训练配置。"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _integer(name, value, minimum=1, maximum=math.inf):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def _number(name, value, minimum=0, maximum=math.inf, positive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not minimum <= value <= maximum
        or (positive and value == 0)
    ):
        raise ValueError(f"invalid {name}: {value!r}")


@dataclass(frozen=True)
class ModelConfig:
    model_name_or_path: str = "~/models/Qwen3-4B-Instruct-2507"
    backbone_dtype: str = "bfloat16"
    num_coarse_tokens: int = 16
    m2_type: str = "mean_pool"
    m4_type: str = "private_sink"
    num_sink_tokens: int = 1
    drop_coarse_start_kv: bool = False
    m8_type: str = "attention"
    router_layers: tuple[int, ...] = ()
    readout_scope: str = "last_token"
    halt_pool: str = "mean"
    num_latent_tokens: int = 2
    m1_lora_rank: int = 32
    m5_lora_rank: int = 32
    m1_lora_alpha: int = 64
    m5_lora_alpha: int = 64
    m1_lora_dropout: float = 0.0
    m5_lora_dropout: float = 0.05

    def __post_init__(self):
        if not isinstance(self.model_name_or_path, str) or not self.model_name_or_path.strip():
            raise ValueError("model_name_or_path must be a nonempty string")
        object.__setattr__(
            self, "model_name_or_path", str(Path(self.model_name_or_path).expanduser())
        )
        choices = {
            "backbone_dtype": ("bfloat16", "float32"),
            "m2_type": ("mean_pool", "gist"),
            "m4_type": ("private_sink", "symmetric_bounds"),
            "m8_type": ("attention", "dual_tower"),
            "readout_scope": ("last_token", "all_tokens"),
            "halt_pool": ("mean", "attention"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        _integer("num_sink_tokens", self.num_sink_tokens)
        if self.num_sink_tokens not in (1, 4):
            raise ValueError("num_sink_tokens must be 1 or 4")
        if type(self.drop_coarse_start_kv) is not bool:
            raise ValueError("drop_coarse_start_kv must be a boolean")
        if self.drop_coarse_start_kv and self.m4_type != "symmetric_bounds":
            raise ValueError("drop_coarse_start_kv requires symmetric_bounds")
        _integer("num_coarse_tokens", self.num_coarse_tokens, 1, 512)
        _integer("num_latent_tokens", self.num_latent_tokens, 0)
        if not isinstance(self.router_layers, (tuple, list)):
            raise ValueError("router_layers must be a sequence of layer indices")
        for index in self.router_layers:
            _integer("router layer index", index, 0)
        if len(set(self.router_layers)) != len(self.router_layers):
            raise ValueError("router_layers must have distinct indices")
        object.__setattr__(self, "router_layers", tuple(self.router_layers))
        for name in ("m1_lora_rank", "m5_lora_rank", "m1_lora_alpha", "m5_lora_alpha"):
            _integer(name, getattr(self, name))
        for name in ("m1_lora_dropout", "m5_lora_dropout"):
            value = getattr(self, name)
            _number(name, value, maximum=1)
            if value == 1:
                raise ValueError(f"{name} must be less than one")

    @property
    def coarse_unit_tokens(self):
        if self.m4_type == "private_sink":
            return self.num_coarse_tokens
        return self.num_coarse_tokens + 2 - self.drop_coarse_start_kv


@dataclass(frozen=True)
class ChunkingConfig:
    max_chunk_tokens: int = 512
    dispersion_ratio: float = 0.9

    def __post_init__(self):
        _integer("max_chunk_tokens", self.max_chunk_tokens, 1, 512)
        _number("dispersion_ratio", self.dispersion_ratio, maximum=1)


@dataclass(frozen=True)
class LoopConfig:
    max_rounds: int = 3
    halt_threshold: float = 0.5
    cum_prob_threshold: float = 0.8
    max_expand_per_round: int = 3
    max_total_expanded: int = 6
    min_ecr: float = 0.0
    max_cached_expanded: int = 8

    def __post_init__(self):
        _integer("max_rounds", self.max_rounds)
        _integer("max_expand_per_round", self.max_expand_per_round)
        _integer("max_total_expanded", self.max_total_expanded, 0)
        _integer("max_cached_expanded", self.max_cached_expanded, 0)
        _number("min_ecr", self.min_ecr)
        _number("cum_prob_threshold", self.cum_prob_threshold, maximum=1, positive=True)
        _number("halt_threshold", self.halt_threshold, maximum=1)


@dataclass(frozen=True)
class TrainingConfig:
    stage: str = "stage0_1"
    attribution_control: str = "full"
    route_weight: float = 1.0
    halt_weight: float = 0.5
    reg_weight: float = 0.25
    halt_pos_weight: float = 1.0
    loo_temperature: float = 1.0
    gate_temperature: float = 1.0
    candidate_pool_size: int = 4
    num_hard_negatives: int = 4
    recompute_batch_size: int = 4
    total_steps: int = 1000
    warmup_steps: int | None = None
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    def __post_init__(self):
        stages = ("stage0_1", "stage0_2", "stage_a", "stage_b", "stage_b_explicit", "stage_c")
        if self.stage not in stages:
            raise ValueError(f"stage must be one of {stages}")
        controls = (
            "full",
            "c1_frozen_comp",
            "c2_no_route_grad",
            "c3_single_step_q",
            "c4_route_only",
            "c4_soft_gate_only",
        )
        if self.attribution_control not in controls:
            raise ValueError(f"attribution_control must be one of {controls}")
        if self.attribution_control != "full" and self.stage != "stage_c":
            raise ValueError("attribution controls require stage_c")
        _integer("num_hard_negatives", self.num_hard_negatives, 0)
        for name in ("total_steps", "candidate_pool_size", "recompute_batch_size"):
            _integer(name, getattr(self, name))
        if self.warmup_steps is not None:
            _integer("warmup_steps", self.warmup_steps, 0, self.total_steps - 1)
        for name in ("weight_decay", "route_weight", "halt_weight", "reg_weight"):
            _number(name, getattr(self, name))
        for name in ("halt_pos_weight", "loo_temperature", "gate_temperature", "max_grad_norm"):
            _number(name, getattr(self, name), positive=True)


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self):
        for name, cls in self.__annotations__.items():
            if not isinstance(getattr(self, name), cls):
                raise ValueError(f"{name} must be a {cls.__name__}")


def load_config(path) -> ExperimentConfig:
    sections = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    types = ExperimentConfig.__annotations__
    if not isinstance(sections, dict) or sections.keys() != types.keys():
        raise ValueError("config must contain exactly model, chunking, loop and training")
    return ExperimentConfig(**{name: cls(**sections[name]) for name, cls in types.items()})


def save_config(config: ExperimentConfig, path):
    Path(path).expanduser().write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
