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
    encoding_mask_type: str = "chunk_independent"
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
            "encoding_mask_type": ("chunk_independent", "contextualized"),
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
class DataConfig:
    lm_path: str | None = None
    qa_path: str | None = None
    anchor_path: str | None = None
    dev_lm_path: str | None = None
    dev_qa_path: str | None = None
    dev_anchor_path: str | None = None
    ntp_token_share: float = 0.82
    qa_ratio: float = 0.60
    zero_expand_ratio: float = 0.25
    anchor_ratio: float = 0.15
    easy_ratio_b2: float = 0.30
    length_curriculum: tuple[int, ...] = ()
    max_train_samples: int | None = None
    max_dev_samples: int | None = None

    def __post_init__(self):
        for name in ("lm_path", "qa_path", "anchor_path", "dev_lm_path", "dev_qa_path",
                     "dev_anchor_path"):
            path = getattr(self, name)
            if path is not None and (not isinstance(path, str) or not path.strip()):
                raise ValueError(f"{name} must be a nonempty path or null")
        _number("ntp_token_share", self.ntp_token_share, 0.8, 1)
        for name in ("qa_ratio", "zero_expand_ratio", "anchor_ratio", "easy_ratio_b2"):
            _number(name, getattr(self, name), maximum=1)
        if not math.isclose(self.qa_ratio + self.zero_expand_ratio + self.anchor_ratio, 1.0):
            raise ValueError("qa_ratio, zero_expand_ratio and anchor_ratio must sum to one")
        for n in self.length_curriculum:
            _integer("length curriculum token budget", n)
        curriculum = tuple(self.length_curriculum)
        if curriculum != tuple(sorted(set(curriculum))):
            raise ValueError("length_curriculum must have strictly increasing token budgets")
        object.__setattr__(self, "length_curriculum", curriculum)
        for name in ("max_train_samples", "max_dev_samples"):
            if getattr(self, name) is not None:
                _integer(name, getattr(self, name))


@dataclass(frozen=True)
class TrainingConfig:
    stage: str = "stage0"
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
    stage0_proj_warmup_steps: int | None = None
    stage0_proj_warmup_ratio: float = 0.15
    stage0_phase1_max_tokens: int = 4096
    stage0_phase2_max_tokens: int = 8192
    output_root: str = "artifacts/v3-3-1"
    run_id: str | None = None
    init_checkpoint: str | None = None
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    gate_temp_end: float = 0.4
    min_lr_ratio: float = 0.1
    dev_every: int = 100
    save_every: int = 200
    save_total_limit: int = 3
    tracking: str = "swanlab"
    swanlab_project: str = "latent-working-memory-v3.3"
    group: str | None = None
    tags: tuple[str, ...] = ()

    @property
    def stage0_warmup_steps(self):
        if self.stage0_proj_warmup_steps is not None:
            return self.stage0_proj_warmup_steps
        return round(self.total_steps * self.stage0_proj_warmup_ratio)

    def __post_init__(self):
        stages = ("stage0", "stage_a", "stage_b", "stage_b_explicit", "stage_c")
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
        for name in (
            "total_steps", "candidate_pool_size", "recompute_batch_size", "micro_batch_size",
            "gradient_accumulation_steps", "stage0_phase1_max_tokens", "stage0_phase2_max_tokens",
            "dev_every", "save_every", "save_total_limit",
        ):
            _integer(name, getattr(self, name))
        _number("stage0_proj_warmup_ratio", self.stage0_proj_warmup_ratio, maximum=1)
        if self.stage == "stage0":
            _integer("stage0_warmup_steps", self.stage0_warmup_steps, 0, self.total_steps - 1)
        if self.stage0_phase2_max_tokens < self.stage0_phase1_max_tokens:
            raise ValueError("stage0_phase2_max_tokens must cover the phase 1 token budget")
        _number("gate_temp_end", self.gate_temp_end, positive=True)
        _number("min_lr_ratio", self.min_lr_ratio, maximum=1)
        if self.tracking not in ("swanlab", "disabled"):
            raise ValueError("tracking must be swanlab or disabled")
        if self.run_id is not None and (
            not self.run_id or Path(self.run_id).name != self.run_id or self.run_id in (".", "..")
        ):
            raise ValueError("run_id must be a directory name")
        if not isinstance(self.tags, (tuple, list)) or not all(
            isinstance(tag, str) and tag.strip() for tag in self.tags
        ):
            raise ValueError("tags must be a sequence of nonempty strings")
        object.__setattr__(self, "tags", tuple(self.tags))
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
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self):
        _integer("seed", self.seed, 0, 2**32 - 1)
        for name, cls in self.__annotations__.items():
            if not isinstance(getattr(self, name), cls):
                raise ValueError(f"{name} must be a {cls.__name__}")


def config_from_dict(sections) -> ExperimentConfig:
    types = ExperimentConfig.__annotations__
    if not isinstance(sections, dict) or sections.keys() != types.keys():
        raise ValueError(f"config must contain exactly {', '.join(types)}")
    return ExperimentConfig(**{
        name: sections[name] if name == "seed" else cls(**sections[name])
        for name, cls in types.items()
    })


def load_config(path) -> ExperimentConfig:
    return config_from_dict(json.loads(Path(path).expanduser().read_text(encoding="utf-8")))


def save_config(config: ExperimentConfig, path):
    Path(path).expanduser().write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
