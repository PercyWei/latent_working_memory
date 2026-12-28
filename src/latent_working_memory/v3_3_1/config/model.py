"""编码、记忆扩展与模型计算配置。"""

from dataclasses import dataclass, field

from ._validation import (
    FINE_PREFILL_MODES,
    STAGES,
    _choice,
    _integer,
    _number,
    _string_tuple,
    _validate_groups,
)


@dataclass(frozen=True)
class EncodingConfig:
    max_chunk_tokens: int = 512
    min_chunk_tokens: int | None = None
    num_coarse_tokens: int = 16
    mask_type: str = "chunk_independent"
    pooling_type: str = "mean_pool"

    def __post_init__(self):
        _integer("max_chunk_tokens", self.max_chunk_tokens, 1, 512)
        min_tokens = self.min_chunk_tokens
        if min_tokens is None:
            min_tokens = max(1, (self.max_chunk_tokens * 7) // 8)
        _integer("min_chunk_tokens", min_tokens, 1, self.max_chunk_tokens)
        object.__setattr__(self, "min_chunk_tokens", min_tokens)
        _integer("num_coarse_tokens", self.num_coarse_tokens, 1, 512)
        _choice("mask_type", self.mask_type, ("chunk_independent", "chunk_contextualized"))
        _choice("pooling_type", self.pooling_type, ("mean_pool", "gist"))


@dataclass(frozen=True)
class WrappingConfig:
    wrap_coarse: bool = False
    wrap_fine: bool | None = True
    wrap_memory: bool = True
    num_sink_tokens: int | None = 1

    def __post_init__(self):
        for name in ("wrap_coarse", "wrap_memory"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.wrap_fine is not None and type(self.wrap_fine) is not bool:
            raise ValueError("wrap_fine must be None or a boolean")
        if self.num_sink_tokens is not None:
            _integer("num_sink_tokens", self.num_sink_tokens, 0, 64)
        if self.wrap_coarse and self.wrap_fine and self.num_sink_tokens:
            object.__setattr__(self, "num_sink_tokens", 0)

    @classmethod
    def for_stage(cls, stage: str, **overrides) -> "WrappingConfig":
        defaults = {"wrap_fine": None, "num_sink_tokens": None} if stage == "stage0" else {}
        return cls(**(defaults | overrides))


@dataclass(frozen=True)
class ExpansionConfig:
    num_latent_tokens: int = 2
    router_type: str = "inner_attention"
    router_layers: tuple[int, ...] | None = None
    latent_readout: str = "last_token"
    latent_update: str = "overwrite"
    max_rounds: int = 5
    halt_threshold: float = 0.5
    cum_prob_threshold: float = 0.8
    max_expand_per_round: int = 3
    max_expand_ratio_per_round: float | None = 0.2
    max_total_expanded: int | None = None
    min_ecr: float = 0.0
    router_aggregation: str = "linear_mass"
    router_rel_threshold: float | None = None

    def __post_init__(self):
        _integer("num_latent_tokens", self.num_latent_tokens, 1, 16)
        _choice("router_type", self.router_type, ("inner_attention", "similarity"))
        _choice("router_aggregation", self.router_aggregation, ("linear_mass", "logsumexp"))
        if self.router_type == "similarity" and self.router_aggregation == "logsumexp":
            raise ValueError("similarity router does not support router_aggregation=logsumexp")
        if self.router_rel_threshold is not None:
            _number("router_rel_threshold", self.router_rel_threshold, maximum=1, positive=True)
        _choice("latent_readout", self.latent_readout, ("last_token", "all_mean", "all_weighted"))
        _choice("latent_update", self.latent_update, ("overwrite", "append"))
        if self.router_type == "similarity" and self.router_layers is not None:
            raise ValueError("similarity router requires router_layers=None")
        if self.router_layers is not None:
            if not isinstance(self.router_layers, (tuple, list)) or not self.router_layers:
                raise ValueError(
                    "router_layers must be None or a nonempty sequence of layer indices"
                )
            for index in self.router_layers:
                _integer("router layer index", index, 0)
            if len(set(self.router_layers)) != len(self.router_layers):
                raise ValueError("router_layers must have distinct indices")
            object.__setattr__(self, "router_layers", tuple(self.router_layers))
        _integer("max_rounds", self.max_rounds)
        _number("halt_threshold", self.halt_threshold, maximum=1)
        _number("cum_prob_threshold", self.cum_prob_threshold, maximum=1, positive=True)
        _integer("max_expand_per_round", self.max_expand_per_round)
        if self.max_expand_ratio_per_round is not None:
            _number("max_expand_ratio_per_round", self.max_expand_ratio_per_round, maximum=1, positive=True)
        if self.max_total_expanded is not None:
            _integer("max_total_expanded", self.max_total_expanded, 0)
        _number("min_ecr", self.min_ecr)

    def structural_key(self):
        return (
            self.num_latent_tokens, self.router_type, self.router_layers, self.router_aggregation,
            self.latent_readout, self.latent_update,
        )

    @classmethod
    def for_stage(cls, stage: str) -> "ExpansionConfig | None":
        _choice("stage", stage, STAGES)
        if stage in ("stage0", "stage_a"):
            return None
        return cls()


@dataclass(frozen=True)
class AdapterLoraConfig:
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.0

    def __post_init__(self):
        _integer("rank", self.rank)
        _integer("alpha", self.alpha)
        _number("dropout", self.dropout, maximum=1, exclusive_max=True)


@dataclass(frozen=True)
class ModelLoraConfig:
    encoder: AdapterLoraConfig = field(default_factory=AdapterLoraConfig)
    decoder: AdapterLoraConfig | None = field(default_factory=lambda: AdapterLoraConfig(dropout=0.05))
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    )

    def __post_init__(self):
        _validate_groups(self, _LORA_GROUPS, optional=("decoder",))
        modules = _string_tuple("target_modules", self.target_modules)
        if not modules or len(set(modules)) != len(modules):
            raise ValueError("target_modules must contain distinct module names")
        object.__setattr__(self, "target_modules", modules)

    @classmethod
    def for_stage(cls, stage: str) -> "ModelLoraConfig":
        return cls(decoder=None) if stage == "stage0" else cls()


_REQUIRED_LATENT_FIELDS = (
    "num_latent_tokens", "router_type", "router_aggregation", "latent_readout", "latent_update",
    "halt_threshold", "cum_prob_threshold", "max_expand_per_round",
)


@dataclass(frozen=True)
class ModelConfig:
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    wrapping: WrappingConfig = field(default_factory=WrappingConfig)
    expansion: ExpansionConfig | None = field(default_factory=ExpansionConfig)
    lora: ModelLoraConfig = field(default_factory=ModelLoraConfig)
    fine_prefill_loop: str | None = "independent"
    fine_prefill_answer: str | None = "independent"

    def __post_init__(self):
        _validate_groups(self, _MODEL_GROUPS, optional=("expansion",))
        for name in ("fine_prefill_loop", "fine_prefill_answer"):
            mode = getattr(self, name)
            if mode is not None:
                _choice(name, mode, FINE_PREFILL_MODES)

    @classmethod
    def for_stage(cls, stage: str, **overrides) -> "ModelConfig":
        defaults = {
            "wrapping": WrappingConfig.for_stage(stage),
            "expansion": ExpansionConfig.for_stage(stage),
            "lora": ModelLoraConfig.for_stage(stage),
            "fine_prefill_loop": None if stage in ("stage0", "stage_a") else "independent",
            "fine_prefill_answer": None if stage == "stage0" else "independent",
        }
        return cls(**(defaults | overrides))

    def _validate_stage(self, stage: str):
        stage0 = stage == "stage0"
        for name, value, must_be_null in (
            ("model.wrapping.wrap_fine", self.wrapping.wrap_fine, stage0),
            ("model.wrapping.num_sink_tokens", self.wrapping.num_sink_tokens, stage0),
            ("model.expansion", self.expansion, stage in ("stage0", "stage_a")),
            ("model.lora.decoder", self.lora.decoder, stage0),
            ("model.fine_prefill_loop", self.fine_prefill_loop, stage in ("stage0", "stage_a")),
            ("model.fine_prefill_answer", self.fine_prefill_answer, stage0),
        ):
            if must_be_null and value is not None:
                raise ValueError(f"{stage} requires {name}=None")
            if not must_be_null and value is None:
                raise ValueError(f"{stage} requires {name}")

    @property
    def coarse_unit_tokens(self) -> int:
        return self.encoding.num_coarse_tokens + 2 * int(self.wrapping.wrap_coarse)


_LORA_GROUPS = {"encoder": AdapterLoraConfig, "decoder": AdapterLoraConfig}
_MODEL_GROUPS = {
    "encoding": EncodingConfig,
    "wrapping": WrappingConfig,
    "expansion": ExpansionConfig,
    "lora": ModelLoraConfig,
}


@dataclass(frozen=True)
class ComputeConfig:
    dtype: str = "bfloat16"
    attention_implementation: str = "flash_attention_2"
    gradient_checkpointing: bool | str = True
    encode_batch_size: int = 4
    max_cached_expanded: int = 12
    activation_budget: int | None = None
    use_liger_rmsnorm: bool = False
    use_liger_swiglu: bool = False

    def __post_init__(self):
        _choice("dtype", self.dtype, ("bfloat16", "float32"))
        _choice(
            "attention_implementation",
            self.attention_implementation,
            ("flash_attention_2", "sdpa", "eager"),
        )
        if self.attention_implementation == "flash_attention_2" and self.dtype != "bfloat16":
            raise ValueError("flash_attention_2 requires compute.dtype=bfloat16")
        if type(self.gradient_checkpointing) is not bool and self.gradient_checkpointing not in (
            "encoder",
            "decoder",
        ):
            raise ValueError("gradient_checkpointing must be a boolean, 'encoder', or 'decoder'")
        _integer("encode_batch_size", self.encode_batch_size)
        _integer("max_cached_expanded", self.max_cached_expanded, 0)
        if self.activation_budget is not None:
            _integer("activation_budget", self.activation_budget, 0)
        for name in ("use_liger_rmsnorm", "use_liger_swiglu"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"compute.{name} must be a boolean")

    @property
    def checkpoint_encoder(self) -> bool:
        return self.gradient_checkpointing is True or self.gradient_checkpointing == "encoder"

    @property
    def checkpoint_decoder(self) -> bool:
        return self.gradient_checkpointing is True or self.gradient_checkpointing == "decoder"
