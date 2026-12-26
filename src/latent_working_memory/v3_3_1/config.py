"""路线二的模型、计算与分阶段训练配置。"""

import json
import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from ..v3_1_1.io import write_json

DEFAULT_MODEL_PATH = "~/models/Qwen3-4B-Instruct-2507"
STAGES = ("stage0", "stage_a", "stage_b", "stage_b_explicit", "stage_c")
FINE_PREFILL_MODES = ("independent", "s_independent", "s_chain")
QA_LENGTHS = ("original", "4k", "8k", "8k-16k", "16k-32k")
MULTIHOP_SOURCES = ("musique", "hotpotqa", "2wiki")
SINGLEHOP_SOURCES = ("squad", "nq")
QA_SOURCES = MULTIHOP_SOURCES + SINGLEHOP_SOURCES
_MIXED_QA_FIELDS = ("qa_singlehop_path", "dev_qa_singlehop_path", "qa_source_ratios")


def _integer(name, value, minimum=1, maximum=math.inf):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def _number(name, value, minimum=0, maximum=math.inf, positive=False, exclusive_max=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not minimum <= value <= maximum
        or (positive and value == 0)
        or (exclusive_max and value == maximum)
    ):
        raise ValueError(f"invalid {name}: {value!r}")


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}")


def _text(name, value, optional=False):
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _string_tuple(name, values):
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of strings")
    for value in values:
        _text(name, value)
    return tuple(values)


def _validate_groups(config, types, optional=()):
    for name, cls in types.items():
        value = getattr(config, name)
        if value is None and name in optional:
            continue
        if type(value) is not cls:
            raise ValueError(f"{name} must be a {cls.__name__}")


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

    @property
    def enable_sink(self) -> bool:
        return bool(self.num_sink_tokens)

    @classmethod
    def for_stage(cls, stage: str, **overrides) -> "WrappingConfig":
        defaults = {"wrap_fine": None, "num_sink_tokens": None} if stage == "stage0" else {}
        return cls(**(defaults | overrides))


@dataclass(frozen=True)
class ExpansionConfig:
    num_latent_tokens: int | None = 2
    router_type: str | None = "inner_attention"
    router_layers: tuple[int, ...] | None = None
    latent_readout: str | None = "last_token"
    latent_update: str | None = "overwrite"
    max_rounds: int = 5
    halt_threshold: float | None = 0.5
    cum_prob_threshold: float | None = 0.8
    max_expand_per_round: int | None = 3
    max_expand_ratio_per_round: float | None = 0.2
    max_total_expanded: int | None = None
    min_ecr: float = 0.0
    router_aggregation: str | None = "linear_mass"
    router_rel_threshold: float | None = None

    def __post_init__(self):
        if self.num_latent_tokens is not None:
            _integer("num_latent_tokens", self.num_latent_tokens, 1, 16)
        if self.router_type is not None:
            _choice("router_type", self.router_type, ("inner_attention", "similarity"))
        if self.router_aggregation is not None:
            if self.router_type is None:
                raise ValueError("router_type=None requires router_aggregation=None")
            _choice("router_aggregation", self.router_aggregation, ("linear_mass", "logsumexp"))
            if self.router_type == "similarity" and self.router_aggregation == "logsumexp":
                raise ValueError("similarity router does not support router_aggregation=logsumexp")
        if self.router_rel_threshold is not None:
            if self.router_type is None:
                raise ValueError("router_type=None requires router_rel_threshold=None")
            _number("router_rel_threshold", self.router_rel_threshold, maximum=1, positive=True)
        if self.latent_readout is not None:
            _choice("latent_readout", self.latent_readout, ("last_token", "all_mean", "all_weighted"))
        if self.latent_update is not None:
            _choice("latent_update", self.latent_update, ("overwrite", "append"))
        if self.router_type == "similarity" and self.router_layers is not None:
            raise ValueError("similarity router requires router_layers=None")
        if self.router_layers is not None:
            if self.router_type is None:
                raise ValueError("router_type=None requires router_layers=None")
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
        if self.halt_threshold is not None:
            _number("halt_threshold", self.halt_threshold, maximum=1)
        if self.cum_prob_threshold is not None:
            _number("cum_prob_threshold", self.cum_prob_threshold, maximum=1, positive=True)
        if self.max_expand_per_round is not None:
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
        if stage == "stage_b_explicit":
            return cls(
                num_latent_tokens=None,
                router_type=None,
                router_layers=None,
                router_aggregation=None,
                router_rel_threshold=None,
                latent_readout=None,
                latent_update=None,
                halt_threshold=None,
                cum_prob_threshold=None,
                max_expand_per_round=None,
                max_expand_ratio_per_round=None,
            )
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
        if self.expansion is None:
            return
        if stage == "stage_b_explicit":
            if self.fine_prefill_loop != self.fine_prefill_answer:
                raise ValueError("stage_b_explicit requires fine_prefill_loop == fine_prefill_answer")
            for name in (
                *_REQUIRED_LATENT_FIELDS, "router_layers", "router_rel_threshold", "max_expand_ratio_per_round",
            ):
                if getattr(self.expansion, name) is not None:
                    raise ValueError(f"{stage} requires model.expansion.{name}=None")
        else:
            for name in _REQUIRED_LATENT_FIELDS:
                if getattr(self.expansion, name) is None:
                    raise ValueError(f"{stage} requires model.expansion.{name}")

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
        for name in ("use_liger_rmsnorm", "use_liger_swiglu"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"compute.{name} must be a boolean")

    @property
    def checkpoint_encoder(self) -> bool:
        return self.gradient_checkpointing is True or self.gradient_checkpointing == "encoder"

    @property
    def checkpoint_decoder(self) -> bool:
        return self.gradient_checkpointing is True or self.gradient_checkpointing == "decoder"


@dataclass(frozen=True)
class RunConfig:
    output_root: str = "artifacts/v3-3-1"
    run_id: str | None = None
    init_checkpoint: str | None = None

    def __post_init__(self):
        _text("output_root", self.output_root)
        _text("init_checkpoint", self.init_checkpoint, optional=True)
        if self.run_id is not None and (
            not isinstance(self.run_id, str)
            or not self.run_id.strip()
            or self.run_id in (".", "..")
            or "\0" in self.run_id
            or Path(self.run_id).name != self.run_id
        ):
            raise ValueError("run_id must be a directory name")


_QA_DATA_DEFAULTS = {
    "qa_path": None,
    "instruct_path": None,
    "dev_qa_path": None,
    "dev_instruct_path": None,
    "dispersion_ratio": 0.9,
}
_DATA_DEFAULTS = {
    "stage0": {},
    "stage_a": {**_QA_DATA_DEFAULTS, "length_curriculum": (4096, 16384, 32768)},
    **{
        stage: {
            **_QA_DATA_DEFAULTS, "qa_gain_path": None, "dev_qa_gain_path": None,
            "max_context_tokens": 32768,
            **({"qa_length_ratios": None, "qa_no_expand_ratio": None, **dict.fromkeys(_MIXED_QA_FIELDS)}
               if stage in {"stage_b", "stage_c"} else {}),
        }
        for stage in ("stage_b", "stage_b_explicit", "stage_c")
    },
}
_SCOPED_DATA_FIELDS = set().union(*_DATA_DEFAULTS.values())


def _validate_scoped_fields(config, stage, stage_defaults, scoped_fields):
    for name in sorted(scoped_fields):
        value = getattr(config, name)
        if name not in stage_defaults and value is not None:
            raise ValueError(f"{name} is forbidden in {stage}")
        if stage_defaults.get(name) is not None and value is None:
            raise ValueError(f"{name} is required in {stage}")


@dataclass(frozen=True)
class TrainingDataConfig:
    lm_path: str | None = None
    qa_path: str | None = None
    instruct_path: str | None = None
    dev_lm_path: str | None = None
    dev_qa_path: str | None = None
    dev_instruct_path: str | None = None
    dispersion_ratio: float | None = None
    length_curriculum: tuple[int, ...] | None = None
    max_context_tokens: int | None = None
    max_train_samples: int | None = None
    max_dev_samples: int | None = None
    qa_gain_path: str | None = None
    dev_qa_gain_path: str | None = None
    qa_length_ratios: dict[str, float] | None = None
    qa_no_expand_ratio: float | None = None
    qa_singlehop_path: str | None = None
    dev_qa_singlehop_path: str | None = None
    qa_source_ratios: dict[str, float] | None = None

    def __post_init__(self):
        for name in (
            "lm_path", "qa_path", "instruct_path", "dev_lm_path", "dev_qa_path", "dev_instruct_path",
            "qa_gain_path", "dev_qa_gain_path", "qa_singlehop_path", "dev_qa_singlehop_path",
        ):
            _text(name, getattr(self, name), optional=True)
        if self.dispersion_ratio is not None:
            _number("dispersion_ratio", self.dispersion_ratio, maximum=1)
        if self.qa_source_ratios is not None:
            ratios = self.qa_source_ratios
            if not isinstance(ratios, dict) or ratios.keys() != set(QA_SOURCES):
                raise ValueError(f"qa_source_ratios requires {QA_SOURCES}")
            for name, ratio in ratios.items():
                _number(f"qa_source_ratios.{name}", ratio, maximum=1, positive=True)
            if not math.isclose(sum(ratios.values()), 1):
                raise ValueError("qa_source_ratios must sum to one")
        if self.qa_length_ratios is not None:
            ratios = self.qa_length_ratios
            if not isinstance(ratios, dict) or ratios.keys() != set(QA_LENGTHS):
                raise ValueError(f"qa_length_ratios requires {QA_LENGTHS}")
            for name, ratio in ratios.items():
                _number(f"qa_length_ratios.{name}", ratio, maximum=1, positive=True)
            if not math.isclose(sum(ratios.values()), 1):
                raise ValueError("qa_length_ratios must sum to one")
            if self.max_context_tokens != 32768:
                raise ValueError("multi-length QA requires max_context_tokens=32768")
            if self.qa_no_expand_ratio is not None:
                _number("qa_no_expand_ratio", self.qa_no_expand_ratio, maximum=1, positive=True, exclusive_max=True)
        elif self.qa_no_expand_ratio is not None:
            raise ValueError("qa_no_expand_ratio requires qa_length_ratios")
        if self.length_curriculum is not None:
            if not isinstance(self.length_curriculum, (tuple, list)) or not self.length_curriculum:
                raise ValueError("length_curriculum must contain token budgets")
            for budget in self.length_curriculum:
                _integer("length_curriculum token budget", budget)
            curriculum = tuple(self.length_curriculum)
            if curriculum != tuple(sorted(set(curriculum))):
                raise ValueError("length_curriculum must have strictly increasing token budgets")
            object.__setattr__(self, "length_curriculum", curriculum)
        for name in ("max_context_tokens", "max_train_samples", "max_dev_samples"):
            value = getattr(self, name)
            if value is not None:
                _integer(name, value)

    @classmethod
    def for_stage(cls, stage, **overrides):
        _choice("stage", stage, STAGES)
        defaults = _DATA_DEFAULTS[stage]
        config = cls(**(defaults | overrides))
        _validate_scoped_fields(config, stage, defaults, _SCOPED_DATA_FIELDS)
        return config


def _validate_mix(objective):
    for name in ("qa_ratio", "zero_expand_ratio", "instruct_ratio"):
        _number(name, getattr(objective, name), maximum=1)
    total = objective.qa_ratio + objective.zero_expand_ratio + objective.instruct_ratio
    if not math.isclose(total, 1):
        raise ValueError("qa_ratio, zero_expand_ratio and instruct_ratio must sum to one")


def _validate_no_expand_thresholds(objective):
    _number("no_expand_min_prob", objective.no_expand_min_prob, maximum=1, positive=True)
    _number("no_expand_max_gain", objective.no_expand_max_gain)


def _validate_sampling(objective):
    _validate_no_expand_thresholds(objective)
    _number("b1_ratio", objective.b1_ratio, maximum=1, exclusive_max=True)
    _number("max_self_prob", objective.max_self_prob, maximum=1)
    _number("no_expand_ratio_b2", objective.no_expand_ratio_b2, maximum=1)
    _number("no_expand_max_upsample", objective.no_expand_max_upsample, positive=True)


def _validate_routing_loss(objective):
    _choice("router_loss", objective.router_loss, ("kl", "or_nll"))
    _choice("router_teacher_order", objective.router_teacher_order, ("evidence", "oracle_greedy"))
    for name in ("route_weight", "halt_weight"):
        _number(name, getattr(objective, name))
    for name in ("halt_pos_weight", "loo_temperature"):
        _number(name, getattr(objective, name), positive=True)


@dataclass(frozen=True)
class Stage0ObjectiveConfig:
    ntp_token_share: float = 0.82
    proj_warmup_steps: int | None = None
    proj_warmup_ratio: float = 0.15
    phase1_max_tokens: int = 4096
    phase2_max_tokens: int = 8192

    def __post_init__(self):
        _number("ntp_token_share", self.ntp_token_share, 0.8, 1)
        if self.proj_warmup_steps is not None:
            _integer("proj_warmup_steps", self.proj_warmup_steps, 0)
        _number("proj_warmup_ratio", self.proj_warmup_ratio, maximum=1)
        _integer("phase1_max_tokens", self.phase1_max_tokens)
        _integer("phase2_max_tokens", self.phase2_max_tokens, self.phase1_max_tokens)

    def warmup_steps(self, total_steps) -> int:
        if self.proj_warmup_steps is not None:
            return self.proj_warmup_steps
        return round(total_steps * self.proj_warmup_ratio)


@dataclass(frozen=True)
class StageAObjectiveConfig:
    qa_ratio: float = 0.60
    zero_expand_ratio: float = 0.25
    instruct_ratio: float = 0.15
    dat_strategy: str = "baseline"

    def __post_init__(self):
        _validate_mix(self)
        _choice("dat_strategy", self.dat_strategy, ("baseline", "random", "mixed"))


@dataclass(frozen=True)
class StageBObjectiveConfig:
    qa_ratio: float = 0.60
    zero_expand_ratio: float = 0.25
    instruct_ratio: float = 0.15
    b1_ratio: float = 0.40
    max_self_prob: float = 0.80
    no_expand_min_prob: float = 0.75
    no_expand_max_gain: float = 0.10
    no_expand_ratio_b2: float = 0.15
    no_expand_max_upsample: float = 2.0
    route_weight: float = 1.0
    halt_weight: float = 0.5
    halt_pos_weight: float = 1.0
    loo_temperature: float = 1.0
    router_loss: str = "kl"
    router_teacher_order: str = "evidence"

    def __post_init__(self):
        _validate_mix(self)
        _validate_sampling(self)
        _validate_routing_loss(self)


@dataclass(frozen=True)
class StageBExplicitObjectiveConfig:
    qa_ratio: float = 0.60
    zero_expand_ratio: float = 0.25
    instruct_ratio: float = 0.15
    b1_ratio: float = 0.40
    max_self_prob: float = 0.80
    no_expand_min_prob: float = 0.75
    no_expand_max_gain: float = 0.10
    no_expand_ratio_b2: float = 0.15
    no_expand_max_upsample: float = 2.0

    def __post_init__(self):
        _validate_mix(self)
        _validate_sampling(self)


@dataclass(frozen=True)
class StageCObjectiveConfig:
    attribution_control: str = "full"
    qa_ratio: float = 0.60
    zero_expand_ratio: float = 0.25
    instruct_ratio: float = 0.15
    no_expand_min_prob: float = 0.75
    no_expand_max_gain: float = 0.10
    self_expand_prob: float = 0.5
    route_weight: float = 1.0
    halt_weight: float = 0.5
    zero_expand_weight: float = 0.25
    instruct_weight: float = 0.25
    halt_pos_weight: float = 1.0
    loo_temperature: float = 1.0
    gate_temperature: float = 1.0
    gate_temp_end: float = 0.4
    candidate_pool_size: int = 4
    num_hard_negatives: int = 4
    router_loss: str = "kl"
    router_teacher_order: str = "evidence"

    def __post_init__(self):
        _choice(
            "attribution_control",
            self.attribution_control,
            (
                "full", "c1_frozen_comp", "c2_no_route_grad", "c3_single_step_q",
                "c4_route_only", "c4_soft_gate_only", "no_route_kl", "dense", "dense_hard",
            ),
        )
        _validate_mix(self)
        _validate_no_expand_thresholds(self)
        _validate_routing_loss(self)
        _number("self_expand_prob", self.self_expand_prob, maximum=1)
        _number("zero_expand_weight", self.zero_expand_weight)
        _number("instruct_weight", self.instruct_weight)
        _number("gate_temperature", self.gate_temperature, positive=True)
        _number("gate_temp_end", self.gate_temp_end, positive=True)
        _integer("candidate_pool_size", self.candidate_pool_size)
        _integer("num_hard_negatives", self.num_hard_negatives, 0)

    @property
    def use_soft_gate(self) -> bool:
        return self.attribution_control not in {"c3_single_step_q", "c4_route_only", "dense_hard"}

    @property
    def use_grad_cache(self) -> bool:
        return self.attribution_control not in {"dense", "dense_hard"}


@dataclass(frozen=True)
class OnlineGainObjective:
    """各轮按后续回答净收益监督 M9，R0 与最终状态共同监督阅读。"""

    halt_supervision: str = "online_gain"
    qa_ratio: float = 0.75
    zero_expand_ratio: float = 0.10
    instruct_ratio: float = 0.15
    route_weight: float = 1.0
    halt_weight: float = 0.5
    halt_expand_cost: float = 0.05
    r0_answer_weight: float = 0.10
    loo_temperature: float = 1.0
    router_loss: str = "kl"
    router_teacher_order: str = "evidence"

    def __post_init__(self):
        _choice("halt_supervision", self.halt_supervision, ("online_gain", "continuous_gain"))
        _choice("router_loss", self.router_loss, ("kl", "or_nll"))
        _choice("router_teacher_order", self.router_teacher_order, ("evidence", "oracle_greedy"))
        _validate_mix(self)
        for name in ("route_weight", "halt_weight", "r0_answer_weight", "halt_expand_cost"):
            _number(name, getattr(self, name))
        _number("loo_temperature", self.loo_temperature, positive=True)


@dataclass(frozen=True)
class OnlineStageBObjectiveConfig(OnlineGainObjective):
    b1_ratio: float = 0.40
    max_self_prob: float = 0.80

    def __post_init__(self):
        super().__post_init__()
        _number("b1_ratio", self.b1_ratio, maximum=1, exclusive_max=True)
        _number("max_self_prob", self.max_self_prob, maximum=1)


@dataclass(frozen=True)
class OnlineStageCObjectiveConfig(OnlineGainObjective):
    attribution_control: str = "dense_hard"
    self_expand_prob: float = 0.5
    r0_answer_weight: float = 0.025
    zero_expand_weight: float = 0.25
    instruct_weight: float = 0.25
    use_soft_gate = False
    use_grad_cache = False

    def __post_init__(self):
        super().__post_init__()
        controls = ("dense_hard",)
        if self.halt_supervision == "continuous_gain":
            controls += ("c1_frozen_comp",)
        _choice("attribution_control", self.attribution_control, controls)
        _number("self_expand_prob", self.self_expand_prob, maximum=1)
        _number("zero_expand_weight", self.zero_expand_weight)
        _number("instruct_weight", self.instruct_weight)


_ONLINE_OBJECTIVES = {"stage_b": OnlineStageBObjectiveConfig, "stage_c": OnlineStageCObjectiveConfig}
_OFFLINE_GAIN_FIELDS = ("qa_gain_path", "dev_qa_gain_path", "qa_no_expand_ratio")
_OBJECTIVES = {
    "stage0": Stage0ObjectiveConfig,
    "stage_a": StageAObjectiveConfig,
    "stage_b": StageBObjectiveConfig,
    "stage_b_explicit": StageBExplicitObjectiveConfig,
    "stage_c": StageCObjectiveConfig,
}
_OBJECTIVE_STAGES = {
    cls: stage for objectives in (_OBJECTIVES, _ONLINE_OBJECTIVES) for stage, cls in objectives.items()
}


@dataclass(frozen=True)
class TrainingLoopConfig:
    total_steps: int = 1000
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    dev_every: int = 100
    save_every: int = 200
    save_total_limit: int = 3

    def __post_init__(self):
        for spec in fields(self):
            _integer(spec.name, getattr(self, spec.name))


_LR_DEFAULTS = {
    "stage0": {
        "warmup_module_lr": 5e-4,
        "encoder_lora_lr": 1e-4,
        "encoder_module_lr": 2e-4,
        "wrapping_lr": 2e-4,
    },
    "stage_a": {"wrapping_lr": 5e-5, "decoder_lora_lr": 5e-5},
    "stage_b": {"decoder_lora_lr": 1e-5, "latent_lr": 1e-4, "router_halt_lr": 2e-4},
    "stage_b_explicit": {"decoder_lora_lr": 1e-5},
    "stage_c": {
        "encoder_lora_lr": 1e-5,
        "encoder_module_lr": 2e-5,
        "wrapping_lr": 2e-5,
        "decoder_lora_lr": 5e-6,
        "latent_lr": 5e-5,
        "router_halt_lr": 5e-5,
    },
}
_SCOPED_LR_FIELDS = set().union(*_LR_DEFAULTS.values())


@dataclass(frozen=True)
class OptimizerConfig:
    warmup_module_lr: float | None = None
    encoder_lora_lr: float | None = None
    encoder_module_lr: float | None = None
    wrapping_lr: float | None = None
    decoder_lora_lr: float | None = None
    latent_lr: float | None = None
    router_halt_lr: float | None = None
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    adam_epsilon: float = 1e-8
    gradient_clip: float = 1.0

    def __post_init__(self):
        for name in sorted(_SCOPED_LR_FIELDS):
            value = getattr(self, name)
            if value is not None:
                _number(name, value, positive=True)
        _number("weight_decay", self.weight_decay)
        _number("beta1", self.beta1, maximum=1, exclusive_max=True)
        _number("beta2", self.beta2, maximum=1, exclusive_max=True)
        _number("adam_epsilon", self.adam_epsilon, positive=True)
        _number("gradient_clip", self.gradient_clip, positive=True)

    @classmethod
    def for_stage(cls, stage, **overrides):
        _choice("stage", stage, STAGES)
        defaults = _LR_DEFAULTS[stage]
        config = cls(**(defaults | overrides))
        _validate_scoped_fields(config, stage, defaults, _SCOPED_LR_FIELDS)
        return config


@dataclass(frozen=True)
class SchedulerConfig:
    warmup_ratio: float = 0.05
    warmup_steps: int | None = None
    min_lr_ratio: float = 0.1

    def __post_init__(self):
        _number("warmup_ratio", self.warmup_ratio, maximum=1, exclusive_max=True)
        if self.warmup_steps is not None:
            _integer("warmup_steps", self.warmup_steps, 0)
        _number("min_lr_ratio", self.min_lr_ratio, maximum=1)


@dataclass(frozen=True)
class DevConfig:
    max_new_tokens: int = 32

    def __post_init__(self):
        _integer("max_new_tokens", self.max_new_tokens)


_DEV_DEFAULTS = {"stage_b_explicit": {"max_new_tokens": 64}}
_SWANLAB_TAG = re.compile(r"([a-z0-9][a-z0-9_-]*):([a-z0-9][a-z0-9_.-]*)")


def parse_swanlab_tag(tag: str) -> tuple[str, str]:
    match = _SWANLAB_TAG.fullmatch(tag) if isinstance(tag, str) else None
    if match is None:
        raise ValueError(
            f"invalid SwanLab tag {tag!r}: expected <key>:<value> matching {_SWANLAB_TAG.pattern}"
        )
    return match[1], match[2]


def merge_swanlab_tags(*tag_groups: Iterable[str]) -> tuple[str, ...]:
    """按键首次出现的顺序排列，同键保留最后一个标签。"""
    merged = {}
    for group in tag_groups:
        for tag in group:
            key, _ = parse_swanlab_tag(tag)
            merged[key] = tag
    return tuple(merged.values())


@dataclass(frozen=True)
class SwanLabConfig:
    tracking: bool = True
    project: str | None = "latent-working-memory-v3.3"
    group: str | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.tracking) is not bool:
            raise ValueError("swanlab.tracking must be a boolean")
        _text("swanlab.project", self.project, optional=not self.tracking)
        _text("swanlab.group", self.group, optional=True)
        if not isinstance(self.tags, (tuple, list)):
            raise ValueError("swanlab.tags must be a sequence of strings")
        object.__setattr__(self, "tags", merge_swanlab_tags(self.tags))


_TRAINING_GROUPS = {
    "run": RunConfig,
    "data": TrainingDataConfig,
    "loop": TrainingLoopConfig,
    "optimizer": OptimizerConfig,
    "scheduler": SchedulerConfig,
    "swanlab": SwanLabConfig,
}


@dataclass(frozen=True)
class TrainingConfig:
    run: RunConfig = field(default_factory=RunConfig)
    data: TrainingDataConfig = field(default_factory=TrainingDataConfig)
    objective: (
        Stage0ObjectiveConfig | StageAObjectiveConfig | StageBObjectiveConfig
        | StageBExplicitObjectiveConfig | StageCObjectiveConfig
        | OnlineStageBObjectiveConfig | OnlineStageCObjectiveConfig
    ) = field(default_factory=Stage0ObjectiveConfig)
    loop: TrainingLoopConfig = field(default_factory=TrainingLoopConfig)
    optimizer: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(**_LR_DEFAULTS["stage0"]),
    )
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    dev: DevConfig | None = None
    swanlab: SwanLabConfig = field(default_factory=SwanLabConfig)

    @classmethod
    def for_stage(cls, stage, **overrides):
        _choice("stage", stage, STAGES)
        defaults = {
            "data": TrainingDataConfig(**_DATA_DEFAULTS[stage]),
            "objective": _OBJECTIVES[stage](),
            "optimizer": OptimizerConfig(**_LR_DEFAULTS[stage]),
            "dev": None if stage == "stage0" else DevConfig(**_DEV_DEFAULTS.get(stage, {})),
        }
        config = cls(**(defaults | overrides))
        config._validate_stage(stage)
        return config

    @property
    def online_gain(self):
        return isinstance(self.objective, OnlineGainObjective)

    @property
    def continuous_gain(self):
        return self.online_gain and self.objective.halt_supervision == "continuous_gain"

    def __post_init__(self):
        _validate_groups(self, _TRAINING_GROUPS)
        stage = _OBJECTIVE_STAGES.get(type(self.objective))
        if stage is None:
            raise ValueError("objective must be a stage objective config")
        _validate_scoped_fields(self.data, stage, _DATA_DEFAULTS[stage], _SCOPED_DATA_FIELDS)
        _validate_scoped_fields(self.optimizer, stage, _LR_DEFAULTS[stage], _SCOPED_LR_FIELDS)
        if self.continuous_gain:
            if not self.data.qa_path or not self.data.qa_singlehop_path or not self.data.qa_source_ratios:
                raise ValueError("continuous_gain requires both training QA pools and qa_source_ratios")
            if self.data.max_train_samples is not None and self.data.max_train_samples < len(QA_SOURCES):
                raise ValueError("continuous_gain needs at least one training example per QA source")
            if bool(self.data.dev_qa_singlehop_path) != bool(self.data.dev_qa_path):
                raise ValueError("continuous_gain validation requires both QA pools")
            _number("halt_expand_cost", self.objective.halt_expand_cost, positive=True)
        elif any(getattr(self.data, field) is not None for field in _MIXED_QA_FIELDS):
            raise ValueError("mixed QA fields require continuous_gain")
        if self.online_gain:
            if self.data.qa_length_ratios is None:
                raise ValueError("online_gain requires qa_length_ratios")
            if any(getattr(self.data, name) is not None for name in _OFFLINE_GAIN_FIELDS):
                raise ValueError("online_gain does not use offline QA gains or quotas")
        elif self.data.qa_length_ratios is not None and self.data.qa_no_expand_ratio is None:
            raise ValueError("offline multi-length QA requires qa_no_expand_ratio")
        if stage == "stage0":
            if self.run.init_checkpoint is not None:
                raise ValueError("init_checkpoint is forbidden in stage0")
            if self.dev is not None:
                raise ValueError("dev is forbidden in stage0")
            if self.objective.warmup_steps(self.loop.total_steps) >= self.loop.total_steps:
                raise ValueError("stage0 projection warmup must be shorter than total_steps")
        elif type(self.dev) is not DevConfig:
            raise ValueError(f"{stage} requires a dev config")
        if self.scheduler.warmup_steps is not None:
            _integer("warmup_steps", self.scheduler.warmup_steps, 0, self.loop.total_steps - 1)

    def _validate_stage(self, stage):
        if _OBJECTIVE_STAGES[type(self.objective)] != stage:
            raise ValueError(f"{stage} requires objective {_OBJECTIVES[stage].__name__}")


@dataclass(frozen=True)
class ExperimentConfig:
    stage: str = "stage0"
    seed: int = 42
    model_name_or_path: str = DEFAULT_MODEL_PATH
    model: ModelConfig | None = None
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    training: TrainingConfig | None = None

    def __post_init__(self):
        _choice("stage", self.stage, STAGES)
        _integer("seed", self.seed, 0, 2**32 - 1)
        source = self.model_name_or_path
        _text("model_name_or_path", source)
        if source.startswith(("/", "~", ".")) or Path(source).is_dir():
            object.__setattr__(self, "model_name_or_path", str(Path(source).expanduser()))
        if self.model is None:
            object.__setattr__(self, "model", ModelConfig.for_stage(self.stage))
        _validate_groups(self, {"model": ModelConfig, "compute": ComputeConfig})
        self.model._validate_stage(self.stage)
        if self.training is None:
            object.__setattr__(self, "training", TrainingConfig.for_stage(self.stage))
        else:
            _validate_groups(self, {"training": TrainingConfig})
            self.training._validate_stage(self.stage)
        if self.compute.use_liger_swiglu and self.stage == "stage_c":
            # Liger SwiGLU 反传会覆写保存的门控与上投影，不能重复取同一张图的梯度。
            if self.training.objective.use_grad_cache:
                raise ValueError("Stage C with Liger SwiGLU does not support GradCache")


def _config_fields(payload, cls, section, required=(), excluded=(), arrays=()):
    if not isinstance(payload, dict):
        raise ValueError(f"{section} must be an object")
    allowed = {spec.name for spec in fields(cls)}.difference(excluded)
    unexpected = payload.keys() - allowed
    if unexpected:
        raise ValueError(f"{section} has unexpected fields {sorted(unexpected, key=str)}")
    missing = set(required) - payload.keys()
    if missing:
        raise ValueError(f"{section} is missing fields {sorted(missing)}")
    for name in arrays:
        if name in payload and not isinstance(payload[name], list):
            raise ValueError(f"{section}.{name} must be an array")
    return payload.copy()


def _excluded_training_fields(stage, online_gain, continuous_gain):
    return {
        "run": ("init_checkpoint",) if stage == "stage0" else (),
        "data": (_SCOPED_DATA_FIELDS - _DATA_DEFAULTS[stage].keys()).union(
            _OFFLINE_GAIN_FIELDS if online_gain else (), () if continuous_gain else _MIXED_QA_FIELDS
        ),
        "optimizer": _SCOPED_LR_FIELDS - _LR_DEFAULTS[stage].keys(),
    }


def config_from_dict(payload) -> ExperimentConfig:
    """读取当前配置格式，并拒绝未定义或不适用于当前阶段的字段。"""
    top = _config_fields(
        payload, ExperimentConfig, "config",
        required=("stage", "model_name_or_path", "model", "compute", "training"),
    )
    stage = top["stage"]
    _choice("stage", stage, STAGES)

    model = _config_fields(top["model"], ModelConfig, "model", required=_MODEL_GROUPS)
    lora = _config_fields(
        model["lora"], ModelLoraConfig, "model.lora", required=_LORA_GROUPS,
        arrays=("target_modules",),
    )
    lora_defaults = ModelLoraConfig()
    for name, cls in _LORA_GROUPS.items():
        if name == "decoder" and lora[name] is None:
            continue
        lora[name] = replace(
            getattr(lora_defaults, name), **_config_fields(lora[name], cls, f"model.lora.{name}"),
        )
    model["lora"] = ModelLoraConfig(**lora)
    for name, cls in _MODEL_GROUPS.items():
        if name != "lora" and not (name == "expansion" and model[name] is None):
            section = _config_fields(model[name], cls, f"model.{name}")
            if name == "expansion":
                if stage == "stage_b_explicit":
                    section.setdefault("router_aggregation", None)
                    section.setdefault("router_rel_threshold", None)
                elif stage in ("stage_b", "stage_c") and "router_type" in section and section["router_type"] is None:
                    raise ValueError(f"{stage} requires model.expansion.router_type")
                layers = section.get("router_layers")
                if layers is not None and not isinstance(layers, list):
                    raise ValueError("model.expansion.router_layers must be null or an array")
            elif name == "encoding" and "min_chunk_tokens" in section:
                if section["min_chunk_tokens"] is None:
                    raise ValueError("model.encoding.min_chunk_tokens must be an integer")
            value = cls(**section)
            if name == "expansion" and not {"router_aggregation", "router_rel_threshold"} & model[name].keys():
                # 保留旧模板的原始字段集，不影响配置比较和新构造的 expansion。
                object.__setattr__(value, "_legacy_router_defaults", True)
            model[name] = value
    top["model"] = ModelConfig.for_stage(stage, **model)
    if not {"fine_prefill_loop", "fine_prefill_answer"} & model.keys():
        object.__setattr__(top["model"], "_legacy_fine_prefill_defaults", True)
    top["compute"] = ComputeConfig(**_config_fields(top["compute"], ComputeConfig, "compute"))

    groups = {**_TRAINING_GROUPS, "objective": _OBJECTIVES[stage]}
    if stage != "stage0":
        groups["dev"] = DevConfig
    training = _config_fields(
        top["training"], TrainingConfig, "training", required=groups,
        excluded=("dev",) if stage == "stage0" else (),
    )
    supervision = training["objective"].get("halt_supervision") if isinstance(training["objective"], dict) else None
    online_gain = stage in _ONLINE_OBJECTIVES and supervision in ("online_gain", "continuous_gain")
    if online_gain:
        groups["objective"] = _ONLINE_OBJECTIVES[stage]
    excluded = _excluded_training_fields(stage, online_gain, supervision == "continuous_gain")
    defaults = {
        "data": _DATA_DEFAULTS[stage],
        "optimizer": _LR_DEFAULTS[stage],
        "dev": _DEV_DEFAULTS.get(stage, {}),
    }
    if online_gain and supervision == "continuous_gain":
        defaults["objective"] = {"halt_expand_cost": 0.03}
    arrays = {"data": ("length_curriculum",), "swanlab": ("tags",)}
    for name, cls in groups.items():
        section = _config_fields(
            training[name], cls, f"training.{name}", excluded=excluded.get(name, ()),
            arrays=arrays.get(name, ()),
        )
        training[name] = cls(**(defaults.get(name, {}) | section))
    top["training"] = TrainingConfig(**training)
    return ExperimentConfig(**top)


def config_to_dict(config: ExperimentConfig) -> dict:
    """保留完整配置，并仅写入当前阶段适用的训练字段。"""
    payload = asdict(config)
    source = Path(config.model_name_or_path)
    if source.is_relative_to(Path.home()):
        payload["model_name_or_path"] = str(Path("~") / source.relative_to(Path.home()))

    model = payload["model"]
    if (
        getattr(config.model, "_legacy_fine_prefill_defaults", False)
        and config.model.fine_prefill_loop in (None, "independent")
        and config.model.fine_prefill_answer in (None, "independent")
    ):
        del model["fine_prefill_loop"], model["fine_prefill_answer"]
    expansion = model["expansion"]
    if expansion is not None and expansion["router_layers"] is not None:
        expansion["router_layers"] = list(expansion["router_layers"])
    model["lora"]["target_modules"] = list(model["lora"]["target_modules"])

    training = payload["training"]
    if getattr(config.model.expansion, "_legacy_router_defaults", False):
        del expansion["router_aggregation"], expansion["router_rel_threshold"]
        objective = training["objective"]
        if objective.get("router_loss") == "kl" and objective["router_teacher_order"] == "evidence":
            del objective["router_loss"], objective["router_teacher_order"]
    training["swanlab"]["tags"] = list(training["swanlab"]["tags"])
    if config.stage == "stage0":
        del training["dev"]
    if config.stage == "stage_a":
        training["data"]["length_curriculum"] = list(training["data"]["length_curriculum"])
    excluded = _excluded_training_fields(config.stage, config.training.online_gain, config.training.continuous_gain)
    for group, names in excluded.items():
        for name in names:
            del training[group][name]
    return payload


def load_config(path) -> ExperimentConfig:
    return config_from_dict(json.loads(Path(path).expanduser().read_text(encoding="utf-8")))


def save_config(config: ExperimentConfig, path):
    write_json(Path(path).expanduser(), config_to_dict(config))
