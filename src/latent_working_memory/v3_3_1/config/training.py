"""分阶段训练、实验配置与 SwanLab 标签。"""

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from pathlib import Path

from ._validation import (
    DEFAULT_MODEL_PATH,
    QA_LENGTHS,
    QA_SOURCES,
    STAGES,
    _choice,
    _integer,
    _number,
    _text,
    _validate_groups,
    _validate_scoped_fields,
)
from .model import ComputeConfig, ModelConfig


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


_MIXED_QA_FIELDS = ("qa_singlehop_path", "dev_qa_singlehop_path", "qa_source_ratios")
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
            **_QA_DATA_DEFAULTS,
            **dict.fromkeys(_MIXED_QA_FIELDS),
            "max_context_tokens": 32768,
            "qa_length_ratios": {"original": 0.2, "4k": 0.15, "8k": 0.15, "8k-16k": 0.2, "16k-32k": 0.3},
        }
        for stage in ("stage_b", "stage_c")
    },
}
_SCOPED_DATA_FIELDS = set().union(*_DATA_DEFAULTS.values())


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
    qa_length_ratios: dict[str, float] | None = None
    qa_singlehop_path: str | None = None
    dev_qa_singlehop_path: str | None = None
    qa_source_ratios: dict[str, float] | None = None

    def __post_init__(self):
        for name in (
            "lm_path", "qa_path", "instruct_path", "dev_lm_path", "dev_qa_path", "dev_instruct_path",
            "qa_singlehop_path", "dev_qa_singlehop_path",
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
            object.__setattr__(self, "qa_length_ratios", ratios.copy())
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

    def __post_init__(self):
        super().__post_init__()
        controls = ("dense_hard",)
        if self.halt_supervision == "continuous_gain":
            controls += ("c1_frozen_comp",)
        _choice("attribution_control", self.attribution_control, controls)
        _number("self_expand_prob", self.self_expand_prob, maximum=1)
        _number("zero_expand_weight", self.zero_expand_weight)
        _number("instruct_weight", self.instruct_weight)


StageBObjectiveConfig = OnlineStageBObjectiveConfig
StageCObjectiveConfig = OnlineStageCObjectiveConfig

_OBJECTIVES = {
    "stage0": Stage0ObjectiveConfig,
    "stage_a": StageAObjectiveConfig,
    "stage_b": OnlineStageBObjectiveConfig,
    "stage_c": OnlineStageCObjectiveConfig,
}
_OBJECTIVE_STAGES = {cls: stage for stage, cls in _OBJECTIVES.items()}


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
        Stage0ObjectiveConfig | StageAObjectiveConfig | OnlineStageBObjectiveConfig | OnlineStageCObjectiveConfig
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
            "dev": None if stage == "stage0" else DevConfig(),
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
