"""分阶段配置的 JSON 读写。"""

import json
from dataclasses import asdict, fields, replace
from pathlib import Path

from ...v3_1_1.io import write_json
from ._validation import STAGES, _choice
from .model import (
    _LORA_GROUPS,
    _MODEL_GROUPS,
    _REQUIRED_LATENT_FIELDS,
    ComputeConfig,
    ModelConfig,
    ModelLoraConfig,
)
from .training import (
    _DATA_DEFAULTS,
    _LR_DEFAULTS,
    _MIXED_QA_FIELDS,
    _OBJECTIVES,
    _SCOPED_DATA_FIELDS,
    _SCOPED_LR_FIELDS,
    _TRAINING_GROUPS,
    DevConfig,
    ExperimentConfig,
    TrainingConfig,
)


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


def _excluded_training_fields(stage, continuous_gain):
    return {
        "run": ("init_checkpoint",) if stage == "stage0" else (),
        "data": (_SCOPED_DATA_FIELDS - _DATA_DEFAULTS[stage].keys()).union(
            () if continuous_gain else _MIXED_QA_FIELDS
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
                for key in _REQUIRED_LATENT_FIELDS:
                    if key in section and section[key] is None:
                        raise ValueError(f"{stage} requires model.expansion.{key}")
                layers = section.get("router_layers")
                if layers is not None and not isinstance(layers, list):
                    raise ValueError("model.expansion.router_layers must be null or an array")
            elif name == "encoding" and "min_chunk_tokens" in section:
                if section["min_chunk_tokens"] is None:
                    raise ValueError("model.encoding.min_chunk_tokens must be an integer")
            model[name] = cls(**section)
    top["model"] = ModelConfig.for_stage(stage, **model)
    top["compute"] = ComputeConfig(**_config_fields(top["compute"], ComputeConfig, "compute"))

    groups = {**_TRAINING_GROUPS, "objective": _OBJECTIVES[stage]}
    if stage != "stage0":
        groups["dev"] = DevConfig
    training = _config_fields(
        top["training"], TrainingConfig, "training", required=groups,
        excluded=("dev",) if stage == "stage0" else (),
    )
    supervision = training["objective"].get("halt_supervision") if isinstance(training["objective"], dict) else None
    continuous_gain = supervision == "continuous_gain"
    excluded = _excluded_training_fields(stage, continuous_gain)
    defaults = {"data": _DATA_DEFAULTS[stage], "optimizer": _LR_DEFAULTS[stage]}
    if continuous_gain:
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
    expansion = model["expansion"]
    if expansion is not None and expansion["router_layers"] is not None:
        expansion["router_layers"] = list(expansion["router_layers"])
    model["lora"]["target_modules"] = list(model["lora"]["target_modules"])

    training = {name: group for name, group in payload["training"].items() if group is not None}
    training["swanlab"]["tags"] = list(training["swanlab"]["tags"])
    if config.stage == "stage_a":
        training["data"]["length_curriculum"] = list(training["data"]["length_curriculum"])
    for group, excluded in _excluded_training_fields(config.stage, config.training.continuous_gain).items():
        training[group] = {name: value for name, value in training[group].items() if name not in excluded}
    payload["training"] = training
    return payload


def load_config(path) -> ExperimentConfig:
    return config_from_dict(json.loads(Path(path).expanduser().read_text(encoding="utf-8")))


def save_config(config: ExperimentConfig, path):
    write_json(Path(path).expanduser(), config_to_dict(config))
