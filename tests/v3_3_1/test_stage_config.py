import json
from pathlib import Path

import pytest

from latent_working_memory.v3_3_1.config import (
    STAGES,
    ExperimentConfig,
    ExpansionConfig,
    ModelConfig,
    WrappingConfig,
    config_from_dict,
    config_to_dict,
    load_config,
)

_LATENT_SETTINGS = {
    "num_latent_tokens": 2,
    "router_type": "inner_attention",
    "router_aggregation": "linear_mass",
    "latent_readout": "last_token",
    "latent_update": "overwrite",
    "halt_threshold": 0.5,
    "cum_prob_threshold": 0.8,
    "max_expand_per_round": 3,
}


@pytest.mark.parametrize("stage", STAGES)
def test_stage_model_defaults_and_json_round_trip(stage):
    config = ExperimentConfig(stage=stage)
    assert config.model == ModelConfig.for_stage(stage)
    payload = json.loads(json.dumps(config_to_dict(config)))
    model = payload["model"]
    assert model["wrapping"]["wrap_fine"] is (None if stage == "stage0" else True)
    assert model["wrapping"]["num_sink_tokens"] == (None if stage == "stage0" else 1)
    assert (model["lora"]["decoder"] is None) == (stage == "stage0")

    if stage in ("stage0", "stage_a"):
        assert model["expansion"] is None
    elif stage == "stage_b_explicit":
        assert model["expansion"] == {
            **dict.fromkeys(_LATENT_SETTINGS),
            "router_layers": None,
            "router_rel_threshold": None,
            "max_expand_ratio_per_round": None,
            "max_rounds": 5,
            "max_total_expanded": None,
            "min_ecr": 0.0,
        }
    else:
        assert config.model.expansion == ExpansionConfig()

    assert config_from_dict(payload) == config


@pytest.mark.parametrize("stage", ("stage_b", "stage_b_explicit", "stage_c"))
def test_legacy_router_defaults(stage):
    config = ExperimentConfig(stage=stage)
    payload = config_to_dict(config)
    expansion = payload["model"]["expansion"]
    del expansion["router_aggregation"], expansion["router_rel_threshold"]
    if stage != "stage_b_explicit":
        objective = payload["training"]["objective"]
        del objective["router_loss"], objective["router_teacher_order"]
    loaded = config_from_dict(payload)
    assert loaded == config
    assert loaded.model.expansion.router_rel_threshold is None
    if stage == "stage_b_explicit":
        assert loaded.model.expansion.router_aggregation is None
    else:
        assert loaded.model.expansion.router_aggregation == "linear_mass"
        assert loaded.training.objective.router_loss == "kl"
        assert loaded.training.objective.router_teacher_order == "evidence"


@pytest.mark.parametrize("path", sorted(Path("configs/v3_3_1").rglob("*.json")))
def test_all_config_templates_round_trip(path):
    config = load_config(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert config_from_dict(payload) == config
    assert config_to_dict(config) == payload


@pytest.mark.parametrize(
    "field,value",
    [("wrapping.wrap_fine", False), ("wrapping.num_sink_tokens", 0), ("expansion", {}), ("lora.decoder", {})],
)
def test_stage0_requires_unused_model_fields_to_be_null(field, value):
    payload = config_to_dict(ExperimentConfig())
    section = payload["model"]
    if "." in field:
        group, name = field.split(".")
        section[group][name] = value
    else:
        section[field] = value
    with pytest.raises(ValueError, match=rf"stage0 requires model\.{field}=None"):
        config_from_dict(payload)


@pytest.mark.parametrize("stage", ("stage_a", "stage_b_explicit", "stage_b", "stage_c"))
@pytest.mark.parametrize(
    "group,field",
    [("wrapping", "wrap_fine"), ("wrapping", "num_sink_tokens"), ("lora", "decoder")],
)
def test_post_stage0_requires_wrapping_and_decoder(stage, group, field):
    payload = config_to_dict(ExperimentConfig(stage=stage))
    payload["model"][group][field] = None
    with pytest.raises(ValueError, match=rf"{stage} requires model\.{group}\.{field}"):
        config_from_dict(payload)


def test_stage_a_requires_null_expansion():
    with pytest.raises(ValueError, match=r"stage_a requires model\.expansion=None"):
        ExperimentConfig(stage="stage_a", model=ModelConfig.for_stage("stage_a", expansion=ExpansionConfig()))


@pytest.mark.parametrize("stage", ("stage_b_explicit", "stage_b", "stage_c"))
def test_expansion_stages_require_expansion(stage):
    with pytest.raises(ValueError, match=rf"{stage} requires model\.expansion"):
        ExperimentConfig(stage=stage, model=ModelConfig.for_stage(stage, expansion=None))


@pytest.mark.parametrize(
    "field,value",
    [
        *_LATENT_SETTINGS.items(), ("router_layers", [0]), ("router_rel_threshold", 0.5),
        ("max_expand_ratio_per_round", 0.2),
    ],
)
def test_explicit_expansion_requires_latent_settings_to_be_null(field, value):
    payload = config_to_dict(ExperimentConfig(stage="stage_b_explicit"))
    payload["model"]["expansion"][field] = value
    with pytest.raises(ValueError, match=rf"{field}=None"):
        config_from_dict(payload)


@pytest.mark.parametrize("stage", ("stage_b", "stage_c"))
@pytest.mark.parametrize("field", _LATENT_SETTINGS)
def test_latent_stages_require_controller_settings(stage, field):
    payload = config_to_dict(ExperimentConfig(stage=stage))
    payload["model"]["expansion"][field] = None
    with pytest.raises(ValueError, match=rf"{stage} requires model\.expansion\.{field}"):
        config_from_dict(payload)


@pytest.mark.parametrize(
    "kwargs,field",
    [
        ({"wrap_fine": 0}, "wrap_fine"),
        ({"num_sink_tokens": True}, "num_sink_tokens"),
        ({"num_sink_tokens": -1}, "num_sink_tokens"),
        ({"num_sink_tokens": 65}, "num_sink_tokens"),
    ],
)
def test_wrapping_rejects_invalid_present_values(kwargs, field):
    with pytest.raises(ValueError, match=field):
        WrappingConfig(**kwargs)


def test_sink_normalization_requires_both_wrapping_levels():
    stage0 = WrappingConfig.for_stage("stage0", wrap_coarse=True)
    assert stage0.num_sink_tokens is None
    assert not stage0.enable_sink
    coarse_only = WrappingConfig(wrap_coarse=True, wrap_fine=False, num_sink_tokens=64)
    assert coarse_only.num_sink_tokens == 64
    assert coarse_only.enable_sink
    both = WrappingConfig(wrap_coarse=True, wrap_fine=True, num_sink_tokens=64)
    assert both.num_sink_tokens == 0
    assert not both.enable_sink
