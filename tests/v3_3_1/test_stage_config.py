import json
from dataclasses import replace
from pathlib import Path

import pytest

from latent_working_memory.v3_3_1 import FINE_PREFILL_MODES, TrainingEngine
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
from test_memory_coupled_latent_loop import tiny_model
from test_stage_checkpoints import _check_initialization, _save_checkpoint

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
    assert model["fine_prefill_loop"] == (None if stage in ("stage0", "stage_a") else "independent")
    assert model["fine_prefill_answer"] == (None if stage == "stage0" else "independent")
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
    del model["fine_prefill_loop"], model["fine_prefill_answer"]
    legacy = config_from_dict(payload)
    assert legacy == config
    assert config_to_dict(legacy) == payload


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("field", ["fine_prefill_loop", "fine_prefill_answer"])
def test_fine_prefill_requires_stage_specific_nulls(stage, field):
    payload = config_to_dict(ExperimentConfig(stage=stage))
    model = payload["model"]
    model[field] = "independent" if model[field] is None else None
    with pytest.raises(ValueError, match=rf"{stage} requires model\.{field}"):
        config_from_dict(payload)
    model[field] = "bad_mode"
    with pytest.raises(ValueError, match=field):
        config_from_dict(payload)


@pytest.mark.parametrize("stage,overrides,expected", [
    ("stage_a", {"fine_prefill_answer": "s_chain"}, (None, "s_chain")),
    ("stage_b", {"fine_prefill_loop": "s_independent"}, ("s_independent", "independent")),
    ("stage_b_explicit", {"fine_prefill_loop": "s_chain", "fine_prefill_answer": "s_chain"},
     ("s_chain", "s_chain")),
    ("stage_c", {"fine_prefill_answer": "s_chain"}, ("independent", "s_chain")),
])
def test_explicit_fine_prefill_round_trip(stage, overrides, expected):
    payload = config_to_dict(ExperimentConfig(stage=stage))
    model = payload["model"]
    del model["fine_prefill_loop"], model["fine_prefill_answer"]
    model.update(overrides)
    config = config_from_dict(payload)
    assert (config.model.fine_prefill_loop, config.model.fine_prefill_answer) == expected
    model["fine_prefill_loop"], model["fine_prefill_answer"] = expected
    assert json.loads(json.dumps(config_to_dict(config))) == payload


def test_explicit_stage_requires_same_fine_prefill_modes():
    assert FINE_PREFILL_MODES == ("independent", "s_independent", "s_chain")
    model = ModelConfig.for_stage("stage_b_explicit", fine_prefill_answer="s_chain")
    with pytest.raises(ValueError, match="stage_b_explicit requires fine_prefill_loop == fine_prefill_answer"):
        ExperimentConfig(stage="stage_b_explicit", model=model)


def test_fine_prefill_can_change_only_for_cross_stage_initialization(tmp_path):
    path, state = _save_checkpoint(TrainingEngine(tiny_model("stage_a")), tmp_path / "a")
    model = tiny_model("stage_b")
    settings = replace(model.config.model, fine_prefill_loop="s_chain", fine_prefill_answer="s_chain")
    model.config = replace(model.config, model=settings)
    target = TrainingEngine(model)
    _check_initialization(target, path, state["model"])
    checkpoint = target.save_checkpoint(tmp_path / "b")
    for field in ("fine_prefill_loop", "fine_prefill_answer"):
        resumed = tiny_model("stage_b")
        resumed.config = replace(model.config, model=replace(settings, **{field: "independent"}))
        with pytest.raises(ValueError, match="same experiment config"):
            TrainingEngine(resumed).load_checkpoint(checkpoint, resume=True)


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
