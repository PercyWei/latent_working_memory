"""验证分阶段 checkpoint 的权重继承和严格续训。"""

from dataclasses import replace

import pytest
import torch

from latent_working_memory.v3_3_1 import ExpansionConfig, TrainingEngine, WrappingConfig
from test_memory_coupled_latent_loop import tiny_model


FINE_NAMES = {"m4.fine_start", "m4.fine_end", "m4.sink"}
LATENT_PREFIXES = ("m6.", "m7.", "m8.", "m9.")


def _save_checkpoint(engine, directory):
    with torch.no_grad():
        for weight in engine.model._method_parameters().values():
            weight.fill_(0.125)
    engine.completed_steps = 1
    path = engine.save_checkpoint(directory, cursor_state={"step": 1})
    return path, torch.load(path, weights_only=False)


def _check_initialization(target, path, saved_weights):
    initial = target.model.trainable_state_dict()
    assert target.load_checkpoint(path, resume=False) == 0
    assert target.cursor_state is None
    assert not target.optimizer.state
    weights = target.model.trainable_state_dict()
    assert saved_weights.keys() <= weights.keys() == initial.keys()
    for name, weight in weights.items():
        assert torch.equal(weight, saved_weights.get(name, initial[name])), name
    return weights.keys() - saved_weights.keys()


def test_stage0_initializes_stage_a_with_new_wrapping_and_decoder(tmp_path):
    source = TrainingEngine(tiny_model("stage0"))
    path, state = _save_checkpoint(source, tmp_path)
    saved_weights = state["model"]
    assert set(source.model.backbone.peft_config) == {"encoder"}
    assert all(not hasattr(source.model.m4, name.split(".")[-1]) for name in FINE_NAMES)
    assert not (saved_weights.keys() & FINE_NAMES)
    assert not any(".decoder." in name or name.startswith(LATENT_PREFIXES) for name in saved_weights)

    compute = replace(source.config.compute, attention_implementation="eager")
    for rank, wrap_fine, sinks in ((4, False, 3), (8, True, 2)):
        wrapping = WrappingConfig(wrap_fine=wrap_fine, num_sink_tokens=sinks)
        target = TrainingEngine(tiny_model(
            "stage_a", wrapping=wrapping, compute=compute, encoder_dropout=0.2, decoder_rank=rank,
        ))
        added = _check_initialization(target, path, saved_weights)
        assert target.model.backbone.peft_config["decoder"].r == rank
        assert target.model.m4.sink.shape[0] == sinks
        assert added & FINE_NAMES == (FINE_NAMES if wrap_fine else {"m4.sink"})
        assert added - FINE_NAMES == {
            name for name in target.model.trainable_state_dict() if ".decoder." in name
        }


def test_stage_a_initializes_latent_and_explicit_stages(tmp_path):
    source = TrainingEngine(tiny_model("stage_a"))
    path, state = _save_checkpoint(source, tmp_path)
    saved_weights = state["model"]
    assert set(source.model.backbone.peft_config) == {"encoder", "decoder"}
    assert not any(name.startswith(LATENT_PREFIXES) for name in saved_weights)

    for router_type, tokens, rounds in (("inner_attention", 4, 1), ("similarity", 3, 8)):
        expansion = ExpansionConfig(router_type=router_type, num_latent_tokens=tokens, max_rounds=rounds)
        target = TrainingEngine(tiny_model("stage_b", expansion=expansion, decoder_dropout=0.2))
        added = _check_initialization(target, path, saved_weights)
        assert {name.split(".")[0] for name in added} == {"m6", "m7", "m8", "m9"}
        assert target.model.m6.weight.shape[0] == tokens
        assert target.config.model.expansion.max_rounds == rounds

    target = TrainingEngine(tiny_model("stage_b_explicit"))
    assert not _check_initialization(target, path, saved_weights)


def test_stage_b_initializes_stage_c_with_new_policy_and_budget(tmp_path):
    source = TrainingEngine(tiny_model("stage_b"))
    path, state = _save_checkpoint(source, tmp_path)
    expansion = replace(
        source.config.model.expansion, max_rounds=3, halt_threshold=0.1, cum_prob_threshold=0.6,
        max_expand_per_round=4, max_expand_ratio_per_round=None, max_total_expanded=10, min_ecr=0.4,
    )
    target = TrainingEngine(tiny_model("stage_c", expansion=expansion))
    assert not _check_initialization(target, path, state["model"])


@pytest.mark.parametrize("change", [
    {"router_type": "similarity"},
    {"num_latent_tokens": 3},
    {"router_layers": (0,)},
    {"latent_readout": "all_mean"},
    {"latent_update": "append"},
])
def test_stage_b_requires_matching_latent_structure(tmp_path, change):
    source = TrainingEngine(tiny_model("stage_b"))
    path = source.save_checkpoint(tmp_path)
    expansion = replace(source.config.model.expansion, **change)
    target = TrainingEngine(tiny_model("stage_c", expansion=expansion))
    with pytest.raises(ValueError, match="inherited method configuration differs"):
        target.load_checkpoint(path, resume=False)


def test_explicit_stage_initializes_stage_c(tmp_path):
    source = TrainingEngine(tiny_model("stage_b_explicit"))
    path, state = _save_checkpoint(source, tmp_path)
    assert all(getattr(source.model, f"m{i}") is None for i in range(6, 10))
    expansion = ExpansionConfig(router_type="similarity", num_latent_tokens=4)
    target = TrainingEngine(tiny_model("stage_c", expansion=expansion))
    added = _check_initialization(target, path, state["model"])
    assert {name.split(".")[0] for name in added} == {"m6", "m7", "m8", "m9"}


@pytest.mark.parametrize("change", [
    {"wrapping": WrappingConfig(wrap_coarse=True)},
    {"wrapping": WrappingConfig(wrap_memory=False)},
])
def test_stage0_requires_compatible_inherited_wrapping(tmp_path, change):
    path = TrainingEngine(tiny_model("stage0")).save_checkpoint(tmp_path)
    target = TrainingEngine(tiny_model("stage_a", **change))
    with pytest.raises(ValueError, match="inherited method configuration differs"):
        target.load_checkpoint(path, resume=False)


@pytest.mark.parametrize("change", [
    {"wrapping": WrappingConfig(wrap_fine=False)},
    {"wrapping": WrappingConfig(num_sink_tokens=3)},
    {"decoder_rank": 8},
])
def test_stage_a_requires_compatible_decoder_and_full_wrapping(tmp_path, change):
    path = TrainingEngine(tiny_model("stage_a")).save_checkpoint(tmp_path)
    target = TrainingEngine(tiny_model("stage_b_explicit", **change))
    with pytest.raises(ValueError, match="inherited method configuration differs"):
        target.load_checkpoint(path, resume=False)


def test_initialization_requires_predecessor_and_fresh_engine(tmp_path):
    path = TrainingEngine(tiny_model("stage0")).save_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="cannot initialize stage_b from stage0"):
        TrainingEngine(tiny_model("stage_b")).load_checkpoint(path, resume=False)
    target = TrainingEngine(tiny_model("stage_a"))
    target.completed_steps = 1
    with pytest.raises(ValueError, match="cannot initialize stage_a from stage0"):
        target.load_checkpoint(path, resume=False)


@pytest.mark.parametrize("resume", [False, True])
def test_load_requires_matching_backbone(tmp_path, resume):
    path = TrainingEngine(tiny_model("stage0")).save_checkpoint(tmp_path)
    model = tiny_model("stage0" if resume else "stage_a")
    model.config = replace(model.config, model_name_or_path="different-backbone")
    with pytest.raises(ValueError, match="checkpoint backbone differs"):
        TrainingEngine(model).load_checkpoint(path, resume=resume)


@pytest.mark.parametrize("change", ["compute", "encoder_dropout", "decoder_dropout", "expansion", "seed"])
def test_same_stage_resume_requires_identical_config(tmp_path, change):
    source = TrainingEngine(tiny_model("stage_b"))
    path = source.save_checkpoint(tmp_path)
    changes = {
        "compute": {"compute": replace(source.config.compute, attention_implementation="eager")},
        "encoder_dropout": {"encoder_dropout": 0.2},
        "decoder_dropout": {"decoder_dropout": 0.2},
        "expansion": {"expansion": ExpansionConfig(max_rounds=3)},
        "seed": {},
    }
    model = tiny_model("stage_b", **changes[change])
    if change == "seed":
        model.config = replace(model.config, seed=13)
    with pytest.raises(ValueError, match="same experiment config and world size"):
        TrainingEngine(model).load_checkpoint(path, resume=True)


def test_resume_requires_matching_world_size(tmp_path):
    source = TrainingEngine(tiny_model("stage0"))
    path, state = _save_checkpoint(source, tmp_path)
    state["rng"] *= 2
    torch.save(state, path)
    with pytest.raises(ValueError, match="same experiment config and world size"):
        TrainingEngine(tiny_model("stage0")).load_checkpoint(path, resume=True)


@pytest.mark.parametrize(("source_stage", "target_stage", "missing"), [
    ("stage0", "stage_a", "m4.mem_start"),
    ("stage_a", "stage_b_explicit", "m4.fine_start"),
    ("stage_a", "stage_b", "m4.fine_start"),
    ("stage_b", "stage_c", "m6.weight"),
    ("stage_b_explicit", "stage_c", "m4.fine_start"),
    ("stage_b", "stage_b", "m6.weight"),
])
def test_checkpoint_requires_all_inherited_parameters(tmp_path, source_stage, target_stage, missing):
    source = TrainingEngine(tiny_model(source_stage))
    path, state = _save_checkpoint(source, tmp_path)
    del state["model"][missing]
    torch.save(state, path)
    target = TrainingEngine(tiny_model(target_stage))
    with pytest.raises(ValueError, match="missing method parameter names") as error:
        target.load_checkpoint(path, resume=source_stage == target_stage)
    assert missing in str(error.value)


@pytest.mark.parametrize(("change", "message"), [
    ("unexpected", "unexpected method parameter names"),
    ("shape", "shape or dtype differs"),
    ("dtype", "shape or dtype differs"),
])
def test_invalid_checkpoint_does_not_copy_any_weights(tmp_path, change, message):
    source = TrainingEngine(tiny_model("stage0"))
    path, state = _save_checkpoint(source, tmp_path)
    if change == "unexpected":
        state["model"]["m6.weight"] = torch.empty(1)
    elif change == "shape":
        state["model"]["m4.mem_end"] = torch.empty(2)
    else:
        state["model"]["m4.mem_end"] = state["model"]["m4.mem_end"].double()
    torch.save(state, path)

    target = TrainingEngine(tiny_model("stage_a"))
    initial = target.model.trainable_state_dict()
    with pytest.raises(ValueError, match=message):
        target.load_checkpoint(path, resume=False)
    for name, weight in target.model.trainable_state_dict().items():
        assert torch.equal(weight, initial[name]), name
