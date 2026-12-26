"""从训练模板解析 SwanLab 元数据，并用同一次训练的本地记录验证续训行为。"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from latent_working_memory.v3_3_1.config import (
    ExperimentConfig,
    SwanLabConfig,
    config_to_dict,
    load_config,
    merge_swanlab_tags,
    parse_swanlab_tag,
)
from latent_working_memory.v3_3_1.training import tracking
from latent_working_memory.v3_3_1.training.tracking import (
    resolve_swanlab_group,
    resolve_swanlab_tags,
    tracking_run,
)

CONFIGS = Path("configs/v3_3_1")
GROUPS = {
    "stage0": "shared_stage-0",
    "stage_a": "inplace-loop_stage-a",
    "stage_b": "inplace-loop_stage-b",
    "stage_b_explicit": "explicit-loop_stage-b",
    "stage_c": "inplace-loop_stage-c",
}


@pytest.mark.parametrize("path", sorted(CONFIGS.rglob("*.json")))
def test_template_metadata(path):
    config = load_config(path)
    assert config.training.swanlab.group is None
    assert config.training.swanlab.tags == ()
    assert resolve_swanlab_group(config) == GROUPS[config.stage]

    pooling = "pooling:gist" if "gist" in path.stem else "pooling:mean-pool"
    halt = "halt:coverage"
    if "continuous-gain" in path.stem:
        halt = "halt:cont-gain"
    elif "online-gain" in path.stem:
        halt = "halt:binary-gain"
    if config.stage == "stage0":
        expected = [pooling]
    elif config.stage in ("stage_a", "stage_b_explicit"):
        expected = [pooling, "dat:none", "fine-prefill:indep"]
    elif config.stage == "stage_b":
        router = "router:log-or" if "p1-router" in path.stem else "router:linear-kl"
        expected = [pooling, "dat:none", halt, router, "fine-prefill:indep"]
    else:
        view, grad = {
            "full": ("soft-gate", "partial"),
            "c1_frozen_comp": ("soft-gate", "frozen"),
            "c2_no_route_grad": ("soft-gate", "no-decision"),
            "no_route_kl": ("soft-gate", "no-route-kl"),
            "dense": ("soft-gate", "dense"),
            "dense_hard": ("hard", "dense"),
        }[config.training.objective.attribution_control]
        expected = [halt, "router:linear-kl", f"ans-view:{view}", "fine-prefill:indep", f"comp-grad:{grad}"]
    assert resolve_swanlab_tags(config) == expected


@pytest.mark.parametrize("stage", ["stage_a", "stage_b_explicit", "stage_b", "stage_c"])
@pytest.mark.parametrize("mode,tag", [
    ("independent", "indep"), ("s_independent", "s-indep"), ("s_chain", "s-chain"),
])
def test_single_fine_prefill_tag(stage, mode, tag):
    config = ExperimentConfig(stage=stage)
    loop = None if stage == "stage_a" else mode
    model = replace(config.model, fine_prefill_loop=loop, fine_prefill_answer=mode)
    tags = resolve_swanlab_tags(replace(config, model=model))
    assert tags[-2 if stage == "stage_c" else -1] == f"fine-prefill:{tag}"


@pytest.mark.parametrize("stage", ["stage_b", "stage_c"])
@pytest.mark.parametrize("loop,answer,tag", [
    ("independent", "s_independent", "indep_s-indep"),
    ("independent", "s_chain", "indep_s-chain"),
    ("s_independent", "independent", "s-indep_indep"),
    ("s_independent", "s_chain", "s-indep_s-chain"),
    ("s_chain", "independent", "s-chain_indep"),
    ("s_chain", "s_independent", "s-chain_s-indep"),
])
def test_mixed_fine_prefill_tag(stage, loop, answer, tag):
    config = ExperimentConfig(stage=stage)
    model = replace(config.model, fine_prefill_loop=loop, fine_prefill_answer=answer)
    tags = resolve_swanlab_tags(replace(config, model=model))
    assert tags[-2 if stage == "stage_c" else -1] == f"fine-prefill:{tag}"


def test_explicit_metadata_overrides():
    config = ExperimentConfig(stage="stage_b_explicit")
    settings = SwanLabConfig(group="custom", tags=("dat:mixed", "study:ablation"))
    config = replace(config, training=replace(config.training, swanlab=settings))
    assert resolve_swanlab_group(config) == "custom"
    assert resolve_swanlab_tags(config) == [
        "pooling:mean-pool", "dat:mixed", "fine-prefill:indep", "study:ablation",
    ]


def test_merge_tags_preserves_first_key_order():
    assert parse_swanlab_tag("3d_study-id:1.0_a-b") == ("3d_study-id", "1.0_a-b")
    tags = ("dat:none", "study:first", "dat:random")
    assert SwanLabConfig(tags=tags).tags == ("dat:random", "study:first")
    assert merge_swanlab_tags(tags, iter(["data:qa", "dat:mixed"]), ["study:last"]) == (
        "dat:mixed", "study:last", "data:qa",
    )


@pytest.mark.parametrize("tag", [
    None, 1, "", "dat", ":mixed", "dat:", "dat:a:b", "Dat:a", "dat:A", "-dat:a", "d.at:a",
    "dat:_a", "dat:a/b", " dat:a", "dat: a", "dat:a b", "dat:a\n",
])
def test_invalid_tags(tag):
    with pytest.raises(ValueError):
        merge_swanlab_tags((tag,))
    with pytest.raises(ValueError):
        SwanLabConfig(tags=(tag,))


@pytest.mark.parametrize("group", [None, "custom"])
def test_tracking_run_writes_metadata_only_on_creation(tmp_path, monkeypatch, group):
    config = load_config(CONFIGS / "stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json")
    settings = replace(config.training.swanlab, group=group)
    config = replace(config, training=replace(config.training, swanlab=settings))
    output = tmp_path / "experiment" / "train"
    output.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SWANLAB_API_KEY", "test-key")
    init = MagicMock()
    run = init.return_value.__enter__.return_value
    run.id = "run-123"
    run.url = f"https://swanlab.example/@team/{config.training.swanlab.project}/runs/{run.id}"
    monkeypatch.setattr(tracking.swanlab, "init", init)
    device = torch.device("cpu")
    with tracking_run(config, output, device, world_size=4) as record:
        record(1, {"train/loss": 1.0}, diagnostics={"train": {}})
    with tracking_run(config, output, device, world_size=4, resume_step=1):
        pass

    fresh, resumed = (call.kwargs for call in init.call_args_list)
    assert fresh["resume"] == "never" and fresh["id"] is None
    assert fresh["name"] == "experiment"
    assert fresh["group"] == (group or "inplace-loop_stage-b")
    assert fresh["job_type"] == "train"
    assert fresh["tags"] == [
        "pooling:mean-pool", "dat:none", "halt:cont-gain", "router:linear-kl", "fine-prefill:indep",
    ]
    assert fresh["config"] == {**config_to_dict(config), "world_size": 4, "effective_batch_size": 64}
    assert resumed["resume"] == "must" and resumed["id"] == run.id
    assert resumed["workspace"] == "team"
    for key in ("name", "group", "job_type", "tags", "config"):
        assert resumed[key] is None
