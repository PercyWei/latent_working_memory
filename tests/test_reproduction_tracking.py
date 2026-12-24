"""复现训练与补传使用真实本地文件和配置，仅替换 SwanLab 的运行入口。"""

import json
import os
from pathlib import Path
import random
from unittest.mock import MagicMock, call

import numpy as np
import pytest
import torch

from reproductions import tracking


def mock_swanlab(monkeypatch, tmp_path, extra_rng=None):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SWANLAB_API_KEY", "test-key")
    init = MagicMock()
    run = init.return_value
    run.id = "run-123"

    def consume_rng(*args, **kwargs):
        random.random()
        torch.rand(1)
        if extra_rng is not None:
            extra_rng.random()

    def initialize(**kwargs):
        consume_rng()
        run.url = f"https://swanlab.example/@team/{kwargs['project']}/runs/{run.id}"
        return run

    init.side_effect = initialize
    run.log.side_effect = consume_rng
    monkeypatch.setattr(tracking.swanlab, "init", init)
    return init


def assert_training_run(init, output, method, stage, train_keys=("loss", "grad_norm", "lr")):
    init.assert_called_once()
    options = init.call_args.kwargs
    run = init.return_value
    assert options["mode"] == "online" and options["resume"] == "never"
    assert options["project"] == f"{method}-reproduction"
    assert options["group"] == f"{method}_{stage}"
    assert options["tags"] == [f"method:{method}", "scope:reproduction", f"stage:{stage}"]
    assert options["job_type"] == "train"
    assert json.loads((output / "swanlab.json").read_text()) == {
        "id": run.id, "url": run.url,
        **{key: options[key] for key in ("project", "group", "name", "job_type", "tags", "mode")},
    }
    summary = json.loads((output / "training_summary.json").read_text())
    config = options["config"]
    assert config["trainable_parameters"] > 0
    assert not any(k.startswith("swanlab_") for k in config.keys() | summary.keys())
    assert run.define_metric.call_args_list == [
        call("train/*", x_axis="_step", section_name="train"),
        call("resources/*", x_axis="_step", section_name="resources"),
    ]
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == config["steps"] == summary["steps"] == run.log.call_count
    for step, (row, logged) in enumerate(zip(rows, run.log.call_args_list), start=1):
        assert row["step"] == step
        assert row["elapsed_seconds"] >= row["step_seconds"] > 0
        assert "peak_memory_gib" not in row  # CPU 训练不记录 CUDA 显存。
        expected = {f"train/{key}": row[key] for key in train_keys}
        expected["resources/elapsed_seconds"] = row["elapsed_seconds"]
        expected["resources/step_seconds"] = row["step_seconds"]
        assert logged == call(expected, step=step)


RUN = {
    "mode": "online", "project": "ssa-reproduction", "run_name": "tiny_pt",
    "group": "ssa_pt", "tags": ["stage:pt", "method:ssa", "stage:pt"],
    "config": {"steps": 10}, "device": torch.device("cpu"),
}


def test_reproduction_names():
    project = tracking.reproduction_swanlab_project(" Activation_Beacon ")
    assert project == "activation-beacon-reproduction"
    assert tracking.reproduction_swanlab_project("SSA") == "ssa-reproduction"
    for stage in (
        "pt", "ft", "ae", "pretrain", "finetune", "autoencoding",
        "stage1", "stage2", "selector", "train",
    ):
        assert tracking.default_swanlab_run_name(Path("tiny") / stage) == f"tiny_{stage}"
    assert tracking.default_swanlab_run_name(Path("pt")) == "pt"
    assert tracking.default_swanlab_run_name(Path("runs/trial")) == "trial"


def test_format_train_metrics():
    row = {
        "loss": 2, "grad_norm": 0.5, "lr": 1e-4, "loss_rec": 0.3, "loss_tok": 0,
        "ema": 1.5, "recon_loss": 0.8, "fkl_loss": 1.2,
        "loss_distill": None, "elapsed_seconds": 10, "step_seconds": 2, "step": 5,
        "peak_memory_gib": tracking.step_peak_memory_gib(torch.device("cpu")),
        "all_positive_samples": 1,
    }
    expected = {
        "train/loss": 2.0, "train/grad_norm": 0.5, "train/lr": 1e-4, "train/loss_rec": 0.3,
        "train/ema": 1.5, "train/recon_loss": 0.8, "train/fkl_loss": 1.2,
        "train/loss_tok": 0.0, "resources/elapsed_seconds": 10.0, "resources/step_seconds": 2.0,
    }
    assert tracking.format_train_metrics(row) == expected
    assert tracking.format_train_metrics({"elapsed_seconds": None, "loss": None}) == {}
    assert tracking.format_train_metrics(row, step_seconds=0, peak_memory_gib=1.5) == {
        **expected, "resources/step_seconds": 0.0, "resources/peak_memory_gib": 1.5,
    }


def test_credentials_and_disabled_mode(tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    monkeypatch.delenv("SWANLAB_API_KEY")
    output = tmp_path / "run"
    for mode in ("offline", "disabled"):
        assert tracking.validate_swanlab_credentials(mode) is None
    with pytest.raises(ValueError, match="mode"):
        tracking.validate_swanlab_credentials("unknown")
    with pytest.raises(ValueError, match="SWANLAB_API_KEY"):
        tracking.validate_swanlab_credentials("online")
    with pytest.raises(ValueError, match="SWANLAB_API_KEY"), tracking.swanlab_run(output, **RUN):
        pytest.fail("missing key")
    with tracking.swanlab_run(output, **{**RUN, "mode": "disabled"}, resume=True) as log:
        log(3, {"train/loss": 1.0})
    init.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_swanlab_identity_settings_and_resume(tmp_path, monkeypatch, mode):
    init = mock_swanlab(monkeypatch, tmp_path)
    if mode == "online":
        (tmp_path / ".env").write_text("SWANLAB_API_KEY=project-key\n")
    else:
        monkeypatch.delenv("SWANLAB_API_KEY")
    options = {**RUN, "mode": mode}
    path = tmp_path / "swanlab.json"
    with tracking.swanlab_run(tmp_path, **options) as log:
        log(7, {"train/loss": 1.0})
        log(8, {})
    kwargs = init.call_args.kwargs
    settings = kwargs["settings"]
    assert settings.interactive is False and settings.terminal.proxy_type == "none"
    assert settings.probe.git is False and settings.probe.monitor is False
    assert settings.api_key == ("project-key" if mode == "online" else None)
    assert kwargs["mode"] == mode and kwargs["resume"] == "never"
    assert kwargs["id"] is kwargs["workspace"] is None
    assert kwargs["config"] == RUN["config"] and kwargs["name"] == RUN["run_name"]
    assert kwargs["public"] is False and kwargs["log_dir"] == str(tmp_path / "swanlab")
    run = init.return_value
    assert run.define_metric.call_args_list == [
        call("train/*", x_axis="_step", section_name="train"),
        call("resources/*", x_axis="_step", section_name="resources"),
    ]
    run.log.assert_called_once_with({"train/loss": 1.0}, step=7)
    assert json.loads(path.read_text()) == {
        "id": run.id, "project": "ssa-reproduction", "name": "tiny_pt", "group": "ssa_pt",
        "job_type": "train", "tags": ["method:ssa", "stage:pt"], "mode": mode,
        "url": run.url if mode == "online" else None,
    }

    # 旧文件仍打开时，原子替换应使路径指向另一个文件。
    with path.open() as previous, tracking.swanlab_run(tmp_path, **options, resume=True):
        assert not os.path.samefile(path, previous.fileno())
        assert not (tmp_path / "swanlab.json.tmp").exists()
    resumed = init.call_args.kwargs
    assert resumed["id"] == run.id
    assert resumed["config"] is resumed["name"] is None
    assert resumed["resume"] == ("must" if mode == "online" else "allow")
    assert resumed["workspace"] == ("team" if mode == "online" else None)


def test_resume_rejects_missing_or_mismatched_identity(tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="missing SwanLab identity"):
        with tracking.swanlab_run(tmp_path, **RUN, resume=True):
            pytest.fail("missing identity")
    identity = {
        "id": "run-123", "project": "ssa-reproduction", "job_type": "train",
        "url": "https://swanlab.example/@team/ssa-reproduction/runs/run-123",
    }
    for change in (
        {"project": "another"}, {"job_type": "evaluate"}, {"url": None}, {"url": "malformed"},
        {"url": "/@team/another/runs/run-123"}, {"url": "/@team/ssa-reproduction/runs/wrong"},
        {"url": "/@/ssa-reproduction/runs/run-123"},
    ):
        path = tmp_path / "swanlab.json"
        path.write_text(json.dumps({**identity, **change}))
        with pytest.raises(ValueError), tracking.swanlab_run(tmp_path, **RUN, resume=True):
            pytest.fail("mismatched identity")
        assert json.loads(path.read_text()) == {**identity, **change}
    init.assert_not_called()


def test_tracking_preserves_rng(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    mock_swanlab(monkeypatch, tmp_path, rng)

    def states():
        return random.getstate(), torch.get_rng_state(), rng.bit_generator.state

    python_state, torch_state, extra_state = states()
    with tracking.swanlab_run(tmp_path, **RUN, extra_rng=rng) as log:
        assert random.getstate() == python_state
        assert torch.equal(torch.get_rng_state(), torch_state)
        assert rng.bit_generator.state == extra_state
        random.random()
        torch.rand(1)
        rng.random()
        python_state, torch_state, extra_state = states()
        log(1, {"train/loss": 0.5})
        assert random.getstate() == python_state
        assert torch.equal(torch.get_rng_state(), torch_state)
        assert rng.bit_generator.state == extra_state


@pytest.mark.parametrize("cli", [False, True])
def test_upload_training_run(tmp_path, monkeypatch, capsys, cli):
    init = mock_swanlab(monkeypatch, tmp_path)
    output = tmp_path / "tiny" / "pretrain"
    output.mkdir(parents=True)
    rows = [
        {"step": 3, "loss": 2.0, "elapsed_seconds": 10},
        {"step": 9, "loss_rec": 0.4, "step_seconds": 1, "peak_memory_gib": 8.5},
    ]
    (output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = {"seed": 42, "steps": 9}
    (output / "training_summary.json").write_text(json.dumps(config))
    if cli:
        tracking.main(["--output-dir", str(output), "--method", "activation-beacon",
                       "--stage", "pretrain"])
        summary = json.loads(capsys.readouterr().out)
    else:
        summary = tracking.upload_training_run(
            output, method=" Activation_Beacon ", stage="pretrain",
        )
    assert summary == {
        "project": "activation-beacon-reproduction", "run_name": "tiny_pretrain",
        "steps": 2, "last_step": 9,
    }
    kwargs = init.call_args.kwargs
    assert kwargs["project"] == summary["project"] and kwargs["name"] == summary["run_name"]
    assert kwargs["group"] == "activation-beacon_pretrain"
    assert kwargs["tags"] == ["method:activation-beacon", "scope:reproduction", "stage:pretrain"]
    assert kwargs["config"] == config and kwargs["resume"] == "never"
    assert init.return_value.log.call_args_list == [
        call({"train/loss": 2.0, "resources/elapsed_seconds": 10.0}, step=3),
        call({"train/loss_rec": 0.4, "resources/step_seconds": 1.0,
              "resources/peak_memory_gib": 8.5}, step=9),
    ]


def test_upload_validates_rows_before_init(tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    metrics = tmp_path / "metrics.jsonl"
    for invalid in ("", '{"step": 1}\n{"loss": 2}\n', '{"step":'):
        metrics.write_text(invalid)
        with pytest.raises(ValueError):
            tracking.upload_training_run(tmp_path, method="ssa", stage="pt")
    init.assert_not_called()
    metrics.write_text('{"step": 1, "loss": 2}\n')
    tracking.upload_training_run(tmp_path, method="ssa", stage="pt", mode="offline")
    assert init.call_args.kwargs["config"] == {}
