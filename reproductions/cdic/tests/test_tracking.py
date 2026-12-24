from __future__ import annotations

import json
import random
import socket
from unittest.mock import MagicMock

import pytest
import swanlab
import torch

from cdic_repro.experiments.tracking import (
    swanlab_api_key,
    swanlab_run,
    validate_swanlab_credentials,
)


def test_online_credentials_use_project_file_before_terminal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SWANLAB_API_KEY", " terminal-key ")
    init = MagicMock()
    init.return_value.id = "mock-run"
    init.return_value.url = "https://example.org/mock-run"
    monkeypatch.setattr(swanlab, "init", init)
    assert swanlab_api_key() == "terminal-key"

    (tmp_path / ".env").write_text("SWANLAB_API_KEY=project-key\n", encoding="utf-8")
    assert validate_swanlab_credentials("online") == "project-key"
    with swanlab_run(
        tmp_path,
        {},
        mode="online",
        group="cdic_msc",
        tags=("method:cdic",),
        job_type="train",
    ) as run:
        assert run is init.return_value
    assert init.call_args.kwargs["settings"].api_key == "project-key"
    assert "project-key" not in (tmp_path / "swanlab.json").read_text(encoding="utf-8")


def test_online_credentials_require_nonempty_key_from_selected_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    init = MagicMock()
    monkeypatch.setattr(swanlab, "init", init)
    for mode in ("offline", "disabled"):
        assert validate_swanlab_credentials(mode) is None
    with pytest.raises(ValueError, match="SWANLAB_API_KEY in terminal environment"):
        validate_swanlab_credentials("online")

    monkeypatch.setenv("SWANLAB_API_KEY", "terminal-key")
    for contents in ("", 'SWANLAB_API_KEY="  "\n'):
        (tmp_path / ".env").write_text(contents, encoding="utf-8")
        with pytest.raises(ValueError, match=r"SWANLAB_API_KEY in project \.env"):
            swanlab_api_key()
    init.assert_not_called()


def test_offline_swanlab_run_records_identity_without_changing_rng(tmp_path, monkeypatch):
    def reject_network(*args, **kwargs):
        raise AssertionError("offline tracking must not access the network")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    monkeypatch.setattr(socket.socket, "connect", reject_network)
    random.seed(42)
    torch.manual_seed(42)
    python_state = random.getstate()
    torch_state = torch.get_rng_state()

    with swanlab_run(
        tmp_path,
        {"threshold": 0.8},
        mode="offline",
        group="cdic-msc-test",
        tags=("scope:reproduction", "method:cdic", "data:msc"),
        job_type="train",
    ) as run:
        assert run is not None
        run.log({"train/mean_turn_nll": 2.0}, step=1)

    identity = json.loads((tmp_path / "swanlab.json").read_text(encoding="utf-8"))
    assert identity["mode"] == "offline"
    assert identity["project"] == "latent-working-memory-cdic-repro"
    assert identity["group"] == "cdic-msc-test"
    assert identity["job_type"] == "train"
    assert identity["tags"] == ["data:msc", "method:cdic", "scope:reproduction"]
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_disabled_swanlab_run_has_no_artifacts(tmp_path):
    with swanlab_run(tmp_path, {}, mode="disabled") as run:
        assert run is None
    assert list(tmp_path.iterdir()) == []


def test_enabled_swanlab_run_requires_organization_metadata(tmp_path):
    with pytest.raises(ValueError, match="require a group"):
        with swanlab_run(tmp_path, {}, mode="offline"):
            pass
