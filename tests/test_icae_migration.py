from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import warnings
from importlib import import_module
from importlib.machinery import ModuleSpec
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reproductions.icae import prepare_data
from reproductions.icae.tracking import TrainingMetrics
from test_reproduction_tracking import mock_swanlab


ROOT = Path(__file__).resolve().parents[1]
ICAE_ROOT = ROOT / "reproductions" / "icae"
DOWNLOAD_DATA = ICAE_ROOT / "scripts/download_data.sh"


@pytest.mark.parametrize("stage", ["pretrained", "finetuned"])
def test_icae_swanlab_defaults(stage, tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    kernel = "cut_cross_entropy"
    monkeypatch.setitem(sys.modules, kernel, Mock(__spec__=ModuleSpec(kernel, None)))
    training = import_module("reproductions.icae.training")
    argv = ["--model-path", "base", "--train-file", "train.jsonl", "--output-dir", "run"]
    if stage == "finetuned":
        argv += ["--checkpoint", "pretrained.safetensors"]
    args = training.parse_args(stage, argv)
    assert args.swanlab_mode == "online"
    assert args.swanlab_project == "icae-reproduction"
    assert args.swanlab_group == f"icae_{stage}"
    for option, blank in (("--swanlab-project", ""), ("--swanlab-group", "  ")):
        with pytest.raises(SystemExit) as error:
            training.parse_args(stage, [*argv, option, blank])
        assert error.value.code == 2
    init.assert_not_called()


def test_icae_swanlab_worker_config(tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    popen = MagicMock()
    worker = popen.return_value.__enter__.return_value
    worker.returncode = 0
    worker.stdin = StringIO()
    worker.stdout = StringIO('{"id":"stub","mode":"online","url":null}\nnull\n')
    monkeypatch.setattr(subprocess, "Popen", popen)
    config = {"output_dir": str(tmp_path), "stage": "pretrained", "seed": 42}
    metrics = TrainingMetrics({
        **config, "swanlab_mode": "online", "swanlab_project": "icae-reproduction",
        "swanlab_group": "icae_pretrained", "swanlab_tag": [], "swanlab_run_id": None,
    })
    with metrics.session(is_world_process_zero=True, resume=False):
        request = json.loads(worker.stdin.getvalue())
        assert request["config"] == config
        assert request["mode"] == "online"
        assert request["metadata"]["project"] == "icae-reproduction"
        assert request["metadata"]["group"] == "icae_pretrained"
    popen.assert_called_once()
    init.assert_not_called()


def test_required_icae_sources_are_present() -> None:
    required = {
        "source/icae/code/icae_v2/modeling_icae_multi_span.py",
        "source/icae/code/icae_v2/pretrain.py",
        "source/icae/code/icae_v2/instruction_finetune.py",
        "source/icae/code/icae_v2/training_utils.py",
        "source/icae/LICENSE",
        "UPSTREAM.md",
    }
    missing = [path for path in sorted(required) if not (ICAE_ROOT / path).is_file()]
    assert not missing, f"Missing migrated ICAE files: {missing}"


def test_migrated_python_sources_parse() -> None:
    for source in ICAE_ROOT.rglob("*.py"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            ast.parse(source.read_text(encoding="utf-8"), filename=str(source))


def test_no_models_or_datasets_were_migrated() -> None:
    forbidden_suffixes = {".pt", ".pth", ".bin", ".safetensors", ".jsonl"}
    forbidden = [
        path.relative_to(ICAE_ROOT).as_posix()
        for path in ICAE_ROOT.rglob("*")
        if path.is_file() and path.suffix in forbidden_suffixes
    ]
    assert not forbidden, f"Unexpected model/data artifacts: {forbidden}"


@pytest.fixture
def download_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("bash", "dirname", "mkdir"):
        (bin_dir / command).symlink_to(shutil.which(command))
    monkeypatch.setenv("PATH", str(bin_dir))
    return bin_dir


def test_download_data_cli(tmp_path: Path, download_bin: Path) -> None:
    command = [DOWNLOAD_DATA, "--raw-root", tmp_path]
    help_result = subprocess.run([*command, "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0
    assert "--dataset" in help_result.stdout
    invalid = subprocess.run([*command, "--dataset", "invalid"], capture_output=True, text=True)
    assert invalid.returncode == 2
    assert "--dataset" in invalid.stderr


def test_download_finetune_skips_existing_files_without_hf(
    tmp_path: Path, download_bin: Path
) -> None:
    pwc = tmp_path / "pwc"
    pwc.mkdir()
    for name in ("PwC_train.jsonl", "PwC_test.jsonl"):
        (pwc / name).write_text("{}\n", encoding="utf-8")
    result = subprocess.run(
        [DOWNLOAD_DATA, "--dataset", "finetune", "--raw-root", tmp_path],
        check=True,
        text=True,
        capture_output=True,
    )
    assert f"已存在，跳过下载：{pwc}" in result.stdout


@pytest.mark.parametrize("val_exists", [False, True])
def test_download_pretrain_with_val(tmp_path: Path, download_bin: Path, val_exists: bool) -> None:
    pile = tmp_path / "the-pile"
    val = pile / "val.jsonl.zst"
    if val_exists:
        pile.mkdir()
        val.write_bytes(b"existing")
    log = download_bin / "hf.log"
    hf = download_bin / "hf"
    hf.write_text(
        "#!/bin/sh\n"
        'test "$HF_XET_HIGH_PERFORMANCE" = 1 || exit 1\n'
        'IFS="|"\n'
        'printf "%s\\n" "$*" >> "$0.log"\n',
        encoding="utf-8",
    )
    hf.chmod(0o755)
    shard = "train/00.jsonl.zst"
    result = subprocess.run(
        [
            DOWNLOAD_DATA, "--dataset", "pretrain", "--raw-root", tmp_path,
            "--pile-include", shard, "--with-val",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    expected = [[
        "download", "xvjiarui/pile", "--repo-type", "dataset", "--include", shard,
        "--local-dir", str(pile),
    ]]
    if val_exists:
        assert f"已存在，跳过下载：{val}" in result.stdout
    else:
        expected.append([
            "download", "xvjiarui/pile", val.name, "--repo-type", "dataset",
            "--local-dir", str(pile),
        ])
    assert [line.split("|") for line in log.read_text(encoding="utf-8").splitlines()] == expected


@pytest.mark.parametrize("mode,source,row", [
    ("pretrain", "the-pile/train/00.jsonl.zst", {"text": "sample"}),
    ("finetune", "pwc/PwC_train.jsonl", {"input": "doc", "prompt": "q", "answer": "a"}),
])
def test_prepare_data_default_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, source: str, row: dict
) -> None:
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "data/raw" / source
    raw.parent.mkdir(parents=True)
    payload = (json.dumps(row) + "\n").encode()
    if mode == "pretrain":
        payload = zstandard.ZstdCompressor().compress(payload)
    raw.write_bytes(payload)

    prepare_data.main([mode])

    output = tmp_path / "data/reproductions/icae" / mode / "train.jsonl"
    assert json.loads(output.read_text(encoding="utf-8")) == row
