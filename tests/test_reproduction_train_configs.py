from importlib import import_module
from importlib.machinery import ModuleSpec
from itertools import product
import os
from pathlib import Path
import shlex
import sys
from unittest.mock import Mock, patch

import pytest

from reproductions import run_train_config as launcher


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "configs/reproductions/train"

# 相对路径对应固定的阶段、优先级和状态，独立于待测目录。
CASES = {
    "cocom/qwen3-4b-instruct-2507_multi-qa-e2_cr4.json": ("finetune", "P0", "completed"),
    "cocom/qwen3-4b-instruct-2507_multi-qa-e2_cr16.json": ("finetune", "P1", "planned"),
    "pisco/qwen3-0.6b-4b_pretrain-e1_cr4.json": ("pretrain", "P0", "planned"),
    "pisco/qwen3-0.6b-4b_finetune-e1_cr4.json": ("finetune", "P0", "planned"),
    "pisco/qwen3-0.6b-4b_pretrain-e1_cr16.json": ("pretrain", "P1", "planned"),
    "pisco/qwen3-0.6b-4b_finetune-e1_cr16.json": ("finetune", "P1", "planned"),
    "icae/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr4.json": ("pretrained", "基线", "completed"),
    "icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr4.json": ("finetuned", "基线", "completed"),
    "icae/qwen3-4b-instruct-2507_pretrain-s10k_mem128-cr16.json": ("pretrained", "P2", "backlog"),
    "icae/qwen3-4b-instruct-2507_finetune-e2_mem128-cr16.json": ("finetuned", "P2", "backlog"),
    "latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr4.json": ("sourceqa", "已新增", "completed"),
    "latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr8.json": ("sourceqa", "已新增", "completed"),
    "latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr16.json": ("sourceqa", "已新增", "completed"),
    "gmsa/qwen3-4b-instruct-2507_ae_cr4-8-16.json": ("autoencoding", "备选", "deferred"),
    "gmsa/qwen3-4b-instruct-2507_ft_cr4-8-16.json": ("finetune", "备选", "deferred"),
    "sedem/qwen3-4b-instruct-2507_stage1_m32-c4.json": ("stage1", "v3.3.1基线", "planned"),
    "sedem/qwen3-4b-instruct-2507_stage2_m32-c4.json": ("stage2", "v3.3.1基线", "planned"),
    "sedem/qwen3-4b-instruct-2507_selector_m32-c4.json": ("selector", "v3.3.1基线", "planned"),
    "activation_beacon/qwen3-4b-instruct-2507_pretrain_w2048.json": ("pretrain", "可选自训", "planned"),
    "activation_beacon/qwen3-4b-instruct-2507_finetune_w2048.json": ("finetune", "可选自训", "planned"),
    "ssa/qwen3-4b-instruct-2507_pt_chunk8.json": ("pt", "可选自训", "planned"),
    "ssa/qwen3-4b-instruct-2507_ft_chunk8.json": ("ft", "可选自训", "planned"),
}


def test_inventory():
    files = {p.relative_to(TRAIN).as_posix() for p in TRAIN.rglob("*") if p.is_file()}
    assert files == {*CASES, "README.md"}
    index = (TRAIN / "README.md").read_text(encoding="utf-8")
    for name in CASES:
        assert index.count(f"]({name})") == 1


@pytest.mark.parametrize("name", CASES)
def test_config_contract(name):
    path = TRAIN / name
    cfg = launcher.load_train_config(path)
    assert set(cfg) == {
        "method", "stage", "provenance", "priority", "status", "env", "entrypoint",
        "cuda_visible_devices", "modelscope_artifact", "depends_on", "args",
        "ddp_2gpu_override", "resume", "notes",
    }
    method = path.parent.name
    stage, priority, status = CASES[name]
    assert cfg["method"] == method
    assert (cfg["stage"], cfg["priority"], cfg["status"]) == (stage, priority, status)
    assert cfg["provenance"] == ("开源续训" if method == "cocom" else "从头自训")
    assert cfg["env"] == ("~/envs/icae-v2" if method == "icae" else f"~/envs/{method}")
    single_gpu = method in ("cocom", "pisco", "latentpress", "gmsa")
    assert cfg["cuda_visible_devices"] == ("0" if single_gpu else "0,1")
    assert isinstance(cfg["notes"], str) and cfg["notes"].strip()

    script = f"train_{stage}.sh"
    if method in ("cocom", "latentpress", "gmsa"):
        script = "train.sh"
    elif method == "icae":
        script = "pretrain.sh" if stage == "pretrained" else "instruction_finetune.sh"
    assert cfg["entrypoint"] == f"reproductions/{method}/scripts/{script}"
    assert (ROOT / cfg["entrypoint"]).is_file()

    args = cfg["args"]
    assert isinstance(args, dict)
    for key, value in args.items():
        assert key and not key.startswith("-")
        if isinstance(value, list):
            assert value and all(type(v) in (str, int, float) for v in value)
        else:
            assert isinstance(value, (str, int, float, bool))
    assert ("stage" in args) == (method in ("cocom", "gmsa"))
    assert args["swanlab-mode"] == "online"
    target = f"reproductions/{method}/train/{path.stem}"
    assert args["output-dir"] == f"artifacts/{target}"
    assert cfg["modelscope_artifact"] == f"percyWeeei/latent-working-memory:{target}"

    dependency = cfg["depends_on"]
    if method == "cocom":
        rate = path.stem.split("_cr")[-1]
        model = f"cocom/cocom-wikipedia-{rate}-qwen3-4b"
        assert dependency == f"percyWeeei/reproduction-models:{model}"
        assert args["init-checkpoint"] == f"~/models/reproductions/{model}"
    elif stage in ("finetune", "finetuned", "stage2", "selector", "ft"):
        assert isinstance(dependency, str)
        upstream = ROOT / dependency
        assert upstream.parent == path.parent and upstream.is_file()
        assert dependency == upstream.relative_to(ROOT).as_posix()
        parent = launcher.load_train_config(upstream)
        assert parent["priority"] == priority
        assert parent["stage"] == {
            "finetune": "autoencoding" if method == "gmsa" else "pretrain",
            "finetuned": "pretrained",
            "stage2": "stage1",
            "selector": "stage2",
            "ft": "pt",
        }[stage]
        expected = parent["args"]["output-dir"]
        if method == "icae":
            expected += f"/{upstream.stem}.safetensors"
        elif method == "ssa":
            expected += "/checkpoint-FINAL"
        key = "init-checkpoint" if method in ("pisco", "gmsa") else "checkpoint"
        assert args[key] == expected
    else:
        assert dependency is None

    override = cfg["ddp_2gpu_override"]
    if method in ("cocom", "pisco"):
        prefix = [
            "torchrun", "--standalone", "--nproc-per-node=2", "-m",
            f"reproductions.{method}.training",
        ]
        if method == "pisco":
            prefix += ["--stage", stage]
        assert override == {
            "cuda_visible_devices": "0,1",
            "command_prefix": prefix,
            "args": {"grad-accum": 4 if method == "cocom" else 16},
        }
    else:
        assert override is None
    if method in ("cocom", "pisco", "activation_beacon", "sedem", "ssa"):
        assert cfg["resume"] == {"mode": "flag", "args": ["--resume"]}
    elif method == "icae":
        assert cfg["resume"] == {"mode": "rerun"}
    else:
        assert cfg["resume"] is None


@pytest.fixture
def local_paths(monkeypatch):
    # 仅解除本地模型和数据必须存在的要求，保留训练器自身的参数校验。
    resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: resolve(self, strict=False))


@pytest.mark.parametrize("name", CASES)
def test_trainer_and_cli(name, local_paths, monkeypatch, capsys):
    path = TRAIN / name
    cfg = launcher.load_train_config(path)
    method, stage = cfg["method"], cfg["stage"]
    if method == "icae":
        kernel = "cut_cross_entropy"
        monkeypatch.setitem(sys.modules, kernel, Mock(__spec__=ModuleSpec(kernel, None)))
    training = import_module(f"reproductions.{method}.training")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    override = cfg["ddp_2gpu_override"]
    for ddp, resume in product(
        [False, True] if override else [False], [False, True] if cfg["resume"] else [False]
    ):
        plan = launcher.build_launch_plan(path, ddp_2gpu=ddp, resume=resume)
        prefix = override["command_prefix"] if ddp else ["bash", cfg["entrypoint"]]
        assert plan.command[:len(prefix)] == prefix
        env = plan.env_updates
        devices = "0,1" if ddp else cfg["cuda_visible_devices"]
        assert env["CUDA_VISIBLE_DEVICES"] == devices
        assert env["TOKENIZERS_PARALLELISM"] == "false"
        assert env["PATH"].split(os.pathsep)[0] == str(Path(cfg["env"]).expanduser() / "bin")
        assert env["PYTHONPATH"].split(os.pathsep)[:2] == [str(ROOT), str(ROOT / "src")]
        monkeypatch.setenv("WORLD_SIZE", "2" if devices == "0,1" else "1")
        if method == "icae":
            parsed = training.parse_args(stage, plan.trainer_argv)
            assert "--resume" not in plan.command
        else:
            parsed = training.parse_args(plan.trainer_argv)
            assert (parsed.objective if method == "latentpress" else parsed.stage) == stage
            if cfg["resume"]:
                assert parsed.resume is resume
        assert parsed.output_dir.resolve() == (ROOT / cfg["args"]["output-dir"]).resolve()
        if override:
            assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
            assert parsed.grad_accum == (override if ddp else cfg)["args"]["grad-accum"]
            assert plan.trainer_argv.count("--stage") == 1
        if method == "activation_beacon":
            assert parsed.train_file == cfg["args"]["train-file"]
            assert parsed.beacon_ratio == cfg["args"]["beacon-ratio"]
        if method == "ssa":
            assert parsed.chunk_size == [8] and "--no-cpu-offload" in plan.command

        flags = (["--ddp-2gpu"] if ddp else []) + (["--resume"] if resume else [])
        with patch("subprocess.run") as run:
            assert launcher.main([str(path), "--dry-run", *flags]) == 0
            run.assert_not_called()
        output = capsys.readouterr().out
        assert f"gpus={devices} output_dir={cfg['args']['output-dir']}" in output
        assert output.rstrip().endswith(shlex.join(plan.command))
        if resume and method == "icae":
            assert "重跑" in output


@pytest.mark.parametrize(
    "name,flag",
    [(n, "--ddp-2gpu") for n in CASES if not n.startswith(("cocom/", "pisco/"))]
    + [(n, "--resume") for n in CASES if n.startswith(("latentpress/", "gmsa/"))],
)
def test_unsupported_options(name, flag, capsys):
    with pytest.raises(SystemExit) as exc:
        launcher.main([str(TRAIN / name), "--dry-run", flag])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_serialize_args():
    args = {
        "train-file": ["~/a[5000]", "~", "~root/x", "data/~/b"],
        "steps": 2, "cpu-offload": False, "gradient-checkpointing": True, "lr": 0.1,
    }
    tail = [
        "~root/x", "data/~/b", "--steps", "2", "--no-cpu-offload",
        "--gradient-checkpointing", "--lr", "0.1",
    ]
    home = str(Path.home())
    assert launcher.serialize_args(args) == ["--train-file", f"{home}/a[5000]", home, *tail]
    assert launcher.serialize_args(args, expand_home=False) == [
        "--train-file", "~/a[5000]", "~", *tail
    ]


def test_extra_args_and_execution(local_paths, capsys):
    path = TRAIN / "latentpress/qwen3-4b-instruct-2507_sourceqa-2048_cr4.json"
    extra = ["--steps", "2", "--swanlab-mode", "disabled"]
    plan = launcher.build_launch_plan(path)
    assert launcher.main([str(path), "--dry-run", "--", "--output-dir", "trial run", *extra]) == 0
    summary, command = capsys.readouterr().out.splitlines()
    assert summary.endswith("output_dir=trial run")
    assert shlex.split(command)[-6:] == ["--output-dir", "trial run", *extra]
    with patch("subprocess.run") as run:
        assert launcher.main([str(path), "--", *extra]) == 0
        run.assert_called_once_with(
            plan.command + extra, cwd=ROOT, env={**os.environ, **plan.env_updates}, check=True
        )
    training = import_module("reproductions.latentpress.training")
    parsed = training.parse_args(run.call_args.args[0][2:])
    assert parsed.steps == 2 and parsed.swanlab_mode == "disabled"
