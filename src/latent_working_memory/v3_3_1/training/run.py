"""保存 Route 2 运行计划，在独占锁内启动训练或恢复。"""

import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from latent_working_memory.devices import visible_devices
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v3_1_1.training.run import _execute
from latent_working_memory.v4_1.execution import run_lock
from ..config import load_config, save_config
from .checkpoint import checkpoint_file
from .train import add_execution_args, execution_end_step


def _now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def _c1_config(source, world_size):
    """复用连续收益 Dense Hard 的计划和 B 起点，卡数取自实际 torchrun 命令。"""
    config = load_config(source / "plan/config.json")
    training = config.training
    if (
        config.stage != "stage_c" or not training.continuous_gain
        or training.objective.attribution_control != "dense_hard"
    ):
        raise ValueError("--c1-from requires a continuous_gain Stage C Dense Hard run")
    command = json.loads((source / "train/status.json").read_text(encoding="utf-8"))["command"]
    source_size = next(
        int(arg.removeprefix("--nproc-per-node="))
        for arg in command if arg.startswith("--nproc-per-node=")
    )
    if world_size != source_size:
        raise ValueError(
            f"C-1 requires the same number of GPUs as Stage C ({source_size}), got {world_size}"
        )
    tags = tuple(
        "control:c1-frozen-comp" if tag == "control:dense-hard" else tag
        for tag in training.swanlab.tags
    )
    training = replace(
        training,
        run=replace(training.run, run_id=None),
        objective=replace(training.objective, attribution_control="c1_frozen_comp"),
        swanlab=replace(training.swanlab, tags=tags),
    )
    return replace(config, training=training)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--c1-from", type=Path, metavar="RUN_DIR",
        help="沿用连续收益 Stage C Dense Hard 的训练计划和 Stage B 起点，冻结 M1–M3",
    )
    parser.add_argument("--run-id")
    parser.add_argument("--init-checkpoint")
    parser.add_argument(
        "--use-liger-rmsnorm", action="store_true", help="新训练在 CUDA 上启用 Liger RMSNorm",
    )
    parser.add_argument(
        "--use-liger-swiglu", action="store_true", help="新训练在 CUDA 上启用 Liger SwiGLU",
    )
    parser.add_argument("--swanlab-group")
    parser.add_argument("--swanlab-tag", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint")
    add_execution_args(parser)
    args = parser.parse_args(argv)
    if args.resume != bool(args.checkpoint):
        parser.error("--resume and --checkpoint must be used together")
    if args.resume and (
        args.config
        or args.c1_from
        or args.use_liger_rmsnorm
        or args.use_liger_swiglu
        or args.init_checkpoint
        or args.run_id
        or args.swanlab_group is not None
        or args.swanlab_tag
    ):
        parser.error("--resume uses the configuration from the existing plan")
    if args.c1_from and (
        args.config or args.init_checkpoint or args.use_liger_rmsnorm or args.use_liger_swiglu
    ):
        parser.error("--c1-from inherits the config, initialization and kernels from Stage C")
    devices = visible_devices()
    allowed = {
        v.strip() for v in os.environ.get("LWM_ALLOWED_PHYSICAL_GPUS", "0,1").split(",")
        if v.strip()
    }
    if not set(devices) <= allowed:
        raise ValueError(f"Route 2 runs use physical GPUs from {sorted(allowed)}")
    if args.resume:
        checkpoint = checkpoint_file(args.checkpoint)
        if (
            checkpoint.name != "state.pt"
            or checkpoint.parent.parent.name != "checkpoints"
            or checkpoint.parents[2].name != "train"
        ):
            raise ValueError("resume requires train/checkpoints/global_step_<step>/state.pt")
        run_dir = checkpoint.parents[3]
    else:
        if args.c1_from:
            config = _c1_config(args.c1_from.expanduser(), len(devices))
        else:
            config = load_config(args.config or "configs/v3_3_1/stage0.json")
        compute = replace(
            config.compute,
            use_liger_rmsnorm=config.compute.use_liger_rmsnorm or args.use_liger_rmsnorm,
            use_liger_swiglu=config.compute.use_liger_swiglu or args.use_liger_swiglu,
        )
        run = config.training.run
        stamp = _now().strftime("%Y%m%d-%H%M")
        variant = "_continuous-gain" if config.training.continuous_gain else ""
        if args.c1_from:
            variant = "_c1-frozen-comp" + variant
        run_id = args.run_id or run.run_id or (
            f"latent-loop_m{config.model.encoding.num_coarse_tokens}_{config.stage}{variant}_{stamp}"
        )
        inherited = args.init_checkpoint or run.init_checkpoint
        if config.stage != "stage0" and not inherited:
            parser.error(f"{config.stage} requires --init-checkpoint")
        run = replace(
            run,
            run_id=run_id,
            init_checkpoint=str(checkpoint_file(inherited)) if inherited else None,
        )
        swanlab = config.training.swanlab
        if args.swanlab_group is not None or args.swanlab_tag:
            swanlab = replace(
                swanlab,
                group=args.swanlab_group if args.swanlab_group is not None else swanlab.group,
                tags=tuple(dict.fromkeys((*swanlab.tags, *args.swanlab_tag))),
            )
        config = replace(
            config, compute=compute, training=replace(config.training, run=run, swanlab=swanlab),
        )
        run_dir = Path(run.output_root).expanduser().resolve() / run_id
    plan = run_dir / "plan"
    output = run_dir / "train"
    with run_lock(run_dir, exclusive=True):
        if args.resume:
            config = load_config(plan / "config.json")
        end_step = execution_end_step(config, args.stop_at_step, args.writer_grad_every)
        if not args.resume:
            if run_dir.exists() and any(run_dir.iterdir()):
                raise FileExistsError(f"run directory already contains data: {run_dir}")
            plan.mkdir(parents=True)
            save_config(config, plan / "config.json")
        output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={len(devices)}",
            "-m",
            "latent_working_memory.v3_3_1.training.train",
            "--plan-dir",
            str(plan),
        ]
        if args.resume:
            command.extend(["--resume", "--checkpoint", str(checkpoint)])
        if args.stop_at_step is not None:
            command.extend(["--stop-at-step", str(args.stop_at_step)])
        if args.writer_grad_every is not None:
            command.extend(["--writer-grad-every", str(args.writer_grad_every)])
        status = {
            "action": "resume" if args.resume else "train",
            "command": command,
            "started_at": _now().isoformat(timespec="seconds"),
            "status": "running",
        }
        path = output / "status.json"
        write_json(path, status)
        try:
            _execute(
                command,
                {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"},
                output / "train.log",
            )
        except BaseException as error:
            status["status"] = (
                "stopped" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
            )
            status["return_code"] = getattr(error, "returncode", getattr(error, "code", 1))
            if isinstance(error, subprocess.CalledProcessError):
                raise SystemExit(error.returncode) from error
            raise
        else:
            paused = end_step < config.training.loop.total_steps
            status.update(status="paused" if paused else "finished", return_code=0)
        finally:
            status["finished_at"] = _now().isoformat(timespec="seconds")
            write_json(path, status)


if __name__ == "__main__":
    main()
