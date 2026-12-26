"""保存 Route 2 运行计划，在独占锁内启动训练或恢复。"""

import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from zoneinfo import ZoneInfo

from latent_working_memory.devices import visible_devices
from latent_working_memory.v3_1_1.execution import stop_process
from latent_working_memory.v3_1_1.io import write_json
from latent_working_memory.v4_1.execution import run_lock
from ..config import load_config, merge_swanlab_tags, parse_swanlab_tag, save_config
from .checkpoint import checkpoint_file
from .train import add_execution_args, execution_end_step


def _now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def _execute(command, environment, log_path):
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    process, previous = None, {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupted)
        with log_path.open("a", encoding="utf-8") as log:
            invocation = "$ " + shlex.join(command) + "\n"
            print(invocation, end="", flush=True)
            log.write(invocation)
            log.flush()
            process = subprocess.Popen(
                command, env=environment, start_new_session=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", bufsize=1,
            )
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = process.wait()
    except BaseException:
        for signum in previous:
            signal.signal(signum, signal.SIG_IGN)
        if process is not None:
            stop_process(process)
        raise
    finally:
        if process is not None:
            process.stdout.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def _dat_config(strategy, stage_a_dir, world_size):
    """复用 CR8 mean-pool 模板，计算参数取 Baseline 实际运行值。"""
    configs = Path("configs/v3_3_1")
    if stage_a_dir is None:
        config = load_config(configs / "stage_a/cr8_mean-pool_r64_bs64_s1500.json")
        training = config.training
        checkpoint = (
            Path(training.run.output_root) / "mean-pool_cr8-r64-bs64-s1250_stage0_20261207"
            / "train/checkpoints/global_step_1250/state.pt"
        )
        compute = replace(config.compute, max_cached_expanded=8)
        training = replace(training, objective=replace(training.objective, dat_strategy=strategy))
    else:
        stage_a_dir = stage_a_dir.expanduser()
        source = load_config(stage_a_dir / "plan/config.json")
        if (
            source.stage != "stage_a" or source.training.objective.dat_strategy == "baseline"
            or source.training.loop.total_steps != 1500
        ):
            raise ValueError("--dat-stage-b-from requires a 1500-step DAT Stage A run")
        strategy = source.training.objective.dat_strategy
        checkpoint = stage_a_dir / "train/checkpoints/global_step_1500/state.pt"
        config = load_config(configs / "stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json")
        compute = replace(config.compute, encode_batch_size=80)
        training = config.training
        tags = merge_swanlab_tags(training.swanlab.tags, (f"dat:{strategy}",))
        training = replace(training, swanlab=replace(training.swanlab, tags=tags))

    loop = training.loop
    batch = world_size * loop.micro_batch_size * loop.gradient_accumulation_steps
    if batch != 64:
        raise ValueError(f"DAT {config.stage} requires global batch 64, got {batch}")
    run = replace(training.run, init_checkpoint=str(checkpoint))
    return replace(config, compute=compute, training=replace(training, run=run)), strategy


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
    tags = tuple(tag for tag in training.swanlab.tags if parse_swanlab_tag(tag)[0] != "comp-grad")
    training = replace(
        training,
        run=replace(training.run, run_id=None),
        objective=replace(training.objective, attribution_control="c1_frozen_comp"),
        swanlab=replace(training.swanlab, tags=tags),
    )
    return replace(config, training=training)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument(
        "--dat-stage-a", choices=("random", "mixed"),
        help="从共用的 Stage 0 第 1250 步启动双卡 DAT Stage A",
    )
    source.add_argument(
        "--dat-stage-b-from", type=Path, metavar="RUN_DIR",
        help="从指定 DAT Stage A 运行的第 1500 步启动四卡连续收益 Stage B",
    )
    source.add_argument(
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
    source.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint")
    add_execution_args(parser)
    args = parser.parse_args(argv)
    if args.resume != bool(args.checkpoint):
        parser.error("--resume and --checkpoint must be used together")
    if args.resume and (
        args.use_liger_rmsnorm
        or args.use_liger_swiglu
        or args.init_checkpoint
        or args.run_id
        or args.swanlab_group is not None
        or args.swanlab_tag
    ):
        parser.error("--resume uses the configuration from the existing plan")
    dat = args.dat_stage_a or args.dat_stage_b_from
    if (dat or args.c1_from) and (
        args.init_checkpoint or args.use_liger_rmsnorm or args.use_liger_swiglu
    ):
        parser.error("DAT and C-1 inherit the initialization and kernels from their training plans")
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
        if dat:
            config, strategy = _dat_config(args.dat_stage_a, args.dat_stage_b_from, len(devices))
        elif args.c1_from:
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
        if dat:
            variant = f"_dat-{strategy}" + variant
        elif args.c1_from:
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
                tags=merge_swanlab_tags(swanlab.tags, args.swanlab_tag),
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
        end_step = execution_end_step(config, args.stop_at_step)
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
