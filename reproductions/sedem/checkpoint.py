"""SeDeM 同阶段断点。只在完整写入后发布 checkpoint-N。"""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import torch
from torch import distributed as dist

from reproductions.tracking import capture_rng, restore_rng
from .modeling import load_trainable_weights


def _checkpoints(output_dir, stage):
    files = ("selector.safetensors", "selector_config.json") if stage == "selector" else (
        "model.safetensors", "sedem_config.json",
    )
    paths = [
        path for path in output_dir.glob("checkpoint-*")
        if re.fullmatch(r"checkpoint-[0-9]+", path.name) and not path.is_symlink()
        and all((path / f).is_file() for f in (*files, "training_state.pt"))
    ]
    return sorted(paths, key=lambda p: int(p.name.removeprefix("checkpoint-")))


def _run_config(args, settings):
    config = {k: v for k, v in settings.items() if k not in ("save_steps", "save_total_limit")}
    config["swanlab_mode"] = args.swanlab_mode
    if args.swanlab_mode != "disabled":
        config["swanlab_id"] = json.loads((args.output_dir / "swanlab.json").read_text())["id"]
    return config


def save_checkpoint(objective, weights, optimizer, settings, step, elapsed, rank, device):
    args = objective.args
    # 短窗起点和 Selector 计数都由本 rank 处理的样本决定。
    local = {"rng": capture_rng(device)}
    if args.stage == "selector":
        local["all_positive_samples"] = objective.all_positive_samples
    ranks = [local] * settings["world_size"]
    if len(ranks) > 1:
        dist.all_gather_object(ranks, local)
    if rank == 0:
        dest = args.output_dir / f"checkpoint-{step}"
        with TemporaryDirectory(dir=args.output_dir, prefix=f".{dest.name}-") as directory:
            staging = Path(directory)
            objective.save(staging, weights)
            torch.save({
                "step": step, "elapsed_seconds": elapsed, "ranks": ranks,
                "config": _run_config(args, settings), "param_names": list(weights),
                "optimizer": optimizer.state_dict(),
            }, staging / "training_state.pt")
            staging.rename(dest)
        for old in _checkpoints(args.output_dir, args.stage)[:-args.save_total_limit]:
            shutil.rmtree(old)
        print(f"saved checkpoint={dest}")
    if len(ranks) > 1:
        dist.barrier()


@torch.no_grad()
def restore_checkpoint(objective, trainable, weights, optimizer, settings, rank, device):
    args = objective.args
    paths = _checkpoints(args.output_dir, args.stage)
    if not paths:
        raise FileNotFoundError(f"no complete SeDeM checkpoint in {args.output_dir}")
    path = paths[-1]
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=True)
    step = state["step"]
    if path.name != f"checkpoint-{step}" or not 0 < step < settings["steps"]:
        raise ValueError(f"inconsistent SeDeM checkpoint step: {path}")
    if state["config"] != _run_config(args, settings) or state["param_names"] != list(weights):
        raise ValueError(f"training configuration or parameters differ from {path}")
    # 直接写入 AdamW 持有的 FP32 主权重，不能先经 BF16 模型加载。
    filename = "selector.safetensors" if args.stage == "selector" else "model.safetensors"
    load_trainable_weights(path / filename, weights)
    if weights is not trainable:
        for name, p in trainable.items():
            p.copy_(weights[name])
    optimizer.load_state_dict(state["optimizer"])
    local = state["ranks"][rank]
    if args.stage == "selector":
        objective.all_positive_samples = local["all_positive_samples"]
    restore_rng(local["rng"], device)
    return step, state["elapsed_seconds"]


@contextmanager
def open_metrics(path, start_step):
    if start_step:
        # 每个优化器步只写一行。保留已提交前缀，丢弃断点之后的记录和残行。
        with path.open("r+b") as stream:
            for step in range(1, start_step + 1):
                row = stream.readline()
                if not row.endswith(b"\n") or json.loads(row)["step"] != step:
                    raise ValueError(f"missing or inconsistent step {step} in {path}")
            stream.truncate(stream.tell())
    with path.open("a" if start_step else "x", encoding="utf-8") as stream:
        yield stream
