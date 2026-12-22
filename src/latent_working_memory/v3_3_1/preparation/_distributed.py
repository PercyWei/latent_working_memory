"""QA 数据准备共用的分片路径与多卡调度。"""

import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.distributed as dist

from benchmarks.qa_extension import separate_output
from latent_working_memory.devices import visible_devices


def shard_output(input_path, output_path, shard_index, num_shards):
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0,num_shards)")
    output = Path(output_path)
    separate_output(output, [input_path])
    if num_shards > 1:
        output = output.with_name(
            f"{output.stem}.{shard_index:05d}-of-{num_shards:05d}{output.suffix}"
        )
        separate_output(output, [input_path])
    return output.resolve()


def launch_shards(args, module, argv):
    if torch.device(args.device).type != "cuda":
        return False
    devices = visible_devices()
    allowed = {
        value.strip() for value in os.environ.get("LWM_ALLOWED_PHYSICAL_GPUS", "0,1").split(",")
        if value.strip()
    }
    if not set(devices) <= allowed:
        raise ValueError(f"use physical GPUs from {sorted(allowed)} for this project")
    if (
        os.environ.get("WORLD_SIZE") is None
        and (args.shard_index, args.num_shards) == (0, 1)
        and len(devices) > 1
    ):
        forwarded = sys.argv[1:] if argv is None else list(argv)
        subprocess.run(
            [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                f"--nproc-per-node={len(devices)}", "-m", module, *forwarded,
            ],
            check=True,
        )
        return True
    return False


def shard_rank(args):
    index, count = args.shard_index, args.num_shards
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if distributed:
        if (index, count) != (0, 1):
            raise ValueError("torchrun sets the shard index and count")
        index, count = dist.get_rank(), dist.get_world_size()
    return index, count, distributed


def merge_distributed_shards(path, output, index, count, device, merge):
    paths = [None] * count
    if device.type == "cuda":
        torch.cuda.empty_cache()
    dist.all_gather_object(paths, str(path))
    if index == 0:
        merge(paths, output)
    return output
