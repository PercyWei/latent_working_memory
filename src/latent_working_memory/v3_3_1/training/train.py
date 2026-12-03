"""从已保存的计划训练，每个进程消费同一个全局游标的本地分片。"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, set_seed

from latent_working_memory.runtime import initialize_device
from latent_working_memory.v3_1_1.io import write_json
from ..config import load_config, save_config
from ..engine import TrainingEngine
from ..model import MemoryCoupledLatentLoopModel
from .data import MixedSampleCursor
from .dev import validate
from .tracking import tracking_run


def checkpoint_file(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "state.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


@contextmanager
def _primary_io(engine):
    """rank 0 的磁盘或跟踪错误须在所有进程进入下一次梯度归约前传达。"""
    if engine.world_size == 1:
        yield True
        return
    error = None
    try:
        yield engine.rank == 0
    except Exception as exc:
        error = exc
    status = [str(error) if error is not None else None]
    dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(f"primary training output failed: {status[0]}") from error


def train(plan_dir, device="cuda", resume=False, checkpoint=None, init_checkpoint=None):
    """单进程可直接调用。多卡由 torchrun 设置 rank 并启动相同的函数。"""
    plan_dir = Path(plan_dir).expanduser().resolve()
    config = load_config(plan_dir / "config.json")
    run, loop = config.training.run, config.training.loop
    output_dir = plan_dir.parent / "train"
    if run.run_id is not None:
        run_dir = Path(run.output_root).expanduser().resolve() / run.run_id
        if plan_dir != run_dir / "plan":
            raise ValueError("training plan differs from its configured run directory")
    if resume != (checkpoint is not None) or (resume and init_checkpoint is not None):
        raise ValueError("use --resume with --checkpoint, or --init-checkpoint for a fresh stage")
    inherited = init_checkpoint or run.init_checkpoint
    if resume:
        checkpoint = checkpoint_file(checkpoint)
        if checkpoint.parent.parent != output_dir / "checkpoints":
            raise ValueError("resume must use a checkpoint from the training plan's own run")
        steps = [
            int(p.parent.name.removeprefix("global_step_"))
            for p in checkpoint.parent.parent.glob("global_step_*/state.pt")
        ]
        if not steps or checkpoint.parent.name != f"global_step_{max(steps)}":
            raise ValueError("resume the latest complete checkpoint to preserve later steps")
    elif any(
        (output_dir / name).exists()
        for name in (
            "metrics.jsonl",
            "checkpoints",
            "summary.json",
            "swanlab.json",
        )
    ):
        raise FileExistsError(f"training results exist at {output_dir}; use --resume")
    elif config.stage != "stage0" and inherited is None:
        raise ValueError(f"{config.stage} requires an --init-checkpoint from its preceding stage")

    if init_checkpoint is not None:
        run = replace(run, init_checkpoint=str(checkpoint_file(init_checkpoint)))
        config = replace(config, training=replace(config.training, run=run))
    device = initialize_device(device)
    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path, local_files_only=True
    )
    cursor = MixedSampleCursor(config, tokenizer)
    model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device=device)
    engine = TrainingEngine(model, device)
    set_seed((config.seed + engine.rank) % 2**32)
    if resume:
        engine.load_checkpoint(checkpoint, resume=True)
        saved_dir = output_dir / "checkpoints" / f"global_step_{engine.completed_steps}"
        if checkpoint != saved_dir / "state.pt":
            raise ValueError("checkpoint filename differs from its saved optimizer step")
        if engine.cursor_state is None or engine.cursor_state["step"] != engine.completed_steps:
            raise ValueError("checkpoint cursor does not match completed optimizer steps")
        cursor.load_state_dict(engine.cursor_state)
    elif inherited is not None:
        engine.load_checkpoint(checkpoint_file(inherited), resume=False)

    with ExitStack() as stack:
        stack.callback(cursor.close)
        with _primary_io(engine) as primary:
            if primary:
                if init_checkpoint is not None:
                    save_config(config, plan_dir / "config.json")
                output_dir.mkdir(parents=True, exist_ok=True)
                record = stack.enter_context(
                    tracking_run(
                        config,
                        output_dir,
                        device,
                        engine.world_size,
                        engine.completed_steps if resume else None,
                    )
                )
        while engine.completed_steps < loop.total_steps:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            scalars = engine.step(cursor.next_step(engine.world_size, engine.rank))
            step = engine.completed_steps
            values = {f"train/{name}": value for name, value in scalars.items()}
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            resources = torch.tensor(
                [
                    time.perf_counter() - started,
                    torch.cuda.max_memory_allocated(device) / 1024**3
                    if device.type == "cuda"
                    else 0,
                ],
                dtype=torch.float64,
                device=device,
            )
            if engine.world_size > 1:
                dist.all_reduce(resources, op=dist.ReduceOp.MAX)
            values["resources/step_seconds"] = resources[0].item()
            if device.type == "cuda":
                values["resources/peak_memory_gib"] = resources[1].item()
            final = step == loop.total_steps
            if cursor.dev_pools and (step % loop.dev_every == 0 or final):
                values.update(validate(model, step, cursor.dev_pools))
            with _primary_io(engine) as primary:
                if primary:
                    record(step, values)
                    print(
                        f"step {step}/{loop.total_steps} loss={scalars['loss']:.5f}", flush=True
                    )
            if final or step % loop.save_every == 0:
                checkpoint = engine.save_checkpoint(output_dir, cursor.state_dict())

        summary = {
            "step": engine.completed_steps,
            "checkpoint": str(checkpoint),
            "output_dir": str(output_dir),
        }
        with _primary_io(engine) as primary:
            if primary:
                stack.close()
                write_json(output_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--init-checkpoint")
    args = parser.parse_args(argv)
    try:
        return train(**vars(args))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
