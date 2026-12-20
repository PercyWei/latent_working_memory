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
from .checkpoint import checkpoint_file, resume_checkpoint
from .data import MixedSampleCursor
from .dev import validate
from .tracking import TrainingProgress, format_duration, format_pools, tracking_run
from .writer_grad import validate_writer_probe, writer_gradients, writer_probe_samples


def add_execution_args(parser):
    parser.add_argument(
        "--stop-at-step", type=int, help="在指定的全局优化步验证、保存并暂停，沿用计划中的完整调度",
    )
    parser.add_argument(
        "--writer-grad-every", type=int, help="在初始化时和每隔指定优化步数记录固定样本的写入端分项梯度",
    )


def execution_end_step(config, stop_at_step, writer_grad_every):
    total = config.training.loop.total_steps
    if stop_at_step is not None and not 1 <= stop_at_step <= total:
        raise ValueError(f"--stop-at-step must be in [1, {total}]")
    if writer_grad_every is not None:
        validate_writer_probe(config, writer_grad_every)
    return total if stop_at_step is None else stop_at_step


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


def _load_plan(plan_dir, resume, checkpoint, init_checkpoint, stop_at_step, writer_grad_every):
    config = load_config(plan_dir / "config.json")
    run = config.training.run
    end_step = execution_end_step(config, stop_at_step, writer_grad_every)
    output_dir = plan_dir.parent / "train"
    if run.run_id is not None:
        run_dir = Path(run.output_root).expanduser().resolve() / run.run_id
        if plan_dir != run_dir / "plan":
            raise ValueError("training plan differs from its configured run directory")
    if resume != (checkpoint is not None) or (resume and init_checkpoint is not None):
        raise ValueError("use --resume with --checkpoint, or --init-checkpoint for a fresh stage")
    inherited = init_checkpoint or run.init_checkpoint
    if resume:
        checkpoint = resume_checkpoint(checkpoint, output_dir, stop_at_step)
    elif any(
        (output_dir / name).exists()
        for name in (
            "metrics.jsonl",
            "writer_gradients.jsonl",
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
    return config, checkpoint, end_step


def _initialize(config, output_dir, device, checkpoint, end_step, stack):
    loop = config.training.loop
    inherited = config.training.run.init_checkpoint
    setup_start = time.perf_counter()
    device = initialize_device(device)
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    is_primary = (not dist.is_initialized()) or dist.get_rank() == 0
    if is_primary:
        enc = config.model.encoding
        eff_batch = world_size * loop.micro_batch_size * loop.gradient_accumulation_steps
        print(
            f"[train] stage={config.stage} run={output_dir.parent.name} pooling={enc.pooling_type} "
            f"m={enc.num_coarse_tokens} world={world_size} eff_batch={eff_batch} "
            f"use_liger_rmsnorm={config.compute.use_liger_rmsnorm} "
            f"use_liger_swiglu={config.compute.use_liger_swiglu} "
            f"steps={loop.total_steps} end_step={end_step} out={output_dir}",
            flush=True,
        )
    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path, local_files_only=True
    )
    cursor = MixedSampleCursor(config, tokenizer)
    stack.callback(cursor.close)
    model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device=device)
    engine = TrainingEngine(model)
    set_seed((config.seed + engine.rank) % 2**32)
    if checkpoint is not None:
        engine.load_checkpoint(checkpoint, resume=True)
        saved_dir = output_dir / "checkpoints" / f"global_step_{engine.completed_steps}"
        if checkpoint != saved_dir / "state.pt":
            raise ValueError("checkpoint filename differs from its saved optimizer step")
        if engine.cursor_state is None or engine.cursor_state["step"] != engine.completed_steps:
            raise ValueError("checkpoint cursor does not match completed optimizer steps")
        cursor.load_state_dict(engine.cursor_state)
        engine.cursor_state = None
    elif inherited is not None:
        engine.load_checkpoint(checkpoint_file(inherited), resume=False)
    if is_primary:
        if config.training.continuous_gain:
            print("[train] continuous_gain: sampling QA by source and length", flush=True)
        elif config.training.online_gain:
            print("[train] online_gain: QA views sampled by length at training time", flush=True)
        elif counts := cursor.qa_counts():
            print(
                "[train] QA pools " + " ".join(
                    f"{key}={len(cursor.order[key]):,}" for key in sorted(counts)
                ), flush=True,
            )
        extra = (
            f" resumed={checkpoint.parent.name}"
            if checkpoint is not None
            else f" init={Path(inherited).parent.name}"
            if inherited is not None
            else ""
        )
        print(
            f"[train] ready: train({format_pools(cursor.train_pools)}) "
            f"dev({format_pools(cursor.dev_pools)}) "
            f"start_step={engine.completed_steps}/{loop.total_steps}{extra} "
            f"({time.perf_counter() - setup_start:.1f}s)",
            flush=True,
        )
    return engine, cursor, setup_start


def _step_resources(engine, started):
    """每一步记录各卡耗时和峰值显存各自的最大值。"""
    device = engine.device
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
    return resources


def train(
    plan_dir, device="cuda", resume=False, checkpoint=None, init_checkpoint=None,
    stop_at_step=None, writer_grad_every=None,
):
    """单进程可直接调用。多卡由 torchrun 设置 rank 并启动相同的函数。"""
    plan_dir = Path(plan_dir).expanduser().resolve()
    config, checkpoint, end_step = _load_plan(
        plan_dir, resume, checkpoint, init_checkpoint, stop_at_step, writer_grad_every,
    )
    output_dir = plan_dir.parent / "train"
    loop = config.training.loop
    with ExitStack() as stack:
        engine, cursor, setup_start = _initialize(config, output_dir, device, checkpoint, end_step, stack)
        model, device = engine.model, engine.device
        is_primary = engine.rank == 0
        if writer_grad_every is not None:
            writer_samples = writer_probe_samples(cursor, engine)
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
        if writer_grad_every is not None and not resume:
            writer_metrics = writer_gradients(engine, writer_samples)
            with _primary_io(engine) as primary:
                if primary:
                    record(0, writer_metrics=writer_metrics)

        if is_primary:
            progress = TrainingProgress(config, engine.completed_steps, end_step)
        while engine.completed_steps < end_step:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            prev_phase = model.stage0_phase
            started = time.perf_counter()
            scalars = engine.step(cursor.next_step(engine.world_size, engine.rank))
            diagnostics = {}
            if config.training.continuous_gain:
                diagnostics["train"] = scalars.pop("gain_diagnostics")
            step = engine.completed_steps
            writer_metrics = None
            if writer_grad_every is not None and step % writer_grad_every == 0:
                writer_metrics = writer_gradients(engine, writer_samples)
            resources = _step_resources(engine, started)
            if is_primary:
                values = progress.log_step(step, scalars, resources, prev_phase)

            final = step == end_step
            if cursor.dev_pools and (step % loop.dev_every == 0 or final):
                if is_primary:
                    print(
                        f"[dev] step {step}/{loop.total_steps} evaluating "
                        f"{format_pools(cursor.dev_pools)} ...",
                        flush=True,
                    )
                dev_started = time.perf_counter()
                dev_metrics = validate(model, step, cursor.dev_pools)
                if "gain_diagnostics" in dev_metrics:
                    diagnostics["dev"] = dev_metrics.pop("gain_diagnostics")
                if is_primary:
                    dev_elapsed = time.perf_counter() - dev_started
                    values.update(dev_metrics)
                    progress.log_validation(step, dev_metrics, dev_elapsed)

            with _primary_io(engine) as primary:
                if primary:
                    record(step, values, writer_metrics, diagnostics)
            if final or step % loop.save_every == 0:
                ckpt_started = time.perf_counter()
                checkpoint = engine.save_checkpoint(output_dir, cursor.state_dict() if is_primary else None)
                if is_primary:
                    print(
                        f"[ckpt] step {step}/{loop.total_steps} saved={checkpoint} "
                        f"({time.perf_counter() - ckpt_started:.1f}s)",
                        flush=True,
                    )

        summary = {
            "step": engine.completed_steps,
            "checkpoint": str(checkpoint),
            "output_dir": str(output_dir),
        }
        if counts := cursor.qa_counts():
            summary["qa_sample_counts"] = counts
        with _primary_io(engine) as primary:
            if primary:
                stack.close()
                finished = engine.completed_steps == loop.total_steps
                if finished:
                    write_json(output_dir / "summary.json", summary)
                print(
                    f"[train] {'done' if finished else 'paused'}: "
                    f"step={engine.completed_steps}/{loop.total_steps} "
                    f"ckpt={checkpoint} total={format_duration(time.perf_counter() - setup_start)}",
                    flush=True,
                )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--init-checkpoint")
    add_execution_args(parser)
    args = parser.parse_args(argv)
    try:
        return train(**vars(args))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
