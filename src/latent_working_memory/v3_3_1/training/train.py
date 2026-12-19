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
from .writer_grad import writer_gradients, writer_probe_samples


def _fmt_duration(seconds):
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _format_pools(pools):
    return " ".join(f"{name}={len(pool.offsets):,}" for name, pool in pools.items()) or "none"


def checkpoint_file(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "state.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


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
        if writer_grad_every <= 0:
            raise ValueError("--writer-grad-every must be positive")
        if config.training.online_gain:
            raise ValueError("--writer-grad-every uses the offline Stage C attribution probe")
        model = config.model
        if (
            config.stage != "stage_c"
            or config.training.objective.attribution_control not in {
                "full", "c2_no_route_grad", "no_route_kl", "dense", "dense_hard",
            }
            or model.encoding.pooling_type != "mean_pool"
            or model.encoding.mask_type != "chunk_independent"
            or model.lora.encoder.dropout != 0
        ):
            raise ValueError(
                "--writer-grad-every requires Stage C full, c2_no_route_grad, no_route_kl, dense or dense_hard with "
                "mean_pool, chunk_independent and zero encoder dropout"
            )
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


def train(
    plan_dir, device="cuda", resume=False, checkpoint=None, init_checkpoint=None,
    stop_at_step=None, writer_grad_every=None,
):
    """单进程可直接调用。多卡由 torchrun 设置 rank 并启动相同的函数。"""
    plan_dir = Path(plan_dir).expanduser().resolve()
    config = load_config(plan_dir / "config.json")
    run, loop = config.training.run, config.training.loop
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
        checkpoint = checkpoint_file(checkpoint)
        if checkpoint.parent.parent != output_dir / "checkpoints":
            raise ValueError("resume must use a checkpoint from the training plan's own run")
        steps = [
            int(p.parent.name.removeprefix("global_step_"))
            for p in checkpoint.parent.parent.glob("global_step_*/state.pt")
        ]
        if not steps or checkpoint.parent.name != f"global_step_{max(steps)}":
            raise ValueError("resume the latest complete checkpoint to preserve later steps")
        if stop_at_step is not None and stop_at_step <= max(steps):
            raise ValueError("--stop-at-step must exceed the resumed checkpoint step")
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
    setup_start = time.perf_counter()
    device = initialize_device(device)
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    is_primary = (not dist.is_initialized()) or dist.get_rank() == 0
    if is_primary:
        enc = config.model.encoding
        eff_batch = world_size * loop.micro_batch_size * loop.gradient_accumulation_steps
        print(
            f"[train] stage={config.stage} run={plan_dir.parent.name} pooling={enc.pooling_type} "
            f"m={enc.num_coarse_tokens} world={world_size} eff_batch={eff_batch} "
            f"steps={loop.total_steps} end_step={end_step} out={output_dir}",
            flush=True,
        )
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
            if resume
            else f" init={Path(inherited).parent.name}"
            if inherited is not None
            else ""
        )
        print(
            f"[train] ready: train({_format_pools(cursor.train_pools)}) "
            f"dev({_format_pools(cursor.dev_pools)}) "
            f"start_step={engine.completed_steps}/{loop.total_steps}{extra} "
            f"({time.perf_counter() - setup_start:.1f}s)",
            flush=True,
        )

    with ExitStack() as stack:
        stack.callback(cursor.close)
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
        run_start = time.perf_counter()
        start_step = engine.completed_steps
        step_time_total = dev_time_total = 0.0
        dev_runs = 0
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
            step_s = resources[0].item()
            values["resources/step_seconds"] = step_s
            mem_gib = resources[1].item() if device.type == "cuda" else None
            if mem_gib is not None:
                values["resources/peak_memory_gib"] = mem_gib
            step_time_total += step_s
            avg_step = step_time_total / (step - start_step)
            rem_steps = end_step - step
            rem_devs = (
                sum(
                    1
                    for s in range(step + 1, end_step + 1)
                    if s % loop.dev_every == 0 or s == end_step
                )
                if cursor.dev_pools
                else 0
            )
            eta = avg_step * rem_steps + (dev_time_total / dev_runs * rem_devs if dev_runs else 0.0)
            if is_primary:
                if config.stage == "stage0" and prev_phase == 1 and scalars.get("stage0_phase") == 2:
                    print(
                        f"[train] stage0 phase 1 -> 2 (unfroze encoder LoRA, "
                        f"max_tokens={config.training.objective.phase2_max_tokens})",
                        flush=True,
                    )
                phase_part = (
                    f" phase={int(scalars['stage0_phase'])}" if "stage0_phase" in scalars else ""
                )
                split_part = "".join(
                    f" {label}={scalars[key]:.4f}"
                    for key, label in (("ntp_loss", "ntp"), ("ae_loss", "ae"))
                    if key in scalars
                )
                mem_part = f" mem={mem_gib:.2f}GiB" if mem_gib is not None else ""
                print(
                    f"[train] step {step}/{loop.total_steps} ({100 * step / loop.total_steps:.1f}%)"
                    f"{phase_part} loss={scalars['loss']:.5f}{split_part} step={step_s:.1f}s{mem_part} "
                    f"elapsed={_fmt_duration(time.perf_counter() - run_start)} "
                    f"eta={_fmt_duration(eta)}",
                    flush=True,
                )
            final = step == end_step
            if cursor.dev_pools and (step % loop.dev_every == 0 or final):
                if is_primary:
                    print(
                        f"[dev] step {step}/{loop.total_steps} evaluating "
                        f"{_format_pools(cursor.dev_pools)} ...",
                        flush=True,
                    )
                dev_started = time.perf_counter()
                dev_metrics = validate(model, step, cursor.dev_pools)
                if "gain_diagnostics" in dev_metrics:
                    diagnostics["dev"] = dev_metrics.pop("gain_diagnostics")
                dev_elapsed = time.perf_counter() - dev_started
                values.update(dev_metrics)
                dev_time_total += dev_elapsed
                dev_runs += 1
                if is_primary:
                    summary_parts = [
                        f"{label}={dev_metrics[key]:.4f}"
                        for key, label in (
                            ("dev/loss", "loss"),
                            ("write/coarse_effective_rank", "rank"),
                            ("write/inter_chunk_cos", "cos"),
                            ("dev/em", "em"),
                            ("dev/f1", "f1"),
                            ("read/ecr", "ecr"),
                        )
                        if key in dev_metrics
                    ]
                    print(
                        f"[dev] step {step}/{loop.total_steps} "
                        f"{' '.join(summary_parts)} ({dev_elapsed:.1f}s)",
                        flush=True,
                    )
            with _primary_io(engine) as primary:
                if primary:
                    record(step, values, writer_metrics, diagnostics)
            if final or step % loop.save_every == 0:
                ckpt_started = time.perf_counter()
                checkpoint = engine.save_checkpoint(output_dir, cursor.state_dict())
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
                    f"ckpt={checkpoint} total={_fmt_duration(time.perf_counter() - setup_start)}",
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
