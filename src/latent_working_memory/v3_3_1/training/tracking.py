"""训练进度与剩余时间估计，按优化步记录本地指标并续接同一个 SwanLab run。"""

from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
import time

import swanlab

from latent_working_memory.runtime import capture_rng, restore_rng
from latent_working_memory.tracking_credentials import swanlab_api_key
from latent_working_memory.v3_1_1.io import write_json

from ..config import config_to_dict, merge_swanlab_tags

_FINE_PREFILL_TAGS = {"independent": "indep", "s_independent": "s-indep", "s_chain": "s-chain"}


def default_swanlab_group(config) -> str:
    return {
        "stage0": "shared_stage-0",
        "stage_a": "inplace-loop_stage-a",
        "stage_b": "inplace-loop_stage-b",
        "stage_b_explicit": "explicit-loop_stage-b",
        "stage_c": "inplace-loop_stage-c",
    }[config.stage]


def resolve_swanlab_group(config) -> str:
    return config.training.swanlab.group or default_swanlab_group(config)


def default_swanlab_tags(config) -> tuple[str, ...]:
    stage = config.stage
    objective = config.training.objective
    tags = []
    if stage != "stage_c":
        pooling = config.model.encoding.pooling_type.replace("_", "-")
        tags.append(f"pooling:{pooling}")
    if stage == "stage_a":
        strategy = objective.dat_strategy
        tags.append("dat:none" if strategy == "baseline" else f"dat:{strategy}")
    elif stage in ("stage_b", "stage_b_explicit"):
        tags.append("dat:none")

    if stage in ("stage_b", "stage_c"):
        if config.training.online_gain:
            halt = "cont-gain" if config.training.continuous_gain else "binary-gain"
        else:
            halt = "coverage"
        expansion = config.model.expansion
        if expansion.router_type == "similarity":
            router = "sim"
        else:
            aggregation = "log" if expansion.router_aggregation == "logsumexp" else "linear"
            loss = "or" if objective.router_loss == "or_nll" else "kl"
            router = f"{aggregation}-{loss}"
        tags.extend((f"halt:{halt}", f"router:{router}"))

    if stage == "stage_c":
        tags.append("ans-view:soft-gate" if objective.use_soft_gate else "ans-view:hard")
    if stage != "stage0":
        answer = config.model.fine_prefill_answer
        loop = config.model.fine_prefill_loop or answer
        prefill = _FINE_PREFILL_TAGS[loop]
        if loop != answer:
            prefill += f"_{_FINE_PREFILL_TAGS[answer]}"
        tags.append(f"fine-prefill:{prefill}")
    if stage == "stage_c":
        control = objective.attribution_control
        comp_grad = {
            "c1_frozen_comp": "frozen",
            "full": "partial",
            "dense": "dense",
            "dense_hard": "dense",
            "c2_no_route_grad": "no-decision",
            "no_route_kl": "no-route-kl",
        }.get(control, control.replace("_", "-"))
        tags.append(f"comp-grad:{comp_grad}")
    return tuple(tags)


def resolve_swanlab_tags(config) -> list[str]:
    return list(merge_swanlab_tags(default_swanlab_tags(config), config.training.swanlab.tags))


def format_duration(seconds):
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def format_pools(pools):
    return " ".join(f"{name}={len(pool.offsets):,}" for name, pool in pools.items()) or "none"


class TrainingProgress:
    """主进程按本段实际训练和验证耗时估计剩余时间。"""

    def __init__(self, config, start_step, end_step):
        self.config = config
        self.start_step = start_step
        self.end_step = end_step
        self.run_start = time.perf_counter()
        self.step_time_total = self.dev_time_total = 0.0
        self.dev_runs = 0

    def log_step(self, step, scalars, resources, prev_phase):
        config = self.config
        loop = config.training.loop
        step_s, mem_gib = resources.tolist()
        values = {f"train/{name}": value for name, value in scalars.items()}
        values["resources/step_seconds"] = step_s
        if resources.device.type == "cuda":
            values["resources/peak_memory_gib"] = mem_gib
        self.step_time_total += step_s
        rem_steps = self.end_step - step
        eta = self.step_time_total / (step - self.start_step) * rem_steps
        if self.dev_runs and rem_steps:
            # 本段最后一步必定验证，整除 dev_every 时只计一次。
            rem_devs = (self.end_step - 1) // loop.dev_every - step // loop.dev_every + 1
            eta += self.dev_time_total / self.dev_runs * rem_devs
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
        mem_part = f" mem={mem_gib:.2f}GiB" if resources.device.type == "cuda" else ""
        print(
            f"[train] step {step}/{loop.total_steps} ({100 * step / loop.total_steps:.1f}%)"
            f"{phase_part} loss={scalars['loss']:.5f}{split_part} step={step_s:.1f}s{mem_part} "
            f"elapsed={format_duration(time.perf_counter() - self.run_start)} "
            f"eta={format_duration(eta)}",
            flush=True,
        )
        return values

    def log_validation(self, step, dev_metrics, dev_elapsed):
        self.dev_time_total += dev_elapsed
        self.dev_runs += 1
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
            f"[dev] step {step}/{self.config.training.loop.total_steps} "
            f"{' '.join(summary_parts)} ({dev_elapsed:.1f}s)",
            flush=True,
        )


def _restore_metrics(path, checkpoint_step, required_key="train/loss"):
    """核对 checkpoint 之前的记录，再原子截去其后的完整或部分行。"""
    with path.open("r+b") as stream:
        for step in range(1, checkpoint_step + 1):
            line = stream.readline()
            if not line.endswith(b"\n"):
                raise ValueError(f"incomplete metrics at checkpoint step {step}")
            row = json.loads(line)
            if row["step"] != step or required_key not in row:
                raise ValueError(f"missing training metrics at step {step}")
        stream.truncate(stream.tell())
        os.fsync(stream.fileno())


def _append_metrics(stream, step, values):
    row = json.dumps({"step": step, **values}, allow_nan=False).encode() + b"\n"
    if stream.write(row) != len(row):
        raise OSError("incomplete training metric write")
    os.fsync(stream.fileno())


@contextmanager
def tracking_run(config, output_dir, device, world_size, resume_step=None):
    """仅由 rank 0 打开。每条 JSONL 用一次 O_APPEND 写入，在保存 checkpoint 前落盘。"""
    settings = config.training.swanlab
    loop = config.training.loop
    metrics = output_dir / "metrics.jsonl"
    gains = output_dir / "gain_diagnostics.jsonl"
    gradients = output_dir / "writer_gradients.jsonl"
    if resume_step is not None:
        _restore_metrics(metrics, resume_step)
        if config.training.continuous_gain:
            _restore_metrics(gains, resume_step, "train")
        # 梯度诊断仅在指定步追加，恢复时即使关闭诊断也须截去未提交的尾部。
        if gradients.exists():
            with gradients.open("r+b") as stream:
                offset = 0
                for line in stream:
                    if not line.endswith(b"\n") or json.loads(line)["step"] > resume_step:
                        stream.truncate(offset)
                        os.fsync(stream.fileno())
                        break
                    offset += len(line)
    with ExitStack() as stack:
        run = None
        if settings.tracking:
            lock = stack.enter_context((output_dir / ".swanlab-publish.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = output_dir / "swanlab.json"
            identity = (
                json.loads(path.read_text(encoding="utf-8")) if resume_step is not None else {}
            )
            workspace = None
            if identity:
                location, run_id = identity["url"].split("/@", 1)[1].split("/runs/", 1)
                workspace, project = location.split("/")
                if project != settings.project or run_id != identity["id"]:
                    raise ValueError("saved SwanLab identity differs from the training project")
            rng = capture_rng(device)
            try:
                run = stack.enter_context(
                    swanlab.init(
                        project=settings.project,
                        workspace=workspace,
                        name=None if identity else output_dir.parent.name,
                        group=None if identity else resolve_swanlab_group(config),
                        job_type=None if identity else "train",
                        tags=None if identity else resolve_swanlab_tags(config),
                        config=None
                        if identity
                        else {
                            **config_to_dict(config),
                            "world_size": world_size,
                            "effective_batch_size": world_size
                            * loop.micro_batch_size
                            * loop.gradient_accumulation_steps,
                        },
                        mode="online",
                        public=False,
                        log_dir=str(output_dir / "swanlab"),
                        id=identity.get("id"),
                        resume="must" if identity else "never",
                        settings=swanlab.Settings(
                            api_key=swanlab_api_key(),
                            interactive=False,
                            terminal={"proxy_type": "none"},
                            probe={"git": False, "monitor": False},
                        ),
                    )
                )
                for prefix in ("train", "dev", "resources", "write", "route", "read", "halt"):
                    section = prefix if prefix in {"train", "resources"} else "dev"
                    run.define_metric(f"{prefix}/*", x_axis="_step", section_name=section)
                if not identity:
                    write_json(path, {"id": run.id, "url": run.url})
            finally:
                restore_rng(rng, device)

        stream = stack.enter_context(
            metrics.open("xb" if resume_step is None else "ab", buffering=0)
        )

        if config.training.continuous_gain:
            gain_stream = stack.enter_context(gains.open("xb" if resume_step is None else "ab", buffering=0))

        def record(step, values=None, writer_metrics=None, diagnostics=None):
            if writer_metrics is not None:
                with gradients.open("ab", buffering=0) as output:
                    _append_metrics(output, step, writer_metrics)
            if values is None:
                return
            if diagnostics:
                _append_metrics(gain_stream, step, diagnostics)
            _append_metrics(stream, step, values)
            if run is not None:
                rng = capture_rng(device)
                try:
                    run.log(values, step=step)
                finally:
                    restore_rng(rng, device)

        yield record
