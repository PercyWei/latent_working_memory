"""按 optimizer step 提交本地标量并续接同一个 SwanLab run。"""

from contextlib import ExitStack, contextmanager
import fcntl
import json
import os

import swanlab

from latent_working_memory.runtime import capture_rng, restore_rng
from latent_working_memory.tracking_credentials import swanlab_api_key
from latent_working_memory.v3_1_1.io import write_json

from ..config import config_to_dict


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
                        group=settings.group,
                        job_type="train",
                        tags=sorted(
                            {
                                "scope:main",
                                "method:memory-coupled-latent-loop",
                                f"stage:{config.stage}",
                                *settings.tags,
                            }
                        ),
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
