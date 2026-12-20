"""训练 checkpoint 的原子保存、同阶段续训和跨阶段权重继承。"""

from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist

from latent_working_memory.runtime import restore_rng

from ..config import config_from_dict, config_to_dict
from .schedule import gate_temperature, stage0_phase


def checkpoint_file(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "state.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _completed_checkpoints(directory):
    return sorted(
        directory.glob("global_step_*/state.pt"),
        key=lambda path: int(path.parent.name.removeprefix("global_step_")),
    )


def resume_checkpoint(path, output_dir, stop_at_step):
    path = checkpoint_file(path)
    directory = output_dir / "checkpoints"
    if path.parent.parent != directory:
        raise ValueError("resume must use a checkpoint from the training plan's own run")
    completed = _completed_checkpoints(directory)
    step = int(completed[-1].parent.name.removeprefix("global_step_")) if completed else None
    if step is None or path.parent.name != f"global_step_{step}":
        raise ValueError("resume the latest complete checkpoint to preserve later steps")
    if stop_at_step is not None and stop_at_step <= step:
        raise ValueError("--stop-at-step must exceed the resumed checkpoint step")
    return path


def commit_checkpoint(engine, output_dir, cursor_state, rng_states):
    """由 rank 0 原子提交并按保留数量清理，所有进程确认提交结果。"""
    directory = Path(output_dir) / "checkpoints"
    path = directory / f"global_step_{engine.completed_steps}" / "state.pt"
    error = None
    if engine.rank == 0:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            state = {
                "config": config_to_dict(engine.model.config),
                "step": engine.completed_steps,
                "cursor_state": cursor_state,
                "model": engine.model.trainable_state_dict(),
                "optimizer": engine.optimizer.state_dict(),
                "scheduler": engine.scheduler.state_dict(),
                "rng": rng_states,
            }
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temporary = Path(tmp.name)
            try:
                torch.save(state, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            completed = _completed_checkpoints(directory)
            for old in completed[:-engine.config.training.loop.save_total_limit]:
                shutil.rmtree(old.parent)
        except Exception as exc:
            error = exc
    status = [str(error) if error is not None else None]
    if engine.world_size > 1:
        dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(f"failed to save {path}: {status[0]}") from error
    return path


def read_checkpoint(path, config):
    state = torch.load(path, map_location="cpu", weights_only=False)
    fields = {"config", "step", "cursor_state", "model", "optimizer", "scheduler", "rng"}
    if set(state) != fields:
        raise ValueError("invalid memory-coupled loop checkpoint fields")
    saved = config_from_dict(state["config"])
    if saved.model_name_or_path != config.model_name_or_path:
        raise ValueError("checkpoint backbone differs")
    return state, saved


def initialize_from_stage(engine, state, saved):
    """只继承前一阶段已有的参数。新模块沿用当前阶段的初始化。"""
    model, config = engine.model, engine.config
    source, target = saved.stage, config.stage
    predecessors = {
        "stage0": (), "stage_a": ("stage0",), "stage_b": ("stage_a",),
        "stage_b_explicit": ("stage_a",), "stage_c": ("stage_b", "stage_b_explicit"),
    }
    if engine.completed_steps or source not in predecessors[target]:
        raise ValueError(f"cannot initialize {target} from {source}")

    if target == "stage_c" and saved.training.continuous_gain != config.training.continuous_gain:
        raise ValueError("continuous_gain Stage B and Stage C must be paired")
    if target == "stage_c" and config.training.online_gain and not saved.training.online_gain:
        raise ValueError("online_gain Stage C requires an online_gain Stage B checkpoint")

    saved_model, target_model = saved.model, config.model
    saved_lora, target_lora = saved_model.lora, target_model.lora
    saved_wrapping, target_wrapping = saved_model.wrapping, target_model.wrapping
    if (
        saved_model.encoding != target_model.encoding
        or saved_wrapping.wrap_coarse != target_wrapping.wrap_coarse
        or saved_wrapping.wrap_memory != target_wrapping.wrap_memory
        or saved_lora.target_modules != target_lora.target_modules
        or replace(saved_lora.encoder, dropout=target_lora.encoder.dropout) != target_lora.encoder
        or (source != "stage0" and (
            saved_wrapping != target_wrapping
            or replace(saved_lora.decoder, dropout=target_lora.decoder.dropout) != target_lora.decoder
        ))
        or (source == "stage_b" and (
            saved_model.expansion.structural_key() != target_model.expansion.structural_key()
        ))
    ):
        raise ValueError("checkpoint inherited method configuration differs")

    groups = model.module_parameters()
    added = []
    if source == "stage0":
        added = groups["m5"] + [
            p for name, p in model.m4.named_parameters()
            if name in {"fine_start", "fine_end", "sink"}
        ]
    elif source in ("stage_a", "stage_b_explicit") and model._has_latent_controller:
        added = [p for name in ("m6", "m7", "m8", "m9") for p in groups[name]]
    allowed_missing = set()
    if added:
        added_ids = {id(p) for p in added}
        allowed_missing = {
            name for name, p in model._method_parameters().items() if id(p) in added_ids
        }
    model.load_trainable_state_dict(state["model"], allowed_missing_keys=allowed_missing)


def resume_training(engine, state, saved):
    """按原阶段恢复模型、游标、优化器、调度器及每个 rank 的随机流。"""
    if saved != engine.config or len(state["rng"]) != engine.world_size:
        raise ValueError("resuming requires the same experiment config and world size")
    engine.model.load_trainable_state_dict(state["model"])
    engine.completed_steps = state["step"]
    engine.cursor_state = state["cursor_state"]
    # checkpoint 对应刚完成的更新，下一次 step 才能切换优化器阶段。
    training = engine.config.training
    last_step = max(0, engine.completed_steps - 1)
    if engine.config.stage == "stage0":
        phase = stage0_phase(training, last_step)
        if engine.model.stage0_phase != phase:
            engine._configure_optimizer(phase)
    if engine.config.stage == "stage_c" and training.objective.use_soft_gate:
        engine.model.gate_temperature = gate_temperature(training, last_step)
    engine.optimizer.load_state_dict(state["optimizer"])
    engine.scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"][engine.rank], engine.device)
