"""独立 LM 与 QA 评估共用的 checkpoint、产物和设备处理。"""

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from benchmarks.qa_extension import separate_output
from latent_working_memory.devices import visible_devices
from latent_working_memory.runtime import initialize_device
from latent_working_memory.v4_1.execution import evaluation_lock, run_lock

from ..config import config_from_dict
from ..model import MemoryCoupledLatentLoopModel


_CHECKPOINT_STEP = re.compile(r"global_step_(\d+)")


def resolve_checkpoint(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.name == "state.pt" and path.is_file():
        return path.resolve()
    if _CHECKPOINT_STEP.fullmatch(path.name) and (path / "state.pt").is_file():
        return (path / "state.pt").resolve()
    candidates = []
    for directory in (path / "checkpoints", path / "train" / "checkpoints"):
        for candidate in directory.glob("global_step_*/state.pt"):
            if (match := _CHECKPOINT_STEP.fullmatch(candidate.parent.name)) and candidate.is_file():
                candidates.append((int(match[1]), candidate))
    if not candidates:
        raise FileNotFoundError(f"no checkpoint state.pt found at {path}")
    return max(candidates, key=lambda item: item[0])[1].resolve()


def validate_output_id(output_id: str) -> str:
    if (
        not output_id or output_id != output_id.strip() or output_id in {".", ".."}
        or any(char in output_id for char in ("/", "\\", "\0"))
        or Path(output_id).name != output_id
    ):
        raise ValueError(f"output-id must be a single directory name: {output_id!r}")
    return output_id


@dataclass(frozen=True)
class OutputTarget:
    output: Path
    source_run_dir: Path | None
    lock_run_dir: Path
    step_key: str


def resolve_output_target(
    checkpoint: Path, output_id: str, output_root: str | Path | None = None,
) -> OutputTarget:
    checkpoint = Path(checkpoint).expanduser().resolve()
    output_id = validate_output_id(output_id)
    root = Path(output_root).expanduser().resolve() if output_root is not None else None
    step_dir = checkpoint.parent.name
    if (
        checkpoint.name == "state.pt"
        and _CHECKPOINT_STEP.fullmatch(step_dir)
        and checkpoint.parents[1].name == "checkpoints"
    ):
        source_run_dir = checkpoint.parents[2]
        if source_run_dir.name == "train":
            source_run_dir = source_run_dir.parent
        target_run_dir = source_run_dir if root is None else root / source_run_dir.name
        return OutputTarget(
            target_run_dir / "eval" / step_dir / output_id, source_run_dir, target_run_dir, step_dir,
        )

    checkpoint_name = step_dir if checkpoint.name == "state.pt" else checkpoint.stem
    eval_dir = (Path("artifacts/v3-3-1").resolve() if root is None else root) / "eval"
    return OutputTarget(eval_dir / checkpoint_name / output_id, None, eval_dir, checkpoint_name)


def ensure_safe_output(output: Path, inputs: Sequence[Path], overwrite: bool) -> None:
    resolved = output.resolve()
    for path in inputs:
        input_path = path.resolve()
        if resolved == input_path or resolved in input_path.parents:
            raise ValueError(f"evaluation output contains an input: {output} -> {path}")
        if input_path.is_dir() and input_path in resolved.parents:
            raise ValueError(f"evaluation output is inside an input directory: {output} -> {path}")
    for filename in ("summary.json", "details.jsonl", "qualitative.md"):
        separate_output(output / filename, inputs)
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"evaluation output must be a directory: {output}")
        if not overwrite and any(output.iterdir()):
            raise FileExistsError(
                f"evaluation output already exists: {output}; pass --overwrite or specify --output-id"
            )


def prepare_output_dir(output: Path, inputs: Sequence[Path], overwrite: bool) -> None:
    ensure_safe_output(output, inputs, overwrite)
    if overwrite and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


@contextmanager
def acquire_eval_locks(target: OutputTarget, output_id: str):
    if os.environ.get("_LWM_EVAL_LOCKED") == "1":
        yield
        return
    with ExitStack() as stack:
        if target.source_run_dir is not None:
            stack.enter_context(run_lock(target.source_run_dir, exclusive=False))
        stack.enter_context(evaluation_lock(target.lock_run_dir, target.step_key, output_id))
        yield


def add_common_arguments(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-id")
    parser.add_argument("--output-root")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cuda")


def run_distributed_evaluation(
    args, module_name, argv, checkpoint, data_path, output_id, evaluate_fn, allow_directory=False,
) -> Path:
    if allow_directory:
        if not data_path.is_dir():
            raise FileNotFoundError(f"evaluation data directory not found: {data_path}")
    elif not data_path.is_file():
        raise FileNotFoundError(f"evaluation data file not found: {data_path}")
    target = resolve_output_target(checkpoint, output_id, args.output_root)
    inputs = [checkpoint, data_path]
    ensure_safe_output(target.output, inputs, args.overwrite)

    with acquire_eval_locks(target, output_id):
        ensure_safe_output(target.output, inputs, args.overwrite)
        # 子进程必须沿用父进程已加锁的 checkpoint 步数。
        forwarded = sys.argv[1:] if argv is None else list(argv)
        run_on_devices(
            args.device, module_name, [*forwarded, "--checkpoint", str(checkpoint)],
            lambda device: evaluate_fn(args, checkpoint, data_path, target.output, output_id, device),
        )
    return target.output


def run_on_devices(device_name, module_name, argv, evaluate):
    """由持锁父进程发起单进程推理或 torchrun，多卡子进程只执行本地分片。"""
    devices = []
    if torch.device(device_name).type == "cuda":
        devices = visible_devices()
        allowed = {value.strip() for value in os.environ.get("LWM_ALLOWED_PHYSICAL_GPUS", "0,1").split(",")}
        if not set(devices) <= allowed:
            raise ValueError(f"use physical GPUs from {sorted(allowed)} for this project")

    if len(devices) > 1 and os.environ.get("WORLD_SIZE") is None:
        subprocess.run(
            [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                f"--nproc-per-node={len(devices)}", "-m", module_name, *argv,
            ],
            check=True,
            env={**os.environ, "_LWM_EVAL_LOCKED": "1"},
        )
    else:
        try:
            evaluate(initialize_device(device_name))
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def with_router_rel_threshold(config, threshold):
    expansion = replace(config.model.expansion, router_rel_threshold=threshold)
    return replace(config, model=replace(config.model, expansion=expansion))


def with_fine_prefill(config, *, loop=None, answer=None):
    if loop is None and answer is None:
        return config
    model = replace(
        config.model,
        fine_prefill_loop=config.model.fine_prefill_loop if loop is None else loop,
        fine_prefill_answer=config.model.fine_prefill_answer if answer is None else answer,
    )
    # ExperimentConfig.__post_init__ 同时校验两处覆盖与 checkpoint 阶段的约束。
    return replace(config, model=model)


def load_eval_model(checkpoint, device, allowed_stages=("stage0",), compute=None, config_override=None):
    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    config = config_from_dict(state["config"])
    if config_override is not None:
        config = config_override(config)
    if config.stage not in allowed_stages:
        raise ValueError(f"evaluation requires a {' or '.join(allowed_stages)} checkpoint, got {config.stage}")
    if compute is not None:
        config = replace(config, compute=compute)
    if device.type == "cuda":
        config = replace(config, compute=replace(
            config.compute, dtype="bfloat16", attention_implementation="flash_attention_2",
        ))
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
    model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device=device)
    model.load_trainable_state_dict(state["model"])
    model.eval()
    return model, tokenizer, config, state["step"]


def load_stage0_model(checkpoint, device):
    return load_eval_model(checkpoint, device, allowed_stages=("stage0",))


def gather_ordered_rows(local_rows):
    if dist.is_initialized() and dist.get_world_size() > 1:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(local_rows, gathered, dst=0)
        if gathered is None:
            return None
    else:
        gathered = [local_rows]
    return sorted((row for rows in gathered for row in rows), key=lambda row: row["index"])


def mean(rows, metric, weight=None):
    total = count = 0
    for row in rows:
        value = row.get(metric)
        if value is not None:
            n = row[weight] if weight else 1
            total += value * n
            count += n
    return total / count if count else None


def base_summary(task, output_id, checkpoint, step, config, model, inputs_dict):
    return {
        "task": task,
        "output_id": output_id,
        "checkpoint": {"path": str(checkpoint), "step": step, "stage": config.stage},
        "config": {
            "model_name_or_path": config.model_name_or_path,
            "encoding": asdict(config.model.encoding),
            "wrapping": asdict(config.model.wrapping),
            **({"fine_prefill_answer": config.model.fine_prefill_answer} if config.stage != "stage0" else {}),
            **({"fine_prefill_loop": config.model.fine_prefill_loop}
               if config.model.fine_prefill_loop is not None else {}),
            **({"ntp_token_share": config.training.objective.ntp_token_share} if config.stage == "stage0" else {}),
            "seed": config.seed,
            "dtype": config.compute.dtype,
            "attention_implementation": model.decoder.config._attn_implementation,
        },
        "inputs": inputs_dict,
    }
