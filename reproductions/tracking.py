"""复现实验的 SwanLab 训练记录与本地指标补传。"""

import argparse
from contextlib import contextmanager
import copy
import fcntl
import json
from pathlib import Path
import random

import swanlab
import torch
import torch.distributed as dist

from latent_working_memory.tracking_credentials import swanlab_api_key


SWANLAB_MODES = ("online", "offline", "disabled")
_STAGE_DIR_NAMES = frozenset({
    "pt", "ft", "ae", "pretrain", "finetune", "autoencoding",
    "stage1", "stage2", "selector", "train",
})


def reproduction_swanlab_project(method: str) -> str:
    normalized = method.strip().lower().replace("_", "-")
    return f"{normalized}-reproduction"


def default_swanlab_run_name(output_dir: Path) -> str:
    if output_dir.name in _STAGE_DIR_NAMES and output_dir.parent.name:
        return f"{output_dir.parent.name}_{output_dir.name}"
    return output_dir.name


def add_swanlab_args(parser: argparse.ArgumentParser, method: str) -> None:
    parser.add_argument("--swanlab-mode", choices=SWANLAB_MODES, default="online")
    parser.add_argument("--swanlab-project", default=reproduction_swanlab_project(method))
    parser.add_argument("--swanlab-run-name")
    parser.add_argument("--swanlab-group")
    parser.add_argument("--swanlab-tags", nargs="*", default=[])


def training_config(args: argparse.Namespace, world_size: int) -> dict:
    """训练与本地摘要共用的已解析参数，排除追踪选项。"""
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items() if not key.startswith("swanlab_")
    }
    config["world_size"] = world_size
    config["effective_batch_size"] = world_size * args.batch_size * args.grad_accum
    return config


def validate_swanlab_credentials(mode: str) -> str | None:
    if mode not in SWANLAB_MODES:
        raise ValueError(f"SwanLab mode must be one of {SWANLAB_MODES}")
    return swanlab_api_key() if mode == "online" else None


def step_peak_memory_gib(device: torch.device, world_size: int = 1) -> float | None:
    if device.type != "cuda":
        return None
    peak = torch.tensor(torch.cuda.max_memory_allocated(device), dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return peak.item() / (1024 ** 3)


def format_train_metrics(
    record: dict, *, step_seconds: float | None = None, peak_memory_gib: float | None = None,
) -> dict[str, float]:
    values = {
        f"train/{key}": float(value)
        for key, value in record.items()
        if value is not None and (
            key in ("loss", "ema", "grad_norm", "lr")
            or key.startswith("loss_")
            or key.endswith("_loss")
        )
    }
    for key, override in (
        ("elapsed_seconds", None),
        ("step_seconds", step_seconds),
        ("peak_memory_gib", peak_memory_gib),
    ):
        value = record.get(key) if override is None else override
        if value is not None:
            values[f"resources/{key}"] = float(value)
    return values


def _capture_all_rng(device, extra_rng=None):
    return (
        random.getstate(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device)
        if device.type == "cuda" and torch.cuda.is_available() else None,
        copy.deepcopy(extra_rng.bit_generator.state) if extra_rng is not None else None,
    )


def _restore_all_rng(saved, device, extra_rng=None):
    python_state, torch_state, cuda_state, extra_state = saved
    random.setstate(python_state)
    torch.set_rng_state(torch_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    if extra_rng is not None:
        extra_rng.bit_generator.state = extra_state


@contextmanager
def _preserve_rng(device, extra_rng):
    saved = _capture_all_rng(device, extra_rng)
    try:
        yield
    finally:
        _restore_all_rng(saved, device, extra_rng)


def _resume_workspace(identity):
    url = identity.get("url")
    if not isinstance(url, str) or "/@" not in url:
        raise ValueError("online resume requires a SwanLab run URL")
    parts = url.split("/@", 1)[1].split("/")
    if not parts[0].strip() or parts[1:] != [identity["project"], "runs", identity["id"]]:
        raise ValueError("SwanLab URL does not match the saved run identity")
    return parts[0]


@contextmanager
def swanlab_run(
    output_dir: Path, *, mode, project, run_name, group, tags, config, device,
    resume=False, job_type="train", extra_rng=None,
):
    if mode == "disabled":
        yield lambda step, values: None
        return

    for key, value in (
        ("project", project), ("run_name", run_name), ("group", group), ("job_type", job_type),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"SwanLab {key} must be a nonempty string")
    sorted_tags = sorted(set(tags))
    api_key = validate_swanlab_credentials(mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".swanlab-publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity_path = output_dir / "swanlab.json"
        identity = workspace = None
        if resume:
            if not identity_path.is_file():
                raise FileNotFoundError(f"missing SwanLab identity for resume: {identity_path}")
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            if identity["project"] != project or identity["job_type"] != job_type:
                raise ValueError("SwanLab project or job_type differs from the saved identity")
            if mode == "online":
                workspace = _resume_workspace(identity)

        with _preserve_rng(device, extra_rng):
            settings = swanlab.Settings(
                interactive=False,
                terminal={"proxy_type": "none"},
                probe={"git": False, "monitor": False},
                **({"api_key": api_key} if api_key is not None else {}),
            )
            run = swanlab.init(
                project=project,
                workspace=workspace,
                name=None if identity else run_name,
                config=None if identity else config,
                group=group,
                job_type=job_type,
                tags=sorted_tags,
                mode=mode,
                public=False,
                log_dir=str(output_dir / "swanlab"),
                id=identity["id"] if identity else None,
                resume=("must" if mode == "online" else "allow") if identity else "never",
                settings=settings,
            )
        with run:
            run.define_metric("train/*", x_axis="_step", section_name="train")
            run.define_metric("resources/*", x_axis="_step", section_name="resources")
            identity = {
                "id": run.id, "project": project, "name": run_name, "group": group,
                "job_type": job_type, "tags": sorted_tags, "mode": mode,
                "url": run.url if mode == "online" else None,
            }
            temporary = identity_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            temporary.replace(identity_path)

            def log(step: int, values: dict[str, float]):
                if not values:
                    return
                with _preserve_rng(device, extra_rng):
                    run.log(values, step=step)

            yield log


def upload_training_run(
    output_dir: Path, *, method: str, stage: str, project: str | None = None,
    run_name: str | None = None, group: str | None = None, tags: tuple[str, ...] | list[str] = (),
    mode: str = "online",
) -> dict:
    summary = output_dir / "training_summary.json"
    config = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}
    metrics = output_dir / "metrics.jsonl"
    rows = []
    with metrics.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("step")) is not int:
                raise ValueError(f"{metrics}:{line_number}: expected an integer step")
            rows.append(row)
    if not rows:
        raise ValueError(f"empty training metrics: {metrics}")

    method = method.strip().lower().replace("_", "-")
    project = project or reproduction_swanlab_project(method)
    run_name = run_name or default_swanlab_run_name(output_dir)
    with swanlab_run(
        output_dir, mode=mode, project=project, run_name=run_name,
        group=group or f"{method}_{stage}",
        tags=("scope:reproduction", f"method:{method}", f"stage:{stage}", *tags),
        config=config, device=torch.device("cpu"), resume=False,
    ) as log:
        for row in rows:
            log(row["step"], format_train_metrics(row))
    return {
        "project": project, "run_name": run_name, "steps": len(rows), "last_step": rows[-1]["step"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--project")
    parser.add_argument("--run-name")
    parser.add_argument("--group")
    parser.add_argument("--tags", nargs="*", default=[])
    parser.add_argument("--mode", choices=SWANLAB_MODES, default="online")
    result = upload_training_run(**vars(parser.parse_args(argv)))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
