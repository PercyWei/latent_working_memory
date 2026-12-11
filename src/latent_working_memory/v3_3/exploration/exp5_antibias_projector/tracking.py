"""Replay Exp5 training metrics through the isolated SwanLab worker."""

import argparse
import json
import math
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

from benchmarks.io import write_json

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_SWANLAB_PROJECT = "latent-working-memory-v3-3-exploration"

_METRIC_NAMES = {
    "train": {
        "loss": "train/loss",
        "task_loss": "train/task_loss",
        "lr": "train/lr",
        "grad_norm": "train/grad_norm",
        "proj_scale_mean": "projector/scale_mean",
        "proj_r_bias": "projector/r_bias",
        "proj_iso_cos2": "projector/iso_cos2",
        "seconds_per_step": "resources/seconds_per_step",
        "peak_allocated_gib": "resources/peak_allocated_gib",
        "document_tokens": "resources/document_tokens",
    },
    "dev": {
        "loss": "dev/loss",
        "task_loss": "dev/task_loss",
        "proj_scale_mean": "dev/scale_mean",
        "proj_r_bias": "dev/r_bias",
        "proj_iso_cos2": "dev/iso_cos2",
    },
}


def build_swanlab_metadata(config, *, project, group, tags=()):
    return {
        "project": project,
        "group": group,
        "job_type": "train",
        "tags": sorted(
            {
                "scope:exploration",
                "exp:exp5",
                f"train_mode:{config['train_mode']}",
                f"proj_mode:{config['proj_mode']}",
                *tags,
            }
        ),
    }


def _metric_names(split, config):
    names = _METRIC_NAMES[split]
    if config["proj_mode"] in {"center_iso", "whiten_iso"}:
        return {**names, "iso_loss": f"{split}/iso_loss"}
    return names


def defined_metrics(config):
    return [name for split in _METRIC_NAMES for name in _metric_names(split, config).values()]


def format_metric_values(row, names):
    values = {}
    for field, name in names.items():
        if field in row:
            value = float(row[field])
            if math.isfinite(value):
                values[name] = value
    return values


def format_swanlab_values(row, config):
    return format_metric_values(row, _metric_names(row["split"], config))


class SwanLabTracker:
    def __init__(
        self,
        run_dir,
        config,
        *,
        mode,
        project=DEFAULT_SWANLAB_PROJECT,
        group=None,
        tags=(),
        run_id=None,
    ):
        self.run_dir = Path(run_dir).expanduser().absolute()
        self.config = {**config, "output_dir": str(self.run_dir), "run_name": self.run_dir.name}
        self.mode = mode
        self.project = project
        self.group = group
        self.tags = tags
        self.run_id = run_id
        self.identity = {}
        self.worker = None

    def __enter__(self):
        self._context = self._session()
        return self._context.__enter__()

    def __exit__(self, exc_type, exc_value, traceback):
        return self._context.__exit__(exc_type, exc_value, traceback)

    def _request(self, message):
        print(json.dumps(message, allow_nan=False, default=str), file=self.worker.stdin, flush=True)
        reply = self.worker.stdout.readline()
        if not reply:
            raise RuntimeError("SwanLab worker exited before acknowledging the request")
        return json.loads(reply)

    @contextmanager
    def _session(self):
        if self.mode == "disabled":
            yield self
            return

        metadata = self.build_metadata(
            self.config, project=self.project, group=self.group, tags=self.tags
        )
        command = [ROOT / ".venv/bin/python", "-m", "reproductions.icae.tracking_worker"]
        pythonpath = os.pathsep.join((str(ROOT), str(ROOT / "src")))
        # 隔离 SDK 依赖和 RNG，并让训练进程在 Ctrl+C 后发送结束状态。
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": pythonpath},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            start_new_session=True,
        ) as worker:
            self.worker = worker
            try:
                identity = self._request(
                    {
                        "metadata": metadata,
                        "config": self.config,
                        "mode": self.mode,
                        "id": self.run_id,
                        "resume": "allow" if self.run_id is not None else "never",
                    }
                )
                try:
                    if self.run_id is not None and identity["id"] != self.run_id:
                        raise RuntimeError(
                            f"SwanLab returned a different run ID than {self.run_id}"
                        )
                    self.identity = {**metadata, **identity}
                    write_json(self.run_dir / "swanlab.json", self.identity)
                    self._request({"define": self.defined_metrics(self.config)})
                    yield self
                except BaseException as error:
                    if worker.poll() is None:
                        state = "aborted" if isinstance(error, KeyboardInterrupt) else "crashed"
                        try:
                            self._request({"finish": state, "error": str(error)})
                        except (OSError, RuntimeError, ValueError) as finish_error:
                            error.add_note(f"SwanLab worker cleanup failed: {finish_error}")
                    raise
                else:
                    self._request({"finish": "success"})
            finally:
                self.worker = None
        if worker.returncode:
            raise RuntimeError(f"SwanLab worker exited with status {worker.returncode}")

    def log_row(self, row):
        if self.worker is not None:
            self._request({"step": row["step"], "values": self.format_values(row, self.config)})

    @classmethod
    def replay(cls, run_dir, *, mode="online", project=DEFAULT_SWANLAB_PROJECT, group, tags=(), run_id=None):
        run_dir = Path(run_dir).expanduser()
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        tracker = cls(
            run_dir, config, mode=mode, project=project, group=group, tags=tags, run_id=run_id
        )
        num_rows = 0
        with (run_dir / "metrics.jsonl").open(encoding="utf-8") as rows, tracker:
            for line in rows:
                tracker.log_row(json.loads(line))
                num_rows += 1
        return tracker.identity, num_rows


class Exp5SwanLabTracker(SwanLabTracker):
    build_metadata = staticmethod(build_swanlab_metadata)
    defined_metrics = staticmethod(defined_metrics)
    format_values = staticmethod(format_swanlab_values)


replay_run = Exp5SwanLabTracker.replay


def replay_cli(replay, description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--swanlab-mode", choices=("online", "offline"), default="online")
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group", required=True)
    parser.add_argument("--swanlab-tag", action="append", default=[])
    parser.add_argument("--swanlab-run-id")
    args = parser.parse_args(argv)
    if args.swanlab_run_id is not None and len(args.run_dir) != 1:
        parser.error("--swanlab-run-id requires a single --run-dir")

    for run_dir in args.run_dir:
        identity, num_rows = replay(
            run_dir,
            mode=args.swanlab_mode,
            project=args.swanlab_project,
            group=args.swanlab_group,
            tags=args.swanlab_tag,
            run_id=args.swanlab_run_id,
        )
        summary = f"Replay | {run_dir.name} | {num_rows} points | {identity['id']}"
        if identity["url"]:
            summary += f" | {identity['url']}"
        print(summary, flush=True)


def main():
    replay_cli(replay_run, __doc__)


if __name__ == "__main__":
    main()
