"""ICAE 的 Trainer 增量指标与本地训练记录。"""

import json
import math
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from accelerate.utils import gather
from transformers import TrainerCallback

from benchmarks.io import write_json


ROOT = Path(__file__).resolve().parents[2]
TRAIN_METRICS = ("loss", "learning_rate", "grad_norm", "epoch")
RESOURCE_METRICS = (
    "resources/step_seconds",
    "resources/tokens_per_second",
    "resources/peak_memory_gib",
)


class TrainingMetrics(TrainerCallback):
    def __init__(self, config):
        self.config = config
        self.directory = Path(config["output_dir"])
        self.worker = None
        self.document_tokens = 0
        self.last_logged = {}

    def _request(self, message):
        print(json.dumps(message, allow_nan=False), file=self.worker.stdin, flush=True)
        reply = self.worker.stdout.readline()
        if not reply:
            raise RuntimeError("SwanLab worker exited before acknowledging the request")
        return json.loads(reply)

    @contextmanager
    def session(self, is_world_process_zero, resume):
        if not is_world_process_zero:
            yield
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        log_path = self.directory / "metrics.jsonl"
        if resume and log_path.exists():
            # 中断前可能已写入晚于最后 checkpoint 的点。逐个指标去重，允许同一步的 train/dev。
            with log_path.open("r+b") as history:
                offset = 0
                for line in history:
                    if not line.endswith(b"\n"):
                        # 单行以换行符提交。只处理意外退出留下的末尾半行。
                        history.truncate(offset)
                        break
                    row = json.loads(line)
                    self.last_logged.update((key, row["step"]) for key in row if key != "step")
                    offset += len(line)

        mode = self.config["swanlab_mode"]
        identity_path = self.directory / "swanlab.json"
        if mode == "disabled":
            if resume and identity_path.exists():
                raise ValueError(
                    "resume this checkpoint with its original SwanLab project and group"
                )
            yield
            return

        metadata = {
            "project": self.config["swanlab_project"],
            "group": self.config["swanlab_group"],
            "job_type": "train",
            "tags": sorted(
                {
                    "scope:reproduction",
                    "method:icae-v2",
                    f"stage:{self.config['stage']}",
                    *self.config["swanlab_tag"],
                }
            ),
        }
        run_id = self.config["swanlab_run_id"]
        policy = "allow" if run_id is not None else "never"
        if resume:
            if not identity_path.is_file():
                raise ValueError(f"cannot resume a SwanLab run without {identity_path}")
            saved = json.loads(identity_path.read_text(encoding="utf-8"))
            if any(saved[key] != value for key, value in metadata.items()) or (
                run_id is not None and run_id != saved["id"]
            ):
                raise ValueError(f"SwanLab run identity differs from {identity_path}")
            run_id = saved["id"]
            policy = "must"

        # define_metric 所需的 SDK 使用 protobuf 6，独立进程也隔离了 SDK 对训练 RNG 的影响。
        command = [ROOT / ".venv/bin/python", "-m", "reproductions.icae.tracking_worker"]
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        ) as worker:
            self.worker = worker
            try:
                identity = self._request(
                    {
                        "metadata": metadata,
                        "config": {
                            k: v for k, v in self.config.items() if not k.startswith("swanlab_")
                        },
                        "mode": mode,
                        "id": run_id,
                        "resume": policy,
                    }
                )
                try:
                    if run_id is not None and identity["id"] != run_id:
                        raise RuntimeError(f"SwanLab returned a different run ID than {run_id}")
                    write_json(identity_path, {**metadata, **identity})
                    yield
                except BaseException as error:
                    if worker.poll() is None:
                        state = "aborted" if isinstance(error, KeyboardInterrupt) else "crashed"
                        self._request({"finish": state, "error": str(error)})
                    raise
                self._request({"finish": "success"})
            finally:
                self.worker = None
                worker.stdin.close()
        if worker.returncode:
            raise RuntimeError(f"SwanLab worker exited with status {worker.returncode}")

    def add_document_tokens(self, count):
        self.document_tokens += count

    def on_train_begin(self, args, state, control, **kwargs):
        if self.worker is not None:
            names = [
                f"train/{key}"
                for key in TRAIN_METRICS
                if key != "grad_norm" or args.max_grad_norm > 0
            ]
            if self.config["validation_file"] is not None:
                names.append("dev/loss")
            if args.device.type == "cuda":
                names.extend(RESOURCE_METRICS)
            self._request({"define": names})
        self.previous_step = state.global_step
        self.previous_time = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == state.max_steps:
            control.should_log = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        if "loss" in logs:
            values = {f"train/{key}": logs[key] for key in TRAIN_METRICS if key in logs}
            if args.device.type == "cuda" and step > self.previous_step:
                # 仅在写训练日志时汇总一次，吞吐按所有进程的实际正文 token 计算。
                totals = torch.tensor(
                    [self.document_tokens, torch.cuda.max_memory_allocated(args.device)],
                    device=args.device,
                    dtype=torch.int64,
                )
                per_rank = gather(totals).view(-1, 2)
                if state.is_world_process_zero:
                    tokens, peak = per_rank[:, 0].sum().item(), per_rank[:, 1].max().item()
                    now = time.perf_counter()
                    elapsed = now - self.previous_time
                    values.update(
                        {
                            "resources/step_seconds": elapsed / (step - self.previous_step),
                            "resources/tokens_per_second": tokens / elapsed,
                            "resources/peak_memory_gib": peak / 1024**3,
                        }
                    )
                    self.previous_time = now
            self.document_tokens = 0
            self.previous_step = step
        elif "eval_loss" in logs and self.config["validation_file"] is not None:
            values = {"dev/loss": logs["eval_loss"]}
        else:
            return
        if not state.is_world_process_zero:
            return
        values = {
            key: value if math.isfinite(value) else None
            for key, value in values.items()
            if step > self.last_logged.get(key, -1)
        }
        if values:
            if self.worker is not None:
                self._request(
                    {"step": step, "values": {k: v for k, v in values.items() if v is not None}}
                )
            record = {"step": step, **values}
            with (self.directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                print(json.dumps(record, allow_nan=False), file=stream)
            self.last_logged.update(dict.fromkeys(values, step))
