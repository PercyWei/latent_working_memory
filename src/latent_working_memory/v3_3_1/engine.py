"""verl 训练引擎；阶段 C 的读取反传和写入重算分开保活。"""

from contextlib import contextmanager
from dataclasses import asdict
from math import ceil
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
from tensordict import TensorDict
from verl.utils.torch_functional import get_cosine_schedule_with_warmup
from verl.workers.config import FSDPOptimizerConfig
from verl.workers.config.optimizer import build_optimizer
from verl.workers.engine import BaseEngine

from latent_working_memory.runtime import capture_rng, initialize_device, restore_rng


# §7.2 的默认学习率。每个集合只含当前阶段可训练的模块。
_LEARNING_RATES = {
    "stage_a": {"m4": 5e-5, "m5": 5e-5},
    "stage_b": {"m5": 1e-5, "m6": 1e-4, "m7": 1e-4, "m8": 2e-4, "m9": 2e-4},
    "stage_b_explicit": {"m5": 1e-5},
    "stage_c": {
        "m1": 5e-5,
        "m2": 1e-4,
        "m3": 1e-4,
        "m4": 1e-4,
        "m5": 5e-6,
        "m6": 5e-5,
        "m7": 5e-5,
        "m8": 5e-5,
        "m9": 5e-5,
    },
}


class TrainingEngine(BaseEngine):
    def __init__(self, model, device=None):
        self.device = initialize_device(device or next(model.parameters()).device)
        self.model = model
        model.place_on_device(self.device)
        self.config = model.config.training
        self.completed_steps = 0
        self.cursor_state = None
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        if self.world_size > 1:
            for parameters in model.module_parameters().values():
                for p in parameters:
                    if p.numel():
                        dist.broadcast(p.detach(), src=0)
        self._configure_optimizer()

    def _configure_optimizer(self, stage0_phase=None):
        self.model.configure_stage(stage0_phase)
        steps = self.config.total_steps
        if self.config.stage == "stage0":
            warmup_steps = self.config.stage0_warmup_steps
            if self.model.stage0_phase == 1:
                rates = {"m2": 5e-4, "m3": 5e-4, "m4": 5e-4}
                steps = warmup_steps
            else:
                rates = {"m1": 1e-4, "m2": 2e-4, "m3": 2e-4, "m4": 2e-4}
                steps -= warmup_steps
        else:
            rates = _LEARNING_RATES[self.config.stage]
        groups = []
        for name, parameters in self.model.module_parameters().items():
            params = [p for p in parameters if p.requires_grad and p.numel()]
            if params:
                groups.append({"name": name, "lr": rates[name], "params": params})
        self.parameters = [p for group in groups for p in group["params"]]
        if any(p.dtype != torch.float32 for p in self.parameters):
            raise ValueError("trainable method parameters must use FP32")
        self.optimizer = build_optimizer(
            groups,
            FSDPOptimizerConfig(
                lr=groups[0]["lr"],
                betas=(0.9, 0.95),
                weight_decay=self.config.weight_decay,
            ),
        )
        warmup = self.config.warmup_steps
        warmup = min(ceil(0.05 * steps) if warmup is None else warmup, steps - 1)
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            warmup,
            steps,
            min_lr_ratio=self.config.min_lr_ratio,
            zero_indexed_step=warmup == 0,
        )

    @property
    def is_param_offload_enabled(self):
        return False

    @property
    def is_optimizer_offload_enabled(self):
        return False

    def is_mp_src_rank_with_outputs(self):
        return True

    @contextmanager
    def _model_mode(self, training):
        previous = self.model.training
        self.model.train(training)
        try:
            with torch.set_grad_enabled(training):
                yield
        finally:
            self.model.train(previous)

    def train_mode(self, **kwargs):
        return self._model_mode(True)

    def eval_mode(self, **kwargs):
        return self._model_mode(False)

    def get_data_parallel_rank(self):
        return self.rank

    def get_data_parallel_size(self):
        return self.world_size

    def get_data_parallel_group(self):
        return dist.group.WORLD if self.world_size > 1 else None

    def backward_stage_c(self, sample, metrics=None):
        """累积单个样本的原始梯度；步间归一化统一在 optimizer_step 中进行。"""
        self.model.train()
        kind = sample["kind"]
        if self.config.attribution_control == "c3_single_step_q" and (
            kind != "qa_collab" or not sample["evidence"]
        ):
            return torch.zeros((), device=self.device)
        if kind == "native_anchor":
            loss = self.model.forward_stage_c(sample, metrics=metrics)
            loss.backward()
            return loss.detach()

        chunks = sample["chunks"]
        replay = self.model.config.model.m1_lora_dropout > 0
        contextualized = self.model.config.model.encoding_mask_type == "contextualized"
        label_free = self.config.attribution_control == "c4_soft_gate_only"
        positives = set(sample["evidence"]) if kind == "qa_collab" and not label_free else set()
        top_count = self.config.num_hard_negatives
        if label_free:
            top_count += self.config.candidate_pool_size
        sparse = kind == "qa_collab" and len(positives) + top_count < len(chunks)
        # 稀疏截断后批成员会改变；两次均逐块编码，保证每块 padding 和内核形状相同。
        width = 1 if replay or sparse else self.config.recompute_batch_size
        states, writes = [], []
        with torch.no_grad():
            if contextualized:
                if replay:
                    states.append(capture_rng(self.device))
                coarse = self.model.encode_chunks(chunks)
            else:
                for start in range(0, len(chunks), width):
                    if replay:
                        states.append(capture_rng(self.device))
                    writes.append(self.model.encode_chunks(chunks[start : start + width]))
                coarse = torch.cat(writes)
                del writes
        train_writer = self.config.attribution_control != "c1_frozen_comp"
        coarse.requires_grad_(train_writer)
        loss = self.model.forward_stage_c(sample, coarse, metrics)
        loss.backward()
        value, gradients = loss.detach(), coarse.grad
        del loss, coarse
        if gradients is None:
            return value

        selected = list(range(len(chunks)))
        if sparse:
            negatives = [j for j in selected if j not in positives]
            norms = gradients[negatives].float().flatten(1).norm(dim=1)
            top = norms.argsort(descending=True, stable=True)[:top_count]
            selected = sorted(positives.union(negatives[i] for i in top.tolist()))

        # Pass 3 重放只影响重算。下一样本继续使用 Pass 2 结束时的随机流。
        after_reader = capture_rng(self.device) if replay else None
        try:
            if contextualized:
                if replay:
                    restore_rng(states[0], self.device)
                    outputs = self.model.encode_chunks(chunks)
                    if sparse:
                        upstream = torch.zeros_like(gradients)
                        upstream[selected] = gradients[selected]
                    else:
                        upstream = gradients
                    torch.autograd.backward(outputs, upstream)
                else:
                    outputs = self.model.encode_chunks(chunks, selected)
                    torch.autograd.backward(outputs, gradients[selected])
            else:
                batch_size = self.config.recompute_batch_size
                for start in range(0, len(selected), batch_size):
                    batch = selected[start : start + batch_size]
                    outputs, upstream = [], []
                    for offset in range(0, len(batch), width):
                        indices = batch[offset : offset + width]
                        if replay:
                            restore_rng(states[indices[0]], self.device)
                        outputs.append(self.model.encode_chunks([chunks[j] for j in indices]))
                        upstream.append(gradients[indices])
                    torch.autograd.backward(outputs, upstream)
        finally:
            if replay:
                restore_rng(after_reader, self.device)
        return value

    def forward_backward_batch(self, data, loss_function=None, forward_only=False):
        batches = data.get_non_tensor("microbatches")
        stage = self.config.stage
        keys = ("loss", "ans_loss", "route_loss", "halt_loss", "reg_loss")
        totals = torch.zeros(len(keys), 2, device=self.device, dtype=torch.float64)
        for sample in (s for batch in batches for s in batch[self.rank::self.world_size]):
            if stage in {"stage_b", "stage_b_explicit"} and "self_probability" not in sample:
                progress = (self.completed_steps + 1) / self.config.total_steps
                probability = 0.8 * min(1.0, max(0.0, (progress - 0.4) / 0.6))
                sample = {**sample, "self_probability": probability}
            weight = self.model.stage0_token_count(sample) if stage == "stage0" else 1
            components = {}
            if stage == "stage_c" and not forward_only:
                loss = self.backward_stage_c(sample, components)
            else:
                with torch.set_grad_enabled(not forward_only):
                    loss = self.model(sample, components)
                    if not forward_only:
                        (weight * loss).backward()
            components["loss"] = loss.detach()
            for index, key in enumerate(keys):
                if key in components:
                    totals[index, 0] += weight * components[key]
                    totals[index, 1] += weight
        if self.world_size > 1:
            dist.all_reduce(totals)
        values = totals.tolist()
        self._normalizer = values[0][1]
        metrics = {
            key: total / self._normalizer for key, (total, count) in zip(keys, values, strict=True)
            if count
        }
        metrics["samples"] = sum(map(len, batches))
        if stage == "stage0":
            metrics["stage0_phase"] = self.model.stage0_phase
        if stage == "stage_c":
            metrics["gate_temperature"] = self.model.gate_temperature
        return {"metrics": metrics}

    def _gate_temperature(self, completed):
        progress = completed / max(self.config.total_steps - 1, 1)
        return (1 - progress) * self.config.gate_temperature + progress * self.config.gate_temp_end

    def step(self, samples):
        """所有 rank 传入同一组全局微批（也可直接传一个样本列表），合并为一次更新。"""
        if not samples:
            raise ValueError("a training step needs at least one sample")
        if self.completed_steps >= self.config.total_steps:
            raise ValueError("training has reached total_steps")
        batches = [samples] if isinstance(samples[0], dict) else samples
        if not all(batches):
            raise ValueError("a microbatch cannot be empty")
        if self.config.stage == "stage0" and self.model.stage0_phase == 1:
            if self.completed_steps == self.config.stage0_warmup_steps:
                self._configure_optimizer(2)
        if self.config.stage == "stage_c":
            self.model.gate_temperature = self._gate_temperature(self.completed_steps)
        data = TensorDict({}, batch_size=[])
        data.set_non_tensor("microbatches", batches)
        with self.train_mode():
            return self.train_batch(data, loss_function=None)["metrics"]

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _synchronize_gradients(self):
        if self.world_size == 1:
            for p in self.parameters:
                if p.grad is not None:
                    p.grad.div_(self._normalizer)
            return
        size = sum(p.numel() for p in self.parameters)
        flat = torch.zeros(size + len(self.parameters), device=self.device)
        offset = 0
        for i, p in enumerate(self.parameters):
            if p.grad is not None:
                flat[offset : offset + p.numel()].copy_(p.grad.reshape(-1))
                flat[size + i] = 1
            offset += p.numel()
        dist.all_reduce(flat)
        flat[:size].div_(self._normalizer)
        offset = 0
        for p, used in zip(self.parameters, flat[size:].tolist(), strict=True):
            p.grad = flat[offset : offset + p.numel()].view_as(p) if used else None
            offset += p.numel()

    def optimizer_step(self):
        self._synchronize_gradients()
        norm = torch.nn.utils.clip_grad_norm_(
            self.parameters, self.config.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.scheduler.step()
        self.completed_steps += 1
        return float(norm)

    def save_checkpoint(self, output_dir, cursor_state=None):
        """所有 rank 参与，rank 0 提交当前步后才清理超出保留数量的文件。"""
        directory = Path(output_dir) / "checkpoints"
        path = directory / f"global_step_{self.completed_steps}" / "state.pt"
        local = capture_rng(self.device)
        states = [local]
        if self.world_size > 1:
            states = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object(local, states, dst=0)
        error = None
        if self.rank == 0:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                state = {
                    "config": asdict(self.model.config),
                    "step": self.completed_steps,
                    "cursor_state": cursor_state,
                    "model": self.model.trainable_state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "rng": states,
                }
                with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    temporary = Path(tmp.name)
                try:
                    torch.save(state, temporary)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
                completed = sorted(
                    directory.glob("global_step_*/state.pt"),
                    key=lambda p: int(p.parent.name.removeprefix("global_step_")),
                )
                for old in completed[:-self.config.save_total_limit]:
                    shutil.rmtree(old.parent)
            except Exception as exc:
                error = exc
        status = [str(error) if error is not None else None]
        if self.world_size > 1:
            dist.broadcast_object_list(status, src=0)
        if status[0] is not None:
            raise RuntimeError(f"failed to save {path}: {status[0]}") from error
        return path

    def load_checkpoint(self, path, resume=None):
        """同阶段严格恢复优化器及各 rank 随机流；新阶段在新的引擎中继承方法权重。"""
        state = torch.load(path, map_location="cpu", weights_only=False)
        fields = {"config", "step", "cursor_state", "model", "optimizer", "scheduler", "rng"}
        if set(state) != fields:
            raise ValueError("invalid memory-coupled loop checkpoint fields")
        saved_model = state["config"]["model"]
        changed = {
            name
            for name, value in asdict(self.model.config.model).items()
            if saved_model[name] != value
        }
        if changed - {"m1_lora_dropout", "m5_lora_dropout"}:
            raise ValueError(
                f"checkpoint backbone or method configuration differs: {sorted(changed)}"
            )
        source = state["config"]["training"]["stage"]
        if resume is None:
            resume = self.config.stage == source
        if resume and (
            asdict(self.model.config) != state["config"] or len(state["rng"]) != self.world_size
        ):
            raise ValueError("resuming requires the same experiment config and world size")
        if not resume:
            predecessors = {
                "stage0": (), "stage_a": ("stage0",), "stage_b": ("stage_a",),
                "stage_b_explicit": ("stage_a",), "stage_c": ("stage_b", "stage_b_explicit"),
            }
            if self.completed_steps or source not in predecessors[self.config.stage]:
                raise ValueError(f"cannot initialize {self.config.stage} from {source}")
        self.model.load_trainable_state_dict(state["model"])
        if resume:
            self.completed_steps = state["step"]
            self.cursor_state = state["cursor_state"]
            if self.config.stage == "stage0":
                warmup = self.config.stage0_warmup_steps
                phase = 1 if warmup and self.completed_steps <= warmup else 2
                if self.model.stage0_phase != phase:
                    self._configure_optimizer(phase)
            if self.config.stage == "stage_c":
                last_update = max(0, self.completed_steps - 1)
                self.model.gate_temperature = self._gate_temperature(last_update)
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            restore_rng(state["rng"][self.rank], self.device)
        return self.completed_steps
