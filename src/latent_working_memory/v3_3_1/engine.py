"""verl 训练引擎，支持 Stage C 全块直接反传和 GradCache 选块重算。"""

from contextlib import contextmanager
from dataclasses import replace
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

from .config import config_from_dict, config_to_dict
from .training.balancing import local_samples
from .training.continuous_gain import gain_diagnostics
from .training.grad_cache import backward_with_replay


class TrainingEngine(BaseEngine):
    def __init__(self, model, device=None):
        # 模型构造时已绑定 CUDA，单独使用 CPU 引擎时仍需初始化进程组。
        self.device = model.device
        if device is not None or self.device.type == "cpu":
            self.device = initialize_device(device or self.device)
        if self.device != model.device:
            model.place_on_device(self.device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model = model
        self.config = model.config
        compute = self.config.compute
        if compute.use_liger_rmsnorm or compute.use_liger_swiglu:
            if self.device.type != "cuda":
                raise ValueError("Liger kernels require CUDA training")
            # Liger 导入时注册 Triton autotuner，须在本进程绑定对应 GPU 后再加载。
            from .training.kernels import enable_liger  # noqa: PLC0415

            enable_liger(model.decoder, compute)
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
        # 初始冻结范围由模型设置，只有 Stage 0 切换阶段时才需要重新配置。
        if stage0_phase is not None:
            self.model.configure_stage(stage0_phase)
        training = self.config.training
        opt = training.optimizer
        steps = training.loop.total_steps
        rates = {
            "m1": opt.encoder_lora_lr,
            "m2": opt.encoder_module_lr,
            "m3": opt.encoder_module_lr,
            "m4": opt.wrapping_lr,
            "m5": opt.decoder_lora_lr,
            "m6": opt.latent_lr,
            "m7": opt.latent_lr,
            "m8": opt.router_halt_lr,
            "m9": opt.router_halt_lr,
        }
        if self.config.stage == "stage0":
            warmup_steps = training.objective.warmup_steps(steps)
            if self.model.stage0_phase == 1:
                rates = dict.fromkeys(("m2", "m3", "m4"), opt.warmup_module_lr)
                steps = warmup_steps
            else:
                steps -= warmup_steps
        groups = []
        for name, parameters in self.model.module_parameters().items():
            params = [p for p in parameters if p.requires_grad and p.numel()]
            if params:
                groups.append({"name": name, "lr": rates[name], "params": params})
        self.parameters = [p for group in groups for p in group["params"]]
        if any(p.dtype != torch.float32 for p in self.parameters):
            raise ValueError("trainable method parameters must use FP32")
        self._grad_sizes = tuple(p.numel() for p in self.parameters)
        self._grad_numel = sum(self._grad_sizes)
        self.optimizer = build_optimizer(
            groups,
            FSDPOptimizerConfig(
                lr=groups[0]["lr"],
                betas=(opt.beta1, opt.beta2),
                weight_decay=opt.weight_decay,
                override_optimizer_config={"eps": opt.adam_epsilon},
            ),
        )
        schedule = training.scheduler
        warmup = schedule.warmup_steps
        warmup = min(ceil(schedule.warmup_ratio * steps) if warmup is None else warmup, steps - 1)
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            warmup,
            steps,
            min_lr_ratio=schedule.min_lr_ratio,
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
        if previous != training:
            self.model.train(training)
        try:
            with torch.set_grad_enabled(training):
                yield
        finally:
            if self.model.training != previous:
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
        """累积单样本梯度，按全局样本数归一化由 optimizer_step 完成。"""
        if not self.model.training:
            self.model.train()
        kind = sample["kind"]
        objective = self.config.training.objective
        if objective.attribution_control == "c3_single_step_q" and (
            kind != "qa_collab" or not sample["evidence"]
        ):
            return torch.zeros((), device=self.device)
        # Dense 的主 QA 和零展开都需要全部写入梯度，直接复用首次编码的计算图。
        if kind == "general_instruct" or objective.attribution_control in {"dense", "dense_hard"}:
            loss = self.model.forward_stage_c(sample, metrics=metrics)
            loss.backward()
            return loss.detach()
        return backward_with_replay(self.model, sample, metrics)

    def _stage_b_self_probability(self):
        training = self.config.training
        progress = (self.completed_steps + 1) / training.loop.total_steps
        objective = training.objective
        fraction = (progress - objective.b1_ratio) / (1 - objective.b1_ratio)
        return objective.max_self_prob * min(1.0, max(0.0, fraction))

    def forward_backward_batch(self, data, loss_function=None, forward_only=False):
        batches = data.get_non_tensor("microbatches")
        stage = self.config.stage
        training = self.config.training
        keys = ("loss", "ans_loss", "route_loss", "halt_loss", "reg_loss", "ntp_loss", "ae_loss")
        if training.online_gain:
            keys += ("r0_answer_loss", "r0_gain", "r0_positive_gain", "instruct_loss")
            if training.continuous_gain:
                keys += ("r0_quality", "covered_stop_rate")
        elif stage == "stage_c":
            keys += ("zero_expand_loss", "zero_expand_lm_loss", "zero_expand_qa_loss", "instruct_loss")
        totals = torch.zeros(len(keys), 2, device=self.device, dtype=torch.float64)
        trajectories = []
        self_probability = (
            self._stage_b_self_probability() if stage in {"stage_b", "stage_b_explicit"} else None
        )
        for sample in local_samples(self.model, batches, self.rank, self.world_size, self_probability):
            assert sample is not None
            if self_probability is not None and "self_probability" not in sample:
                sample = {**sample, "self_probability": self_probability}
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
            if "quality" in components:
                trajectories.append((
                    sample["qa_type"], sample["qa_length"], components["quality"], components.get("covered_stop_rate"),
                ))
            if stage == "stage0":
                components[f"{sample['kind']}_loss"] = components["loss"]
            for index, key in enumerate(keys):
                if key in components:
                    totals[index, 0] += weight * components[key]
                    totals[index, 1] += weight
        if self.world_size > 1:
            dist.all_reduce(totals)
        values = totals.tolist()
        self._normalizer = values[0][1]
        # 在线收益与 Stage C 的分项只在产生该项的样本上取均值，反传仍按全局样本数归一化。
        per_component = stage in {"stage0", "stage_c"} or training.online_gain
        metrics = {
            key: total / (count if per_component else self._normalizer)
            for key, (total, count) in zip(keys, values, strict=True)
            if count
        }
        metrics["samples"] = sum(map(len, batches))
        if training.continuous_gain:
            metrics["gain_diagnostics"] = gain_diagnostics(
                trajectories, metrics["samples"], self.config.model.expansion.max_rounds, self.device,
            )
        if stage == "stage0":
            metrics["stage0_phase"] = self.model.stage0_phase
        if stage == "stage_c" and training.objective.use_soft_gate:
            metrics["gate_temperature"] = self.model.gate_temperature
        return {"metrics": metrics}

    def _gate_temperature(self, completed):
        training = self.config.training
        objective = training.objective
        progress = completed / max(training.loop.total_steps - 1, 1)
        return (1 - progress) * objective.gate_temperature + progress * objective.gate_temp_end

    def step(self, samples):
        """所有 rank 传入同一组全局微批（也可直接传一个样本列表），合并为一次更新。"""
        if not samples:
            raise ValueError("a training step needs at least one sample")
        training = self.config.training
        total_steps = training.loop.total_steps
        if self.completed_steps >= total_steps:
            raise ValueError("training has reached total_steps")
        batches = [samples] if isinstance(samples[0], dict) else samples
        if not all(batches):
            raise ValueError("a microbatch cannot be empty")
        if self.config.stage == "stage0" and self.model.stage0_phase == 1:
            if self.completed_steps == training.objective.warmup_steps(total_steps):
                self._configure_optimizer(2)
        if self.config.stage == "stage_c" and training.objective.use_soft_gate:
            self.model.gate_temperature = self._gate_temperature(self.completed_steps)
        data = TensorDict({}, batch_size=[])
        data.set_non_tensor("microbatches", batches)
        with self.train_mode():
            metrics = self.train_batch(data, loss_function=None)["metrics"]
        if self.config.stage == "stage_c":
            metrics.update(self._grad_metrics)
        return metrics

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _synchronize_gradients(self):
        if self.world_size == 1:
            for p in self.parameters:
                if p.grad is not None:
                    p.grad.div_(self._normalizer)
            return
        # 梯度和参与标记共用一次归约。缺失梯度用零的展开视图占位，避免单独分配整块张量。
        flags = torch.tensor(
            [p.grad is not None for p in self.parameters], device=self.device, dtype=torch.float32,
        )
        zero = flags.new_zeros(())
        parts = [
            p.grad.reshape(-1) if p.grad is not None else zero.expand(size)
            for p, size in zip(self.parameters, self._grad_sizes, strict=True)
        ]
        flat = torch.cat([*parts, flags])
        dist.all_reduce(flat)
        grads = flat[:self._grad_numel].div_(self._normalizer).split(self._grad_sizes)
        used = flat[self._grad_numel:].tolist()
        for p, grad, active in zip(self.parameters, grads, used, strict=True):
            p.grad = grad.view_as(p) if active else None

    def optimizer_step(self):
        self._synchronize_gradients()
        limit = self.config.training.optimizer.gradient_clip
        if self.config.stage == "stage_c":
            # 分别统计写入端和读取端的裁剪前范数，合并后只执行一次全局裁剪。
            grads = {"writer_grad_norm": [], "reader_grad_norm": []}
            for group in self.optimizer.param_groups:
                writer = group["name"] in {"m1", "m2", "m3"}
                target = grads["writer_grad_norm" if writer else "reader_grad_norm"]
                target.extend(p.grad for p in group["params"] if p.grad is not None)
            norms = {key: torch.nn.utils.get_total_norm(g) for key, g in grads.items() if g}
            norm = torch.nn.utils.get_total_norm(norms.values(), error_if_nonfinite=True)
            torch.nn.utils.clip_grads_with_norm_(self.parameters, limit, norm)
            norms["grad_clip_coef"] = (limit / (norm + 1e-6)).clamp(max=1.0)
            norm, *values = torch.stack((norm, *norms.values())).tolist()
            self._grad_metrics = dict(zip(norms, values, strict=True))
        else:
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, limit, error_if_nonfinite=True)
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
                    "config": config_to_dict(self.model.config),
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
                for old in completed[:-self.config.training.loop.save_total_limit]:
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
        saved = config_from_dict(state["config"])
        if saved.model_name_or_path != self.config.model_name_or_path:
            raise ValueError("checkpoint backbone differs")
        source = saved.stage
        target = self.config.stage
        if resume is None:
            resume = target == source
        if not resume:
            predecessors = {
                "stage0": (), "stage_a": ("stage0",), "stage_b": ("stage_a",),
                "stage_b_explicit": ("stage_a",), "stage_c": ("stage_b", "stage_b_explicit"),
            }
            if self.completed_steps or source not in predecessors[target]:
                raise ValueError(f"cannot initialize {target} from {source}")

            if target == "stage_c" and saved.training.continuous_gain != self.config.training.continuous_gain:
                raise ValueError("continuous_gain Stage B and Stage C must be paired")
            if target == "stage_c" and self.config.training.online_gain and not saved.training.online_gain:
                raise ValueError("online_gain Stage C requires an online_gain Stage B checkpoint")

            saved_model, target_model = saved.model, self.config.model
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

            groups = self.model.module_parameters()
            added = []
            if source == "stage0":
                added = groups["m5"] + [
                    p for name, p in self.model.m4.named_parameters()
                    if name in {"fine_start", "fine_end", "sink"}
                ]
            elif source in ("stage_a", "stage_b_explicit") and self.model._has_latent_controller:
                added = [p for name in ("m6", "m7", "m8", "m9") for p in groups[name]]
            allowed_missing = set()
            if added:
                added_ids = {id(p) for p in added}
                allowed_missing = {
                    name for name, p in self.model._method_parameters().items() if id(p) in added_ids
                }
            self.model.load_trainable_state_dict(state["model"], allowed_missing_keys=allowed_missing)
            return self.completed_steps

        if saved != self.config or len(state["rng"]) != self.world_size:
            raise ValueError("resuming requires the same experiment config and world size")
        self.model.load_trainable_state_dict(state["model"])
        self.completed_steps = state["step"]
        self.cursor_state = state["cursor_state"]
        if target == "stage0":
            training = self.config.training
            warmup = training.objective.warmup_steps(training.loop.total_steps)
            phase = 1 if warmup and self.completed_steps <= warmup else 2
            if self.model.stage0_phase != phase:
                self._configure_optimizer(phase)
        if target == "stage_c" and self.config.training.objective.use_soft_gate:
            last_update = max(0, self.completed_steps - 1)
            self.model.gate_temperature = self._gate_temperature(last_update)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"][self.rank], self.device)
        return self.completed_steps
