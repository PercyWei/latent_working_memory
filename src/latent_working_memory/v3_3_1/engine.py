"""verl 训练引擎，支持 Stage C 全块直接反传和 GradCache 选块重算。"""

from contextlib import contextmanager
from math import ceil

import torch
import torch.distributed as dist
from tensordict import TensorDict
from verl.utils.torch_functional import get_cosine_schedule_with_warmup
from verl.workers.config import FSDPOptimizerConfig
from verl.workers.config.optimizer import build_optimizer
from verl.workers.engine import BaseEngine

from latent_working_memory.runtime import capture_rng, initialize_device

from .training import checkpoint, schedule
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
        # 连续收益 C 和 C-1 共用硬展开前向，冻结的写入端由 encode_chunks 自动关闭梯度。
        if kind == "general_instruct" or not objective.use_grad_cache:
            loss = self.model.forward_stage_c(sample, metrics=metrics)
            loss.backward()
            return loss.detach()
        return backward_with_replay(self.model, sample, metrics)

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
        if stage == "stage_a" or (stage == "stage_b" and training.continuous_gain):
            keys += ("qa_expanded_tokens",)
        totals = torch.zeros(len(keys), 2, device=self.device, dtype=torch.float64)
        trajectories = []
        _, self_probability = schedule.stage_b_schedule(self.config, self.completed_steps)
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
            elif stage == "stage_a" and sample["kind"] == "qa_collab":
                expanded = sample.get("expanded", sample["evidence"])
                components["qa_expanded_tokens"] = sum(len(sample["chunks"][j].token_ids) for j in expanded)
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
            key: total / (count if per_component or key == "qa_expanded_tokens" else self._normalizer)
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
            if schedule.stage0_phase(training, self.completed_steps) == 2:
                self._configure_optimizer(2)
        if self.config.stage == "stage_c" and training.objective.use_soft_gate:
            self.model.gate_temperature = schedule.gate_temperature(training, self.completed_steps)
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
        local = capture_rng(self.device)
        states = [local]
        if self.world_size > 1:
            states = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object(local, states, dst=0)
        return checkpoint.commit_checkpoint(self, output_dir, cursor_state, states)

    def load_checkpoint(self, path, resume=None):
        state, saved = checkpoint.read_checkpoint(path, self.config)
        if resume is None:
            resume = self.config.stage == saved.stage
        if resume:
            checkpoint.resume_training(self, state, saved)
        else:
            checkpoint.initialize_from_stage(self, state, saved)
        return self.completed_steps
