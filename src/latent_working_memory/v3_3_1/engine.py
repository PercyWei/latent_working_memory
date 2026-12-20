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
from .training.continuous_gain import gain_diagnostics
from .training.samples import ntp_span_indices


def _balanced_shard(shards, rank, sample_work):
    """只在微批的同一槽位交换各卡样本，优先分配卡间差距最大的槽位。"""
    rows = list(zip(*shards, strict=True))
    costs = [[sample_work(sample) for sample in row] for row in rows]
    ranks = range(len(shards))
    loads = [0] * len(shards)
    local = list(shards[rank])
    for i in sorted(range(len(rows)), key=lambda i: max(costs[i]) - min(costs[i]), reverse=True):
        targets = sorted(ranks, key=loads.__getitem__)
        # 等成本样本沿用目标卡顺序，避免在同质微批内做无效交换。
        sources = sorted(targets, key=costs[i].__getitem__, reverse=True)
        for target, source in zip(targets, sources, strict=True):
            loads[target] += costs[i][source]
            if target == rank:
                local[i] = rows[i][source]
    original_peak = max(map(sum, zip(*costs, strict=True)))
    return local if max(loads) < original_peak else shards[rank]


def writer_replay_indices(sample, gradients, objective):
    """按合并后的粗表示梯度筛选，所有诊断分项共用这一组块。"""
    indices = list(range(len(gradients)))
    if sample["kind"] != "qa_collab":
        return indices
    label_free = objective.attribution_control == "c4_soft_gate_only"
    positives = set() if label_free else set(sample["evidence"])
    count = objective.num_hard_negatives + (objective.candidate_pool_size if label_free else 0)
    if len(positives) + count >= len(indices):
        return indices
    negatives = [j for j in indices if j not in positives]
    norms = gradients[negatives].float().flatten(1).norm(dim=1)
    top = norms.argsort(descending=True, stable=True)[:count]
    return sorted(positives.union(negatives[i] for i in top.tolist()))


class TrainingEngine(BaseEngine):
    def __init__(self, model, device=None):
        self.device = initialize_device(device or next(model.parameters()).device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model = model
        model.place_on_device(self.device)
        self.config = model.config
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

        chunks = sample["chunks"]
        replay = self.config.model.lora.encoder.dropout > 0
        contextualized = self.config.model.encoding.mask_type == "chunk_contextualized"
        batch_size = self.config.compute.encode_batch_size
        states = []
        with torch.no_grad():
            if replay and not contextualized:
                writes = []
                for chunk in chunks:
                    states.append(capture_rng(self.device))
                    writes.append(self.model.encode_chunks([chunk]))
                coarse = torch.cat(writes)
                del writes
            else:
                if replay:
                    states.append(capture_rng(self.device))
                coarse = self.model.encode_chunks(chunks)
        train_writer = objective.attribution_control != "c1_frozen_comp"
        coarse.requires_grad_(train_writer)
        writer_grad = None
        if kind == "qa_collab" and objective.attribution_control == "no_route_kl":
            loss, writer_loss = self.model._collaborate(
                sample, coarse, stage_c=True, metrics=metrics, split_writer_loss=True,
            )
            if writer_loss is not None:
                # 仅计算到粗表示为止，不累积读端参数梯度。读端仍按原损失更新一次。
                writer_grad, = torch.autograd.grad(writer_loss, coarse, retain_graph=True)
                del writer_loss
        else:
            loss = self.model.forward_stage_c(sample, coarse, metrics)
        loss.backward()
        value, gradients = loss.detach(), coarse.grad
        del loss, coarse
        if gradients is None:
            return value

        selected = writer_replay_indices(sample, gradients, objective)
        if writer_grad is not None:
            # 难负例始终按本次前向的完整梯度选择，选定后才切换写入端上游。
            gradients = writer_grad

        # Pass 3 重放只影响重算。下一样本继续使用 Pass 2 结束时的随机流。
        after_reader = capture_rng(self.device) if replay else None
        try:
            if contextualized:
                if replay:
                    restore_rng(states[0], self.device)
                    outputs = self.model.encode_chunks(chunks)
                    if len(selected) < len(chunks):
                        upstream = torch.zeros_like(gradients)
                        upstream[selected] = gradients[selected]
                    else:
                        upstream = gradients
                    torch.autograd.backward(outputs, upstream)
                else:
                    outputs = self.model.encode_chunks(chunks, selected)
                    torch.autograd.backward(outputs, gradients[selected])
            elif replay:
                for idx in selected:
                    restore_rng(states[idx], self.device)
                    out = self.model.encode_chunks([chunks[idx]])
                    torch.autograd.backward(out, gradients[idx : idx + 1])
            else:
                for start in range(0, len(selected), batch_size):
                    batch = selected[start : start + batch_size]
                    out = self.model.encode_chunks([chunks[j] for j in batch])
                    torch.autograd.backward(out, gradients[batch])
        finally:
            if replay:
                restore_rng(after_reader, self.device)
        return value

    def _stage_b_self_probability(self):
        training = self.config.training
        progress = (self.completed_steps + 1) / training.loop.total_steps
        objective = training.objective
        fraction = (progress - objective.b1_ratio) / (1 - objective.b1_ratio)
        return objective.max_self_prob * min(1.0, max(0.0, fraction))

    def _continuous_work(self, sample) -> int:
        """估计连续收益版每道题的编码、预填和多轮读取工作量。"""
        model, compute = self.config.model, self.config.compute
        stage_c = self.config.stage == "stage_c"
        lengths = [len(c.token_ids) for c in sample.get("chunks", ())]
        n = len(lengths)
        width = compute.encode_batch_size
        encoder = sum(
            min(width, n - i) * max(lengths[i:i + width]) for i in range(0, n, width)
        )
        if stage_c:
            # Dense Hard 对所有块反传，开启检查点时还需重算编码器。
            encoder *= 3 if compute.checkpoint_encoder else 2
        coarse = n * model.coarse_unit_tokens
        suffix = len(sample["question_ids"]) + len(sample["answer_ids"])
        decoder = len(sample.get("system_ids", ())) + coarse + suffix
        if sample["kind"] == "qa_collab":
            expansion = model.expansion
            limit = expansion.max_total_expanded
            blocks = min(n, limit) if limit is not None else n
            rounds = min(expansion.max_rounds - 1, blocks)
            gold = sample["evidence"][:rounds]
            # 教师每轮只展开一个证据块。自主轨迹用轮次和每轮选块上限近似。
            if stage_c:
                # C 的整条轨迹已由采样器决定，教师预填按批内最长证据块计。
                p = float(sample["self_expand"])
                teacher_tokens = len(gold) * max((lengths[j] for j in gold), default=0)
            else:
                p = sample.get("self_probability", self._stage_b_self_probability())
                teacher_tokens = sum(lengths[j] for j in gold)
            reads = (1 - p) * len(gold) + p * rounds
            selected = min(blocks, rounds * self.model._round_expand_cap(n))
            fine = (1 - p) * teacher_tokens + p * selected * max(lengths)
            # 每轮还要读取可见 KV，短后缀按至少一次单块前向估算调度开销。
            decoder += fine + reads * (max(suffix, model.encoding.max_chunk_tokens) + coarse / 16)
        return encoder + round((3 if compute.checkpoint_decoder else 2) * decoder)

    def _sample_work(self, sample) -> int:
        if self.config.stage != "stage0":
            return (
                sum(len(c.token_ids) for c in sample.get("chunks", ()))
                + len(sample.get("system_ids", ()))
                + len(sample.get("question_ids", ()))
                + len(sample.get("answer_ids", ()))
            )
        chunks = sample["chunks"]
        enc = self.config.model.encoding
        compute = self.config.compute
        gist = enc.num_coarse_tokens if enc.pooling_type == "gist" else 0
        is_ntp = sample["kind"] == "ntp"
        comp_indices = ntp_span_indices(chunks, sample["spans"])[0] if is_ntp else range(len(chunks))
        enc_chunks = [chunks[i] for i in comp_indices]
        if enc.mask_type == "chunk_contextualized" and enc_chunks:
            enc_tokens = sum(len(c.token_ids) for c in chunks[: comp_indices[-1] + 1]) + len(enc_chunks) * gist
        else:
            enc_tokens = len(enc_chunks) * (max((len(c.token_ids) for c in enc_chunks), default=0) + gist)
        wrap_mem = 2 * int(self.config.model.wrapping.wrap_memory)
        dec_tokens = len(enc_chunks) * self.config.model.coarse_unit_tokens
        if is_ntp:
            dec_tokens += len(sample["spans"]) * wrap_mem + self.model.stage0_token_count(sample)
        else:
            dec_tokens += (
                wrap_mem * bool(enc_chunks) + len(sample.get("system_ids", ()))
                + len(sample["question_ids"]) + len(sample["answer_ids"])
            )
        enc_mult = (3 if compute.checkpoint_encoder else 2) if (self.model.stage0_phase == 2 or gist) else 1
        dec_mult = 3 if compute.checkpoint_decoder else 2
        return enc_mult * enc_tokens + dec_mult * dec_tokens

    def _local_samples(self, batches):
        if self.world_size == 1:
            return [s for batch in batches for s in batch]
        sharded = any(s is None for batch in batches for s in batch)
        if (
            self.config.training.continuous_gain
            and all(len(batch) % self.world_size == 0 for batch in batches)
        ):
            # 游标仍然只在所属 rank 分词和打包一次，每个优化步只汇集一次 CPU 样本。
            if sharded:
                local = [s for batch in batches for s in batch[self.rank::self.world_size]]
                shards = [None] * self.world_size
                dist.all_gather_object(shards, local)
            else:
                shards = [
                    [s for batch in batches for s in batch[r::self.world_size]]
                    for r in range(self.world_size)
                ]
            return _balanced_shard(shards, self.rank, self._continuous_work)
        if sharded:
            return [s for batch in batches for s in batch[self.rank::self.world_size]]
        samples = [s for batch in batches for s in batch]
        costs = [self._sample_work(s) for s in samples]
        order = sorted(range(len(samples)), key=lambda i: (-costs[i], i))
        loads = [0] * self.world_size
        assigned = [[] for _ in range(self.world_size)]
        for idx in order:
            target = min(range(self.world_size), key=lambda r: (loads[r], r))
            assigned[target].append(idx)
            loads[target] += costs[idx]
        return [samples[i] for i in sorted(assigned[self.rank])]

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
        for sample in self._local_samples(batches):
            assert sample is not None
            if stage in {"stage_b", "stage_b_explicit"} and "self_probability" not in sample:
                sample = {**sample, "self_probability": self._stage_b_self_probability()}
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
