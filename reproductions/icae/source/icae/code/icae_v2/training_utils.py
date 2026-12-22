import math
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from cut_cross_entropy import linear_cross_entropy
from safetensors.torch import save_file
from torch.nn.utils.rnn import pad_sequence
from transformers import Trainer
from transformers.trainer import TRAINING_ARGS_NAME
from transformers.trainer_utils import get_last_checkpoint

from reproductions.icae.formatting import icae_input_format
from .modeling_icae_multi_span import ICAE, segment_count


def weights_path(directory: Path) -> Path:
    directory = Path(directory).resolve()
    prefix, _, step = directory.name.partition("-")
    if prefix == "checkpoint" and step:
        return directory / f"{directory.parent.name}_step-{step}.safetensors"
    return directory / f"{directory.name}.safetensors"


class ICAEForTraining(ICAE):
    """训练与验证的损失依赖 CCE，独立生成只加载 ICAE 基类。"""

    def forward(
        self, input_ids, prompt_answer_ids, labels, document_lengths=None, num_items_in_batch=None
    ):
        if document_lengths is None:
            document_lengths = input_ids.ne(self.pad_token_id).sum(dim=1).tolist()
        segments = []
        for document, length in zip(input_ids, document_lengths, strict=True):
            width = math.ceil(length / self.compute_num_segments(length))
            segments.extend(document[:length].split(width))
        padded = pad_sequence(
            segments, batch_first=True, padding_value=self.pad_token_id, padding_side="left"
        )
        writer_ids = torch.cat((padded, self.append_sequence.expand(len(segments), -1)), dim=1)
        base = self.icae.get_base_model()
        writer_mask = writer_ids.ne(self.pad_token_id)
        hidden = base.model(
            inputs_embeds=self.tokens_to_embeddings(writer_ids),
            attention_mask=writer_mask,
            position_ids=writer_mask.long().cumsum(dim=1).sub_(1).clamp_min_(0),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        # 按正文、段、槽位顺序展平，恰好对应 Reader 占位符的行优先顺序。
        memories = hidden[:, -self.mem_size :].reshape(-1, self.dim)
        reader_embeddings = self.tokens_to_embeddings(prompt_answer_ids)
        slots = (prompt_answer_ids >= self.vocab_size) & (
            prompt_answer_ids < self.vocab_size_with_mem
        )
        reader_embeddings[slots] = memories.to(reader_embeddings)
        reader_mask = prompt_answer_ids.ne(self.pad_token_id)
        reader = self.decoder if self.model_args.train else base
        with nullcontext() if self.model_args.train else self.icae.disable_adapter():
            reader_hidden = reader.model(
                inputs_embeds=reader_embeddings,
                attention_mask=reader_mask,
                position_ids=reader_mask.long().cumsum(dim=1).sub_(1).clamp_min_(0),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            targets = labels[:, 1:]
            supervised = targets.ne(-100) & reader_mask[:, 1:]
            rows, positions = supervised.nonzero(as_tuple=True)
            # PAD 是首个扩展 ID，Reader 的交叉熵只在原词表上归一化。
            bias = reader.lm_head.bias
            token_losses = linear_cross_entropy(
                reader_hidden[rows, positions],
                reader.lm_head.weight[: self.pad_token_id],
                targets[rows, positions],
                bias=bias[: self.pad_token_id] if bias is not None else None,
                reduction="none",
                impl="cce_exact",
            )
        # 原实现每篇正文内先对监督 token 求均值，再按正文等权累积梯度。
        token_counts = supervised.sum(dim=1)
        documents = labels.size(0) if num_items_in_batch is None else num_items_in_batch
        loss = (token_losses / token_counts[rows]).sum() / documents
        return {"loss": loss}


class ICAETrainer(Trainer):
    """沿用 Trainer 的优化器及随机数状态断点，模型文件仅保存可训练参数。"""

    def __init__(self, tracking, **kwargs):
        super().__init__(callbacks=[tracking], **kwargs)
        self.tracking = tracking
        self.model_accepts_loss_kwargs = True

    def _save(self, output_dir=None, state_dict=None):
        # Trainer 只在负责保存的进程调用 _save，参数名取自原始 ICAE 模型。
        parameters = self.model.adapter_parameters()
        if state_dict is None:
            state_dict = parameters
        weights = {name: state_dict[name].detach().cpu().contiguous() for name in parameters}
        directory = Path(output_dir or self.args.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        target = weights_path(directory)
        temporary = target.with_suffix(".safetensors.tmp")
        save_file(weights, str(temporary), metadata={"format": "pt"})
        temporary.replace(target)
        torch.save(self.args, directory / TRAINING_ARGS_NAME)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        # 基座与冻结的解码器已经从 model_name_or_path 初始化。
        target = self.model if model is None else self.accelerator.unwrap_model(model)
        target.load_adapter_weights(weights_path(resume_from_checkpoint))

    def _load_best_model(self):
        self._load_from_checkpoint(self.state.best_model_checkpoint)

    def _get_num_items_in_batch(self, batch_samples, device):
        # 学习目标按文档等权。每个 rank 的 batch 由 Accelerate 补齐至同样大小。
        lengths = [length for batch in batch_samples for length in batch["document_lengths"]]
        if device.type == "cuda" and torch.is_grad_enabled():
            self.tracking.add_document_tokens(sum(lengths))
        return len(lengths)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Accelerate 会复制样本补齐 DDP 尾批，而 Trainer 会先在卡内取 loss 均值再裁剪。
        state = self.accelerator.gradient_state
        if state.end_of_dataloader and state.remainder > 0:
            size = self.args.eval_batch_size
            real = state.remainder - self.accelerator.process_index * size
            if 0 < real < len(inputs["labels"]):
                inputs = {key: value[:real] for key, value in inputs.items()}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)


def train_model(model, train_dataset, eval_dataset, training_args, data_collator, tracking):
    directory = Path(training_args.output_dir)
    checkpoint = None
    if directory.is_dir() and not training_args.overwrite_output_dir:
        checkpoint = get_last_checkpoint(str(directory))
        if checkpoint is None and any(directory.iterdir()):
            raise ValueError(f"{directory} has no Trainer checkpoint; use a new output directory")
    checkpoint = training_args.resume_from_checkpoint or checkpoint
    trainer = ICAETrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tracking=tracking,
    )
    # 所有 rank 完成输出目录检查后，主进程才能创建 run 身份和日志。
    trainer.accelerator.wait_for_everyone()
    with tracking.session(trainer.is_world_process_zero(), resume=checkpoint is not None):
        result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", result.metrics)
        if eval_dataset is not None:
            # 最后一步已周期验证时直接保存这组数值，避免重复评估和重复记录。
            metrics = next(
                (
                    row
                    for row in reversed(trainer.state.log_history)
                    if row["step"] == trainer.state.global_step and "eval_loss" in row
                ),
                None,
            )
            if metrics is None:
                metrics = trainer.evaluate()
            trainer.log_metrics("eval", metrics)
            trainer.save_metrics("eval", metrics)


def text_extraction(input_ids, length, lm_ratio=0.0):
    input_len = len(input_ids)
    if not input_len:
        raise ValueError("Cannot construct an ICAE pretraining target from an empty document")
    if random.random() >= lm_ratio:
        if input_len <= length:
            return input_ids, []
        start = random.randint(0, input_len - length)
        return input_ids[start : start + length], []

    if input_len <= length:
        end = random.randint(0, input_len - 1) + 1
        return input_ids[:end], input_ids[end:]
    start = random.randint(0, input_len - length)
    return input_ids[start : start + length], input_ids[start + length :]


class ICAETrainingInputs:
    """逐样本构建 Writer 输入和只对答案计算损失的 Reader 输入。仅保留分词器及配置。"""

    def __init__(self, model, stage):
        args = model.training_args
        self.tokenizer = model.tokenizer
        self.window = model.icae.config.max_position_embeddings
        self.max_length = args.model_max_length
        self.mem_size = model.mem_size
        self.compression_rate = model.mean_compression_rate
        self.first_mem_id = model.vocab_size
        self.ae_id = model.ae_token_id
        self.lm_id = model.lm_token_id
        self.eos_id = model.eos_id
        if self.eos_id is None:
            raise ValueError("ICAE training requires a tokenizer EOS token")
        self.min_tokens_for_lm = args.min_tokens_for_lm
        self.leave_tokens_for_lm = args.leave_tokens_for_lm
        self.add_lm_token = args.add_special_token_for_lm
        if stage == "finetuned":
            self.template = icae_input_format(
                self.tokenizer, stage, model.ft_token_id, system_prompt=None
            )

    def tokenize(self, examples, field, **options):
        values = examples[field]
        for index, value in enumerate(values):
            if not isinstance(value, str) or not value or value.isspace():
                raise ValueError(f"ICAE batch row {index}: {field!r} requires nonblank text")
        token_ids = self.tokenizer(values, return_attention_mask=False, **options)["input_ids"]
        if field in ("text", "input"):
            for index, tokens in enumerate(token_ids):
                if not tokens:
                    raise ValueError(
                        f"ICAE batch row {index}: document field {field!r} produced zero tokens. "
                        "Clean the dataset with prepare_data --model-path before training."
                    )
        return token_ids

    def memory_slots(self, document):
        count = segment_count(len(document), self.mem_size, self.compression_rate)
        writer_length = math.ceil(len(document) / count) + self.mem_size
        if writer_length > self.window:
            raise ValueError(f"ICAE writer needs {writer_length} positions (window {self.window})")
        return [self.first_mem_id] * (count * self.mem_size)

    def append_example(self, output, document, prompt, answer, skip=0):
        reader_ids = prompt + answer
        if len(reader_ids) > self.window:
            raise ValueError(
                f"ICAE reader needs {len(reader_ids)} positions (window {self.window})"
            )
        output["input_ids"].append(document)
        output["prompt_answer_ids"].append(reader_ids)
        output["labels"].append([-100] * (len(prompt) + skip) + answer[skip:])

    def pretrain(self, examples, lm_ratio=0.0, validation=False):
        output = {"input_ids": [], "prompt_answer_ids": [], "labels": []}
        texts = self.tokenize(examples, "text", truncation=False)
        for tokens in texts:
            if validation:
                document, continuation = tokens[: self.max_length], []
            else:
                document, continuation = text_extraction(tokens, self.max_length, lm_ratio)
            prompt = self.memory_slots(document)
            if (
                len(continuation) > self.min_tokens_for_lm
                and self.max_length > self.leave_tokens_for_lm
            ):
                if self.add_lm_token:
                    prompt.append(self.lm_id)
                self.append_example(
                    output,
                    document,
                    prompt,
                    continuation[: self.max_length],
                    self.leave_tokens_for_lm,
                )
            else:
                self.append_example(
                    output, document, prompt + [self.ae_id], document + [self.eos_id]
                )
        return output

    def finetune(self, examples):
        output = {"input_ids": [], "prompt_answer_ids": [], "labels": []}
        documents = self.tokenize(examples, "input", truncation=True, max_length=self.max_length)
        prompts = self.tokenize(examples, "prompt", add_special_tokens=False)
        answers = self.tokenize(examples, "answer", add_special_tokens=False)
        for document, prompt, answer in zip(documents, prompts, answers, strict=True):
            reader_prompt = (
                self.template["reader_prefix_ids"]
                + self.memory_slots(document)
                + self.template["question_prefix_ids"]
                + prompt
                + self.template["answer_prefix_ids"]
            )
            self.append_example(output, document, reader_prompt, answer + [self.eos_id])
        return output
