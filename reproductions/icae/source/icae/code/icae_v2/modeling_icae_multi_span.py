# ICAE that supports multi span concat

import math
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import transformers
from cut_cross_entropy import linear_cross_entropy
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="mistralai/Mistral-7B-v0.1")
    lora_r: int = field(default=128, metadata={"help": "lora rank"})
    lora_dropout: float = field(default=0.05, metadata={"help": "lora dropout"})
    train: bool = field(
        default=True,
        metadata={"help": "Initialize the model for training (True) or inference (False)."},
    )


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    debug_data: bool = field(default=False, metadata={"help": "Use the debug training dataset."})


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    writer_gradient_checkpointing: bool = True
    model_max_length: int = field(
        default=28000,
        metadata={"help": "Maximum document length before dynamic right padding."},
    )
    fixed_mem_size: int = field(
        default=128,
        metadata={"help": "Enalbing the fixed mem size."},
    )
    mean_compression_rate: int = field(
        default=4,
        metadata={"help": "Mean compression rate; default=4"},
    )
    min_tokens_for_lm: int = field(
        default=64,
        metadata={"help": "Minimum tokens for lm objective learning"},
    )
    leave_tokens_for_lm: int = field(
        default=8,
        metadata={"help": "Leave some tokens without loss for lm objective"},
    )
    lm_ratio: float = field(
        default=0.0,
        metadata={"help": "Ratio for LM training."},
    )
    add_special_token_for_lm: bool = field(
        default=False,
        metadata={"help": "Add a special token to the language modeling prompt."},
    )
    restore_from: str = field(
        default="", metadata={"help": "The checkpoint that should be restored from for fine-tuning"}
    )


def print_trainable_parameters(model):
    trainable_parameters = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_parameters += param.numel()
    print(
        f"trainable params: {trainable_parameters} || all params: {all_param} || "
        f"trainable%: {100 * trainable_parameters / all_param}"
    )


def adapter_config():
    return LoraConfig(r=512, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")


def segment_count(length, mem_size, compression_rate):
    if length <= 0:
        raise ValueError("ICAE requires at least one document token")
    return math.ceil(length / (mem_size * compression_rate))


class ICAE(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config, mean_resizing=None):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        load_options = {
            "dtype": torch.bfloat16 if training_args.bf16 else torch.float16,
            "attn_implementation": "flash_attention_2",
        }
        self.icae = AutoModelForCausalLM.from_pretrained(self.model_name, **load_options)
        self.training = self.model_args.train

        self.vocab_size = self.icae.config.vocab_size + 1  # [PAD] token
        self.pad_token_id = self.vocab_size - 1
        self.mean_compression_rate = training_args.mean_compression_rate

        # tunable
        self.mem_size = self.training_args.fixed_mem_size
        self.vocab_size_with_mem = self.vocab_size + self.mem_size

        # special tokens in addition to mem and length tokens
        self.ae_token_id = self.vocab_size_with_mem + 0
        self.lm_token_id = self.vocab_size_with_mem + 1
        self.ft_token_id = self.vocab_size_with_mem + 2

        resize_options = {} if mean_resizing is None else {"mean_resizing": mean_resizing}
        self.icae.resize_token_embeddings(self.vocab_size_with_mem + 3, **resize_options)

        if self.training:
            # 先搬到训练设备，再共享冻结参数；两套模块各自管理梯度检查点。
            self.icae.to(training_args.device)
            self.icae.tie_weights()
            self.icae.requires_grad_(False)
            self.decoder = deepcopy(
                self.icae, {id(parameter): parameter for parameter in self.icae.parameters()}
            )

        self.dim = self.icae.config.hidden_size
        self.icae = get_peft_model(self.icae, lora_config)

        self.memory_token_embed = nn.Embedding(self.mem_size + 3, self.dim, padding_idx=None)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)
        self.bos_id = self.tokenizer.bos_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.register_buffer(
            "append_sequence",
            torch.arange(self.vocab_size, self.vocab_size_with_mem).unsqueeze(0),
            persistent=False,
        )

        if self.training:
            self.init()

    def init(self):
        self.decoder.eval()
        print_trainable_parameters(self)
        if self.training_args.restore_from is not None and self.training_args.restore_from != "":
            print(f"Loading from the pretrained checkpoint: {self.training_args.restore_from}...")
            self.load_adapter_weights(self.training_args.restore_from)
            print(f"Finished loading from {self.training_args.restore_from}")
        checkpoint_options = {"use_reentrant": False}
        self.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_options)
        if self.training_args.writer_gradient_checkpointing:
            self.icae.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=checkpoint_options
            )

    def adapter_parameters(self):
        return {name: param for name, param in self.named_parameters() if param.requires_grad}

    def load_adapter_weights(self, path):
        weights = load_file(str(path))
        expected = self.adapter_parameters().keys()
        if weights.keys() != expected:
            raise ValueError(
                f"ICAE adapter keys differ: missing={sorted(expected - weights.keys())}, "
                f"unexpected={sorted(weights.keys() - expected)}"
            )
        self.load_state_dict(weights, strict=False)

    def compute_num_segments(self, total_length):
        return segment_count(total_length, self.mem_size, self.mean_compression_rate)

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

    def tokens_to_embeddings(self, token_ids):
        embeddings = self.icae.get_base_model().model.embed_tokens(token_ids)
        special_flags = token_ids >= self.vocab_size
        special_ids = token_ids[special_flags] - self.vocab_size
        embeddings[special_flags] = self.memory_token_embed(special_ids).to(embeddings)
        return embeddings

    def _compress(
        self, input_ids: torch.LongTensor = None
    ):  # for inference; compress a fixed length of input into memory slots
        total_length = input_ids.size(1)
        num_segments = self.compute_num_segments(total_length)
        segment_length = math.ceil(total_length / num_segments)

        max_compressed_length = num_segments * self.mem_size
        compress_outputs = torch.zeros((max_compressed_length, self.dim))

        for segment_idx in range(num_segments):
            start_idx = segment_idx * segment_length
            end_idx = min((segment_idx + 1) * segment_length, total_length)
            segment_input_ids = input_ids[:, start_idx:end_idx]
            segment_input_ids = torch.cat([segment_input_ids, self.append_sequence], dim=1)
            mem_flag = segment_input_ids >= self.vocab_size

            segment_input_embedding = self.tokens_to_embeddings(segment_input_ids)

            # compress the current segment
            segment_compress_outputs = self.icae(
                inputs_embeds=segment_input_embedding, output_hidden_states=True
            )
            segment_compress_outputs = segment_compress_outputs.hidden_states[-1]

            # collect memory tokens
            start = segment_idx * self.mem_size
            compress_outputs[start : start + self.mem_size] = segment_compress_outputs[mem_flag]

            del segment_input_ids, segment_input_embedding
            torch.cuda.empty_cache()

        return compress_outputs
