"""从本地 SSA Qwen2 或 Qwen3 checkpoint 加载分词器、BF16 权重与推理配置。"""

import argparse
import os
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen2Config, Qwen3Config

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import qa_input_format
from ..modeling_qwen3 import GIST_TOKENS, GistQwen3ForCausalLM
from ..source.ssa.gist_qwen2 import GistQwen2ForCausalLM
from .adapter import SSAAdapter


MODELS = {
    "qwen2": (Qwen2Config, GistQwen2ForCausalLM),
    "qwen3": (Qwen3Config, GistQwen3ForCausalLM),
}


def _checkpoint_model(path):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type not in MODELS:
        raise ValueError(f"unsupported SSA model_type: {config.model_type}")
    config_class, model_class = MODELS[config.model_type]
    if not isinstance(config, config_class):
        raise ValueError(f"expected {config_class.__name__} for {config.model_type}")
    return config, model_class


def add_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, required=True, help="本地 SSA Qwen2/Qwen3 目录")
    parser.add_argument("--chunk-size", type=int, nargs="+", default=[8])
    parser.add_argument("--meta-gist", type=int, choices=(0, 1), default=0)
    parser.add_argument("--selective", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--top-k", type=int, help="每级选择的块数上限，默认按序列长度自适应")
    parser.add_argument("--decode-select", choices=("head", "group"), default="head")
    parser.add_argument("--prefill-kernel", choices=("flex", "dense"))
    parser.add_argument("--attn-impl", choices=("sparse", "ref"))
    parser.add_argument("--max-positions", type=int, help="限制包含 gist 和生成预算的总窗口")


def checkpoint_settings(checkpoint, chunk_size=(8,), meta_gist=0, selective=True, top_k=None,
                        decode_select="head", prefill_kernel=None, attn_impl=None,
                        max_positions=None):
    if meta_gist not in (0, 1) or len(chunk_size) != meta_gist + 1 or min(chunk_size) < 1:
        raise ValueError("--chunk-size requires one positive size per gist level")
    if top_k is not None and top_k < 1:
        raise ValueError("--top-k must be positive")
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"--checkpoint must be a local directory: {path}")
    config, _ = _checkpoint_model(path)
    window = config.max_position_embeddings
    if max_positions is not None and not 1 <= max_positions <= window:
        raise ValueError(f"--max-positions must be between 1 and {window}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if not set(GIST_TOKENS).issubset(tokenizer.additional_special_tokens):
        raise ValueError(f"expected SSA additional_special_tokens to contain {GIST_TOKENS}")

    cuda = torch.cuda.is_available()
    attn_impl = attn_impl or ("sparse" if cuda else "ref")
    use_sparse = selective and attn_impl == "sparse"
    prefill_kernel = prefill_kernel or ("flex" if cuda and use_sparse else "dense")
    if prefill_kernel == "flex" and not use_sparse:
        raise ValueError("flex prefill requires --selective --attn-impl sparse")
    if not cuda and (attn_impl != "ref" or prefill_kernel != "dense"):
        raise ValueError("CPU evaluation requires --attn-impl ref --prefill-kernel dense")
    revision = (Path(__file__).resolve().parents[1] / "source/revision").read_text().strip()
    return {
        "checkpoint": str(path), "checkpoint_files": file_identity(path),
        "upstream_revision": revision, "input_format": qa_input_format(tokenizer),
        "gist_token_ids": tokenizer.convert_tokens_to_ids(GIST_TOKENS),
        "chunk_size": list(chunk_size), "meta_gist": meta_gist, "selective": selective,
        "top_k": top_k, "decode_select": decode_select, "attn_impl": attn_impl,
        "prefill_kernel": prefill_kernel, "max_positions": max_positions or window,
        # 第 0 层同样需要四维 gist mask，不能交给只接受 padding mask 的 FA2。
        "attention_implementation": "sdpa" if cuda else "eager",
        "dtype": "bfloat16", "mixed_precision": False,
    }


def configuration(parser, args):
    try:
        return checkpoint_settings(
            args.checkpoint, args.chunk_size, args.meta_gist, args.selective, args.top_k,
            args.decode_select, args.prefill_kernel, args.attn_impl, args.max_positions,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


def output_name(settings):
    chunks = "-".join(map(str, settings["chunk_size"]))
    return f"chunk{chunks}_{settings['decode_select']}"


def load_adapter(settings):
    cuda = torch.cuda.is_available()
    if cuda and "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    checkpoint = settings["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    config, model_class = _checkpoint_model(checkpoint)
    model = model_class.from_pretrained(
        checkpoint, config=config, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=settings["attention_implementation"],
        device_map={"": 0 if cuda else "cpu"},
    )
    model.selective = settings["selective"]
    return SSAAdapter(model.requires_grad_(False).eval(), tokenizer, settings)
