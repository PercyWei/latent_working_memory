"""加载本地 Activation Beacon Qwen2 或 Qwen3 权重，固定单一压缩倍率。"""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, qa_input_format
from ..modeling_qwen3 import BeaconQwen3Config, BeaconQwen3ForCausalLM
from ..source.activation_beacon.src.qwen2.modeling_qwen2 import (
    BeaconQwen2ForCausalLM,
    Qwen2Config,
)
from .adapter import ActivationBeaconAdapter

MODELS = {
    "qwen2": (Qwen2Config, BeaconQwen2ForCausalLM),
    "qwen3": (BeaconQwen3Config, BeaconQwen3ForCausalLM),
}


def add_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, required=True, help="本地 Beacon 模型目录")
    parser.add_argument("--beacon-ratio", type=int, choices=(2, 4, 8, 16, 32), default=4)
    parser.add_argument("--beacon-window", type=int, help="默认使用 checkpoint 窗长")
    parser.add_argument("--beacon-stride", type=int, help="默认使用 checkpoint 步长")
    parser.add_argument("--max-context-tokens", type=int, help="超过此正文长度时跳过整篇")
    parser.add_argument("--prefill-chunk-size", type=int, help="每次预填的输入长度，默认一个窗口")


def configuration(parser, args):
    checkpoint = args.checkpoint.expanduser().resolve()
    path = checkpoint / "config.json"
    if not path.is_file():
        parser.error(f"--checkpoint must contain config.json: {checkpoint}")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["model_type"] not in MODELS or config.get("beacon_pos") != "interleave":
        parser.error("expected an interleaved Activation Beacon Qwen2 or Qwen3 checkpoint")
    window = config["beacon_window"] if args.beacon_window is None else args.beacon_window
    stride = config["beacon_stride"] if args.beacon_stride is None else args.beacon_stride
    if window != stride or window < 1 or stride % args.beacon_ratio:
        parser.error("interleave needs equal positive window and stride divisible by beacon ratio")
    if args.max_context_tokens is not None and args.max_context_tokens < 1:
        parser.error("--max-context-tokens must be positive")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < 1:
        parser.error("--prefill-chunk-size must be positive")

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False,
    )
    input_format = qa_input_format(tokenizer)
    # 官方 Qwen2 模板在没有 system 消息时自动补入这段文本。LongBench Pro 要求仅有用户消息。
    if config["model_type"] == "qwen2":
        input_format["chat_template"] = input_format["chat_template"].replace(
            "{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}", "",
        )
    revision = Path(__file__).resolve().parents[1] / "source/revision"
    return {
        "checkpoint": str(checkpoint), "checkpoint_files": file_identity(checkpoint),
        "upstream_revision": revision.read_text().strip(), "input_format": input_format,
        "beacon_ratio": args.beacon_ratio, "beacon_ratio_mix": "step-random",
        "beacon_window": window, "beacon_stride": stride,
        "beacon_sink_size": config["beacon_sink_size"],
        "max_context_tokens": args.max_context_tokens,
        "prefill_chunk_size": args.prefill_chunk_size,
        "model_window": config["max_position_embeddings"],
        "dtype": "bfloat16", "mixed_precision": False,
        "attention_implementation": "flash_attention_2" if torch.cuda.is_available() else "eager",
    }


def output_name(settings):
    return f"cr{settings['beacon_ratio']}_w{settings['beacon_window']}"


def load_adapter(settings):
    checkpoint = settings["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False,
    )
    raw_config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    config_class, model_class = MODELS[raw_config["model_type"]]
    config = config_class.from_dict(
        raw_config,
        beacon_ratio=[settings["beacon_ratio"]], beacon_ratio_mix=settings["beacon_ratio_mix"],
        beacon_window=settings["beacon_window"], beacon_stride=settings["beacon_stride"],
    )
    model, info = model_class.from_pretrained(
        checkpoint, config=config, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation=settings["attention_implementation"],
        device_map={"": 0 if torch.cuda.is_available() else "cpu"}, output_loading_info=True,
    )
    if info["missing_keys"] or info["unexpected_keys"]:
        raise ValueError(f"incompatible Beacon {config.model_type} checkpoint: {info}")
    return ActivationBeaconAdapter(
        model.requires_grad_(False).eval(), tokenizer, settings["input_format"],
        settings["max_context_tokens"], settings["prefill_chunk_size"],
        settings.get("system_prompt", QA_SYSTEM_PROMPT),
    )
