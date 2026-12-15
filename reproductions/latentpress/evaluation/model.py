"""从本地解码器与 LatentPress 的投影头、门控头加载纯软槽模型。"""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.latentpress.modeling import (
    LatentPressCompressor,
    load_decoder,
    read_checkpoint_config,
    validate_window,
)
from .locomo_adapter import LatentPressLoCoMo, latentpress_input_format


def add_arguments(parser):
    parser.add_argument("--model-path", type=Path, required=True, help="本地冻结解码器及 tokenizer 目录")
    parser.add_argument("--checkpoint", type=Path, required=True, help="LatentPress checkpoint 目录")
    parser.add_argument("--enc-window", type=int, default=512,
                        help="编码窗口长度，默认 512，须为压缩倍率的整数倍，0 表示整段编码")
    parser.add_argument("--max-encode-batch-size", type=int, default=32,
                        help="每批编码的完整窗口数上限，默认 32，0 表示不分批")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096,
                        help="解码器共享前缀分块预填长度，默认 4096")


def checkpoint_settings(model_path, checkpoint, enc_window=512, max_encode_batch_size=32,
                        prefill_chunk_size=4096):
    if max_encode_batch_size < 0:
        raise ValueError("--max-encode-batch-size must be nonnegative")
    if prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be positive")
    base = Path(model_path).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    config_path = checkpoint / "config.json"
    weights = checkpoint / "adapter.safetensors"
    if not config_path.is_file() or not weights.is_file():
        raise ValueError(f"--checkpoint must contain config.json and adapter.safetensors: {checkpoint}")
    config = read_checkpoint_config(checkpoint)
    validate_window(enc_window, config["factor"])
    decoder_config = AutoConfig.from_pretrained(base, local_files_only=True)
    if config["base_hidden_size"] != decoder_config.hidden_size:
        raise ValueError("LatentPress base_hidden_size differs from the decoder hidden size")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    revision = (Path(__file__).resolve().parents[1] / "source/revision").read_text().strip()
    return {
        "model_path": str(base), "model_files": file_identity(base),
        "checkpoint": str(checkpoint),
        "checkpoint_files": {**file_identity(config_path), **file_identity(weights)},
        "upstream_revision": revision, "mode": config["mode"], "pool_mode": config["pool_mode"],
        "train_encoder": config["train_encoder"], "base_hidden_size": config["base_hidden_size"],
        "factor": config["factor"], "enc_layers": config["enc_layers"], "enc_window": enc_window,
        "max_encode_batch_size": max_encode_batch_size, "prefill_chunk_size": prefill_chunk_size,
        "input_format": latentpress_input_format(tokenizer),
        "dtype": "bfloat16",
        "attention_implementation": "flash_attention_2" if torch.cuda.is_available() else "eager",
    }


def configuration(parser, args):
    try:
        return checkpoint_settings(args.model_path, args.checkpoint, args.enc_window,
                                   args.max_encode_batch_size, args.prefill_chunk_size)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def output_name(settings):
    return f"cr{settings['factor']}_w{settings['enc_window']}"


def load_adapter(settings):
    base = settings["model_path"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    input_format = latentpress_input_format(tokenizer)
    if input_format != settings["input_format"]:
        raise ValueError("loaded LatentPress input format differs from the evaluation plan")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    decoder = load_decoder(base, device)
    compressor = LatentPressCompressor.load_checkpoint(settings["checkpoint"], decoder)
    if compressor.factor != settings["factor"] or compressor.enc_layers != settings["enc_layers"]:
        raise ValueError("loaded LatentPress compression settings differ from the evaluation plan")
    return LatentPressLoCoMo(
        compressor.requires_grad_(False).eval(), tokenizer, input_format, settings["enc_window"],
        settings["max_encode_batch_size"], settings["prefill_chunk_size"],
        settings.get("system_prompt", QA_SYSTEM_PROMPT),
    )


load_longmemeval_adapter = load_adapter
