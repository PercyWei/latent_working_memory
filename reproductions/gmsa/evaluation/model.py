"""从本地基座目录和官方或自训 GMSA checkpoint 准备统一 QA 评估。"""

from pathlib import Path

import torch
from transformers import AutoTokenizer

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.gmsa.modeling import (
    DEFAULT_LORA_ALPHA,
    checkpoint_files,
    load_gmsa_checkpoint,
    read_checkpoint_config,
    validate_lora_alpha,
    validate_window,
)
from .locomo_adapter import GMSALoCoMo, gmsa_input_format


def add_arguments(parser):
    parser.add_argument("--model-path", type=Path, required=True, help="本地基座和 tokenizer 目录")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="GMSA 官方或自训 checkpoint 目录，或官方 .bin 权重文件")
    parser.add_argument("--merge-size", type=int, default=16, help="每个记忆槽合并的 token 数，默认 16")
    parser.add_argument("--enc-window", type=int, default=0,
                        help="编码窗长，正数须为合并组长的整数倍，默认 0 表示整段编码")
    parser.add_argument("--lora-alpha", type=float, help="官方权重默认 32，自训权重须与配置一致")
    parser.add_argument("--max-encode-batch-size", type=int, default=32,
                        help="每批编码的完整窗口数上限，默认 32，0 表示不分批")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096,
                        help="解码器共享前缀分块预填长度，默认 4096")


def checkpoint_settings(model_path, checkpoint, merge_size=16, enc_window=0, lora_alpha=None,
                        max_encode_batch_size=32, prefill_chunk_size=4096):
    validate_window(enc_window, merge_size)
    if max_encode_batch_size < 0:
        raise ValueError("--max-encode-batch-size must be nonnegative")
    if prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be positive")
    base = Path(model_path).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().absolute()
    files = checkpoint_files(checkpoint)
    if files[0].suffix == ".bin":
        lora_alpha = DEFAULT_LORA_ALPHA if lora_alpha is None else lora_alpha
        validate_lora_alpha(lora_alpha)
    else:
        lora_alpha = read_checkpoint_config(checkpoint, lora_alpha)["lora_alpha"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    revision = (Path(__file__).resolve().parents[1] / "source/revision").read_text().strip()
    return {
        "model_path": str(base), "model_files": file_identity(base),
        "checkpoint": str(checkpoint),
        "checkpoint_files": {k: v for path in files for k, v in file_identity(path).items()},
        "upstream_revision": revision, "merge_size": merge_size, "enc_window": enc_window,
        "lora_alpha": lora_alpha, "max_encode_batch_size": max_encode_batch_size,
        "prefill_chunk_size": prefill_chunk_size, "input_format": gmsa_input_format(tokenizer),
        "dtype": "bfloat16",
        "attention_implementation": "flash_attention_2" if torch.cuda.is_available() else "eager",
    }


def configuration(parser, args):
    try:
        return checkpoint_settings(args.model_path, args.checkpoint, args.merge_size, args.enc_window,
                                   args.lora_alpha, args.max_encode_batch_size, args.prefill_chunk_size)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def output_name(settings):
    return f"cr{settings['merge_size']}_w{settings['enc_window']}"


def checkpoint_display_name(checkpoint):
    checkpoint = Path(checkpoint)
    return checkpoint.stem if checkpoint.is_file() else checkpoint.name


def load_adapter(settings):
    base = settings["model_path"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    input_format = gmsa_input_format(tokenizer)
    if input_format != settings["input_format"]:
        raise ValueError("loaded GMSA input format differs from the evaluation plan")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_gmsa_checkpoint(base, settings["checkpoint"], device, settings["lora_alpha"])
    return GMSALoCoMo(
        model, tokenizer, input_format, settings["merge_size"],
        settings["enc_window"], settings["max_encode_batch_size"], settings["prefill_chunk_size"],
        settings.get("system_prompt", QA_SYSTEM_PROMPT),
    )


load_longmemeval_adapter = load_adapter
