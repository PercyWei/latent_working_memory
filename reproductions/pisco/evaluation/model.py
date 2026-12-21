"""从本地解码器和 PISCO checkpoint 准备统一 QA 评估。"""

from pathlib import Path

import torch
from transformers import AutoTokenizer

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, qa_input_format
from reproductions.pisco.modeling import load_pisco_checkpoint, read_checkpoint_config, validate_window
from .locomo_adapter import PISCOLoCoMo


def add_arguments(parser):
    parser.add_argument("--model-path", type=Path, required=True, help="本地解码器基座和 tokenizer 目录")
    parser.add_argument("--checkpoint", type=Path, required=True, help="PISCO checkpoint 目录")
    parser.add_argument("--enc-window", type=int, default=128,
                        help="每个编码窗口的正文 token 数，默认 128，须大于或等于压缩倍率")
    parser.add_argument("--max-encode-batch-size", type=int, default=32,
                        help="每批编码的完整窗口数上限，默认 32，0 表示不分批")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096,
                        help="解码器共享前缀分块预填长度，默认 4096")


def checkpoint_settings(model_path, checkpoint, enc_window=128, max_encode_batch_size=32,
                        prefill_chunk_size=4096):
    if type(max_encode_batch_size) is not int or max_encode_batch_size < 0:
        raise ValueError("--max-encode-batch-size must be a nonnegative integer")
    if type(prefill_chunk_size) is not int or prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be a positive integer")
    base = Path(model_path).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().absolute()
    config = read_checkpoint_config(checkpoint)
    validate_window(enc_window, config["compr_rate"])
    files = (checkpoint / "config.json", checkpoint / "compressor",
             checkpoint / "connector.safetensors", checkpoint / "decoder_adapter.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("PISCO requires a tokenizer EOS token")
    revision = (Path(__file__).resolve().parents[1] / "source/revision").read_text().strip()
    return {
        "model_path": str(base), "model_files": file_identity(base),
        "checkpoint": str(checkpoint),
        "checkpoint_files": {k: v for path in files for k, v in file_identity(path).items()},
        "upstream_revision": revision,
        "compr_rate": config["compr_rate"], "enc_window": enc_window,
        "lora_r_decoder": config["lora_r_decoder"], "stage": config["stage"],
        "max_encode_batch_size": max_encode_batch_size, "prefill_chunk_size": prefill_chunk_size,
        "input_format": qa_input_format(tokenizer), "dtype": "bfloat16",
        "attention_implementation": "flash_attention_2" if torch.cuda.is_available() else "eager",
    }


def configuration(parser, args):
    try:
        return checkpoint_settings(args.model_path, args.checkpoint, args.enc_window,
                                   args.max_encode_batch_size, args.prefill_chunk_size)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def output_name(settings):
    return f"cr{settings['compr_rate']}_w{settings['enc_window']}"


def load_adapter(settings):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_pisco_checkpoint(settings["checkpoint"], settings["model_path"], device)
    if model.compr_rate != settings["compr_rate"]:
        raise ValueError("loaded PISCO compression settings differ from the evaluation plan")
    if qa_input_format(model.decoder_tokenizer) != settings["input_format"]:
        raise ValueError("loaded PISCO input format differs from the evaluation plan")
    return PISCOLoCoMo(
        model.requires_grad_(False).eval(), settings["input_format"], settings["enc_window"],
        settings["max_encode_batch_size"], settings["prefill_chunk_size"],
        settings.get("system_prompt", QA_SYSTEM_PROMPT),
    )


load_longmemeval_adapter = load_adapter
