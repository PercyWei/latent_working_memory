"""从本地基座、Stage 2 和可选的 Selector 权重准备 SeDeM 评估。"""

from pathlib import Path

import torch
from transformers import AutoTokenizer

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.sedem.modeling import load_model, load_selector, qa_format, read_config

from .adapter import SeDeMAdapter


def add_arguments(parser):
    parser.add_argument("--model-path", type=Path, required=True, help="本地基座目录")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Stage 2 checkpoint 目录")
    parser.add_argument("--selector-checkpoint", type=Path, help="Selector 目录或权重文件")
    parser.add_argument(
        "--selection-mode", choices=("learned", "off"),
        help="提供 Selector 时默认 learned，否则默认 off",
    )
    parser.add_argument("--top-k", type=int, default=8, help="每题最多选几块，默认 8")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096, help="预填块长，默认 4096")


def checkpoint_settings(
    model_path, checkpoint, selector_checkpoint=None, selection_mode=None, top_k=8,
    prefill_chunk_size=4096,
):
    if type(top_k) is not int or top_k < 1:
        raise ValueError("--top-k must be a positive integer")
    if type(prefill_chunk_size) is not int or prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be a positive integer")
    if selection_mode is None:
        selection_mode = "learned" if selector_checkpoint is not None else "off"
    if selection_mode not in ("learned", "off"):
        raise ValueError("--selection-mode must be learned or off")

    base = Path(model_path).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().absolute()
    config = read_config(checkpoint)
    if config["stage"] != "stage2":
        raise ValueError("SeDeM evaluation requires a Stage 2 checkpoint")
    files = [checkpoint / "sedem_config.json", checkpoint / "model.safetensors"]
    selector = None
    if selection_mode == "learned":
        if selector_checkpoint is None:
            raise ValueError("--selection-mode learned requires --selector-checkpoint")
        selector = Path(selector_checkpoint).expanduser().absolute()
        if selector.is_dir():
            selector = selector / "selector.safetensors"
        files.extend((selector, selector.with_name("selector_config.json")))

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("SeDeM requires a tokenizer EOS token")
    revision = (Path(__file__).resolve().parents[1] / "source/revision").read_text().strip()
    cuda = torch.cuda.is_available()
    return {
        "model_path": str(base), "model_files": file_identity(base),
        "checkpoint": str(checkpoint), "selector_checkpoint": str(selector) if selector else None,
        "checkpoint_files": {k: v for path in files for k, v in file_identity(path).items()},
        "upstream_revision": revision,
        "memory_slots": config["memory_slots"], "compression_factor": config["compression_factor"],
        "selection_mode": selection_mode, "top_k": top_k, "prefill_chunk_size": prefill_chunk_size,
        "input_format": qa_format(tokenizer), "dtype": "bfloat16" if cuda else "float32",
        "attention_implementation": "flash_attention_2" if cuda else "eager",
        "mixed_precision": False,
    }


def configuration(parser, args):
    try:
        return checkpoint_settings(
            args.model_path, args.checkpoint, args.selector_checkpoint, args.selection_mode,
            args.top_k, args.prefill_chunk_size,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))


def output_name(settings):
    mode = f"k{settings['top_k']}" if settings["selection_mode"] == "learned" else "all"
    return f"{mode}_m{settings['memory_slots']}_c{settings['compression_factor']}"


def load_adapter(settings):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(settings["model_path"], settings["checkpoint"], device)
    if (model.memory_slots != settings["memory_slots"]
            or model.compression_factor != settings["compression_factor"]
            or model.input_format != settings["input_format"]):
        raise ValueError("loaded SeDeM model differs from the evaluation plan")
    selector = None
    if settings["selection_mode"] == "learned":
        selector = load_selector(settings["selector_checkpoint"], model)
        selector.requires_grad_(False).eval()
    return SeDeMAdapter(
        model.requires_grad_(False).eval(), selector, settings["top_k"],
        settings["prefill_chunk_size"], settings.get("system_prompt", QA_SYSTEM_PROMPT),
    )
