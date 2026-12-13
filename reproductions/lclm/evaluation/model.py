"""从自包含的本地 LCLM checkpoint 加载压缩模型或同权重纯文本 decoder。"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.lclm.source.lclm.latent_context import LCLM, LCLMProcessor
from .locomo_adapter import LCLMLoCoMo, LCLMFullContextLoCoMo, lclm_input_format


def add_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, required=True, help="自包含的本地 LCLM checkpoint 目录")
    parser.add_argument("--mode", choices=("compressed", "full_context"), default="compressed",
                        help="使用记忆槽或直接读取完整正文，默认 compressed")
    parser.add_argument("--max-encode-batch-size", type=int, default=32,
                        help="编码器每批最多处理的窗口数，默认 32，0 表示不分批")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096,
                        help="decoder 前缀分块预填长度，默认 4096")


def validate_model_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("LCLM model_config.json must contain an object")
    ratio = cfg.get("compression_ratio")
    window = cfg.get("encoder_window_size")
    if type(ratio) is not int or ratio <= 0:
        raise ValueError("LCLM compression_ratio must be a positive integer")
    if type(window) is not int or window <= 0 or window % ratio:
        raise ValueError("LCLM encoder_window_size must be a positive integer multiple of compression_ratio")
    if cfg.get("pooling") != "mean":
        raise ValueError("LCLM evaluation requires pooling=mean")
    if cfg.get("encoder_mask_type") != "causal":
        raise ValueError("LCLM evaluation requires encoder_mask_type=causal")
    if type(cfg.get("boundary_overlap")) is not int or cfg["boundary_overlap"] != 0:
        raise ValueError("LCLM evaluation requires boundary_overlap=0")
    if cfg.get("adapter_type") not in ("mlp", "mlp_attn", "attn_mlp"):
        raise ValueError("LCLM adapter_type must be mlp, mlp_attn or attn_mlp")


def checkpoint_settings(checkpoint, mode, max_encode_batch_size=32, prefill_chunk_size=4096):
    if max_encode_batch_size < 0:
        raise ValueError("--max-encode-batch-size must be nonnegative")
    if prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be positive")
    checkpoint = Path(checkpoint).expanduser().resolve()
    config_path = checkpoint / "model_config.json"
    decoder = checkpoint / "decoder"
    if not config_path.is_file() or not decoder.is_dir():
        raise ValueError(f"--checkpoint must contain model_config.json and decoder/: {checkpoint}")
    paths = [config_path, decoder]
    if mode == "compressed":
        encoder = checkpoint / "encoder"
        adapter = checkpoint / "adapter/adapter.safetensors"
        if not encoder.is_dir() or not adapter.is_file():
            raise ValueError(f"compressed mode requires encoder/ and adapter/adapter.safetensors: {checkpoint}")
        paths.extend((encoder, adapter))

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    validate_model_config(cfg)
    tokenizer = AutoTokenizer.from_pretrained(decoder, local_files_only=True)
    checkpoint_files = {}
    for path in paths:
        checkpoint_files.update(file_identity(path))
    revision = (Path(__file__).resolve().parents[1] / "source/revision").read_text().strip()
    return {
        "checkpoint": str(checkpoint), "checkpoint_files": checkpoint_files,
        "upstream_revision": revision, "mode": mode,
        "compression_ratio": cfg["compression_ratio"] if mode == "compressed" else 1,
        "checkpoint_compression_ratio": cfg["compression_ratio"],
        "encoder_window_size": cfg["encoder_window_size"], "pooling": cfg["pooling"],
        "encoder_mask_type": cfg["encoder_mask_type"], "boundary_overlap": cfg["boundary_overlap"],
        "adapter_type": cfg["adapter_type"], "num_adapter_layers": cfg.get("num_adapter_layers", 1),
        "max_encode_batch_size": max_encode_batch_size, "prefill_chunk_size": prefill_chunk_size,
        "input_format": lclm_input_format(tokenizer, mode),
        "dtype": "bfloat16", "attention_implementation": "flash_attention_2",
    }


def configuration(parser, args):
    try:
        return checkpoint_settings(args.checkpoint, args.mode, args.max_encode_batch_size, args.prefill_chunk_size)
    except ValueError as error:
        parser.error(str(error))


def output_name(settings):
    return "full_context" if settings["mode"] == "full_context" else f"cr{settings['compression_ratio']}"


def load_adapter(settings):
    if not torch.cuda.is_available():
        raise RuntimeError("LCLM evaluation requires CUDA and FlashAttention 2")
    checkpoint = Path(settings["checkpoint"])
    decoder_tokenizer = AutoTokenizer.from_pretrained(checkpoint / "decoder", local_files_only=True)
    input_format = lclm_input_format(decoder_tokenizer, settings["mode"])
    if input_format != settings["input_format"]:
        raise ValueError("loaded LCLM input format differs from the evaluation plan")
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, attn_implementation="flash_attention_2",
                  device_map={"": 0})
    decoder = AutoModelForCausalLM.from_pretrained(checkpoint / "decoder", **kwargs)
    system_prompt = settings.get("system_prompt", QA_SYSTEM_PROMPT)
    if settings["mode"] == "full_context":
        return LCLMFullContextLoCoMo(decoder.requires_grad_(False).eval(), decoder_tokenizer, input_format,
                                  settings["prefill_chunk_size"], system_prompt)

    encoder = AutoModel.from_pretrained(checkpoint / "encoder", **kwargs)
    embed_tokenizer = AutoTokenizer.from_pretrained(checkpoint / "encoder", local_files_only=True)
    processor = LCLMProcessor(
        decoder_tokenizer=decoder_tokenizer, embed_tokenizer=embed_tokenizer,
        compression_ratio=settings["compression_ratio"], use_memory_wrapping=True,
    )
    model = LCLM(
        decoder=decoder, decoder_tokenizer=decoder_tokenizer, embed_model=encoder,
        embed_tokenizer=embed_tokenizer, processor=processor,
        compression_ratio=settings["compression_ratio"], encoder_window_size=settings["encoder_window_size"],
        pooling=settings["pooling"], encoder_mask_type=settings["encoder_mask_type"],
        boundary_overlap=settings["boundary_overlap"], adapter_type=settings["adapter_type"],
        num_adapter_layers=settings["num_adapter_layers"], max_encode_batch_size=settings["max_encode_batch_size"],
        train_decoder=False, train_encoder=False, use_fused_ce=False,
    )
    model.adapter.load_state_dict(load_safetensors(checkpoint / "adapter/adapter.safetensors"), strict=True)
    model.adapter.to(device=decoder.device, dtype=torch.bfloat16)
    return LCLMLoCoMo(model.requires_grad_(False).eval(), decoder_tokenizer, embed_tokenizer, input_format,
                      settings["prefill_chunk_size"], system_prompt)


def load_longmemeval_adapter(settings):
    return load_adapter(settings)
