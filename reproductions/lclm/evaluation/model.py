"""从本地 LCLM checkpoint 加载压缩、Agent 或纯文本评估模型。"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from benchmarks.comparison_runs import lclm_output_name as output_name
from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.lclm.source.lclm.latent_context import LCLM, LCLMProcessor
from .agent_adapter import DEFAULT_MAX_CALLS, DEFAULT_TURN_MAX_TOKENS, SEGMENT_TOKENS, LCLMAgentLoCoMo
from .locomo_adapter import LCLMLoCoMo, LCLMFullContextLoCoMo, lclm_input_format


def add_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, required=True, help="自包含的本地 LCLM checkpoint 目录")
    parser.add_argument("--mode", choices=("compressed", "full_context", "agent"), default="compressed",
                        help="使用记忆槽、读取完整正文或按需展开原文，默认 compressed")
    parser.add_argument("--agent-max-calls", type=int, default=DEFAULT_MAX_CALLS,
                        help="每题最多调用 expand 的次数，默认 %(default)s")
    parser.add_argument("--agent-segment-tokens", type=int, default=SEGMENT_TOKENS,
                        help="每段最多包含的 encoder token 数，默认 %(default)s")
    parser.add_argument("--agent-turn-max-tokens", type=int, default=DEFAULT_TURN_MAX_TOKENS,
                        help="每轮生成上限，与任务生成上限取较大值，默认 %(default)s")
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


def checkpoint_settings(checkpoint, mode, max_encode_batch_size=32, prefill_chunk_size=4096,
                        agent_max_calls=DEFAULT_MAX_CALLS, agent_segment_tokens=SEGMENT_TOKENS,
                        agent_turn_max_tokens=DEFAULT_TURN_MAX_TOKENS):
    if max_encode_batch_size < 0:
        raise ValueError("--max-encode-batch-size must be nonnegative")
    if prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be positive")
    if mode == "agent":
        if agent_max_calls < 1:
            raise ValueError("--agent-max-calls must be positive")
        if agent_segment_tokens < 2:
            raise ValueError("--agent-segment-tokens must be at least 2")
        if agent_turn_max_tokens < 1:
            raise ValueError("--agent-turn-max-tokens must be positive")
    checkpoint = Path(checkpoint).expanduser().resolve()
    config_path = checkpoint / "model_config.json"
    decoder = checkpoint / "decoder"
    if not config_path.is_file() or not decoder.is_dir():
        raise ValueError(f"--checkpoint must contain model_config.json and decoder/: {checkpoint}")
    paths = [config_path, decoder]
    if mode in ("compressed", "agent"):
        encoder = checkpoint / "encoder"
        adapter = checkpoint / "adapter/adapter.safetensors"
        if not encoder.is_dir() or not adapter.is_file():
            raise ValueError(f"{mode} mode requires encoder/ and adapter/adapter.safetensors: {checkpoint}")
        paths.extend((encoder, adapter))

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    validate_model_config(cfg)
    tokenizer = AutoTokenizer.from_pretrained(decoder, local_files_only=True)
    checkpoint_files = {}
    for path in paths:
        checkpoint_files.update(file_identity(path))
    revision = (Path(__file__).resolve().parents[1] / "source/revision").read_text().strip()
    settings = {
        "checkpoint": str(checkpoint), "checkpoint_files": checkpoint_files,
        "upstream_revision": revision, "mode": mode,
        "compression_ratio": 1 if mode == "full_context" else cfg["compression_ratio"],
        "checkpoint_compression_ratio": cfg["compression_ratio"],
        "encoder_window_size": cfg["encoder_window_size"], "pooling": cfg["pooling"],
        "encoder_mask_type": cfg["encoder_mask_type"], "boundary_overlap": cfg["boundary_overlap"],
        "adapter_type": cfg["adapter_type"], "num_adapter_layers": cfg.get("num_adapter_layers", 1),
        "max_encode_batch_size": max_encode_batch_size, "prefill_chunk_size": prefill_chunk_size,
        "input_format": lclm_input_format(tokenizer, mode),
        "dtype": "bfloat16", "attention_implementation": "flash_attention_2",
    }
    if mode == "agent":
        settings.update(agent_max_calls=agent_max_calls, agent_segment_tokens=agent_segment_tokens,
                        agent_turn_max_tokens=agent_turn_max_tokens)
    return settings


def configuration(parser, args):
    try:
        return checkpoint_settings(
            args.checkpoint, args.mode, args.max_encode_batch_size, args.prefill_chunk_size,
            args.agent_max_calls, args.agent_segment_tokens, args.agent_turn_max_tokens,
        )
    except ValueError as error:
        parser.error(str(error))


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
    reader_args = (model.requires_grad_(False).eval(), decoder_tokenizer, embed_tokenizer, input_format,
                   settings["prefill_chunk_size"], system_prompt)
    if settings["mode"] == "agent":
        return LCLMAgentLoCoMo(
            *reader_args, max_calls=settings["agent_max_calls"], segment_tokens=settings["agent_segment_tokens"],
            turn_max_tokens=settings["agent_turn_max_tokens"],
        )
    return LCLMLoCoMo(*reader_args)


def load_longmemeval_adapter(settings):
    return load_adapter(settings)
