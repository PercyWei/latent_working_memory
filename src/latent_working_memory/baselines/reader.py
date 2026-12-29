"""各基线共用的原生阅读器、可选 LoRA 合并及生成统计。"""

from pathlib import Path
from statistics import fmean

from peft import PeftModel
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

from benchmarks.locomo.records import file_identity
from latent_working_memory.prompts import qa_input_format


WEIGHT_DTYPES = {"fp32": "float32", "bf16": "bfloat16"}
ATTENTION_IMPLEMENTATIONS = ("sdpa", "flash_attention_2")


def validate_compute(config):
    if config["backbone_dtype"] not in WEIGHT_DTYPES.values():
        raise ValueError("unsupported model.backbone_dtype")
    if config["attention_implementation"] not in ATTENTION_IMPLEMENTATIONS:
        raise ValueError("attention implementation must be sdpa or flash_attention_2")
    amp = config["mixed_precision"]
    if type(amp) is not bool:
        raise ValueError("model.mixed_precision must be true or false")
    if amp and config["backbone_dtype"] != "float32":
        raise ValueError("--mixed-precision requires --dtype fp32")
    if (
        config["attention_implementation"] == "flash_attention_2"
        and config["backbone_dtype"] == "float32"
        and not amp
    ):
        raise ValueError("flash_attention_2 with --dtype fp32 requires --mixed-precision")


def resolve_lora_path(parser, path):
    if path is None:
        return None
    path = path.expanduser().resolve()
    if not path.is_dir():
        parser.error(f"--lora-path must be an existing directory: {path}")
    return path


def parse_chat_evaluation(parser, argv):
    """问答评估共用的基座、精度及聊天模板配置。"""
    parser.add_argument("--model-path", type=Path, default=Path("~/models/Qwen3-4B-Instruct-2507"),
                        help="本地基座模型目录，默认 ~/models/Qwen3-4B-Instruct-2507")
    parser.add_argument("--lora-path", type=Path, help="可选的本地 LoRA 目录，加载后合并到基座")
    parser.add_argument("--dtype", choices=tuple(WEIGHT_DTYPES), default="bf16",
                        help="基座权重精度，默认 bf16")
    parser.add_argument("--attention-implementation", choices=ATTENTION_IMPLEMENTATIONS,
                        default="flash_attention_2", help="注意力实现，默认 flash_attention_2")
    parser.add_argument("--mixed-precision", action="store_true",
                        help="为 FP32 权重启用 PyTorch BF16 autocast，默认关闭")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    args.lora_path = resolve_lora_path(parser, args.lora_path)
    model_config = {
        "model_name_or_path": str(args.model_path.expanduser().resolve()),
        "backbone_dtype": WEIGHT_DTYPES[args.dtype],
        "attention_implementation": args.attention_implementation,
        "mixed_precision": args.mixed_precision,
    }
    validate_compute(model_config)
    model_path = Path(model_config["model_name_or_path"])
    settings = {
        "model": model_config,
        "model_files": file_identity(model_path),
        "model_window": AutoConfig.from_pretrained(model_path).max_position_embeddings,
        "input_format": qa_input_format(AutoTokenizer.from_pretrained(model_path)),
        "seed": args.seed,
    }
    if args.lora_path is not None:
        model_config["lora_path"] = str(args.lora_path)
        settings["lora_files"] = file_identity(args.lora_path)
    return args, settings


def reader_checkpoint_name(settings) -> str:
    config = settings["model"]
    name = Path(config["model_name_or_path"]).name
    if config.get("lora_path"):
        name += "+" + Path(config["lora_path"]).name
    return name


def load_model(config, seed, device):
    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_seed(seed)
    model_path = config["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.eos_token_id is None:
        raise ValueError("benchmark generation requires tokenizer.eos_token_id")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=getattr(torch, config["backbone_dtype"]),
        attn_implementation=config["attention_implementation"],
        **({"device_map": device} if device.type == "cuda" else {}),
    )
    if device.type == "cpu":
        model = model.to(device)
    if config.get("lora_path"):
        model = PeftModel.from_pretrained(model, config["lora_path"], is_trainable=False)
        model = model.merge_and_unload()
    model.eval()
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        use_cache=True,
    )
    return tokenizer, model, generation


def resolve_eos_token_ids(model, tokenizer) -> list[int]:
    """与 Stage B 一致，基座模型和 tokenizer 声明的结束 token 均可停止生成。"""
    stops = set()
    for value in (model.generation_config.eos_token_id, tokenizer.eos_token_id):
        ids = value if isinstance(value, (list, tuple)) else (value,)
        stops.update(token for token in ids if type(token) is int)
    return sorted(stops)


def left_pad(rows, pad_token_id, device):
    """左侧补齐 token 行，按真实长度构建 mask，支持 pad 与 EOS 共用 ID。"""
    inputs = pad_sequence(
        [torch.tensor(row, dtype=torch.long) for row in rows],
        batch_first=True, padding_value=pad_token_id, padding_side="left",
    ).to(device)
    width = inputs.shape[1]
    lengths = torch.tensor([len(row) for row in rows], device=device)
    mask = torch.arange(width, device=device) >= (width - lengths[:, None])
    return inputs, mask.long()


def generated_ids(row, eos_token_id):
    """保留首个 EOS，去掉生成器在该行结束后追加的填充。"""
    if eos_token_id in row:
        return row[:row.index(eos_token_id) + 1]
    return row


def generation_metrics(records, extra_means=()):
    """各基线按已回答题目统计生成长度和耗尽回答预算的比例。"""
    answered = [row for row in records if isinstance(row, dict) and row.get("status") != "skipped"]
    metrics = {}
    for field in ("generated_tokens", *extra_means):
        values = [row[field] for row in answered if field in row]
        if values:
            metrics[f"mean_{field}"] = fmean(values)
    reasons = [row["stop_reason"] for row in answered if "stop_reason" in row]
    if reasons:
        count = reasons.count("max_new_tokens")
        metrics["max_new_tokens_samples"] = count
        metrics["max_new_tokens_rate"] = count / len(reasons)
    return metrics


def _positive_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def context_ecr(row, view_tokens) -> float | None:
    context = row.get("context")
    if (isinstance(context, dict) and _positive_number(context.get("context_tokens"))
            and _positive_number(view_tokens)):
        return context["context_tokens"] / view_tokens
    return None


def ecr_metrics(records, ecr_of) -> dict:
    """逐题计算已答题的有效压缩比，在总体和各数据集内等权平均。"""
    values = []
    grouped = {}
    has_dataset = False
    for row in records:
        if not isinstance(row, dict):
            continue
        dataset = row.get("dataset")
        group = None
        if isinstance(dataset, str) and dataset:
            has_dataset = True
            group = grouped.setdefault(dataset, [])
        if row.get("status") == "skipped":
            continue
        value = ecr_of(row)
        if value is not None:
            values.append(value)
            if group is not None:
                group.append(value)
    if not values:
        return {}
    metrics = {"mean_ecr": fmean(values)}
    if has_dataset:
        metrics["ecr_by_dataset"] = {
            dataset: fmean(items) if items else None for dataset, items in grouped.items()
        }
    return metrics
