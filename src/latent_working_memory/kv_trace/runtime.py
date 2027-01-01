"""独立推理。常规进程使用一张卡，32B 单进程分两卡。位置与实际缓存长度解耦。"""

from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


def plan_run(directory, settings):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if settings["study"] == "scale":
        if settings["model"] != "Qwen3-32B" or gpu != "1,3" or torch.cuda.device_count() != 2:
            raise ValueError("32B 复核使用物理卡 1、3")
    elif gpu not in {"1", "3", "5", "7"} or torch.cuda.device_count() != 1:
        raise ValueError(f"单进程须绑定物理卡 1、3、5 或 7，实际值 {gpu}")
    directory.mkdir(parents=True, exist_ok=True)
    model_path = Path.home() / "models" / settings["model"]
    plan = {
        **settings,
        "model_path": str(model_path.resolve()),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "attention": "flash_attention_2",
        "dtype": "bfloat16",
        "autocast": False,
        "gpu": gpu,
        "device": torch.cuda.get_device_name(),
        "output": str(directory.resolve()),
    }
    plan_path = directory / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"已有运行身份不一致 {plan_path}")
    else:
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    if (directory / "summary.json").exists():
        raise FileExistsError(f"已有汇总 {directory}")
    print(f"GPU {gpu} | {settings['model']} | {directory}", flush=True)
    return model_path


def start(directory, settings):
    model_path = plan_run(directory, settings)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    placement = {"": 0}
    if settings["study"] == "scale":
        placement = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
        placement.update({f"model.layers.{i}": i // 32 for i in range(64)})
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=placement,
        local_files_only=True,
    ).eval()
    if settings["study"] == "scale":
        for name, param in model.named_parameters():
            module = (
                ".".join(name.split(".")[:3])
                if name.startswith("model.layers.")
                else name.rsplit(".", 1)[0]
            )
            if (
                param.device != torch.device("cuda", placement[module])
                or param.dtype != torch.bfloat16
            ):
                raise ValueError(f"双卡放置或权重精度不符 {name}")
    return tokenizer, model


def prefill(model, tokens, positions=None):
    output = model.model(input_ids=tokens, position_ids=positions, use_cache=True)
    return [(layer.keys, layer.values) for layer in output.past_key_values.layers]


def read(model, past, question, original_length):
    positions = torch.arange(
        original_length, original_length + question.size(1), device=question.device
    ).expand_as(question)
    return (
        model(
            input_ids=question,
            position_ids=positions,
            past_key_values=DynamicCache(past),
            use_cache=True,
            logits_to_keep=1,
        )
        .logits[:, -1]
        .float()
    )


def select(cache, indices):
    # indices 的形状为 [batch, 保留位置数]，所有层、所有头均真正缩短。
    return [
        tuple(
            x.gather(2, indices[:, None, :, None].expand(-1, x.size(1), -1, x.size(3)))
            for x in layer
        )
        for layer in cache
    ]


def finish(directory, rows, count, start_time):
    if len(rows) != count or len({r["id"] for r in rows}) != count:
        raise ValueError("结果缺失或重复")
    views = list(rows[0]["results"])
    means = {}
    for view in views:
        values = defaultdict(list)
        for row in rows:
            for k, val in row["results"][view].items():
                if isinstance(val, (float, int)):
                    values[k].append(val)
        means[view] = {k: sum(seq) / len(seq) for k, seq in values.items()}
    peak = torch.cuda.max_memory_allocated()
    if "batch_peak_bytes" in rows[0]:
        peak = max(r["batch_peak_bytes"] for r in rows)
    if torch.cuda.device_count() == 2:
        peak = max(peak, torch.cuda.max_memory_allocated(1))
    summary = {
        "pairs": count,
        "means": means,
        "elapsed_s": round(time.monotonic() - start_time, 3),
        "peak_allocated_gib": peak / 2**30,
    }
    path = directory / "summary.json"
    if torch.cuda.device_count() == 2:
        summary["peak_gib_by_device"] = [torch.cuda.max_memory_allocated(i) / 2**30 for i in (0, 1)]
    path.with_suffix(".tmp").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)
    if len(views) > 100:
        print(f"{count} samples | {len(views)} conditions | {path}", flush=True)
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
