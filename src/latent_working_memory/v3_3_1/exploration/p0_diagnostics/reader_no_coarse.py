"""固定 #23 选块，分别用 #22 和 #23 做纯细块预填与合并 decoder LoRA 的原文阅读。"""

import argparse
from functools import partial
import gc
from pathlib import Path

import torch

from latent_working_memory.baselines.reader import resolve_eos_token_ids
from latent_working_memory.cli import positive_int

from ...attention import prefill_units
from ...evaluation._common import load_eval_model, resolve_checkpoint, with_fine_prefill
from ...evaluation.diagnostics.qa_replay import checkpoint_config
from ...memory import ContextMemory
from ..loop_and_reader_probe._common import (
    adaptive_chunks, add_probe_arguments, decode_view, iter_probe_batches,
)
from ..loop_and_reader_probe.reader_replay import _raw_batch
from . import run_diagnostic


@torch.inference_mode()
def drop_coarse_batch(model, tokenizer, batch, details, view):
    """仅预填系统提示。局部编号全部展开，空选择也能直接在系统 KV 后读取问题。"""
    model._activate("decoder")
    systems = {}
    inputs, memories, expanded, rows = [], [], [], []
    for i, row, sample in batch:
        chunks = sample["chunks"]
        selected = tuple(chunks[j] for j in adaptive_chunks(details[i]))
        ids = tuple(sample["system_ids"])
        if ids not in systems:
            system = model._embed(ids)
            if model.m4.wrap_memory:
                system = torch.cat((system, model.m4.mem_start))
            systems[ids] = prefill_units(model.decoder, [system] if len(system) else [])
        memories.append(ContextMemory(
            token_ids=tuple(torch.tensor(c.token_ids, dtype=torch.int32, device="cpu") for c in selected),
            system_kv=systems[ids], coarse_kv=(None,) * len(selected), coarse=None,
        ))
        inputs.append((i, row, {**sample, "chunks": selected}))
        expanded.append(set(range(len(selected))))
        # ECR 分子仍是完整原文。分母按实际保留的系统提示、记忆边界和细块计算。
        visible = len(ids) + 2 * int(model.m4.wrap_memory)
        visible += sum(len(c.token_ids) + 2 * int(model.m4.wrap_fine) for c in selected)
        ecr = sum(len(c.token_ids) for c in chunks) / visible if visible else None
        rows.append({"index": i, f"{view}_ecr": ecr})
    scores = decode_view(model, tokenizer, inputs, memories, expanded, view)
    return [row | score for row, score in zip(rows, scores, strict=True)]


@torch.no_grad()
def merge_decoder(model):
    """只合并 decoder。PEFT 通过 _ComputeDtypeLoraVariant.merge_unsafe 保持基座精度。"""
    model._activate("decoder")
    merged = model.backbone.merge_and_unload(adapter_names=["decoder"])
    return merged.eval().requires_grad_(False)


def reader_batches(view, args, summary, details, indices, device):
    stage_a = view.startswith("run22_")
    native = view.endswith("_native_raw")
    checkpoint = args.stage_a_checkpoint if stage_a else summary["checkpoint"]["path"]
    stage = "stage_a" if stage_a else "stage_b"
    model, tokenizer, config, step = load_eval_model(checkpoint, device, (stage,))
    if stage_a:
        source = checkpoint_config(summary)
        if (config.seed != source.seed or config.model_name_or_path != source.model_name_or_path
                or config.model.encoding != source.model.encoding or config.model.wrapping != source.model.wrapping
                or config.model.lora != source.model.lora):
            raise ValueError("Stage A and #23 reader settings differ")
    elif step != summary["checkpoint"]["step"]:
        raise ValueError("QA checkpoint step changed")

    benchmark = summary["benchmark"]
    if native:
        model = merge_decoder(model)
        eos = resolve_eos_token_ids(model, tokenizer) if benchmark == "musique" else tokenizer.eos_token_id
    else:
        model.config = with_fine_prefill(config, answer="s_chain")
    work = iter_probe_batches(
        summary, details, indices, args.raw_batch_size if native else args.batch_size, device,
        load_v331_model=False,
    )
    for _, _, batch, _ in work:
        if native:
            # 复用基座的原文拼接、生成预算和 EOS 评分路径，仅重命名视图。
            answers = _raw_batch(model, tokenizer, batch, details, benchmark, eos, device)
            yield [{k.replace("base_qwen3_raw_", f"{view}_"): v for k, v in answer.items()}
                   for answer in answers]
        else:
            yield drop_coarse_batch(model, tokenizer, batch, details, view)
    del model, work
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_probe_arguments(parser)
    parser.add_argument("--stage-a-checkpoint", type=Path, required=True)
    parser.add_argument("--raw-batch-size", type=positive_int, help="原文阅读每卡批量，默认沿用 --batch-size")
    args = parser.parse_args(argv)
    args.stage_a_checkpoint = resolve_checkpoint(args.stage_a_checkpoint)
    args.raw_batch_size = args.raw_batch_size or args.batch_size
    views = ("run22_drop_coarse", "run23_drop_coarse", "run22_native_raw", "run23_native_raw")
    passes = {view: partial(reader_batches, view) for view in views}
    extra = {
        "stage_a_checkpoint": str(args.stage_a_checkpoint), "raw_batch_size": args.raw_batch_size,
        "drop_coarse_fine_prefill": "s_chain",
    }
    return run_diagnostic(args, "probe_reader_no_coarse", __spec__.name, argv, passes, extra)


if __name__ == "__main__":
    main()
