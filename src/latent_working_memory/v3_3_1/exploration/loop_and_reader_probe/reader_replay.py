"""固定 #23 每题展开的块，比较原回答、去 latent、Stage A 与基座原文阅读器。"""

import argparse
from functools import partial
import gc
from pathlib import Path

import torch

from benchmarks.locomo.reader import prefill_prefixes, read_prefixes
from benchmarks.longbench_qa.data import SYSTEM_PROMPT as LONGBENCH_SYSTEM_PROMPT
from benchmarks.musique.data import SYSTEM_PROMPT as MUSIQUE_SYSTEM_PROMPT
from benchmarks.qasper.data import SYSTEM_PROMPT as QASPER_SYSTEM_PROMPT
from latent_working_memory.baselines.rag import assemble_context
from latent_working_memory.baselines.reader import load_model, resolve_eos_token_ids
from latent_working_memory.cli import positive_int
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, QAInputBuilder, qa_input_format

from ...evaluation._common import resolve_checkpoint
from ...evaluation.diagnostics.qa_replay import copy_answer
from ...evaluation.qa_metrics import score_prediction
from ...evaluation.qa_sources import _question_key
from ._common import (
    adaptive_chunks, add_probe_arguments, base_budget_for, check_ecr, decode_view,
    iter_probe_batches, load_source, question_row, run_probe,
)


def stage_batches(args, summary, details, indices, device):
    work = iter_probe_batches(
        summary, details, indices, args.batch_size, device, checkpoint_override=args.stage_a_checkpoint,
    )
    for model, tokenizer, batch, memories in work:
        expanded = [set(adaptive_chunks(details[i])) for i, _, _ in batch]
        rows = [
            {"index": i, "run22_replay_ecr": check_ecr(details[i], sample, selected, model.config)}
            for (i, _, sample), selected in zip(batch, expanded, strict=True)
        ]
        answers = decode_view(model, tokenizer, batch, memories, expanded, "run22_replay")
        del model, memories
        for row, answer in zip(rows, answers, strict=True):
            row.update(answer)
        yield rows
    del work
    gc.collect()
    torch.cuda.empty_cache()


def raw_prompt(tokenizer, benchmark, row, sample, selected):
    """复用 RAG 的原文拼接和提示分词边界，零展开时只保留模板与问题。"""
    chunks = sample["chunks"]
    context = assemble_context(row["history"], chunks, selected) if selected else ""
    system = {
        "musique": MUSIQUE_SYSTEM_PROMPT,
        "qasper": QASPER_SYSTEM_PROMPT,
        "longbench_qa": LONGBENCH_SYSTEM_PROMPT,
    }
    parts = QAInputBuilder(
        tokenizer, qa_input_format(tokenizer), system.get(benchmark, QA_SYSTEM_PROMPT),
    ).parts()
    encode = partial(tokenizer.encode, add_special_tokens=False)
    context_ids = encode(context) if selected else []
    if benchmark == "musique":
        prefix_ids = encode(parts.prefix + "Context:\n") + context_ids
        suffix_ids = encode(f"\n\nQuestion: {row['question']}" + parts.suffix)
    else:
        suffix_text = row["suffix"] + parts.suffix
        suffix_ids = encode(suffix_text)
        prompt = encode(parts.prefix + context + suffix_text)
        split = len(prompt) - len(suffix_ids)
        if prompt[split:] != suffix_ids:
            # 跨越问题起点的 BPE token 归入后缀，与 RAGAdapter._select 一致。
            prefix = encode(parts.prefix + context)
            split = next((i for i, (a, b) in enumerate(zip(prefix, prompt)) if a != b),
                         min(len(prefix), len(prompt) - 1))
        prefix_ids, suffix_ids = prompt[:split], prompt[split:]
    total = sum(len(c.token_ids) for c in chunks)
    return prefix_ids, suffix_ids, {
        "max_new_tokens": base_budget_for(sample["max_new_tokens"]),
        "prompt_tokens": len(prefix_ids) + len(suffix_ids),
        "selected_context_tokens": len(context_ids),
        "empty_selection": not selected,
        "ecr": total / len(context_ids) if context_ids else None,
    }


@torch.inference_mode()
def _raw_batch(model, tokenizer, batch, details, benchmark, eos_ids, device):
    prompts = [
        raw_prompt(tokenizer, benchmark, row, sample, adaptive_chunks(details[i]))
        for i, row, sample in batch
    ]
    prefixes = [torch.tensor(ids, device=device) for ids, _, _ in prompts]
    caches = prefill_prefixes(model, prefixes, chunk_size=4096)
    embed = model.get_input_embeddings()
    suffixes = [embed(torch.tensor(ids, device=device)) for _, ids, _ in prompts]
    budgets = [stats["max_new_tokens"] for _, _, stats in prompts]
    answers = [None] * len(batch)
    read_prefixes(model, caches, [len(p) for p in prefixes], suffixes, budgets, eos_ids,
                  answers.__setitem__, native_logits=True)
    del caches, prefixes, suffixes
    stops = (eos_ids,) if isinstance(eos_ids, int) else eos_ids
    view = "base_qwen3_raw"
    results = []
    for (i, row, _), (_, _, stats), answer in zip(batch, prompts, answers, strict=True):
        tokens = answer["generated_token_ids"]
        # read_prefixes 只返回 token 和停止原因，不报告缺少 logits 的置信度和间隔。
        missing = [float("nan")] * len(tokens)
        scores = score_prediction(
            tokenizer, details[i]["references"], tokens, missing, missing, stops, view,
            source=row["source"], category=row.get("category"),
        )
        del scores[f"{view}_confidence"], scores[f"{view}_margin"]
        stats.update(generated_tokens=len(tokens), stop_reason=answer["stop_reason"])
        results.append({"index": i, **scores, **{f"{view}_{k}": v for k, v in stats.items()}})
    return results


def base_batches(args, summary, details, indices, device):
    tokenizer, model, generation = load_model({
        "model_name_or_path": str(args.base_model_path),
        "backbone_dtype": "bfloat16", "attention_implementation": "flash_attention_2",
        "mixed_precision": False,
    }, seed=42, device=device)
    model.requires_grad_(False)
    benchmark = summary["benchmark"]
    eos_ids = (resolve_eos_token_ids(model, tokenizer) if benchmark == "musique"
               else generation.eos_token_id)
    work = iter_probe_batches(
        summary, details, indices, args.base_batch_size, device,
        load_v331_model=False,
    )
    for _, _, batch, _ in work:
        yield _raw_batch(model, tokenizer, batch, details, benchmark, eos_ids, device)
    del model, work
    gc.collect()
    torch.cuda.empty_cache()


def validate_exp1(summary, details, digest, exp1_summary, exp1_details):
    if exp1_summary["task"] != "probe_r0_topk" or exp1_summary["benchmark"] != summary["benchmark"]:
        raise ValueError("expected an R0 Top-K probe on the same benchmark")
    if exp1_summary["source_sha256"] != digest:
        raise ValueError("Exp 1 used different #23 predictions or trajectories")
    for original, replay in zip(details, exp1_details, strict=True):
        if (_question_key(original) != _question_key(replay)
                or original["num_chunks"] != replay["num_chunks"]
                or adaptive_chunks(original) != replay["adaptive_chunks"]):
            raise ValueError(f"Exp 1 question or adaptive selection differs for {original['id']}")


def merge(details, results, exp1_details):
    rows = []
    for i, (original, replay) in enumerate(zip(details, exp1_details, strict=True)):
        row = question_row(original)
        copy_answer(row, "run23_adaptive_orig", original, "adaptive_expand")
        copy_answer(row, "run23_nolatent", replay, "adaptive_nolatent")
        row["run23_adaptive_orig_ecr"] = original["adaptive_expand_ecr"]
        row["run23_nolatent_ecr"] = replay["adaptive_nolatent_ecr"]
        row.update(results["batches_stage_a"][i])
        row.update(results["batches_base"][i])
        rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_probe_arguments(parser)
    parser.add_argument("--exp1-dir", type=Path, required=True)
    parser.add_argument("--stage-a-checkpoint", type=Path, required=True)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--base-batch-size", type=positive_int, help="基座每卡批量，默认沿用 --batch-size")
    args = parser.parse_args(argv)
    args.exp1_dir = args.exp1_dir.expanduser().resolve()
    args.stage_a_checkpoint = resolve_checkpoint(args.stage_a_checkpoint)
    args.base_model_path = args.base_model_path.expanduser().resolve(strict=True)
    args.base_batch_size = args.base_batch_size or args.batch_size
    exp1_summary, exp1_details, digest = load_source(args.exp1_dir)
    extra = {
        "exp1_dir": str(args.exp1_dir), "exp1_sha256": digest,
        "stage_a_checkpoint": str(args.stage_a_checkpoint),
        "base_model_path": str(args.base_model_path), "base_batch_size": args.base_batch_size,
    }
    return run_probe(
        args, "probe_reader_replay", __spec__.name, argv,
        {"batches_stage_a": stage_batches, "batches_base": base_batches}, extra=extra,
        validate=partial(validate_exp1, exp1_summary=exp1_summary, exp1_details=exp1_details),
        merge=partial(merge, exp1_details=exp1_details),
    )


if __name__ == "__main__":
    main()
