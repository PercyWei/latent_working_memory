"""独立评估 Stage 0 写入几何、续写、重构及零展开问答。"""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from html import escape
from itertools import islice, zip_longest
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from latent_working_memory.devices import visible_devices
from latent_working_memory.runtime import initialize_device
from latent_working_memory.v3_1_1.io import write_json

from ..config import config_from_dict
from ..model import MemoryCoupledLatentLoopModel
from ..preparation.bucketing import score_coarse_answer
from ..preparation.records import atomic_output, read_rows, separate_output, write_row
from ..scoring import score_answer
from ..training.samples import pack_qa
from ._lm import causal_generate, evaluate_lm_row, loss_metrics


_CHECKPOINT_STEP = re.compile(r"global_step_(\d+)")


def resolve_checkpoint(path):
    path = Path(path).expanduser()
    if path.name == "state.pt" and path.is_file():
        return path.resolve()
    if _CHECKPOINT_STEP.fullmatch(path.name) and (path / "state.pt").is_file():
        return (path / "state.pt").resolve()
    candidates = []
    for directory in (path / "checkpoints", path / "train" / "checkpoints"):
        for candidate in directory.glob("global_step_*/state.pt"):
            if (match := _CHECKPOINT_STEP.fullmatch(candidate.parent.name)) and candidate.is_file():
                candidates.append((int(match[1]), candidate))
    if not candidates:
        raise FileNotFoundError(f"no Stage 0 checkpoint state.pt found at {path}")
    return max(candidates, key=lambda item: item[0])[1].resolve()


def _generation_indices(rows, limit):
    by_source = defaultdict(list)
    for index, row in enumerate(rows):
        by_source[row["source"]].append(index)
    indices = (i for group in zip_longest(*by_source.values()) for i in group if i is not None)
    return set(islice(indices, limit))


def _evaluate_qa_row(model, tokenizer, row, index, max_tokens, max_new_tokens):
    config = model.config
    sample = pack_qa(
        row, tokenizer, config, max_tokens, multihop_index=0,
        seed=config.seed + index, dispersion_ratio=0.9,
    )
    coarse = model.encode_chunks(sample["chunks"])
    references = [row["answer"], *row.get("answer_aliases", [])]
    causal_ids = causal_generate(model, sample, coarse, max_new_tokens)
    prediction = tokenizer.decode(causal_ids, skip_special_tokens=True).strip()
    f1, em = score_answer(prediction, references)

    memory = model.prefill_memory(sample["chunks"], sample.get("system_ids", ()), coarse=coarse)
    view = model._view(memory, set())
    query = model._question(sample["question_ids"])
    generated = model._generate(view, query, max_new_tokens)
    return {
        "index": index,
        "id": row["id"],
        "source": row["source"],
        "question": row["question"],
        "references": references,
        "causal": {"prediction": prediction, "em": em, "f1": f1},
        "prefill": score_coarse_answer(model, tokenizer, row, view, query, generated),
    }


def _mean(rows, metric, weight=None):
    total = count = 0
    for row in rows:
        value = row.get(metric)
        if value is not None:
            n = row[weight] if weight else 1
            total += value * n
            count += n
    return total / count if count else None


def _summarize_lm(rows, embed_norm, ntp_share):
    coarse_norm = _mean(rows, "coarse_norm", "num_chunks")
    return {
        "samples": len(rows),
        "num_chunks": sum(row["num_chunks"] for row in rows),
        "ntp_tokens": sum(row["ntp_tokens"] for row in rows),
        "ae_tokens": sum(row["ae_tokens"] for row in rows),
        "ae_gen_samples": sum("ae_prediction" in row for row in rows),
        "coarse_effective_rank": _mean(rows, "coarse_effective_rank", "num_chunks"),
        "inter_chunk_cos": _mean(rows, "inter_chunk_cos"),
        "intra_chunk_cos": _mean(rows, "intra_chunk_cos", "num_chunks"),
        "coarse_norm": coarse_norm,
        "backbone_embed_norm": embed_norm,
        "coarse_to_embed_norm_ratio": coarse_norm / embed_norm if embed_norm else None,
        **loss_metrics(
            _mean(rows, "ntp_loss", "ntp_tokens"),
            _mean(rows, "ntp_raw_loss", "ntp_tokens"),
            _mean(rows, "ntp_no_ctx_loss", "ntp_tokens"),
            _mean(rows, "ae_loss", "ae_tokens"),
            ntp_share,
        ),
        "ae_token_acc": _mean(rows, "ae_token_acc", "ae_tokens"),
        "ae_gen_rouge_l": _mean(rows, "ae_gen_rouge_l"),
        "ae_gen_token_f1": _mean(rows, "ae_gen_token_f1"),
        "ae_gen_number_recall": _mean(rows, "ae_gen_number_recall"),
        "ae_gen_len_ratio": _mean(rows, "ae_gen_len_ratio"),
    }


def _write_results(output, summary, lm_rows, qa_rows, embed_norm, ntp_share):
    by_source = defaultdict(list)
    with atomic_output(output / "lm_samples.jsonl") as stream:
        for row in lm_rows:
            row["coarse_to_embed_norm_ratio"] = row["coarse_norm"] / embed_norm if embed_norm else None
            by_source[row["source"]].append(row)
            write_row(stream, row)
    summary["overall"] = _summarize_lm(lm_rows, embed_norm, ntp_share)
    summary["by_source"] = {
        source: _summarize_lm(rows, embed_norm, ntp_share)
        for source, rows in sorted(by_source.items())
    }
    if qa_rows is not None:
        with atomic_output(output / "qa_samples.jsonl") as stream:
            for row in qa_rows:
                write_row(stream, row)
        causal, prefill = ([row[view] for row in qa_rows] for view in ("causal", "prefill"))
        summary["qa"] = {
            "samples": len(qa_rows),
            "causal": {metric: _mean(causal, metric) for metric in ("em", "f1")},
            "prefill": {
                **{metric: _mean(prefill, metric) for metric in ("em", "f1", "confidence", "margin")},
                "easy_rate": _mean(prefill, "easy"),
            },
        }
    with atomic_output(output / "qualitative.md") as stream:
        stream.write("# Stage 0 生成样例\n\n## AE 重构\n\n")
        for row in lm_rows:
            if "ae_prediction" in row:
                stream.write(f"### 样本 {row['index']}\n\n")
                stream.write(f"参考\n\n<pre>{escape(row['ae_reference'])}</pre>\n\n")
                stream.write(f"生成\n\n<pre>{escape(row['ae_prediction'])}</pre>\n\n")
        if qa_rows is not None:
            stream.write("## 零展开 QA\n\n")
            for row in qa_rows:
                stream.write(f"### 样本 {row['index']}\n\n<pre>{escape(row['question'])}</pre>\n\n")
                references = "\n".join(row["references"])
                stream.write(f"参考\n\n<pre>{escape(references)}</pre>\n\n")
                for view in ("causal", "prefill"):
                    stream.write(f"{view}\n\n<pre>{escape(row[view]['prediction'])}</pre>\n\n")
    write_json(output / "summary.json", summary)


def _evaluate(args, output, device):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    checkpoint = resolve_checkpoint(args.checkpoint)
    lm_path = Path(args.lm_path).expanduser().resolve()
    qa_path = Path(args.qa_path).expanduser().resolve() if args.qa_path else None
    inputs = [checkpoint, lm_path, *([qa_path] if qa_path else [])]
    filenames = ["summary.json", "lm_samples.jsonl", "qualitative.md"]
    if qa_path:
        filenames.append("qa_samples.jsonl")
    for filename in filenames:
        separate_output(output / filename, inputs)

    started = time.perf_counter()
    if rank == 0:
        qa = f" qa={qa_path}" if qa_path else ""
        print(
            f"[eval-stage0] start checkpoint={checkpoint} lm={lm_path}{qa} ranks={world} -> {output}",
            flush=True,
        )
    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    config = config_from_dict(state["config"])
    if config.stage != "stage0":
        raise ValueError("evaluation requires a stage0 checkpoint")
    rows = list(islice(read_rows(lm_path, split=args.lm_split), args.max_samples))
    if not rows:
        raise ValueError(f"no LM samples in {lm_path}")
    gen_indices = _generation_indices(rows, args.num_ae_gen)
    if device.type == "cuda":
        config = replace(config, compute=replace(
            config.compute, dtype="bfloat16", attention_implementation="flash_attention_2",
        ))
    step = state["step"]
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True)
    model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device=device)
    model.load_trainable_state_dict(state["model"])
    del state
    model.eval()

    with torch.inference_mode():
        lm_results = [
            evaluate_lm_row(model, rows[i], tokenizer, config, args.max_tokens, i, i in gen_indices)
            for i in range(rank, len(rows), world)
        ]
        qa_results = []
        if qa_path:
            qa_results = [
                _evaluate_qa_row(model, tokenizer, row, i, args.qa_max_tokens, args.qa_max_new_tokens)
                for i, row in enumerate(islice(read_rows(qa_path), args.max_qa_samples))
                if i % world == rank
            ]
        if rank == 0:
            weight = model.decoder.embed_tokens.weight
            norms = torch.stack([block.float().norm(dim=-1).sum() for block in weight.split(4096)])
            embed_norm = float(norms.sum() / len(weight))

    local_results = (lm_results, qa_results)
    if world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(local_results, gathered, dst=0)
    else:
        gathered = [local_results]
    if rank != 0:
        return

    lm_results = sorted((row for lm, _ in gathered for row in lm), key=lambda row: row["index"])
    qa_results = (
        sorted((row for _, qa in gathered for row in qa), key=lambda row: row["index"])
        if qa_path else None
    )
    ntp_share = config.training.objective.ntp_token_share
    summary = {
        "checkpoint": {"path": str(checkpoint), "step": step, "stage": config.stage},
        "config": {
            "model_name_or_path": config.model_name_or_path,
            "encoding": asdict(config.model.encoding),
            "wrapping": asdict(config.model.wrapping),
            "ntp_token_share": ntp_share,
            "seed": config.seed,
            "dtype": config.compute.dtype,
            "attention_implementation": model.decoder.config._attn_implementation,
        },
        "inputs": {
            "lm_path": str(lm_path), "lm_split": args.lm_split, "max_tokens": args.max_tokens,
            "max_samples": args.max_samples, "num_ae_gen": args.num_ae_gen,
        },
    }
    if qa_path:
        summary["inputs"].update(
            qa_path=str(qa_path), max_qa_samples=args.max_qa_samples,
            qa_max_tokens=args.qa_max_tokens, qa_max_new_tokens=args.qa_max_new_tokens,
        )
    _write_results(output, summary, lm_results, qa_results, embed_norm, ntp_share)
    print(
        f"[eval-stage0] done lm={len(lm_results):,} ae_gen={len(gen_indices):,} "
        f"qa={len(qa_results or []):,} saved={output} ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lm-path", default="data/v3-3-1/test/lm.jsonl")
    parser.add_argument("--lm-split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--num-ae-gen", type=int, default=40)
    parser.add_argument("--qa-path")
    parser.add_argument("--max-qa-samples", type=int)
    parser.add_argument("--qa-max-tokens", type=int, default=32768)
    parser.add_argument("--qa-max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    for option in ("max_tokens", "max_samples", "qa_max_tokens", "max_qa_samples", "qa_max_new_tokens"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if args.num_ae_gen < 0:
        parser.error("--num-ae-gen must be nonnegative")

    output = Path(args.output_dir).expanduser().resolve()
    if torch.device(args.device).type == "cuda":
        devices = visible_devices()
        allowed = {
            v.strip() for v in os.environ.get("LWM_ALLOWED_PHYSICAL_GPUS", "0,1").split(",")
            if v.strip()
        }
        if not set(devices) <= allowed:
            raise ValueError(f"use physical GPUs from {sorted(allowed)} for this project")
        if os.environ.get("WORLD_SIZE") is None and len(devices) > 1:
            forwarded = sys.argv[1:] if argv is None else list(argv)
            subprocess.run(
                [
                    sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                    f"--nproc-per-node={len(devices)}", "-m",
                    "latent_working_memory.v3_3_1.evaluation.stage0", *forwarded,
                ],
                check=True,
            )
            return output

    try:
        _evaluate(args, output, initialize_device(args.device))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return output


if __name__ == "__main__":
    main()
