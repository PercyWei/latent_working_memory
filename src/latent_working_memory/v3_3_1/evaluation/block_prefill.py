"""第三版 Stage B 真值展开的 P0–P6 预填对照，沿用正式 QA 的输入、权重与解码预算。"""

import argparse
from functools import partial
from itertools import chain
import json
import os
from pathlib import Path
import sys

import torch

from benchmarks.answer_judge import JUDGE_OPTIONS
from benchmarks.io import write_jsonl
from benchmarks.qa_extension import read_qa_rows
from latent_working_memory.v4_1.execution import evaluation_lock

from ..scoring import PREFILL_VIEWS, summarize_block_prefill
from ._common import run_on_devices
from .prefill_attention import prefill_answers
from .qa import _score_prediction
from .qa_replay import collect_replay, copy_answer, paired_question, publish_replay, replay_batches
from .qa_sources import ScoredRun, attach_answer_judgments


def _source(directory):
    summary = json.loads((directory / "summary.json").read_text())
    if (summary.get("task") != "qa" or summary["checkpoint"]["stage"] != "stage_b"
            or summary["config"].get("halt_supervision") != "continuous_gain"
            or not summary["config"]["wrapping"]["wrap_fine"]
            or summary["inputs"]["read_mode"] != "block_prefill"):
        raise ValueError("expected a third-generation Stage B continuous-gain QA evaluation with wrapped fine blocks")
    source = ScoredRun.load(directory, summary["benchmark"])
    selected = []
    for i, row in enumerate(source.details):
        if row["index"] != i or bool(row["evidence_chunks"]) != ("gold_expand_prediction" in row):
            raise ValueError(f"invalid gold view for {row['id']}")
        if row["evidence_chunks"]:
            selected.append(i)
    if not selected or len(selected) != summary["overall"]["gold_expand_samples"]:
        raise ValueError("expected the complete nonempty set of gold-expanded questions")
    return source, selected


@torch.inference_mode()
def _replay(directory, device):
    plan = json.loads((directory / "plan.json").read_text())
    details = list(read_qa_rows(Path(plan["source"]) / "details.jsonl"))
    work = replay_batches(plan, details, set(plan["pending"]), plan["inputs"]["batch_size"], device)
    for model, tokenizer, batch, memories in work:
        samples = [sample for _, _, sample in batch]
        results = []
        for i, _, sample in batch:
            full = sum(len(chunk.token_ids) for chunk in sample["chunks"])
            gold = len(sample["system_ids"]) + 2 * int(model.m4.wrap_memory) + sum(
                len(sample["chunks"][j].token_ids) + 2 for j in sample["evidence"]
            )
            results.append({"index": i, "full_tokens": full, "evidence_only_tokens": gold})
        eos = model._stop_token_ids()
        for mode, answers, lengths in prefill_answers(
            model, memories, samples, PREFILL_VIEWS[1:], plan["inputs"]["max_new_tokens"],
        ):
            for (i, row, _), result, answer, length in zip(batch, results, answers, lengths, strict=True):
                result.update(_score_prediction(
                    tokenizer, details[i]["references"], *answer, eos, mode,
                    source=row["source"], category=row.get("category"),
                ))
                # _pad_contexts 已计入 system 和 mem_start，mem_end 在问题后缀中。
                width = length + int(model.m4.wrap_memory)
                ecr = result["full_tokens"] / width
                expected = details[i]["gold_expand_ecr"]
                if mode in ("P5", "P6"):
                    expected = result["full_tokens"] / result["evidence_only_tokens"]
                if ecr != expected:
                    raise ValueError(f"{row['id']}: unexpected context width for {mode}")
                result[f"{mode}_ecr"] = ecr
        del memories
        write_jsonl(directory / "batches" / f"{batch[0][0]}.jsonl", results)
        print(f"[block-prefill] rank={os.getenv('RANK', '0')} saved={len(results)} first={batch[0][0]}", flush=True)


def _paired_rows(source, selected, updates):
    details = []
    for i in selected:
        base = source.details[i]
        row = paired_question(base, len(details))
        # 仅用于事后分层，预填输入不依赖选块、停机轨迹或原回答正误。
        expanded = set(chain.from_iterable(base["adaptive_expand_expansions"]))
        row["covered"] = expanded.issuperset(base["evidence_chunks"])
        copy_answer(row, "P0", base, "gold_expand")
        row["P0_ecr"] = base["gold_expand_ecr"]
        label = source.judgments[i]
        row["cached_judgments"] = {"P0": {
            "source": str(source.directory), "correct": label["gold_expand_judge_correct"],
            "reason": label["gold_expand_judge_reason"],
        }}
        row.update(updates[i])
        details.append(row)
    return details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True, help="第三版 Stage B 最终 checkpoint 已评分的正式 QA 目录")
    parser.add_argument("--run-dir", type=Path, required=True, help="本套评估的独立对照目录")
    parser.add_argument("--reuse-judge-from", type=Path, nargs="+", default=[], help="其他同协议已评分目录")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="复用原计划中已完成所有条件的批次")
    args = parser.parse_args(argv)
    directory = args.run_dir.expanduser().resolve()
    replay = partial(run_on_devices, args.device, f"{__package__}.block_prefill",
                     sys.argv[1:] if argv is None else argv, partial(_replay, directory))
    if os.environ.get("_LWM_EVAL_LOCKED") == "1":
        replay()
        return directory

    directory.mkdir(parents=True, exist_ok=True)
    with evaluation_lock(directory.parent, directory.name, "block_prefill"):
        if (directory / "summary.json").exists() or (not args.resume and any(directory.iterdir())):
            raise FileExistsError(f"choose an empty directory or resume an incomplete replay: {directory}")
        source, selected = _source(args.source.expanduser().resolve())
        total = len(source.details)
        plan = {
            "task": "qa_block_prefill", "source": str(source.directory), "source_sha256": source.judge["details_sha256"],
            **{k: source.summary[k] for k in ("checkpoint", "benchmark", "inputs", "config")},
            "selection": {"total": total, "annotated": len(selected), "unannotated": total - len(selected)},
            "views": list(PREFILL_VIEWS),
            "reuse_judge_from": [str(path.expanduser().resolve()) for path in args.reuse_judge_from],
            "judge_protocol": {k: source.judge[k] for k in ("model", "system_prompt", *JUDGE_OPTIONS)},
        }
        saved = collect_replay(directory, plan, set(selected), args.resume, replay, source.summary)
        details = _paired_rows(source, selected, saved)
        extra = (ScoredRun.load(path, plan["benchmark"]) for path in plan["reuse_judge_from"])
        cache = attach_answer_judgments(details, chain([source], extra), PREFILL_VIEWS)
        result = {
            **{k: v for k, v in plan.items() if k != "pending"},
            "judge_cache": cache, **summarize_block_prefill(details),
        }
        publish_replay(directory, details, result)
        print(f"[block-prefill] paired={len(details)} Judge {cache} -> {directory}", flush=True)
    return directory


if __name__ == "__main__":
    main()
