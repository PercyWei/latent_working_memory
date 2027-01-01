"""将 MuSiQue 训练题上冻结的层集合原样移到 LongBench 测试子集。"""

import argparse
from functools import partial
import json
from pathlib import Path
import time

import torch

from benchmarks.longbench_qa.data import (
    SUBSET_QUESTION_FORMATS,
    SYSTEM_PROMPT,
    load_longbench_qa,
)
from benchmarks.vendor.longbench import SUBSET_MAX_NEW_TOKENS
from latent_working_memory.prompts import QAInputBuilder, qa_input_format

from . import factors, margin
from .alignment import evaluate
from .budgets import assignment_solver
from .musique import run_batches
from .runtime import start


def encode(builder, sample):
    suffix = SUBSET_QUESTION_FORMATS[sample.dataset].format(question=sample.question)
    text = builder.render(sample.history + suffix)
    enc = builder.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    off = text.index(sample.history)
    begin = enc.char_to_token(off)
    cut = enc.char_to_token(off + len(sample.history) + 2)
    if not 0 < begin < cut < len(enc.input_ids):
        raise ValueError(f"正文与问题位置错误 {sample.id}")
    row = {
        "id": sample.id,
        "longbench_subset": sample.dataset,
        "document_id": sample.document_id,
        "question": sample.question,
        "references": sample.references,
        "length": cut,
        "query_tokens": len(enc.input_ids) - cut,
        "starts": [begin, cut],
        "support": [],
        "results": {},
    }
    return row, enc.input_ids[:cut], enc.input_ids[cut:]


def run_longbench(args, study, evaluate_batch, prepare_queries=None):
    t0 = time.monotonic()
    inputs = load_longbench_qa(args.source, [args.subset])
    args.limit = 128 if study == "extended-factors" else SUBSET_MAX_NEW_TOKENS[args.subset]
    settings = {
        "study": study,
        **{k: v for k, v in vars(args).items() if k not in ("source", "output")},
        "source": str(args.source.resolve()),
        "split": "test",
        "questions": len(inputs),
        "system_prompt": SYSTEM_PROMPT,
        "question_format": SUBSET_QUESTION_FORMATS[args.subset],
    }
    tokenizer, model = start(args.output, settings)
    builder = QAInputBuilder(tokenizer, qa_input_format(tokenizer), SYSTEM_PROMPT)
    data = sorted((encode(builder, x) for x in inputs), key=lambda item: item[0]["length"])
    if prepare_queries is not None:
        prepare_queries(builder, data)
    run_batches(args, tokenizer, model, data, evaluate_batch, t0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--subset", choices=["hotpotqa", "2wikimqa", "multifieldqa_en"], required=True
    )
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    experiment = parser.add_mutually_exclusive_group(required=True)
    experiment.add_argument("--profile", type=Path)
    experiment.add_argument("--solver")
    experiment.add_argument("--margin", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if args.subset == "multifieldqa_en" and (args.solver or args.budget != 256 or args.batch != 3):
        parser.error("MultiFieldQA-en 复核使用每头 256 个位置、批量 3 和层轮换或单次交换")
    if args.extended and (not args.solver or args.batch != 2):
        parser.error("128 词元仅用于三项分解的配对续写，批量为 2")
    extended = args.extended
    del args.extended
    use_margin = args.margin
    del args.margin
    if use_margin:
        if args.budget != 256:
            parser.error("LongBench 单次交换沿用每头 256 个位置")
        del args.profile, args.solver
        args.move_seed = 660181
        with torch.inference_mode(False), torch.no_grad():
            run_longbench(
                args,
                "margin",
                partial(margin.evaluate, seed=None, budget=args.budget, move_seed=args.move_seed),
            )
        return
    if args.solver:
        if args.budget != 256:
            parser.error("LongBench 三因素对照沿用每头 256 个位置")
        del args.profile
        dataset = {"hotpotqa": "hotpotqa", "2wikimqa": "2wikimultihopqa"}[args.subset]
        args.donors = str(args.source.parents[1] / "processed" / dataset / "train.jsonl")
        args.donor_seed = 472901
        run_longbench(
            args,
            "extended-factors" if extended else "three-factors",
            partial(
                factors.evaluate,
                seed=None,
                solve=assignment_solver(args.solver),
                budget=args.budget,
            ),
            partial(factors.distractors, path=args.donors, seed=args.donor_seed),
        )
        return
    del args.solver
    args.profile = json.loads(args.profile.read_text())
    if args.model != args.profile["model"] or args.budget < 1:
        raise ValueError("校准模型或预算错误")
    run_longbench(
        args,
        "longbench-alignment",
        partial(
            evaluate, seed=None, budget=args.budget, profile=args.profile, selection="question"
        ),
    )


if __name__ == "__main__":
    main()
