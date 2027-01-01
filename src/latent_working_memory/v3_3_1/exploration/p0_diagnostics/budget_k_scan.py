"""在同一批粗 KV 上按检索排序扫描固定 K，复用同题相同选块的无 latent 作答。"""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re

from ...evaluation._common import resolve_checkpoint
from ...evaluation.diagnostics.qa_replay import copy_answer
from ...evaluation.qa_metrics import qa_ecr
from ..loop_and_reader_probe._common import (
    EVIDENCE_METRICS, add_probe_arguments, decode_view, evidence_metrics, iter_probe_batches,
)
from . import run_diagnostic


def parse_specs(text):
    specs = {}
    for item in text.split(","):
        match = re.fullmatch(r"([a-z][a-z0-9_]*):([1-9][0-9]*)", item.strip())
        if not match:
            raise ValueError(f"expected selector:positive_K, got {item!r}")
        selector, k = match.groups()
        view = f"{selector}_k{k}"
        if view in specs:
            raise ValueError(f"duplicate spec: {item}")
        specs[view] = (selector, int(k))
    return specs


def validate_rankings(rankings, specs, details):
    if len(rankings) != len(details):
        raise ValueError("rankings length differs from source")
    selectors = {selector for selector, _ in specs.values()}
    for row, detail in zip(rankings, details, strict=True):
        if any(row[key] != detail[key] for key in ("index", "id", "num_chunks")):
            raise ValueError(f"ranking does not match source question {detail['index']}")
        for selector in selectors:
            if selector not in row["rankings"]:
                raise ValueError(f"missing selector {selector} for {row['id']}")
            order = row["rankings"][selector]
            if (any(type(j) is not int for j in order)
                    or sorted(order) != list(range(row["num_chunks"]))):
                raise ValueError(f"invalid chunk ranking for {row['id']}: {selector}")


def probe_batch(model, tokenizer, batch, memories, rankings, specs):
    rows = [{"index": i} for i, _, _ in batch]
    decoded = [{} for _ in batch]
    for view, (selector, k) in specs.items():
        active, expanded = [], []
        for pos, (i, _, sample) in enumerate(batch):
            # 完整排列的前缀自动截断到实际块数，细块始终按原文顺序预填。
            selected = tuple(sorted(rankings[i]["rankings"][selector][:k]))
            row = rows[pos]
            row[f"{view}_chunks"] = list(selected)
            if selected in decoded[pos]:
                previous = decoded[pos][selected]
                copy_answer(row, view, row, previous)
                for metric in ("ecr", *EVIDENCE_METRICS):
                    row[f"{view}_{metric}"] = row[f"{previous}_{metric}"]
                continue
            decoded[pos][selected] = view
            chunks = set(selected)
            row[f"{view}_ecr"] = qa_ecr(sample, chunks, model.config)
            evidence = evidence_metrics(chunks, sample["evidence_sets"])
            for metric in EVIDENCE_METRICS:
                row[f"{view}_{metric}"] = evidence[metric] if evidence else None
            active.append(pos)
            expanded.append(chunks)
        if active:
            answers = decode_view(
                model, tokenizer, [batch[p] for p in active], [memories[p] for p in active],
                expanded, view,
            )
            for pos, answer in zip(active, answers, strict=True):
                rows[pos].update(answer)
    return rows


def probe_batches(rankings, args, summary, details, indices, device):
    work = iter_probe_batches(
        summary, details, indices, args.batch_size, device, checkpoint_override=args.stage_a_checkpoint,
    )
    for model, tokenizer, batch, memories in work:
        yield probe_batch(model, tokenizer, batch, memories, rankings, args.specs)
        del memories


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_probe_arguments(parser)
    parser.add_argument("--reader", choices=("stage_b", "stage_a"), default="stage_b")
    parser.add_argument("--stage-a-checkpoint", type=Path)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--specs", type=parse_specs, required=True, help="例如 r0:2,r0:4,bm25:4,dense:8")
    args = parser.parse_args(argv)
    if args.reader == "stage_a" and args.stage_a_checkpoint is None:
        parser.error("--reader stage_a requires --stage-a-checkpoint")
    if args.reader == "stage_b" and args.stage_a_checkpoint is not None:
        parser.error("--stage-a-checkpoint requires --reader stage_a")
    path = args.rankings.expanduser().resolve()
    content = path.read_bytes()
    rankings = [json.loads(line) for line in content.splitlines()]
    extra = {
        "views": list(args.specs), "specs": [f"{s}:{k}" for s, k in args.specs.values()],
        "reader": args.reader, "rankings": str(path), "rankings_sha256": hashlib.sha256(content).hexdigest(),
    }
    if args.reader == "stage_a":
        args.stage_a_checkpoint = resolve_checkpoint(args.stage_a_checkpoint)
        extra["stage_a_checkpoint"] = str(args.stage_a_checkpoint)
    return run_diagnostic(
        args, "probe_budget_k_scan", __spec__.name, argv,
        {"batches": partial(probe_batches, rankings)}, extra,
        validate=partial(validate_rankings, rankings, args.specs),
    )


if __name__ == "__main__":
    main()
