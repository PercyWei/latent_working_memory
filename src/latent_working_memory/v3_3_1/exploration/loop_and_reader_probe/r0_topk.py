"""固定 #23 每题实际展开的块数，比较自主选块与首轮 Top-K 的无 latent 作答。"""

import argparse

import torch

from ...evaluation.diagnostics.qa_replay import copy_answer
from ...evaluation.qa_metrics import qa_ecr
from ._common import (
    EVIDENCE_METRICS, add_probe_arguments, check_ecr, decode_view, evidence_metrics,
    iter_probe_batches, question_row, run_probe,
)


@torch.inference_mode()
def probe_batch(model, tokenizer, batch, memories, details):
    prefixes = [model._latent_prefix(model._question(s["question_ids"]), None) for _, _, s in batch]
    _, full_scores, halt_probs, _ = model._decision_batch(memories, [set() for _ in batch], prefixes)
    rows = []
    for k, (i, _, sample) in enumerate(batch):
        base = details[i]
        row = question_row(base)
        adaptive = set(row["adaptive_chunks"])
        size = row["k_expanded"]
        scores = full_scores[k].detach().float()
        order = scores.sort(descending=True, stable=True).indices.tolist()
        selected = sorted(order[:size])
        topk = set(selected)
        hits = len(adaptive & topk)
        union = len(adaptive | topk)
        copy_answer(row, "adaptive_orig", base, "adaptive_expand")
        row.update(
            r0_scores=scores.tolist(), r0_halt_prob=halt_probs[k].item(), r0_topk_chunks=selected,
            exact_set_match=selected == row["adaptive_chunks"], overlap_count=hits,
            overlap_ratio=hits / size if size else None, jaccard=hits / union if union else 1.0,
            adaptive_orig_ecr=base["adaptive_expand_ecr"],
            adaptive_nolatent_ecr=check_ecr(base, sample, adaptive, model.config),
            r0_topk_ecr=qa_ecr(sample, topk, model.config),
        )
        for name, expanded in (("adaptive", adaptive), ("r0_topk", topk)):
            evidence = evidence_metrics(expanded, sample["evidence_sets"])
            for metric in EVIDENCE_METRICS:
                row[f"{name}_{metric}"] = evidence[metric] if evidence else None
        rows.append(row)

    adaptive_answers = decode_view(
        model, tokenizer, batch, memories, [set(r["adaptive_chunks"]) for r in rows], "adaptive_nolatent",
    )
    active = []
    for k, (row, answer) in enumerate(zip(rows, adaptive_answers, strict=True)):
        row.update(answer)
        if row["exact_set_match"]:
            copy_answer(row, "r0_topk", row, "adaptive_nolatent")
        else:
            active.append(k)
    if active:
        answers = decode_view(
            model, tokenizer, [batch[k] for k in active], [memories[k] for k in active],
            [set(rows[k]["r0_topk_chunks"]) for k in active], "r0_topk",
        )
        for k, answer in zip(active, answers, strict=True):
            rows[k].update(answer)
    return rows


def probe_batches(args, summary, details, indices, device):
    work = iter_probe_batches(summary, details, indices, args.batch_size, device)
    for model, tokenizer, batch, memories in work:
        yield probe_batch(model, tokenizer, batch, memories, details)
        del memories


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_probe_arguments(parser)
    args = parser.parse_args(argv)
    return run_probe(args, "probe_r0_topk", __spec__.name, argv, {"batches": probe_batches})


if __name__ == "__main__":
    main()
