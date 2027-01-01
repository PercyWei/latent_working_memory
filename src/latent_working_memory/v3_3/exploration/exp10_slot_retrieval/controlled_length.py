"""B2：固定证据、核心候选和读出预算，逐级增加历史长度。"""

from itertools import batched
import json
from statistics import fmean
from time import perf_counter

from benchmarks.qa_extension.bm25 import BM25Text

from . import ROOT, _intervention as common
from ._length_windows import LENGTHS, nested_document, nested_layout, select_questions
from .analyze import holm, paired
from .geometry import document_telemetry
from .memory import _tokenizer

EXPERIMENT = "controlled_length"


def fixed16_pool(ranks, core_block_indices):
    """MaxSim 只依赖本块和问题。从稳定全序中取出全部核心块，再截取前四名。"""
    core = set(core_block_indices)
    if len(core) != 16 or len(core_block_indices) != 16:
        raise ValueError("expected 16 distinct core blocks")
    result = {key: [i for i in ranks[key] if i in core] for key in "GL"}
    if any(len(order) != 16 or set(order) != core for order in result.values()):
        raise ValueError("ranking does not cover the core exactly once")
    return result


def evaluate(backend, question, query, ids, spec, settings, batch_size):
    tokenizer = _tokenizer(backend)
    lengths = {}
    for length in settings["lengths"]:
        tokens, layout = nested_document(ids, spec, length, tokenizer.eos_token_id)
        memories, scores, rank = common.encode(backend, tokens, query)
        texts = tokenizer.batch_decode(list(batched(tokens, 256)), skip_special_tokens=True)
        lexical = BM25Text(texts).rank(question.query)
        rank["B"] = list(dict.fromkeys([*lexical, *range(len(texts))]))
        trial = {
            **layout,
            "n_blocks": length // 256,
            "memory_slots": length // 8,
            "rank": rank,
            "fixed16_pool": fixed16_pool(rank, layout["core_block_indices"])
            if length > 4096
            else {},
            "telemetry": document_telemetry(
                memories["G"],
                memories["L"],
                layout["evidence_block_indices"],
                scores["G"],
                scores["L"],
            ),
        }
        common.decode(backend, question, memories, trial, batch_size)
        lengths[str(length)] = trial
    return {"lengths": lengths}


def _measurements(trial, key, labels):
    center = trial["evidence_center_block"]
    ranks = trial["rank"]
    fixed = trial["fixed16_pool"] if key != "4096" else ranks
    metrics = {f"R@4_{k}": center in order[:4] for k, order in ranks.items()}
    metrics.update({f"fixed16_R@4_{k}": center in fixed[k][:4] for k in "GL"})
    if labels is not None:
        acc = {k: labels[f"lengths/{key}/generation/{k}"] for k in trial["generation"]}
        metrics.update({f"Acc_{k}": v for k, v in acc.items()})
        metrics["Oracle Gap"] = acc["OL"] - acc["OG"]
        for name, suffix in (
            ("Interaction", ""),
            ("Fixed16 Interaction", "_fix" if key != "4096" else ""),
        ):
            gg, gl, lg, ll = (acc[k + suffix] for k in ("GG", "GL", "LG", "LL"))
            metrics[name] = ll - gl - lg + gg
    return metrics


def _aggregate(rows, labels=None):
    means, scores = {}, {}
    for key in rows[0]["lengths"]:
        trials = [r["lengths"][key] for r in rows]
        values = [
            _measurements(t, key, labels[r["id"]] if labels is not None else None)
            for r, t in zip(rows, trials, strict=True)
        ]
        scores[key] = values
        means[key] = {
            **{k: fmean(x[k] for x in values) for k in values[0]},
            "telemetry": {
                k: fmean(t["telemetry"][k] for t in trials) for k in trials[0]["telemetry"]
            },
            "token_f1": {
                k: fmean(t["generation"][k]["token_f1"] for t in trials)
                for k in trials[0]["generation"]
            },
        }
    return means, scores


def summarize(rows, plan):
    manifest = json.loads((ROOT / EXPERIMENT / "manifest.json").read_text())
    if manifest["n_questions"] != plan["n_questions"]:
        raise ValueError("question count differs from the selection manifest")
    keys = list(map(str, plan["lengths"]))
    sources = "GLNB" if plan["method"] == "lclm" else "GLB"
    for row, spec in zip(rows, manifest["questions"][: len(rows)], strict=True):
        if row["spec"] != spec or row["id"] != spec["id"] or list(row["lengths"]) != keys:
            raise ValueError(f"{row['id']}: question or lengths differ from manifest/plan")
        for key, trial in row["lengths"].items():
            length = int(key)
            layout = nested_layout(spec, length)
            if any(trial[k] != v for k, v in layout.items()):
                raise ValueError(f"{row['id']}/{key}: nested blocks changed")
            core = layout["core_block_indices"]
            expected = fixed16_pool(trial["rank"], core) if length > 4096 else {}
            if trial["fixed16_pool"] != expected:
                raise ValueError(f"{row['id']}/{key}: incorrect fixed pool")
            common.verify_trial(trial, sources, length)
    return {"n": len(rows), "lengths": _aggregate(rows)[0]}


def compare(judge_labels=None):
    start = perf_counter()
    runs, labels = common.read_pair(EXPERIMENT, "lengths", summarize, judge_labels)
    ids = [r["id"] for r in runs["sdcc"]]
    tests, within, results = [], [], {}
    for method, rows in runs.items():
        results[method], scores = _aggregate(rows, labels.get(method))
        if labels:
            for key, values in scores.items():
                for metric in ("Oracle Gap", "Interaction", "Fixed16 Interaction"):
                    if key == "4096" and metric == "Fixed16 Interaction":
                        continue
                    within.append(
                        {
                            "method": method,
                            "contrast": metric,
                            "length": int(key),
                            **paired(ids, [x[metric] for x in values]),
                        }
                    )
        if "32768" not in scores or "4096" not in scores:
            continue
        metrics = ["R@4_G", "R@4_L"]
        if labels:
            metrics += ["Acc_OG", "Acc_OL", "Oracle Gap", "Interaction", "Fixed16 Interaction"]
        for metric in metrics:
            delta = [
                b[metric] - a[metric] for a, b in zip(scores["4096"], scores["32768"], strict=True)
            ]
            tests.append(
                {"method": method, "contrast": "32K-4K", "metric": metric, **paired(ids, delta)}
            )
    holm(tests)
    holm(within)
    report = {"n": len(ids), "judged": bool(labels), "lengths": results, "tests": tests + within}
    common.publish(EXPERIMENT, report, start)
    return report


def main():
    parser = common.parser_for(__doc__)
    parser.add_argument("--n-questions", type=int, default=120)
    parser.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, default=list(LENGTHS))
    args = parser.parse_args()
    if args.n_questions < 1 or args.lengths != sorted(set(args.lengths)):
        parser.error("expected a positive sample size and strictly increasing lengths")
    if args.method == "compare":
        compare(args.judge_labels)
        return
    common.run(
        args,
        EXPERIMENT,
        {"lengths": args.lengths, "n_questions": args.n_questions},
        lambda tok, opts: select_questions(tok, opts.n_questions, opts.limit),
        evaluate,
        summarize,
    )


if __name__ == "__main__":
    main()
