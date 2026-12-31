"""分析 #23 后期监督问答中的校准题与证据重合。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
from scipy.stats import spearmanr

from .inference import clusters
from .statistics import completed, values, pair, compare


def agreement(a, b):
    k = len(a) // 2
    lhs = np.argsort(-a, kind="stable")[:k]
    rhs = np.argsort(-b, kind="stable")[:k]
    return {"spearman": float(spearmanr(a, b).statistic), "common": len(set(lhs) & set(rhs))}


def rankings(root, seen):
    heads = completed(root / "eval/heads-train")
    unseen = {r["id"] for r in heads} - seen
    rng = random.Random(528913)
    n = min(len(seen), len(unseen))
    balanced = [set(rng.sample(sorted(ids), n)) for ids in (seen, unseen)]
    result = {"exposed": len(seen), "balanced": n}
    for stage, field in [("soft", "damage"), ("heads", "damage"), ("gates", "four")]:
        rows = completed(root / "eval" / f"{stage}-train")
        pair(heads, rows)
        keys = sorted(
            (k for k in rows[0]["results"] if k != "seconds"),
            key=lambda s: tuple(map(int, s.split("_"))),
        )
        scores = np.array([[r["results"][k][field] for k in keys] for r in rows])

        def mean(ids):
            return scores[[r["id"] in ids for r in rows]].mean(0)

        g, h = map(mean, balanced)
        result[stage] = {
            "complete": agreement(mean(seen), mean(unseen)),
            "balanced": agreement(g, h),
            "seen_to_all": agreement(g, scores.mean(0)),
            "unseen_to_all": agreement(h, scores.mean(0)),
        }
    return result


def score(root, evidence, distractors, lexical):
    soft = completed(root / "eval/soft-musique_dev")
    heads = completed(root / "eval/heads-musique_dev")
    pair(soft, heads)
    groups = np.asarray(clusters(soft))
    ids = {r["id"] for r in soft}
    strata = {
        "any": evidence | distractors,
        "none": ids - evidence - distractors,
        "evidence": evidence,
        "distractors_only": distractors - evidence,
        "lexical": lexical,
    }
    result = {}
    for name, subset in strata.items():
        mask = np.array([r["id"] in subset for r in soft])
        stats = {"questions": int(mask.sum()), "clusters": len(set(groups[mask]))}
        for other, tag in [(soft, "routed"), (heads, "mirror")]:
            stats[tag] = compare(
                values(heads, "global", "f1")[mask], values(other, tag, "f1")[mask], groups[mask]
            )
        result[name] = stats
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    sources = json.loads((args.input / "compare/reader-exposure.json").read_text())
    calibration = Counter()
    hits = defaultdict(Counter)
    support, distractors = set(), set()
    for source in sources.values():
        calibration.update(source["calibration"])
        for name, scores in source["similar"].items():
            hits[name] |= Counter(scores)
        support.update(source["evidence"])
        distractors.update(source["distractors"])
    result = {
        "draws": sum(r["draws"] for r in sources.values()),
        "draws_per_example": Counter(calibration.values()),
        "neighbors": {
            ds: {str(k): sum(s >= k for s in hits[ds].values()) for k in (0.8, 0.9, 1.0)}
            for ds in ("musique_dev", "hotpotqa", "2wikimqa", "qasper_test")
        },
        "rankings": rankings(args.input, set(calibration)),
        "strata": score(args.input, support, distractors, set(hits["musique_dev"])),
    }
    print(f"{result['draws']} 次监督 QA，{len(calibration)} 道校准题重合 → {args.output}")
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
