"""Stage A 的 DAT 同题配对。先固定每个条件的有效题，再比较模型或输入。"""

from collections import defaultdict

import numpy as np


STRATEGIES = ("baseline", "random", "mixed")
_PAIRS = (("random", "baseline"), ("mixed", "baseline"), ("mixed", "random"))
_SEED, _RESAMPLES = 42, 10_000


def _bootstrap(rows, unit, columns):
    """以题或文档为单位重采样。同次抽样的所有配对共享权重，聚类内仍逐题等权。"""
    names, ids = np.unique([r[unit] for r in rows], return_inverse=True)
    count = len(names)
    sums = np.zeros((count, len(columns) + 1))
    np.add.at(sums, ids, np.column_stack([*columns, np.ones(len(rows))]))
    rng = np.random.default_rng(_SEED)
    draws = np.empty((_RESAMPLES, len(columns)))
    for start in range(0, _RESAMPLES, 200):
        batch = draws[start:start + 200]
        picks = rng.integers(count, size=(len(batch), count))
        picks += count * np.arange(len(batch))[:, None]
        weights = np.bincount(picks.ravel(), minlength=picks.size).reshape(picks.shape)
        totals = weights @ sums
        batch[:] = totals[:, :-1] / totals[:, -1:]
    return count, np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()


def _paired(rows, unit, pairs):
    paired, intervals = {}, {}
    for label, (new, old) in pairs.items():
        stats = paired[label] = {}
        for key in ("f1", "judge_acc", "em"):
            if key not in new:
                continue
            diff = new[key] - old[key]
            name = "judge" if key == "judge_acc" else key
            stats[f"{name}_delta"] = float(diff.mean())
            if key != "em":
                intervals[label, name] = diff
            if key == "judge_acc":
                stats.update(gains=int((diff > 0).sum()), losses=int((diff < 0).sum()))
    count, bounds = _bootstrap(rows, unit, intervals.values())
    for (label, name), ci in zip(intervals, bounds, strict=True):
        paired[label][f"{name}_ci"] = ci
    return {"samples": len(rows), "n_clusters": count, "paired": paired}


def _scores(rows, condition, metrics):
    return {
        strategy: {
            name: np.array([r[f"{strategy}_{condition}_{key}"] for r in rows], dtype=float)
            for name, key in metrics.items()
        }
        for strategy in STRATEGIES
    }


def _means(scores):
    return {s: {k: float(v.mean()) for k, v in values.items()} for s, values in scores.items()}


def summarize_dat(rows, conditions, judged=False):
    """模型差值为前者减后者，输入差值为当前条件减同题参照。无标注题不参与真值对照。"""
    unit = "document_id" if rows[0]["source"] in ("locomo", "qasper") else "id"
    metrics = {"f1": "f1", "ecr": "ecr"}
    if "baseline_zero_expand_em" in rows[0]:
        metrics["em"] = "em"
    if judged:
        metrics["judge_acc"] = "judge_correct"

    def summarize(group, condition):
        if not group:
            return {"samples": 0}
        scores = _scores(group, condition, metrics)
        pairs = {f"{a}-{b}": (scores[a], scores[b]) for a, b in _PAIRS}
        result = {
            **_paired(group, unit, pairs),
            "avg_expanded_chunks": sum(len(r["expanded"][condition]) for r in group) / len(group),
            "avg_expanded_tokens": sum(r["expanded_tokens"][condition] for r in group) / len(group),
            "scores": _means(scores),
        }
        if condition == "zero_expand":
            return result
        ref = "zero_expand" if condition == "gold_expand" else "gold_expand"
        matched = [r for r in group if ref in r["expanded"]]
        if matched:
            before = _scores(matched, ref, metrics)
            after = scores if len(matched) == len(group) else _scores(matched, condition, metrics)
            result[f"vs_{ref}"] = {
                **_paired(matched, unit, {s: (after[s], before[s]) for s in STRATEGIES}),
                "reference_scores": _means(before), "scores": _means(after),
            }
        return result

    overall = {c: summarize([r for r in rows if c in r["expanded"]], c) for c in conditions}
    result = {
        "bootstrap": {"unit": unit, "seed": _SEED, "resamples": _RESAMPLES, "ci": 0.95},
        "overall": {"samples": len(rows), "conditions": overall},
    }
    fixed = [c for c in conditions if c not in ("zero_expand", "gold_expand", "replay")]
    if fixed:
        curve = ["gold_expand", *fixed]
        common = [r for r in rows if all(c in r["expanded"] for c in curve)]
        result["common_fixed"] = {
            "samples": len(common),
            "conditions": {
                c: overall[c] if len(common) == overall[c]["samples"] else summarize(common, c)
                for c in curve
            },
        }

    # 只在已收齐指定组时把其余块算作干扰。QASPER 覆盖另一份标注的题另列。
    coverage, extras = defaultdict(list), defaultdict(list)
    with_extra = []
    for row in rows:
        gold, selected = set(row["evidence_chunks"]), set(row["expanded"]["replay"])
        if not gold:
            label = "unannotated"
        elif gold <= selected:
            label = "covered"
            k = len(selected - gold)
            bucket = "0"
            if k:
                with_extra.append(row)
                bucket = "1-2" if k <= 2 else "3-5" if k <= 5 else "6+"
            extras[bucket].append(row)
        elif any(set(group) <= selected for group in row["evidence_sets"]):
            label = "other_reference_only"
        else:
            label = "uncovered"
        coverage[label].append(row)
    result["by_replay_coverage"] = {k: summarize(v, "replay") for k, v in coverage.items()}
    result["by_replay_extra"] = {k: summarize(v, "replay") for k, v in extras.items()}
    result["covered_with_extra"] = summarize(with_extra, "replay")
    return result
