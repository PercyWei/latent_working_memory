"""在同一题的 MuSiQue 候选中，配对问题词频与长度相近的正负段落。"""

from collections import Counter
import json
import random
from math import log
from statistics import fmean

from scipy.cluster.hierarchy import DisjointSet

from benchmarks.io import write_json
from benchmarks.qa_extension.bm25 import _STOPWORDS, normalized
from . import ROOT
from .analyze import holm, paired
from .musique import COMPARISONS, candidates, support


def matches():
    groups = {"frequency": [], "terms": [], "zero": []}
    documents = {}
    for qid, query, texts, gold in candidates():
        terms = set(normalized(query).split()) - _STOPWORDS
        words = [normalized(text).split() for text in texts]
        shared = [tuple(sorted(w for w in row if w in terms)) for row in words]
        sizes = list(map(len, words))
        for key in ("frequency", "terms"):
            features = shared if key == "frequency" else list(map(set, shared))
            negatives = [j for j in range(len(texts)) if j not in gold]
            for i in gold:
                eligible = [j for j in negatives if features[j] == features[i]]
                if not eligible:
                    continue
                j = min(eligible, key=lambda b: (abs(log(sizes[b] / sizes[i])), abs(b - i), b))
                if 4 * max(sizes[i], sizes[j]) > 5 * min(sizes[i], sizes[j]):
                    continue
                negatives.remove(j)
                documents[qid, i] = texts[i]
                documents[qid, j] = texts[j]
                groups[key].append((qid, i, j))
                if key == "frequency" and not shared[i]:
                    groups["zero"].append((qid, i, j))

    for key, pairs in groups.items():
        connected = DisjointSet()
        for qid, i, j in pairs:
            connected.add(qid)
            for idx in (i, j):
                text = documents[qid, idx]
                connected.add(text)
                connected.merge(qid, text)
        ids = {}
        clusters = [ids.setdefault(connected[qid], len(ids)) for qid, _, _ in pairs]
        yield key, pairs, clusters


def sharing(runs):
    """追加的敏感性检查。按支撑材料聚类，再只看没有候选段落复用的子集。"""
    items = list(candidates())
    counts = {}
    for key in ("all", "support"):
        connected = DisjointSet()
        for qid, _, texts, gold in items:
            connected.add(qid)
            for i in gold if key == "support" else range(len(texts)):
                connected.add(texts[i])
                connected.merge(qid, texts[i])
        clusters = [connected[qid] for qid, *_ in items]
        if key == "support":
            support_clusters = clusters
        sizes = Counter(clusters)
        counts[key] = {"clusters": len(sizes), "largest": max(sizes.values())}

    order = list(range(len(items)))
    random.Random(42).shuffle(order)
    used, distinct = set(), []
    for i in order:
        texts = items[i][2]
        if used.isdisjoint(texts):
            used.update(texts)
            distinct.append(i)
    checks, calibration = [], []
    for name, ranks in runs.items():
        for treatment, control in (*COMPARISONS, ("fine_null", "fine"), ("white_null", "white")):
            delta = []
            for qid, _, _, gold in items:
                row = {"rank": ranks[qid], "support": gold}
                delta.append(
                    support(row, treatment)["support_f1"] - support(row, control)["support_f1"]
                )
            if treatment.endswith("_null"):
                subset = paired(distinct, [delta[i] for i in distinct])
                calibration.append({"method": name, "base": control, **subset})
                continue
            checks.append(
                {
                    "model": name,
                    "treatment": treatment,
                    "control": control,
                    "support": paired(support_clusters, delta),
                    "distinct": paired(distinct, [delta[i] for i in distinct]),
                }
            )
    holm(calibration)
    write_json(ROOT / "report/calibration_distinct.json", calibration)
    return {"sharing": counts, "distinct_ids": [items[i][0] for i in distinct], "tests": checks}


def main():
    report, tests = {}, []
    runs = {}
    for name in ("sdcc", "lclm"):
        path = ROOT / "eval" / f"musique-{name}8" / "details.jsonl"
        with path.open() as stream:
            runs[name] = {r["id"]: r["rank"] for r in map(json.loads, stream)}
    write_json(ROOT / "report/musique_sharing.json", sharing(runs))
    for group, pairs, clusters in matches():
        result = {
            "n": len(pairs),
            "questions": len({qid for qid, _, _ in pairs}),
            "clusters": len(set(clusters)),
            "order": fmean(i < j for _, i, j in pairs),
            "pairs": pairs,
            "cluster_ids": clusters,
            "win_rates": {},
        }
        report[group] = result
        for name, ranks in runs.items():
            wins = {
                method: [
                    ranks[qid][method].index(i) < ranks[qid][method].index(j) for qid, i, j in pairs
                ]
                for method in next(iter(ranks.values()))
            }
            rates = {k: fmean(y) for k, y in wins.items()}
            result["win_rates"][name] = rates
            print(group, name, len(pairs), result["clusters"], rates["fine"], rates["bm25"])
            if group == "frequency":
                wins["chance"] = [0.5] * len(pairs)
                for control in ("chance", "bm25", "static"):
                    diff = [a - b for a, b in zip(wins["fine"], wins[control], strict=True)]
                    tests.append({"model": name, "control": control, **paired(clusters, diff)})
    holm(tests)
    write_json(ROOT / "report/musique_matched.json", {"groups": report, "tests": tests})


if __name__ == "__main__":
    main()
