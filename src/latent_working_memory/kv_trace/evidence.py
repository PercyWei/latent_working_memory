"""后问的人工证据和首问是否重叠，仅用于评估完成后的同篇比较。"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.qasper.data import SPLIT_FILES, answerability_group, iter_qasper_papers
from .inference import holm, sign_test
from .statistics import MODELS, bootstrap, completed, values


def annotations(source):
    result = {}
    for paper, spans, qas in iter_qasper_papers(source / SPLIT_FILES["test"]):
        for q, raw in zip(paper.questions, qas, strict=True):
            if answerability_group(q.references) != "answerable":
                continue
            found = set()
            strict = True
            for record in raw["answers"]:
                evidence = record["answer"]["evidence"]
                located = [spans.get(s.replace("\n", " ").strip()) for s in evidence]
                found.update(p for p in located if p is not None)
                strict &= bool(located) and None not in located
            if found:
                result[q.id] = (paper.id, found, strict)
    return result


def evidence_pairs(rows, meta):
    groups = {}
    for r in rows:
        i, j = r["id"], r["next_id"]
        if i not in meta or j not in meta:
            continue
        doc, first, complete = meta[i]
        target, later, full = meta[j]
        if target != doc or doc != r["document_id"] or j in groups:
            raise ValueError("后问须为同一论文中的唯一目标题")
        groups[j] = dict(shared=bool(first & later), strict=complete and full)
    return groups


def contrast(rows, groups):
    shared = np.array([groups[r["id"]]["shared"] for r in rows])
    docs = np.array([r["document_id"] for r in rows])
    fields = ("static", "free", "drop0", "drop10")
    scores = np.stack([values(rows, k, "f1") for k in fields], axis=1)
    changes = np.column_stack((scores[:, 1] - scores[:, 0], scores[:, 2] - scores[:, 1]))
    out = {}
    for key, idx in (("shared", shared), ("separate", ~shared)):
        transfer, protection = bootstrap(changes[idx], docs[idx])
        out[key] = dict(
            questions=int(idx.sum()),
            documents=len(set(docs[idx])),
            f1=dict(zip(fields, scores[idx].mean(0).tolist(), strict=True)),
            transfer=transfer,
            protection=protection,
        )
    # 题目数量再多，每篇论文也只贡献一份组间差。
    both = np.intersect1d(docs[shared], docs[~shared])
    diff = np.stack(
        [
            changes[(docs == d) & shared].mean(0) - changes[(docs == d) & ~shared].mean(0)
            for d in both
        ]
    )
    diff[:, 1] *= -1
    out["paired_papers"] = len(both)
    out["paired_questions"] = int(np.isin(docs, both).sum())
    for i, (name, effect) in enumerate(
        zip(("transfer", "protection"), bootstrap(diff), strict=True)
    ):
        out[name] = effect | dict(p=sign_test(diff[:, i], both))
    return out


def analyze(path, meta):
    rows = completed(path)
    pairs = evidence_pairs(rows, meta)
    later = [
        dict(id=r["id"], document_id=r["document_id"], results=r["later"])
        for r in rows
        if r["id"] in pairs
    ]
    strict = [q for q in later if pairs[q["id"]]["strict"]]
    if (len(rows), len(later), len(strict)) != (1451, 939, 522):
        raise ValueError("同文证据分组与固定的题对不一致")
    return dict(targets=pairs, all=contrast(later, pairs), strict=contrast(strict, pairs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = annotations(args.source)
    result = {m: analyze(args.input / m, meta) for m in MODELS[:2]}
    holm(s["all"][k] for s in result.values() for k in ("transfer", "protection"))
    for m, r in result.items():
        print(m, "paired papers", r["all"]["paired_papers"], "strict", r["strict"]["paired_papers"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
