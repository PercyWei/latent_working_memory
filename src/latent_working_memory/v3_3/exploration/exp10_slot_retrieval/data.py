"""按项目基准协议构造输入，保留独立的字符级证据标注用于离线评分。"""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random

from benchmarks.data import load_locomo, locomo_history, locomo_question_prompt
from benchmarks.longmemeval.data import (
    format_history,
    format_question,
    load_longmemeval_with_evidence,
)
from .. import DEFAULT_POOLS_DIR


@dataclass(frozen=True)
class Question:
    qid: str
    category: str
    query: str
    prompt: str
    reference: str
    evidence: tuple[tuple[int, int], ...]


def documents(split):
    root = Path("data/benchmarks")
    if split == "locomo":
        groups = defaultdict(list)
        for row in load_locomo(root / "locomo/locomo10.json", with_evidence=True):
            groups[row.metadata["conversation_id"]].append(row)
        for key, rows in groups.items():
            questions = []
            for row in rows:
                meta = row.metadata
                query, category = meta["question"], meta["category"]
                questions.append(
                    Question(
                        row.id,
                        str(category),
                        query,
                        locomo_question_prompt(query, category),
                        row.references[0],
                        tuple(dict.fromkeys(meta["evidence_spans"])),
                    )
                )
            yield key, locomo_history(rows[0]), questions
        return

    pool = json.loads((DEFAULT_POOLS_DIR / "common-a120-g30.json").read_text())
    common = set(pool["answerable"])
    pairs = load_longmemeval_with_evidence("longmemeval_s_cleaned", root / "longmemeval")
    pairs = list(pairs)
    random.Random(42).shuffle(pairs)
    for row, evidence in pairs:
        partition = (
            "guards" if row.id.endswith("_abs") else "common" if row.id in common else "heldout"
        )
        if split != partition:
            continue
        yield (
            row.id,
            format_history(row.input),
            [
                Question(
                    row.id,
                    row.question_type,
                    row.input.question,
                    format_question(row.input),
                    str(row.answer),
                    evidence.answer_turn_spans if split != "guards" else (),
                )
            ],
        )


def evidence_blocks(boundaries, evidence):
    """每个证据区间映射到相交块，中心块另记，防止只擦过长发言边界就算命中。"""
    hits, centers = [], []
    for start, end in evidence:
        hits.append([i for i, (a, b) in enumerate(boundaries) if a < end and b > start])
        center = (start + end - 1) // 2
        centers.append(next(i for i, (a, b) in enumerate(boundaries) if a <= center < b))
    return hits, centers
