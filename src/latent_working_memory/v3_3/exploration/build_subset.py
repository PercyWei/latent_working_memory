"""按模型对应的 Oracle 判分抽样，配对两份历史以构造嵌套的干扰会话集合。"""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random

from benchmarks.io import run_lock, write_json
from benchmarks.longmemeval.data import LONGMEMEVAL_FILES, QUESTION_TYPES


from . import ARTIFACT_ROOT, validate_name


SINGLE_SESSION_TYPES = {
    "single-session-user", "single-session-assistant", "single-session-preference",
}
DEFAULT_SUBSET = ARTIFACT_ROOT / "subset.json"


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)
    by_id = {row["question_id"]: row for row in rows}
    if len(by_id) != len(rows) or not rows:
        raise ValueError(f"{path}: expected nonempty rows with unique question IDs")
    return by_id


def _correct_pool(path, oracle):
    seen, correct = set(), set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid, label = row["question_id"], row["autoeval_label"]["label"]
            if qid in seen or qid not in oracle or type(label) is not bool:
                raise ValueError(f"{path}: duplicate/unknown question or invalid label for {qid}")
            # 官方 S 与 Oracle 共享题号，使用评分产物中的提问日期区分两个划分。
            if row["metadata"]["question_date"] != oracle[qid]["question_date"]:
                raise ValueError(f"{path}: question date differs from Oracle for {qid}")
            seen.add(qid)
            if label and "_abs" not in qid:
                correct.add(qid)
    if seen != oracle.keys():
        raise ValueError(f"{path}: missing Oracle judgments for {sorted(oracle.keys() - seen)}")
    return correct


def _sample_pool(oracle, pool, count, seed, checkpoint):
    if not 0 < count <= len(pool):
        raise ValueError(f"{checkpoint}: cannot draw {count} answerable questions from {len(pool)}")
    strata = {kind: [] for kind in QUESTION_TYPES}
    for qid in sorted(pool):
        strata[oracle[qid]["question_type"]].append(qid)
    # 用整数余数避免浮点数破坏并列；平局依照 benchmark 的 QUESTION_TYPES 顺序。
    quotas, remainders = {}, {}
    for kind, questions in strata.items():
        quotas[kind], remainders[kind] = divmod(count * len(questions), len(pool))
    remaining = count - sum(quotas.values())
    for kind in sorted(strata, key=remainders.__getitem__, reverse=True)[:remaining]:
        quotas[kind] += 1
    selection = []
    for kind, questions in strata.items():
        rng = random.Random(f"{seed}/{checkpoint}/{kind}")
        selection.extend(rng.sample(questions, quotas[kind]))
    return sorted(selection), {"pool": {k: len(v) for k, v in strata.items()}, "selected": quotas}


def _sorted_sessions(row):
    # 与 load_longmemeval 相同的稳定时间序；下标可直接用于其返回的 input.sessions。
    sessions = zip(
        row["haystack_dates"], row["haystack_session_ids"], row["haystack_sessions"], strict=True,
    )
    return [
        (date, sid, tuple((turn["role"], turn["content"]) for turn in turns))
        for date, sid, turns in sorted(sessions, key=lambda item: item[0])
    ]


def _pair_sessions(oracle, full, seed):
    qid = oracle["question_id"]
    if any(oracle[key] != full[key] for key in ("question", "question_type", "answer")):
        raise ValueError(f"{qid}: question, type or reference differs between Oracle and S")
    source, target = _sorted_sessions(oracle), _sorted_sessions(full)
    abstention = "_abs" in qid
    if not abstention and {s[1] for s in source} != set(oracle["answer_session_ids"]):
        raise ValueError(f"{qid}: Oracle sessions differ from answer_session_ids")
    evidence_ids = set() if abstention else set(full["answer_session_ids"])
    core, date_changes = [], []
    for date, sid, turns in source:
        # 官方划分会重采日期。日期不同时仍要求会话 ID 及每轮 role/content 完全匹配。
        same_turns = [
            i for i, (_, target_id, dialogue) in enumerate(target)
            if (abstention or target_id in evidence_ids) and dialogue == turns
        ]
        same_id = [i for i in same_turns if target[i][1] == sid]
        exact = [i for i in (same_id or same_turns) if target[i][0] == date]
        matches = exact or same_id
        if len(matches) != 1 or matches[0] in core:
            raise ValueError(f"{qid}/{sid}: missing or ambiguous Oracle session in S")
        index = matches[0]
        core.append(index)
        if date != target[index][0]:
            date_changes.append({"s_index": index, "oracle": date, "s": target[index][0]})
    if not source or (not abstention and {target[i][1] for i in core} != evidence_ids):
        raise ValueError(f"{qid}: incomplete core session alignment")
    distractors = [i for i in range(len(target)) if i not in core]
    random.Random(f"{seed}/distractors/{qid}").shuffle(distractors)
    return {
        "question_type": oracle["question_type"],
        "core": core,
        "distractors": distractors,
        "core_date_changes": date_changes,
        "question_dates": {"oracle": oracle["question_date"], "s": full["question_date"]},
    }


def _audit_questions(oracle, full, selected, seed):
    questions = {}
    audit = Counter()
    for qid in sorted(oracle):
        entry = _pair_sessions(oracle[qid], full[qid], seed)
        dates = entry["question_dates"]
        audit.update({
            "questions": 1,
            "core_sessions": len(entry["core"]),
            "changed_question_dates": int(dates["oracle"] != dates["s"]),
            "changed_core_dates": len(entry["core_date_changes"]),
            "changed_core_order_questions": int(entry["core"] != sorted(entry["core"])),
        })
        if qid in selected:
            questions[qid] = entry
    return questions, dict(audit)


def build_subset(
    data_dir, oracle_details: dict[str, Path], seed=42, answerable_count=80, guard_count=20,
    existing: dict | None = None,
):
    if not oracle_details:
        raise ValueError("at least one Oracle details file is required")
    details = {validate_name(k): path.expanduser().resolve() for k, path in oracle_details.items()}
    data_dir = Path(data_dir).expanduser().resolve()
    oracle = _rows(data_dir / LONGMEMEVAL_FILES["longmemeval_oracle"])
    full = _rows(data_dir / LONGMEMEVAL_FILES["longmemeval_s_cleaned"])
    if oracle.keys() != full.keys():
        raise ValueError("Oracle and S question IDs differ")
    abstentions = sorted(qid for qid in oracle if "_abs" in qid)
    metadata = {"benchmark_data": str(data_dir), "seed": seed, "guard_pool_size": len(abstentions)}
    if existing is not None:
        for key, value in metadata.items():
            if existing[key] != value:
                raise ValueError(f"{key} differs from existing subset: {value} != {existing[key]}")
        duplicates = details.keys() & existing["details"].keys()
        if duplicates:
            raise ValueError(f"checkpoints already in subset: {sorted(duplicates)}")

    pools = {checkpoint: _correct_pool(path, oracle) for checkpoint, path in details.items()}
    intersection = set.intersection(*pools.values())
    answerable, strata = {}, {}
    for checkpoint, pool in pools.items():
        answerable[checkpoint], strata[checkpoint] = _sample_pool(
            oracle, pool, answerable_count, seed, checkpoint,
        )
    selected = set().union(*answerable.values())
    paths = {checkpoint: str(path) for checkpoint, path in details.items()}
    if existing is None:
        if not 0 < guard_count <= len(abstentions):
            raise ValueError(f"cannot draw {guard_count} guards from {len(abstentions)}")
        guards = sorted(random.Random(f"{seed}/guards").sample(abstentions, guard_count))
        questions, audit = _audit_questions(oracle, full, selected.union(guards), seed)
    else:
        guards, audit = existing["guards"], existing["date_audit"]
        questions = existing["questions"] | {
            qid: _pair_sessions(oracle[qid], full[qid], seed)
            for qid in sorted(selected - existing["questions"].keys())
        }
        paths = existing["details"] | paths
        strata = existing["strata"] | strata
        answerable = existing["answerable"] | answerable
        intersection.intersection_update(existing["intersection"])
    return {
        **metadata,
        "details": paths,
        "strata": strata,
        "answerable": answerable,
        "guards": guards,
        "intersection": sorted(intersection),
        "date_audit": audit,
        "questions": questions,
    }


def assemble_sessions(oracle_sample, s_sample, entry, distractors, position="chronological", source="s"):
    """按数据来源和干扰会话数组装输入，并返回各会话的 S 时间序下标。"""
    if source not in {"oracle", "s"}:
        raise ValueError(f"unknown source: {source}")
    core, distractor_indices = entry["core"], entry["distractors"]
    if distractors != "all":
        if type(distractors) is not int or not 0 <= distractors <= len(distractor_indices):
            raise ValueError(
                f"invalid distractor count {distractors!r} for pool of {len(distractor_indices)}"
            )
        distractor_indices = distractor_indices[:distractors]
    sessions = list(s_sample.input.sessions)
    source_input = oracle_sample.input if source == "oracle" else s_sample.input
    if source == "oracle":
        for index, session in zip(core, source_input.sessions, strict=True):
            sessions[index] = session
    if position == "chronological":
        # 按 S 的自然时间序槽位放置会话，避免跨划分重采日期将核心会话整体挤到首尾。
        order = sorted([*core, *distractor_indices])
        if source == "oracle":
            oracle_order = iter(core)
            order = [next(oracle_order) if i in core else i for i in order]
    else:
        if entry["question_type"] not in SINGLE_SESSION_TYPES or len(core) != 1:
            raise ValueError("position control requires a single-session extraction question")
        order = sorted(distractor_indices)
        positions = {"front": 0, "middle": len(order) // 2, "back": len(order)}
        if position not in positions:
            raise ValueError(f"unknown position: {position}")
        order.insert(positions[position], core[0])
    return replace(source_input, sessions=tuple(sessions[i] for i in order)), tuple(order)


def _oracle_detail(spec):
    path = Path(spec).expanduser()
    if path.is_file():
        return path.resolve().parent.parent.name, path
    # SDCC 的 checkpoint 名和路径都可含等号，使用实际存在的评分文件定位分隔符。
    for i, char in enumerate(spec.partition("/")[0]):
        if char == "=":
            path = Path(spec[i + 1:]).expanduser()
            if path.is_file():
                return spec[:i], path
    raise argparse.ArgumentTypeError(f"Oracle details file not found: {spec}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-data", type=Path, default=Path("data/benchmarks/longmemeval"))
    parser.add_argument(
        "--oracle-details", type=_oracle_detail, action="append", required=True,
        metavar="[CHECKPOINT=]PATH",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    details = {}
    for checkpoint, path in args.oracle_details:
        if checkpoint in details:
            parser.error(f"duplicate checkpoint in --oracle-details: {checkpoint}")
        details[checkpoint] = path
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output.parent):
        existing = None
        if args.append and args.output.exists():
            existing = json.loads(args.output.read_text(encoding="utf-8"))
        manifest = build_subset(args.benchmark_data, details, args.seed, existing=existing)
        write_json(args.output, manifest)


if __name__ == "__main__":
    main()
