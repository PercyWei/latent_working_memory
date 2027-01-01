"""受控长度实验的共同题表与逐级插窗。所有窗口起点都按原历史的 token 编号记录。"""

from bisect import bisect_left, bisect_right
import fcntl
from hashlib import sha256
from itertools import cycle, islice, pairwise
import json
from operator import itemgetter
import random
from time import perf_counter

from transformers import AutoTokenizer

from benchmarks.io import write_json
from benchmarks.longmemeval.data import (
    format_history,
    format_question,
    load_longmemeval_with_evidence,
)

from . import ROOT
from .data import Question, documents
from .run import model_paths

LENGTHS = (4096, 8192, 16384, 32768)
PREFERRED = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "knowledge-update",
    "temporal-reasoning",
)


def _center(offsets, evidence):
    a, b = min(evidence)
    mid = (a + b - 1) // 2
    token = bisect_right(offsets, mid, key=itemgetter(0)) - 1
    if token < 0 or offsets[token][1] <= mid:
        raise ValueError("annotated midpoint missing from tokenizer offsets")
    return token


def verify_windows(offsets, evidence, spec):
    target = spec["target_start"]
    backgrounds = spec["background_starts"]
    starts = sorted([target, *backgrounds])
    if (
        len(starts) != 32
        or starts[0] < 0
        or starts[-1] + 1024 > len(offsets)
        or any(b - a < 1024 for a, b in pairwise(starts))
    ):
        raise ValueError("expected 32 disjoint complete windows")
    for a, b in evidence:
        if not offsets[target][0] <= a < b <= offsets[target + 1023][1]:
            raise ValueError("target does not contain all annotated evidence")
        if any(offsets[i][0] < b and offsets[i + 1023][1] > a for i in backgrounds):
            raise ValueError("background intersects annotated evidence")
    if (_center(offsets, evidence) - target) // 256 != spec["block_offset"]:
        raise ValueError("evidence center block differs from manifest")


def window_spec(offsets, evidence, qid):
    """允许证据跨越原始网格线。在完整覆盖的起点中优先保留最多背景窗。"""
    n = len(offsets)
    if not evidence or n < 32768:
        return None
    first = bisect_right(offsets, min(a for a, _ in evidence), key=itemgetter(1))
    stop = bisect_left(offsets, max(b for _, b in evidence), key=itemgetter(0))
    lo, hi = max(0, stop - 1024), min(n - 1024, first)
    if lo > hi:
        return None
    target = max(
        range(lo, hi + 1),
        key=lambda t: (t // 1024 + (n - t) // 1024, -abs(2 * t + 1024 - first - stop)),
    )
    pool = [*range(0, target - 1023, 1024), *range(target + 1024, n - 1023, 1024)]
    if len(pool) < 31:
        return None
    spec = {
        "target_start": target,
        "background_starts": random.Random(f"42/{qid}").sample(pool, 31),
        "block_offset": (_center(offsets, evidence) - target) // 256,
    }
    verify_windows(offsets, evidence, spec)
    return spec


def nested_layout(spec, length):
    if length not in LENGTHS:
        raise ValueError(f"unsupported length {length}")
    target, bg = spec["target_start"], spec["background_starts"]
    if len(bg) != 31 or spec["placement"] not in ("early", "middle", "late"):
        raise ValueError("invalid background count or target placement")
    starts = bg[:3]
    starts.insert(0 if spec["placement"] == "early" else 2, target)
    core = set(starts)
    while len(starts) < length // 1024:
        n = len(starts) * 2
        position = {"early": n // 8, "middle": n // 2, "late": n - 2}[spec["placement"]]
        left = position - starts.index(target)
        extra = bg[len(starts) - 1 : n - 1]
        # 末窗固定为 bg_2，替换 EOS 后四档长度仍保留逐 token 相同的所有旧块。
        starts = extra[:left] + starts[:-1] + extra[left:] + starts[-1:]
    idx = starts.index(target)
    return {
        "window_starts": starts,
        "core_block_indices": [
            i * 4 + j for i, start in enumerate(starts) if start in core for j in range(4)
        ],
        "evidence_window_idx": idx,
        "evidence_block_indices": list(range(idx * 4, idx * 4 + 4)),
        "evidence_center_block": idx * 4 + spec["block_offset"],
    }


def nested_document(ids, spec, length, eos_token_id):
    layout = nested_layout(spec, length)
    tokens = [x for i in layout["window_starts"] for x in ids[i : i + 1024]]
    if len(tokens) != length:
        raise ValueError("incomplete token windows")
    tokens[-1] = eos_token_id
    return tokens, layout


def _pilot_ids():
    path = ROOT / "eval/pilot-sdcc8/plan.json"
    if path.exists():
        pilot = json.loads(path.read_text())["question_ids"]
    else:
        pilot = [qid for qid, _, _ in islice(documents("common"), 24)]
    if len(pilot) != 24 or len(set(pilot)) != 24:
        raise ValueError("expected 24 distinct pilot questions")
    return pilot


def _session_ids(evidence):
    return sorted({s.session_id for s in evidence.sessions if s.is_answer_session})


def _encode(tokenizer, row):
    doc = tokenizer(
        format_history(row.input), add_special_tokens=False, return_offsets_mapping=True
    )
    ids, offsets = doc.input_ids, doc.offset_mapping
    digest = sha256(json.dumps([ids, offsets], separators=(",", ":")).encode()).hexdigest()
    return ids, offsets, digest


def _stratified(groups):
    rng = random.Random(42)
    for group in groups.values():
        rng.shuffle(group)
    used, selected = set(), []
    for kinds in (PREFERRED, ("multi-session",)):
        while any(groups[k] for k in kinds):
            for kind in kinds:
                while groups[kind]:
                    spec = groups[kind].pop()
                    if used.isdisjoint(spec["answer_session_ids"]):
                        used.update(spec["answer_session_ids"])
                        selected.append(spec)
                        break
    return selected


def _build_manifest(tokenizer, samples, n_questions):
    start = perf_counter()
    groups = {kind: [] for kind in (*PREFERRED, "multi-session")}
    for i, (row, evidence) in enumerate(samples.values(), 1):
        _, offsets, digest = _encode(tokenizer, row)
        spec = window_spec(offsets, evidence.answer_turn_spans, row.id)
        if spec is not None:
            groups[row.question_type].append(
                {
                    "id": row.id,
                    "category": row.question_type,
                    "answer_session_ids": _session_ids(evidence),
                    "history_sha256": digest,
                    **spec,
                }
            )
        if i % 50 == 0 or i == len(samples):
            print(f"Qwen3 selection {i}/{len(samples)} | {perf_counter() - start:.1f}s", flush=True)
    contained = sum(map(len, groups.values()))
    eligible = _stratified(groups)
    questions = eligible[:n_questions]
    # 在各题型内循环分配，余数顺延至下一题型，保证每层及总体任意两组相差至多 1。
    placement = cycle(("early", "middle", "late"))
    for spec in sorted(questions, key=itemgetter("category")):
        spec["placement"] = next(placement)
    return {"contained": contained, "eligible": len(eligible), "questions": questions}


def select_questions(tokenizer, n_questions=120, limit=None):
    """按 Qwen3 的共同清单选题，再用实际写端逐题核实 token、偏移、证据与背景。"""
    start = perf_counter()
    path = ROOT / "controlled_length/manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    pilot = _pilot_ids()
    pairs = load_longmemeval_with_evidence("longmemeval_s_cleaned", "data/benchmarks/longmemeval")
    samples = {r.id: (r, ev) for r, ev in pairs if not r.id.endswith("_abs") and r.id not in pilot}
    base = model_paths("sdcc", 8)[0]
    settings = {"tokenizer": base.name, "pilot_ids": pilot, "n_questions": n_questions}
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            manifest = json.loads(path.read_text())
            if any(manifest[k] != v for k, v in settings.items()):
                raise ValueError(f"selection settings differ from {path}")
        else:
            canonical = AutoTokenizer.from_pretrained(base, local_files_only=True)
            manifest = settings | _build_manifest(canonical, samples, n_questions)
            if manifest["eligible"] >= 30:
                write_json(path, manifest)
    eligible, questions = manifest["eligible"], manifest["questions"]
    print(
        f"{path} | contained={manifest['contained']} after_session_dedup={eligible} "
        f"selected={len(questions)} requested={n_questions}",
        flush=True,
    )
    if eligible < 30:
        raise ValueError(f"only {eligible} eligible questions after deduplication, need 30")
    if len(questions) != min(eligible, n_questions):
        raise ValueError("manifest count does not match eligible questions")
    result, used = [], set()
    for spec in questions[:limit]:
        row, evidence = samples[spec["id"]]
        sessions = _session_ids(evidence)
        if (
            not sessions
            or sessions != spec["answer_session_ids"]
            or not used.isdisjoint(sessions)
            or row.question_type != spec["category"]
        ):
            raise ValueError(f"{row.id}: invalid or repeated answer sessions in manifest")
        used.update(sessions)
        ids, offsets, digest = _encode(tokenizer, row)
        if digest != spec["history_sha256"]:
            raise ValueError(f"{row.id}: writer token IDs or offsets differ from Qwen3")
        verify_windows(offsets, evidence.answer_turn_spans, spec)
        question = Question(
            row.id,
            row.question_type,
            row.input.question,
            format_question(row.input),
            str(row.answer),
            evidence.answer_turn_spans,
        )
        result.append((question, ids, spec))
    print(f"verified {len(result)} histories | {perf_counter() - start:.1f}s", flush=True)
    return result
