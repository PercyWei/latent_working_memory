"""按任务、长度和文件内原始题序读取 BABILong。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from benchmarks.vendor.babilong import (
    DATASET_REVISION, DEFAULT_LENGTHS, DEFAULT_TASKS, SUPPORTED_LENGTHS, SUPPORTED_TASKS,
    TASK_INSTRUCTIONS, TASK_POST_PROMPTS,
)


SYSTEM_PROMPT = (
    "Answer the question using the facts in the provided context. "
    "Follow the response instructions given with the question."
)
DEFAULT_MAX_NEW_TOKENS = 20


@dataclass(frozen=True, slots=True)
class BabilongSample:
    id: str
    task: str
    length: str
    sample_index: int
    history: str
    question: str
    target: str


def normalize_tasks(tasks=None) -> tuple[str, ...]:
    selected = set(DEFAULT_TASKS if tasks is None else tasks)
    if not selected:
        raise ValueError("at least one BABILong task is required")
    unknown = selected.difference(SUPPORTED_TASKS)
    if unknown:
        raise ValueError(f"unknown BABILong tasks: {sorted(unknown)}")
    return tuple(task for task in SUPPORTED_TASKS if task in selected)


def normalize_lengths(lengths=None) -> tuple[str, ...]:
    selected = set(DEFAULT_LENGTHS if lengths is None else lengths)
    if not selected:
        raise ValueError("at least one BABILong length is required")
    unknown = selected.difference(SUPPORTED_LENGTHS)
    if unknown:
        raise ValueError(f"unknown BABILong lengths: {sorted(unknown)}")
    return tuple(length for length in SUPPORTED_LENGTHS if length in selected)


def question_suffix(task: str, question: str) -> str:
    return f"\n\n{TASK_INSTRUCTIONS[task]}\n\n{TASK_POST_PROMPTS[task]}\n\nQuestion: {question}"


def resolve_task_file(data_dir: Path, task: str, length: str) -> Path:
    for root in (data_dir, data_dir / "data"):
        path = root / task / f"{length}.json"
        if path.is_file():
            return path
    raise FileNotFoundError(f"{data_dir}: missing BABILong file {task}/{length}.json")


def load_babilong(data_dir, tasks=None, lengths=None) -> tuple[BabilongSample, ...]:
    data_dir = Path(data_dir).expanduser()
    tasks, lengths = normalize_tasks(tasks), normalize_lengths(lengths)
    samples = []
    for task in tasks:
        for length in lengths:
            path = resolve_task_file(data_dir, task, length)
            records = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(records, list) or not records:
                raise ValueError(f"{path}: expected a nonempty JSON array")
            for index, raw in enumerate(records):
                if not isinstance(raw, dict):
                    raise ValueError(f"{path}[{index}]: expected a JSON object")
                for field in ("input", "question", "target"):
                    if not isinstance(raw.get(field), str) or not raw[field].strip():
                        raise ValueError(f"{path}[{index}]: expected nonempty {field} string")
                samples.append(BabilongSample(
                    f"{task}:{length}:{index}", task, length, index,
                    raw["input"].strip(), raw["question"].strip(), raw["target"].strip(),
                ))
    return tuple(samples)


def babilong_data_identity(samples, data_dir, tasks, lengths) -> dict:
    fingerprint = hashlib.blake2b(digest_size=32)
    for sample in samples:
        line = json.dumps(asdict(sample), ensure_ascii=False, sort_keys=True)
        fingerprint.update(line.encode("utf-8"))
        fingerprint.update(b"\n")
    return {
        "directory": str(Path(data_dir).expanduser().resolve()),
        "tasks": list(tasks), "lengths": list(lengths),
        "filenames": [f"{task}/{length}.json" for task in tasks for length in lengths],
        "source_release": DATASET_REVISION, "samples": len(samples),
        "fingerprint": fingerprint.hexdigest(),
    }
