"""校验 LongBench Pro test 记录，按原始题序筛选并保留完整正文。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from benchmarks.vendor.longbench_pro import (
    CONTEXTUAL_REQUIREMENTS, DATASET_REVISION, DEFAULT_CONTEXTUAL_REQUIREMENTS,
    DEFAULT_LANGUAGES, DEFAULT_TOKEN_LENGTHS, DIFFICULTIES, LANGUAGES, PRIMARY_TASKS,
    TASK_METRIC_CONFIG, TOKEN_LENGTHS,
)


DATASET_FILE = "longbench_pro.json"
SYSTEM_PROMPT = None
QUESTION_SEPARATOR = "\n\n\n\n"
DEFAULT_MAX_NEW_TOKENS = 1024


@dataclass(frozen=True, slots=True)
class LongBenchProSample:
    id: str
    context: str
    language: str
    token_length: str
    primary_task: str
    secondary_task: str
    contextual_requirement: str
    difficulty: str
    question_nonthinking: str
    question_thinking: str
    answers: tuple[str, ...]


def _normalize(values, choices, default, label):
    if values is None:
        return default
    selected = set(values)
    if not selected:
        raise ValueError(f"at least one LongBench Pro {label} is required")
    unknown = selected.difference(choices)
    if unknown:
        raise ValueError(f"unknown LongBench Pro {label}: {sorted(unknown)}")
    return tuple(choice for choice in choices if choice in selected)


def normalize_languages(languages=None) -> tuple[str, ...]:
    return _normalize(languages, LANGUAGES, DEFAULT_LANGUAGES, "language")


def normalize_token_lengths(token_lengths=None) -> tuple[str, ...]:
    return _normalize(token_lengths, TOKEN_LENGTHS, DEFAULT_TOKEN_LENGTHS, "token length")


def normalize_contextual_requirements(contextual_requirements=None) -> tuple[str, ...]:
    return _normalize(
        contextual_requirements, CONTEXTUAL_REQUIREMENTS, DEFAULT_CONTEXTUAL_REQUIREMENTS,
        "contextual requirement",
    )


def normalize_primary_tasks(primary_tasks=None) -> tuple[str, ...]:
    return _normalize(primary_tasks, PRIMARY_TASKS, PRIMARY_TASKS, "primary task")


def format_question_suffix(sample, prompt_mode="nonthinking") -> str:
    if prompt_mode == "nonthinking":
        question = sample.question_nonthinking
    elif prompt_mode == "thinking":
        question = sample.question_thinking
    else:
        raise ValueError(f"unknown prompt mode: {prompt_mode}")
    return QUESTION_SEPARATOR + question


def subset_scope(languages, token_lengths, contextual_requirements, primary_tasks) -> str:
    selection = (
        normalize_languages(languages), normalize_token_lengths(token_lengths),
        normalize_contextual_requirements(contextual_requirements),
        normalize_primary_tasks(primary_tasks),
    )
    if selection == (LANGUAGES, TOKEN_LENGTHS, CONTEXTUAL_REQUIREMENTS, PRIMARY_TASKS):
        return "full"
    if selection == (
        DEFAULT_LANGUAGES, DEFAULT_TOKEN_LENGTHS, DEFAULT_CONTEXTUAL_REQUIREMENTS, PRIMARY_TASKS,
    ):
        return "project_subset"
    return "custom_subset"


def load_longbench_pro(
    data_dir, languages=DEFAULT_LANGUAGES, token_lengths=DEFAULT_TOKEN_LENGTHS,
    contextual_requirements=DEFAULT_CONTEXTUAL_REQUIREMENTS, primary_tasks=None,
) -> tuple[LongBenchProSample, ...]:
    filters = {
        "language": normalize_languages(languages),
        "token_length": normalize_token_lengths(token_lengths),
        "contextual_requirement": normalize_contextual_requirements(contextual_requirements),
        "primary_task": normalize_primary_tasks(primary_tasks),
    }
    enums = {
        "language": LANGUAGES, "token_length": TOKEN_LENGTHS, "primary_task": PRIMARY_TASKS,
        "secondary_task": TASK_METRIC_CONFIG, "contextual_requirement": CONTEXTUAL_REQUIREMENTS,
        "difficulty": DIFFICULTIES,
    }
    path = Path(data_dir).expanduser() / DATASET_FILE
    with path.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: expected a nonempty JSON array")

    samples, seen = [], set()
    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            raise ValueError(f"{path}[{index}]: expected a JSON object")
        for field in ("id", "context", "question_nonthinking", "question_thinking"):
            if not isinstance(raw.get(field), str) or not raw[field].strip():
                raise ValueError(f"{path}[{index}]: expected nonempty {field} string")
        qid = raw["id"]
        if qid in seen:
            raise ValueError(f"{path}: duplicate question ID {qid!r}")
        seen.add(qid)
        for field, choices in enums.items():
            if not isinstance(raw.get(field), str) or raw[field] not in choices:
                raise ValueError(f"{qid}: invalid {field}: {raw.get(field)!r}")
        answers = raw.get("answer")
        if not isinstance(answers, list) or not answers or any(
            not isinstance(answer, str) or not answer.strip() for answer in answers
        ):
            raise ValueError(f"{qid}: answer must be a nonempty list of nonempty strings")
        if all(raw[field] in values for field, values in filters.items()):
            samples.append(LongBenchProSample(
                qid, raw["context"], raw["language"], raw["token_length"], raw["primary_task"],
                raw["secondary_task"], raw["contextual_requirement"], raw["difficulty"],
                raw["question_nonthinking"], raw["question_thinking"], tuple(answers),
            ))
    if not samples:
        raise ValueError("no LongBench Pro samples match the selected filters")
    return tuple(samples)


def longbench_pro_data_identity(
    samples, data_dir, languages, token_lengths, contextual_requirements, primary_tasks,
) -> dict:
    scope = subset_scope(languages, token_lengths, contextual_requirements, primary_tasks)
    fingerprint = hashlib.blake2b(digest_size=32)
    for sample in samples:
        line = json.dumps(asdict(sample), ensure_ascii=False, sort_keys=True)
        fingerprint.update(line.encode("utf-8"))
        fingerprint.update(b"\n")
    return {
        "directory": str(Path(data_dir).expanduser().resolve()),
        "filename": DATASET_FILE, "split": "test", "subset_scope": scope,
        "languages": list(languages), "token_lengths": list(token_lengths),
        "contextual_requirements": list(contextual_requirements),
        "primary_tasks": list(primary_tasks), "source_release": DATASET_REVISION,
        "samples": len(samples), "fingerprint": fingerprint.hexdigest(),
    }


def load_planned_samples(data, data_dir=None) -> tuple[LongBenchProSample, ...]:
    """生成与独立评分共用数据契约，跨机器评分允许目录不同。"""
    directory = data_dir or data["directory"]
    selection = (
        data["languages"], data["token_lengths"], data["contextual_requirements"],
        data["primary_tasks"],
    )
    samples = load_longbench_pro(directory, *selection)
    actual = longbench_pro_data_identity(samples, directory, *selection)
    if data_dir is not None:
        data = {**data, "directory": actual["directory"]}
    if actual != data:
        raise ValueError("LongBench Pro data differ from the saved generation run")
    return samples


def validate_prediction(row, question_id, location):
    if (not isinstance(row, dict) or set(row) != {"question_id", "prediction"}
            or row["question_id"] != question_id or not isinstance(row["prediction"], str)):
        raise ValueError(f"{location}: invalid prediction or order, expected {question_id}")
