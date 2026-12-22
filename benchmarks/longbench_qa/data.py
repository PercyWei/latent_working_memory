"""按子集和原始题序读取 LongBench 英文问答，保留完整上下文。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from benchmarks.documents import document_id
from benchmarks.vendor.longbench import DATASET_REVISION, QA_SUBSETS, SUBSET_TASK_TYPES


SUBSET_FILES = {subset: f"{subset}.jsonl" for subset in QA_SUBSETS}
SUBSET_LABELS = {
    "narrativeqa": "NarrativeQA",
    "qasper": "QASPER",
    "multifieldqa_en": "MultiFieldQA-en",
    "hotpotqa": "HotpotQA",
    "2wikimqa": "2WikiMQA",
    "musique": "MuSiQue",
}
SYSTEM_PROMPT = (
    "Answer the question using the provided context. "
    "Follow the concise response instructions given with the question."
)
_MULTI_DOC_QUESTION = (
    "\n\nAnswer the question based on the given passages. Only give me the answer and do not "
    "output any other words.\n\nQuestion: {question}"
)
SUBSET_QUESTION_FORMATS = {
    "narrativeqa": (
        "\n\nNow, answer the question based on the story as concisely as you can, using a single "
        "phrase if possible. Do not provide any explanation.\n\nQuestion: {question}"
    ),
    "qasper": (
        "\n\nAnswer the question based on the above article as concisely as you can, using a "
        "single phrase or sentence if possible. If the question cannot be answered based on the "
        'information in the article, write "unanswerable". If the question is a yes/no question, '
        'answer "yes", "no", or "unanswerable". Do not provide any explanation.'
        "\n\nQuestion: {question}"
    ),
    "multifieldqa_en": (
        "\n\nNow, answer the following question based on the above text, only give me the "
        "answer and do not output any other words.\n\nQuestion: {question}"
    ),
    "hotpotqa": _MULTI_DOC_QUESTION,
    "2wikimqa": _MULTI_DOC_QUESTION,
    "musique": _MULTI_DOC_QUESTION,
}


@dataclass(frozen=True, slots=True)
class LongBenchQASample:
    id: str
    source_id: str
    dataset: str
    task_type: str
    history: str
    question: str
    references: tuple[str, ...]
    length: int

    @property
    def document_id(self):
        return f"{self.dataset}:{document_id(self.history)}"

    @property
    def context_chars(self):
        return len(self.history)


def normalize_subsets(subsets=None) -> tuple[str, ...]:
    if subsets is None:
        return QA_SUBSETS
    selected = set(subsets)
    if not selected:
        raise ValueError("at least one LongBench-QA subset is required")
    unknown = selected.difference(QA_SUBSETS)
    if unknown:
        raise ValueError(f"unknown LongBench-QA subsets: {sorted(unknown)}")
    return tuple(subset for subset in QA_SUBSETS if subset in selected)


def load_longbench_qa(data_dir, subsets=None) -> tuple[LongBenchQASample, ...]:
    samples, seen = [], set()
    for subset in normalize_subsets(subsets):
        path = Path(data_dir).expanduser() / SUBSET_FILES[subset]
        start = len(samples)
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                for field in ("_id", "context", "input"):
                    if not isinstance(raw.get(field), str) or not raw[field].strip():
                        raise ValueError(f"{path}:{number}: expected nonempty {field} string")
                qid = f"{subset}:{raw['_id']}"
                if qid in seen:
                    raise ValueError(f"{path}: duplicate question ID {qid!r}")
                if raw.get("dataset", subset) != subset:
                    raise ValueError(f"{qid}: expected dataset {subset}")
                answers = raw.get("answers")
                if not isinstance(answers, list) or not answers or any(
                    not isinstance(answer, str) or not answer.strip() for answer in answers
                ):
                    raise ValueError(f"{qid}: answers must be a nonempty list of nonempty strings")
                length = raw.get("length")
                if type(length) is not int or length < 0:
                    raise ValueError(f"{qid}: length must be a nonnegative integer")
                seen.add(qid)
                samples.append(LongBenchQASample(
                    qid, raw["_id"], subset, SUBSET_TASK_TYPES[subset],
                    raw["context"], raw["input"], tuple(answers), length,
                ))
        if len(samples) == start:
            raise ValueError(f"{path}: empty dataset")
    return tuple(samples)


def longbench_qa_data_identity(samples, data_dir, subsets):
    fingerprint = hashlib.blake2b(digest_size=32)
    for sample in samples:
        line = json.dumps(asdict(sample), ensure_ascii=False, sort_keys=True)
        fingerprint.update(line.encode("utf-8"))
        fingerprint.update(b"\n")
    return {
        "directory": str(Path(data_dir).expanduser().resolve()),
        "split": "test", "subsets": list(subsets),
        "filenames": [SUBSET_FILES[s] for s in subsets], "source_release": DATASET_REVISION,
        "samples": len(samples), "fingerprint": fingerprint.hexdigest(),
    }
