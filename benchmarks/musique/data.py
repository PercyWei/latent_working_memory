"""读取 MuSiQue-Ans v1.0 dev，保留所选输入协议需要的段落信息。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re


SPLIT_FILES = {"dev": "musique_ans_v1.0_dev.jsonl"}
INPUT_VARIANTS = ("official", "v331-ext")
EXTENDED_FILE = "dev.jsonl"
QUESTION_FORMAT = "\n\nQuestion: {question}"
SYSTEM_PROMPT = (
    "Answer the question using the provided paragraphs. Give only a short answer."
)


@dataclass(frozen=True, slots=True)
class ExtendedContext:
    # 选段依赖原始题序；在分卡和续评筛选之前记录。
    index: int
    row: dict


@dataclass(frozen=True, slots=True)
class MusiqueSample:
    id: str
    history: str | ExtendedContext
    question: str
    references: tuple[str, ...]
    hops: int


def official_context(paragraphs):
    """按原始顺序拼接全部候选，记录不含段间空行的字符区间。"""
    blocks, spans = [], {}
    start = 0
    for index, paragraph in enumerate(paragraphs):
        block = f"Title: {paragraph['title']}\n{paragraph['paragraph_text']}"
        blocks.append(block)
        end = start + len(block)
        spans[index] = (start, end)
        start = end + 2
    return "\n\n".join(blocks), spans


def load_musique(split, data_dir, input_variant="official"):
    """官方协议直接拼正文；匹配评估保留原始行，由各卡仅对待评题目分词排段。"""
    if input_variant not in INPUT_VARIANTS or split not in SPLIT_FILES:
        raise ValueError(f"unsupported MuSiQue input: {input_variant}/{split}")
    extended = input_variant == "v331-ext"
    path = Path(data_dir).expanduser() / (EXTENDED_FILE if extended else SPLIT_FILES[split])
    samples, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            raw = json.loads(line)
            qid, question = raw["id"], raw["question"]
            if not isinstance(qid, str) or not qid or qid in seen:
                raise ValueError(f"{path}: empty or duplicate question ID {qid!r}")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{qid}: missing question")
            if not extended and raw["answerable"] is not True:
                raise ValueError(f"{qid}: MuSiQue-Ans requires an answerable question")
            answer, aliases = raw["answer"], raw["answer_aliases"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{qid}: missing answer")
            if not isinstance(aliases, list) or any(not isinstance(a, str) for a in aliases):
                raise ValueError(f"{qid}: answer_aliases must be a list of strings")
            if extended:
                match = re.match(r"^([234])hop", qid)
                if not match or raw["source"] != "musique-dev-ext" or raw["split"] != split:
                    raise ValueError(f"{qid}: expected a MuSiQue-dev-ext question")
                hops = int(match[1])
            else:
                decomposition = raw["question_decomposition"]
                if not isinstance(decomposition, list) or len(decomposition) not in (2, 3, 4):
                    raise ValueError(f"{qid}: expected a 2-, 3-, or 4-hop question")
                hops = len(decomposition)
            paragraphs = raw["paragraphs"]
            if not isinstance(paragraphs, list) or not paragraphs:
                raise ValueError(f"{qid}: expected candidate paragraphs")
            for paragraph in paragraphs:
                title, text = paragraph["title"], paragraph["text" if extended else "paragraph_text"]
                if not isinstance(title, str) or not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{qid}: invalid paragraph title or text")
            history = ExtendedContext(len(samples), raw) if extended else official_context(paragraphs)[0]
            samples.append(MusiqueSample(qid, history, question, (answer, *aliases), hops))
            seen.add(qid)
    if not samples:
        raise ValueError(f"{path}: empty dataset")
    return tuple(samples)


def musique_data_identity(samples, data_dir, split, settings=None):
    fingerprint = hashlib.blake2b(digest_size=32)
    filename = SPLIT_FILES[split]
    if settings and settings.get("input_variant") == "v331-ext":
        filename = EXTENDED_FILE
        # 同一个源文件使用不同排段种子或预算时，实际题面并不相同。
        keys = ("input_variant", "seed", "max_tokens", "max_chunk_tokens", "dispersion_ratio")
        protocol = {k: settings[k] for k in keys}
        fingerprint.update(json.dumps(protocol, sort_keys=True).encode("utf-8"))
    for sample in samples:
        record = sample.history.row if isinstance(sample.history, ExtendedContext) else asdict(sample)
        fingerprint.update(json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        fingerprint.update(b"\n")
    return {
        "directory": str(Path(data_dir).expanduser().resolve()),
        "filename": filename, "split": split, "source_release": "v1.0",
        "samples": len(samples), "fingerprint": fingerprint.hexdigest(),
    }
