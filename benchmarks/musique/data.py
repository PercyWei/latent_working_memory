"""读取 MuSiQue-Ans v1.0 dev 的官方候选段落或已固定的扩长正文。"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re


SPLIT_FILES = {"dev": "musique_ans_v1.0_dev.jsonl"}
INPUT_VARIANTS = ("official", "ext")
EXTENDED_FILE = "musique_dev_ext.jsonl"
QUESTION_FORMAT = "\n\nQuestion: {question}"
SYSTEM_PROMPT = "Answer the question using the provided context. Give only a short answer."


@dataclass(frozen=True, slots=True)
class MusiqueSample:
    id: str
    history: str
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


def _iter_samples(split, data_dir, input_variant):
    if input_variant not in INPUT_VARIANTS or split not in SPLIT_FILES:
        raise ValueError(f"unsupported MuSiQue input: {input_variant}/{split}")
    extended = input_variant == "ext"
    path = Path(data_dir).expanduser() / (EXTENDED_FILE if extended else SPLIT_FILES[split])
    seen = set()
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
                paragraph_spans = None
                match = re.match(r"^([234])hop", qid)
                if not match or raw["source"] != "musique-dev-ext" or raw["split"] != split:
                    raise ValueError(f"{qid}: expected a MuSiQue-dev-ext question")
                hops = int(match[1])
                history = raw["context"]
                if not isinstance(history, str) or not history.strip():
                    raise ValueError(f"{qid}: expected nonempty context text")
            else:
                decomposition = raw["question_decomposition"]
                if not isinstance(decomposition, list) or len(decomposition) not in (2, 3, 4):
                    raise ValueError(f"{qid}: expected a 2-, 3-, or 4-hop question")
                hops = len(decomposition)
                paragraphs = raw["paragraphs"]
                if not isinstance(paragraphs, list) or not paragraphs:
                    raise ValueError(f"{qid}: expected candidate paragraphs")
                for paragraph in paragraphs:
                    title, text = paragraph["title"], paragraph["paragraph_text"]
                    if not isinstance(title, str) or not isinstance(text, str) or not text.strip():
                        raise ValueError(f"{qid}: invalid paragraph title or text")
                history, paragraph_spans = official_context(paragraphs)
            seen.add(qid)
            sample = MusiqueSample(qid, history, question, (answer, *aliases), hops)
            yield sample, raw, paragraph_spans
    if not seen:
        raise ValueError(f"{path}: empty dataset")


def load_musique(split, data_dir, input_variant="official"):
    """按文件顺序读取推理样本，保留正文换行，不读取证据标注。"""
    return tuple(sample for sample, _, _ in _iter_samples(split, data_dir, input_variant))


def load_musique_with_evidence(
    split, data_dir, input_variant="official",
) -> tuple[tuple[MusiqueSample, tuple[tuple[int, int], ...]], ...]:
    """按正文顺序返回样本和支撑段在 history 中的左闭右开字符区间。"""
    pairs = []
    for sample, raw, paragraph_spans in _iter_samples(split, data_dir, input_variant):
        if input_variant == "ext":
            spans = raw.get("supporting_spans")
            if not isinstance(spans, list) or any(
                not isinstance(span, list) or len(span) != 2
                or any(type(i) is not int for i in span)
                or not 0 <= span[0] < span[1] <= len(sample.history)
                for span in spans
            ):
                raise ValueError(f"{sample.id}: invalid supporting_spans")
            evidence = tuple((start, end) for start, end in spans)
        else:
            evidence = tuple(
                paragraph_spans[i] for i, p in enumerate(raw["paragraphs"]) if p["is_supporting"]
            )
        pairs.append((sample, evidence))
    return tuple(pairs)


def musique_data_identity(samples, data_dir, split, settings=None):
    fingerprint = hashlib.blake2b(digest_size=32)
    extended = settings and settings.get("input_variant") == "ext"
    filename = EXTENDED_FILE if extended else SPLIT_FILES[split]
    for sample in samples:
        fingerprint.update(json.dumps(asdict(sample), ensure_ascii=False, sort_keys=True).encode())
        fingerprint.update(b"\n")
    return {
        "directory": str(Path(data_dir).expanduser().resolve()),
        "filename": filename, "split": split, "source_release": "v1.0",
        "samples": len(samples), "fingerprint": fingerprint.hexdigest(),
    }
