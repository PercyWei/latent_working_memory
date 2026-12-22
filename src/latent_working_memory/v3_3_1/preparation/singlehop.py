"""从 SQuAD v1.1 和 Natural Questions 训练集构造带单段证据的 QA 池。"""

import argparse
from collections import Counter
import gzip
from hashlib import blake2b
import json
from pathlib import Path
import random
import re
import time
from urllib.parse import parse_qs, unquote, urlsplit

from transformers import AutoTokenizer

from benchmarks.qa_extension import (
    BM25, atomic_output, expand_qa_sample, load_wiki_distractors, normalized,
    paragraph_token_lengths, read_qa_rows, reserved_wiki_title, separate_output, write_row,
)
from latent_working_memory.v3_1_1.io import write_json

from ..config import DEFAULT_MODEL_PATH, SINGLEHOP_SOURCES
from .qa_pool import _filter_source
from .records import batches


def _squad(path):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if data["version"] != "1.1":
        raise ValueError("expected SQuAD v1.1 train")
    for article in data["data"]:
        title = article["title"].replace("_", " ")
        for paragraph in article["paragraphs"]:
            text = paragraph["context"]
            for qa in paragraph["qas"]:
                span = qa["answers"][0]
                answer, start = span["text"], span["answer_start"]
                if start >= 0 and text[start:start + len(answer)] == answer:
                    yield qa["id"], title, text, qa["question"], answer


def _nq_text(tokens):
    # 先按原始 token 下标切出证据和短答案，再统一处理标点空格。
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    return re.sub(r"([(\[])\s+", r"\1", text).strip()


def _nq(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            annotation, = raw["annotations"]
            shorts = annotation["short_answers"]
            if annotation["yes_no_answer"] != "NONE" or len(shorts) != 1:
                continue
            long = annotation["long_answer"]
            i, j = long["start_token"], long["end_token"]
            a, b = shorts[0]["start_token"], shorts[0]["end_token"]
            if not 0 <= i < a < b < j:
                continue
            # 官方 simplified 格式以单个 ASCII 空格分隔，end_token 是开区间端点。
            tokens = raw["document_text"].split(" ")
            if j > len(tokens) or tokens[i].lower() != "<p>" or tokens[j - 1].lower() != "</p>":
                continue
            body = tokens[i + 1:j - 1]
            if any(t.startswith("<") and t.endswith(">") for t in body):
                continue
            url = urlsplit(raw["document_url"])
            query = parse_qs(url.query)
            title = query["title"][0] if "title" in query else unquote(url.path.removeprefix("/wiki/"))
            text, answer = _nq_text(body), _nq_text(tokens[a:b])
            if answer in text:
                yield str(raw["example_id"]), title.lstrip("/").replace("_", " "), text, raw["question_text"], answer


def _evidence_key(text):
    return blake2b(normalized(text).encode(), digest_size=16).digest()


def _exclusions(musique_dev, multihop_dir):
    questions, titles, held_out, train = set(), set(), set(), set()
    for row in read_qa_rows(musique_dev, split="dev"):
        questions.add(normalized(row["question"]))
        answers = {}
        for index, step in enumerate(row["question_decomposition"], 1):
            question = step["question"]
            questions.add(normalized(question))
            resolved = re.sub(r"#\d+", lambda m: answers.get(m[0], m[0]), question)
            questions.add(normalized(resolved))
            answers[f"#{index}"] = step["answer"]
        for p in row["paragraphs"]:
            if p["is_supporting"]:
                titles.add(normalized(p["title"]))
                held_out.add(_evidence_key(p["paragraph_text"]))
    for split in ("dev", "train"):
        for row in read_qa_rows(multihop_dir / f"{split}.jsonl", split=split):
            questions.add(normalized(row["question"]))
            for i in row["supporting_indices"]:
                p = row["paragraphs"][i]
                if split == "dev":
                    titles.add(normalized(p["title"]))
                    held_out.add(_evidence_key(p["text"]))
                else:
                    train.add(_evidence_key(p["text"]))
    return questions, titles, held_out, train


def _candidates(source, records, tokenizer, questions, titles, held_out):
    for batch in batches(records, 256):
        lengths = paragraph_token_lengths(({"title": r[1], "text": r[2]} for r in batch), tokenizer)
        for (identifier, title, text, question, answer), length in zip(batch, lengths, strict=True):
            key = normalized(question)
            if (
                not key or key in questions or not normalized(answer) or not normalized(title)
                or length >= 2048 or reserved_wiki_title(title) or normalized(title) in titles
                or _evidence_key(text) in held_out
            ):
                continue
            questions.add(key)
            yield {
                "id": identifier, "source": source, "question": question.strip(),
                "answer": answer.strip(), "answer_aliases": [],
                "paragraphs": [{"title": title, "text": text}], "token_count": length,
            }


def _split(rows, train_evidence, dev_per_source, rng):
    # 跨两个单跳来源按证据段整体划分，同段多问不会分别进入训练和验证。
    groups = {}
    for row in rows:
        key = _evidence_key(row["paragraphs"][0]["text"])
        groups.setdefault(key, []).append(row)
    keys = list(groups)
    rng.shuffle(keys)
    dev_counts = Counter()
    for key in keys:
        group = groups[key]
        dev = key not in train_evidence and any(dev_counts[r["source"]] < dev_per_source for r in group)
        for row in group:
            row["split"] = "dev" if dev else "train"
            if dev:
                dev_counts[row["source"]] += 1
    for source in SINGLEHOP_SOURCES:
        if dev_counts[source] < dev_per_source or not any(
            row["source"] == source and row["split"] == "train" for row in rows
        ):
            raise ValueError(f"not enough distinct {source} evidence for train and dev")


def _pack(row, pool, lengths, rng):
    support = row["paragraphs"][0]
    entities = [support["title"]]
    total, short = expand_qa_sample(
        row, pool, lengths, entities, row["token_count"], 2048, 3072, rng,
    )
    rng.shuffle(row["paragraphs"])
    index = row["paragraphs"].index(support)
    row.update(native_paragraph_count=len(row["paragraphs"]), supporting_indices=[index], hop_order=[index])
    row["token_count"], extra = expand_qa_sample(
        row, pool, lengths, entities, total, 16384, 32768, rng,
    )
    return Counter(short) + Counter(extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squad", type=Path, default=Path("data/raw/squad/train-v1.1.json"))
    parser.add_argument("--nq", type=Path, default=Path("data/raw/natural-questions/simplified-nq-train.jsonl.gz"))
    parser.add_argument("--musique-dev", type=Path, default=Path("data/benchmarks/musique/musique_ans_v1.0_dev.jsonl"))
    parser.add_argument("--multihop-dir", type=Path, default=Path("data/v3-3-1/multihop-gold-qa"))
    parser.add_argument("--wikipedia", type=Path, default=Path("data/v3-3-1/sources/wikipedia.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/v3-3-1/singlehop-gold-qa"))
    parser.add_argument("--model-path", type=Path, default=Path(DEFAULT_MODEL_PATH))
    parser.add_argument("--filter-batch-size", type=int, default=64)
    parser.add_argument("--max-per-source", type=int, default=20000)
    parser.add_argument("--dev-per-source", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.squad.name != "train-v1.1.json" or args.nq.name != "simplified-nq-train.jsonl.gz":
        parser.error("use the official SQuAD v1.1 and simplified NQ train files")
    if not 0 < args.dev_per_source < args.max_per_source or args.filter_batch_size < 1:
        parser.error("expected 0 < dev_per_source < max_per_source and positive filter_batch_size")
    inputs = [
        args.squad, args.nq, args.musique_dev, args.wikipedia,
        args.multihop_dir / "train.jsonl", args.multihop_dir / "dev.jsonl",
    ]
    for filename in ("train.jsonl", "dev.jsonl", "preparation.json"):
        separate_output(args.output_dir / filename, inputs)
    start = time.perf_counter()
    print(f"[singlehop] loading exclusions and tokenizer -> {args.output_dir}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path.expanduser(), local_files_only=True)
    questions, titles, held_out, train = _exclusions(args.musique_dev, args.multihop_dir)
    rows, filters = [], {}
    for source, records in (("squad", _squad(args.squad)), ("nq", _nq(args.nq))):
        print(f"[singlehop] reading {source}", flush=True)
        candidates = list(_candidates(source, records, tokenizer, questions, titles, held_out))
        print(f"[singlehop] {source} candidates={len(candidates):,}", flush=True)
        kept, stats = _filter_source(
            candidates, f"{args.seed}:{source}", args.max_per_source, None, tokenizer,
            args.model_path, "cuda", args.filter_batch_size, 32,
        )
        filters[source] = {"candidates": len(candidates), **stats}
        rows.extend(kept)
        del candidates
    rng = random.Random(args.seed)
    _split(rows, train, args.dev_per_source, rng)
    titles.update(normalized(r["paragraphs"][0]["title"]) for r in rows)
    print(f"[singlehop] indexing Wikipedia for {len(rows):,} questions", flush=True)
    wiki = {}
    for p, length in load_wiki_distractors(args.wikipedia, tokenizer, 2048, excluded_titles=titles):
        if _evidence_key(p["text"]) not in held_out:
            wiki.setdefault(normalized(p["title"]), (p, length))
    pool = BM25((p for p, _ in wiki.values()), filter_title_answers=True)
    lengths = [n for _, n in wiki.values()]
    counts, added = Counter(), Counter()
    with (
        atomic_output(args.output_dir / "train.jsonl") as training,
        atomic_output(args.output_dir / "dev.jsonl") as dev,
    ):
        for i, row in enumerate(rows, 1):
            added.update(_pack(row, pool, lengths, rng))
            write_row(training if row["split"] == "train" else dev, row)
            counts[f"{row['split']}/{row['source']}"] += 1
            if i % 2000 == 0:
                print(f"[singlehop] packed {i:,}/{len(rows):,}", flush=True)
    write_json(args.output_dir / "preparation.json", {
        "inputs": [str(p) for p in inputs], "model_path": str(args.model_path), "seed": args.seed,
        "max_per_source": args.max_per_source, "dev_per_source": args.dev_per_source,
        "parametric_filter": filters, "filter_max_new_tokens": 32, "filter_batch_size": args.filter_batch_size,
        "samples": dict(counts), "wikipedia_passages": len(wiki), "added_distractors": dict(added),
        "original_tokens": [2048, 3072], "expanded_tokens": [16384, 32768],
    })
    print(f"[singlehop] done {dict(counts)} -> {args.output_dir} ({time.perf_counter() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
