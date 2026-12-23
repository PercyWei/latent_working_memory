"""从 Hugging Face 或本地训练集准备 SeDeM Protocol A 的三个阶段。"""

import argparse
from itertools import islice
import json
from pathlib import Path
import random
import re
from time import perf_counter

from datasets import load_dataset
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from benchmarks.io import write_json, write_jsonl


RAW_DIR = Path("data/raw")
DATA_DIR = Path("data/reproductions/sedem")
LOCAL_SOURCES = {
    "squad": RAW_DIR / "squad/train-v1.1.json",
    "hotpotqa": RAW_DIR / "hotpotqa/hotpot_train_v1.json",
    "musique": RAW_DIR / "musique/musique_ans_v1.0_train.jsonl",
    "longalpaca": RAW_DIR / "long-llm/longalpaca/train.json",
    "twowiki": RAW_DIR / "2wikimultihopqa/train.parquet",
}
SLIMPAJAMA = "DKYoon/SlimPajama-6B"
SOURCES = {
    "squad": ("rajpurkar/squad", {}),
    "hotpotqa": ("hotpotqa/hotpot_qa", {"name": "distractor"}),
    "musique": ("dgslibisey/MuSiQue", {}),
    "longalpaca": ("Yukang/LongAlpaca-12k", {}),
    "twowiki": ("xanhho/2WikiMultihopQA", {"revision": "refs/convert/parquet"}),
}
MIXES = {
    "stage2": ("squad", "hotpotqa", "musique", "longalpaca"),
    "selector": ("hotpotqa", "twowiki", "musique"),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stage1 = stages.add_parser("stage1", help="SlimPajama 重构预训练")
    stage1.add_argument("--model-path", type=Path, required=True, help="本地 tokenizer 目录")
    local = stage1.add_mutually_exclusive_group()
    local.add_argument("--input-files", type=Path, nargs="+")
    local.add_argument("--input-dir", type=Path)
    stage1.add_argument("--target-tokens", type=int, default=300_000_000)
    stage1.add_argument("--min-tokens", type=int, default=128)
    stage1.add_argument("--max-doc-tokens", type=int, default=4096)
    for name, sources in MIXES.items():
        stage = stages.add_parser(name, help=" + ".join(sources))
        stage.add_argument("--max-per-source", type=int, help="各来源最多保留的有效样本数")
        for source in sources:
            stage.add_argument(f"--{source}-file", type=Path, help="本地 train 文件")
    for name, stage in stages.choices.items():
        stage.add_argument("--output", type=Path, default=DATA_DIR / name / "train.jsonl")
        stage.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.name == "preparation.json":
        parser.error("--output must differ from preparation.json")
    if args.stage == "stage1":
        if args.target_tokens < 1 or not 1 <= args.min_tokens <= args.max_doc_tokens:
            parser.error("expected target-tokens > 0 and 1 <= min-tokens <= max-doc-tokens")
    elif args.max_per_source is not None and args.max_per_source < 1:
        parser.error("--max-per-source must be positive")
    return args


def _local_rows(path):
    if _excluded_file(path):
        raise ValueError(f"expected a train file: {path}")
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=512):
                yield from batch.to_pylist()
        return
    if path.suffix not in (".json", ".jsonl"):
        raise ValueError(f"expected JSON, JSONL or Parquet: {path}")
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".json":
            # long-llm 的 train.json 实际是 JSONL。普通 JSON 还可能是数组或嵌套对象。
            try:
                data = json.loads(next((line for line in stream if line.strip()), "[]"))
            except json.JSONDecodeError:
                stream.seek(0)
                data = json.load(stream)
            if isinstance(data, list):
                yield from data
                return
            yield data
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _excluded_file(path):
    markers = set(re.split(r"[^a-z0-9]+", path.stem.casefold()))
    markers.add(path.parent.name.casefold())
    return bool(markers & {"dev", "validation", "valid", "val", "test", "qasper"})


def _local_train_rows(path):
    for item in _local_rows(path):
        for row in item.get("train", [item]):
            if row.get("split", "train") != "train":
                continue
            if "qasper" in str(row.get("source", "")).casefold():
                continue
            yield row


def _stage1_rows(args):
    if not args.input_files and not args.input_dir:
        data = load_dataset(SLIMPAJAMA, split="train", streaming=True)
        yield from data.shuffle(seed=args.seed, buffer_size=1000)
        return
    if args.input_dir:
        paths = sorted(
            p for p in args.input_dir.rglob("*")
            if p.suffix in (".jsonl", ".json", ".parquet") and p.name != "preparation.json"
            and not _excluded_file(p)
        )
        if not paths:
            raise FileNotFoundError(f"no input files in {args.input_dir}")
    else:
        paths = list(args.input_files)
    if args.output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("--output must differ from the input files")
    random.Random(args.seed).shuffle(paths)
    for path in paths:
        yield from _local_train_rows(path)


def _documents(args, stats):
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    for row in _stage1_rows(args):
        text = (row.get("text") or "").strip()
        if not text:
            continue
        encoded = tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=args.max_doc_tokens + 1,
        )
        count = len(encoded["input_ids"])
        if count > args.max_doc_tokens:
            # 按原文字符边界截断，避免在多字节字符中间 decode。
            text = text[:encoded.token_to_chars(args.max_doc_tokens).start]
            count = len(tokenizer.encode(text, add_special_tokens=False))
        if not args.min_tokens <= count <= args.max_doc_tokens:
            continue
        stats["num_tokens"] += count
        stats["num_samples"] += 1
        yield {"text": text}
        if stats["num_tokens"] >= args.target_tokens:
            break


def _squad_rows(rows):
    for row in rows:
        if "data" not in row:
            yield row
            continue
        # SQuAD 官方 train-v1.1.json 按文章和段落组织。
        for article in row["data"]:
            for paragraph in article["paragraphs"]:
                for qa in paragraph["qas"]:
                    yield {**qa, "context": paragraph["context"]}


def _paragraphs(source, row):
    if source == "musique":
        for p in row.get("paragraphs") or []:
            yield p.get("title"), p.get("paragraph_text"), p.get("is_supporting")
        return

    context = row.get("context") or []
    facts = row.get("supporting_facts") or []
    # 2Wiki 的转换版 Parquet 将两列分别保存为 JSON 字符串。
    if isinstance(context, str):
        context = json.loads(context)
    if isinstance(facts, str):
        facts = json.loads(facts)
    if isinstance(context, dict):
        sentences = context["sentences"] if "sentences" in context else context["content"]
        context = zip(context["title"], sentences, strict=True)
    titles = set(facts["title"]) if isinstance(facts, dict) else {t for t, _ in facts}
    for title, sentences in context:
        text = " ".join(s.strip() for s in sentences if s)
        yield title, text, title in titles


def _longalpaca(row):
    turns = row.get("conversations")
    if turns:
        if turns[0]["role"] == "system":
            turns = turns[1:]
        if len(turns) < 2 or turns[0]["role"] != "user" or turns[1]["role"] != "assistant":
            return None
        instruction, answer = turns[0]["content"], turns[1]["content"]
    else:
        instruction, answer = row.get("instruction"), row.get("output")
    context = (row.get("input") or "").strip()
    if context:
        return context, instruction, answer
    parts = re.split(r"Now the (?:paper|review guideline) ends\.", instruction or "", maxsplit=1)
    if len(parts) != 2:
        parts = re.split(r"\n\s*Question:", instruction or "", maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            return None
    question = re.sub(r"^\s*Question:", "", parts[1], flags=re.IGNORECASE)
    return parts[0], question, answer


def _examples(stage, source, rows):
    if source == "squad":
        rows = _squad_rows(rows)
    for row in rows:
        question, answer = row.get("question"), row.get("answer")
        if source == "squad":
            context = row.get("context")
            answers = row.get("answers") or []
            if isinstance(answers, dict):
                answers = answers["text"]
            if not answers:
                continue
            answer = answers[0]["text"] if isinstance(answers[0], dict) else answers[0]
        elif source == "longalpaca":
            fields = _longalpaca(row)
            if fields is None:
                continue
            context, question, answer = fields
        question = (question or "").strip()
        answer = (answer or "").strip()
        if not question or not answer or not row.get("answerable", True):
            continue
        qa = {"question": question, "answer": answer, "source": source}
        if source in ("hotpotqa", "twowiki", "musique"):
            paragraphs, supporting = [], []
            for title, text, positive in _paragraphs(source, row):
                text = (text or "").strip()
                if not text:
                    continue
                if stage == "stage2" and source == "musique" and not positive:
                    continue
                if positive:
                    supporting.append(len(paragraphs))
                title = (title or "").strip()
                paragraphs.append(f"{title}: {text}" if title else text)
            if stage == "selector":
                if 0 < len(supporting) < len(paragraphs):
                    yield {"paragraphs": paragraphs, **qa, "supporting_indices": supporting}
                continue
            context = "\n\n".join(paragraphs)
        if context and context.strip():
            yield {"context": context.strip(), **qa}


def _local_source(source):
    path = LOCAL_SOURCES[source]
    return path if path.is_file() else None


def _mix(args, stats):
    records = []
    for source in MIXES[args.stage]:
        path = getattr(args, f"{source}_file") or _local_source(source)
        if path and path.resolve() == args.output.resolve():
            raise ValueError("--output must differ from the input files")
        repo, options = SOURCES[source]
        stats["sources"][source] = str(path) if path else {"repo": repo, **options}
        print(f"{source} | train={path or repo}", flush=True)
        start = len(records)
        if path:
            rows = _local_train_rows(path)
        else:
            rows = load_dataset(repo, split="train", streaming=True, **options)
        records.extend(islice(_examples(args.stage, source, rows), args.max_per_source))
        stats["per_source"][source] = len(records) - start
    random.Random(args.seed).shuffle(records)
    stats["num_samples"] = len(records)
    return records


def main(argv=None):
    args = parse_args(argv)
    started = perf_counter()
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"SeDeM {args.stage} | output={output} | seed={args.seed}", flush=True)
    stats = {"output": str(output), "seed": args.seed, "split": "train", "num_samples": 0}
    if args.stage == "stage1":
        source = str(args.input_dir or SLIMPAJAMA)
        if args.input_files:
            source = [str(p) for p in args.input_files]
        stats.update(
            source=source, model_path=str(args.model_path), target_tokens=args.target_tokens,
            min_tokens=args.min_tokens, max_doc_tokens=args.max_doc_tokens, num_tokens=0,
        )
        print(
            f"input={source} | model={args.model_path} | target_tokens={args.target_tokens:,}",
            flush=True,
        )
        rows = _documents(args, stats)
    else:
        stats.update(sources={}, per_source={}, max_per_source=args.max_per_source)
        rows = _mix(args, stats)
    write_jsonl(output, rows)
    stats["elapsed_seconds"] = perf_counter() - started
    metadata = output.with_name("preparation.json")
    stages = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
    stages[args.stage] = stats
    write_json(metadata, stages)
    if args.stage == "stage1":
        detail = f"tokens={stats['num_tokens']:,}"
    else:
        detail = " | ".join(f"{k}={v:,}" for k, v in stats["per_source"].items())
    print(f"{detail} | samples={stats['num_samples']:,} | elapsed={stats['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
