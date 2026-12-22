"""准备 v3.3.1 源数据，并划分训练集与在线验证集。"""

import argparse
from pathlib import Path
import random
import time

import pyarrow.parquet as pq

from benchmarks.qa_extension import (
    atomic_output, read_qa_rows, sample_rows, separate_output, write_row,
)


_OUTPUT_ROOT = Path("data/v3-3-1")


def _write_sample(output_path, rows, limit, seed):
    eligible = 0

    def counted_rows():
        nonlocal eligible
        for row in rows:
            eligible += 1
            yield row

    sample = sample_rows(counted_rows(), limit, seed)
    if limit == 0:
        eligible = sum(1 for _ in rows)
    with atomic_output(output_path) as stream:
        for row in sample:
            write_row(stream, row)
    return {"kept": len(sample), "eligible": eligible}


def _source_shards(directory, source, min_chars):
    shards = sorted(Path(directory).rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no {source} Parquet files found in {directory}")
    if min_chars < 0:
        raise ValueError("min_chars must be nonnegative")
    return shards


def _parquet_rows(shards, columns):
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=4096, columns=columns):
            yield from batch.to_pylist()


def iter_fineweb_docs(fineweb_dir, min_chars=8000, split="train"):
    shards = _source_shards(fineweb_dir, "FineWeb", min_chars)
    for row in _parquet_rows(shards, ["id", "text"]):
        if row["id"] is None:
            continue
        doc_id = str(row["id"]).strip()
        content = (row["text"] or "").strip()
        if doc_id and len(content) >= min_chars:
            yield {"id": doc_id, "source": "fineweb", "split": split, "text": content}


def iter_wikipedia_docs(wiki_dir, min_chars=0, split="train"):
    shards = _source_shards(wiki_dir, "Wikipedia", min_chars)
    for row in _parquet_rows(shards, ["id", "title", "text"]):
        title = (row["title"] or "").strip()
        content = (row["text"] or "").strip()
        if title and content and len(content) >= min_chars:
            yield {
                "id": str(row["id"]),
                "source": "wikipedia",
                "split": split,
                "title": title,
                "text": content,
            }


def extract_fineweb(fineweb_dir, output_path, limit=30000, min_chars=8000, seed=42):
    """从嵌套 Parquet 分片抽样，保留符合最小字符数的 FineWeb 文档。"""
    separate_output(output_path, _source_shards(fineweb_dir, "FineWeb", min_chars))
    return _write_sample(output_path, iter_fineweb_docs(fineweb_dir, min_chars), limit, seed)


def extract_wikipedia(wiki_dir, output_path, limit=15000, seed=42):
    """从嵌套 Parquet 分片抽样，保留 Stage 0 和 QA 共用的维基文章字段。"""
    separate_output(output_path, _source_shards(wiki_dir, "Wikipedia", 0))
    return _write_sample(output_path, iter_wikipedia_docs(wiki_dir), limit, seed)


def prepare_instruct(pwc_path, train_output, dev_output, dev_size=200, max_chars=6000, seed=42):
    """从 PwC 构造去重后的通用指令数据，直接写入训练集与在线验证集。"""
    separate_output(train_output, [pwc_path])
    separate_output(dev_output, [pwc_path, train_output])
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    rows, seen = [], set()
    for i, row in enumerate(read_qa_rows(pwc_path)):
        context = (row.get("input") or "").strip()
        prompt = (row.get("prompt") or "").strip()
        answer = (row.get("answer") or "").strip()
        if not context or not prompt or not answer:
            continue
        if len(context) + 2 + len(prompt) > max_chars:
            continue
        key = (context, prompt, answer)
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "id": f"pwc:{i}", "source": "pwc", "context": context, "question": prompt,
            "answer": answer,
        })

    if not 0 <= dev_size <= len(rows):
        raise ValueError("dev_size must be between 0 and the number of valid distinct instruct samples")
    dev_indices = set(random.Random(seed).sample(range(len(rows)), dev_size))
    with atomic_output(train_output) as train, atomic_output(dev_output) as dev:
        for i, row in enumerate(rows):
            if i in dev_indices:
                write_row(dev, dict(row, split="dev"))
            else:
                write_row(train, dict(row, split="train"))
    return {"train": len(rows) - len(dev_indices), "dev": len(dev_indices)}


def _split_rows(input_path, train_output, dev_output, key, dev_keys):
    separate_output(train_output, [input_path])
    separate_output(dev_output, [input_path, train_output])
    train_rows = dev_rows = 0
    with atomic_output(train_output) as train, atomic_output(dev_output) as dev:
        for row in read_qa_rows(input_path, split="train"):
            if key(row) in dev_keys:
                write_row(dev, dict(row, split="dev"))
                dev_rows += 1
            else:
                write_row(train, dict(row, split="train"))
                train_rows += 1
    return train_rows, dev_rows


def _keys(input_path, key):
    return list(dict.fromkeys(key(row) for row in read_qa_rows(input_path, split="train")))


def _lm_key(row):
    return row["id"].rsplit(":", 1)[0]


def split_lm(input_path, train_output, dev_output, dev_ratio=0.05, seed=42):
    """按 Stage 0 原文档抽取验证集，同一文档的所有片段归入同一划分。"""
    if not 0 <= dev_ratio <= 1:
        raise ValueError("dev_ratio must be between 0 and 1")
    keys = _keys(input_path, _lm_key)
    count = min(max(1, round(len(keys) * dev_ratio)), len(keys) - 1) if len(keys) >= 2 else 0
    dev_keys = set(random.Random(seed).sample(keys, count))
    train_rows, dev_rows = _split_rows(input_path, train_output, dev_output, _lm_key, dev_keys)
    return {
        "train": train_rows,
        "dev": dev_rows,
        "train_docs": len(keys) - len(dev_keys),
        "dev_docs": len(dev_keys),
    }


def _qa_key(row):
    return row["source"].removesuffix("-dev-ext"), str(row["id"])


def split_qa(input_path, train_output, dev_output, dev_size=300, seed=42):
    """抽取 dev_size 个 QA 标识，同一来源的重复题目整体划分。"""
    keys = _keys(input_path, _qa_key)
    if not 0 <= dev_size <= len(keys):
        raise ValueError("dev_size must be between 0 and the number of distinct QA IDs")
    dev_keys = set(random.Random(seed).sample(keys, dev_size))
    train_rows, dev_rows = _split_rows(input_path, train_output, dev_output, _qa_key, dev_keys)
    return {
        "train": train_rows,
        "dev": dev_rows,
        "train_ids": len(keys) - len(dev_keys),
        "dev_ids": len(dev_keys),
    }


def _output_path(value):
    path = Path(value).resolve()
    root = _OUTPUT_ROOT.resolve()
    if root not in path.parents or path.is_relative_to(Path("data/raw").resolve()):
        raise argparse.ArgumentTypeError(f"output must be under {_OUTPUT_ROOT}/")
    return path


def _run_step(label, details, fn, *args):
    start = time.perf_counter()
    print(f"[corpus] {label}: {details}", flush=True)
    stats = fn(*args)
    elapsed = time.perf_counter() - start
    counts = " ".join(f"{key}={count:,}" for key, count in stats.items())
    print(f"[corpus] {label} done: {counts} ({elapsed:.1f}s)", flush=True)


def main(argv=None):
    """准备 v3.3.1 源数据或切分训练与验证集。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sources = commands.add_parser("prepare-sources", help="抽样 FineWeb 与 Wikipedia 源文档")
    sources.add_argument("--fineweb-dir", default="data/raw/fineweb")
    sources.add_argument(
        "--fineweb-output", type=_output_path, default=str(_OUTPUT_ROOT / "sources/fineweb.jsonl")
    )
    sources.add_argument("--fineweb-limit", type=int, default=30000)
    sources.add_argument("--fineweb-min-chars", type=int, default=8000)
    sources.add_argument("--wiki-dir", default="data/raw/wikipedia-en-20231101")
    sources.add_argument(
        "--wiki-output", type=_output_path, default=str(_OUTPUT_ROOT / "sources/wikipedia.jsonl")
    )
    sources.add_argument("--wiki-limit", type=int, default=15000)
    sources.add_argument("--seed", type=int, default=42)
    instruct = commands.add_parser("prepare-instruct", help="处理并切分 PwC 通用指令数据")
    instruct.add_argument("--input", default="data/raw/pwc/PwC_train.jsonl")
    instruct.add_argument(
        "--train-output", type=_output_path, default=str(_OUTPUT_ROOT / "instruct/train.jsonl")
    )
    instruct.add_argument(
        "--dev-output", type=_output_path, default=str(_OUTPUT_ROOT / "instruct/dev.jsonl")
    )
    instruct.add_argument("--dev-size", type=int, default=200)
    instruct.add_argument("--max-chars", type=int, default=6000)
    instruct.add_argument("--seed", type=int, default=42)
    lm = commands.add_parser("split-lm", help="按原文档切分 Stage 0 LM")
    lm.add_argument("--dev-ratio", type=float, default=0.05)
    qa = commands.add_parser("split-qa", help="按来源和题目 ID 切分 QA")
    qa.add_argument("--dev-size", type=int, default=300)
    for command in (lm, qa):
        command.add_argument("--input", required=True)
        command.add_argument("--train-output", type=_output_path, required=True)
        command.add_argument("--dev-output", type=_output_path, required=True)
        command.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.command == "prepare-sources":
        _run_step(
            "prepare fineweb",
            f"{args.fineweb_dir} -> {args.fineweb_output} "
            f"limit={args.fineweb_limit:,} min_chars={args.fineweb_min_chars:,}",
            extract_fineweb,
            args.fineweb_dir,
            args.fineweb_output,
            args.fineweb_limit,
            args.fineweb_min_chars,
            args.seed,
        )
        _run_step(
            "prepare wikipedia",
            f"{args.wiki_dir} -> {args.wiki_output} limit={args.wiki_limit:,}",
            extract_wikipedia,
            args.wiki_dir,
            args.wiki_output,
            args.wiki_limit,
            args.seed,
        )
    elif args.command == "prepare-instruct":
        _run_step(
            "prepare instruct",
            f"{args.input} -> train={args.train_output} dev={args.dev_output} "
            f"dev_size={args.dev_size:,} max_chars={args.max_chars:,}",
            prepare_instruct,
            args.input,
            args.train_output,
            args.dev_output,
            args.dev_size,
            args.max_chars,
            args.seed,
        )
    else:
        paths = f"{args.input} -> train={args.train_output} dev={args.dev_output}"
        if args.command == "split-lm":
            _run_step(
                "split-lm",
                f"{paths} dev_ratio={args.dev_ratio:g}",
                split_lm,
                args.input,
                args.train_output,
                args.dev_output,
                args.dev_ratio,
                args.seed,
            )
        else:
            _run_step(
                "split-qa",
                f"{paths} dev_size={args.dev_size:,}",
                split_qa,
                args.input,
                args.train_output,
                args.dev_output,
                args.dev_size,
                args.seed,
            )


if __name__ == "__main__":
    main()
