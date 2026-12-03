"""解包本地语料，并为 Stage 0 LM 和 QA 划分训练与在线验证池。"""

import argparse
import json
from pathlib import Path
import random

import pyarrow.parquet as pq

from .bm25 import normalized
from .records import atomic_output, read_rows, separate_output, write_row


def _valid_native_qa(row):
    context, facts = row.get("context"), row.get("supporting_facts")
    if not (row.get("answer") or "").strip() or not context or facts is None:
        return False
    context_titles = {normalized(title) for title, _ in context}
    return all(normalized(title) in context_titles for title, _ in facts)


def _write_rows(path, rows):
    with atomic_output(path) as stream:
        for row in rows:
            write_row(stream, row)


def _sample_rows(rows, limit, seed):
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if not limit:
        return []
    rng = random.Random(seed)
    sample = []
    # 水库抽样限制长文占用的内存，并按原始次序写出。
    for i, row in enumerate(rows):
        if i < limit:
            sample.append((i, row))
        elif (pick := rng.randrange(i + 1)) < limit:
            sample[pick] = (i, row)
    return [row for _, row in sorted(sample)]


def unpack_two_wiki(parquet_path, output_path):
    """解码 2Wiki 的 JSON 列，保留答案与支撑标题有效的训练题。"""
    separate_output(output_path, [parquet_path])

    def rows():
        for batch in pq.ParquetFile(parquet_path).iter_batches():
            for row in batch.to_pylist():
                for column in ("context", "supporting_facts", "evidences"):
                    if isinstance(row.get(column), str):
                        row[column] = json.loads(row[column])
                if _valid_native_qa(row):
                    yield dict(row, split="train")

    _write_rows(output_path, rows())


def sample_hotpot(input_path, output_path, limit=30000, seed=42):
    """从答案与支撑标题有效的 HotpotQA 训练题中无放回抽样。"""
    separate_output(output_path, [input_path])
    rows = (dict(row, split="train") for row in read_rows(input_path) if _valid_native_qa(row))
    _write_rows(output_path, _sample_rows(rows, limit, seed))


def extract_fineweb(fineweb_dir, output_path, limit=30000, min_chars=8000, seed=42):
    """从嵌套 Parquet 分片抽样，保留符合最小字符数的 FineWeb 文档。"""
    shards = sorted(Path(fineweb_dir).rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no FineWeb Parquet files found in {fineweb_dir}")
    if min_chars < 0:
        raise ValueError("min_chars must be nonnegative")
    separate_output(output_path, shards)

    def rows():
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=4096, columns=["id", "text"]
            ):
                for row in batch.to_pylist():
                    if row["id"] is None:
                        continue
                    doc_id = str(row["id"]).strip()
                    content = (row["text"] or "").strip()
                    if doc_id and len(content) >= min_chars:
                        yield {"id": doc_id, "source": "fineweb", "split": "train", "text": content}

    _write_rows(output_path, _sample_rows(rows(), limit, seed))


def extract_wikipedia(wiki_dir, output_path, limit=15000, seed=42):
    """从嵌套 Parquet 分片抽样，保留 Stage 0 和 QA 共用的维基文章字段。"""
    shards = sorted(Path(wiki_dir).rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no Wikipedia Parquet files found in {wiki_dir}")
    separate_output(output_path, shards)

    def rows():
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=4096, columns=["id", "title", "text"]
            ):
                for row in batch.to_pylist():
                    title = (row["title"] or "").strip()
                    content = (row["text"] or "").strip()
                    if title and content:
                        yield {
                            "id": str(row["id"]),
                            "source": "wikipedia",
                            "split": "train",
                            "title": title,
                            "text": content,
                        }

    _write_rows(output_path, _sample_rows(rows(), limit, seed))


def build_anchors(pwc_path, output_path):
    """将 PwC 正文与指令合并为原生阅读问题，并去除重复样本。"""
    separate_output(output_path, [pwc_path])

    def rows():
        seen = set()
        for i, row in enumerate(read_rows(pwc_path)):
            context = (row.get("input") or "").strip()
            prompt = (row.get("prompt") or "").strip()
            answer = (row.get("answer") or "").strip()
            if not context or not prompt or not answer:
                continue
            question = f"{context}\n\n{prompt}"
            key = (question, answer)
            if len(question) > 6000 or key in seen:
                continue
            seen.add(key)
            yield {
                "id": f"pwc:{i}",
                "source": "pwc",
                "split": "train",
                "question": question,
                "answer": answer,
            }

    _write_rows(output_path, rows())


def _split_rows(input_path, train_output, dev_output, key, dev_keys):
    separate_output(train_output, [input_path])
    separate_output(dev_output, [input_path, train_output])
    with atomic_output(train_output) as train, atomic_output(dev_output) as dev:
        for row in read_rows(input_path, split="train"):
            if key(row) in dev_keys:
                write_row(dev, dict(row, split="dev"))
            else:
                write_row(train, dict(row, split="train"))


def _keys(input_path, key):
    return list(dict.fromkeys(key(row) for row in read_rows(input_path, split="train")))


def _lm_key(row):
    return row["id"].rsplit(":", 1)[0]


def split_lm(input_path, train_output, dev_output, dev_ratio=0.05, seed=42):
    """按 Stage 0 原文档抽取验证集，同一文档的所有片段归入同一划分。"""
    if not 0 <= dev_ratio <= 1:
        raise ValueError("dev_ratio must be between 0 and 1")
    keys = _keys(input_path, _lm_key)
    count = min(max(1, round(len(keys) * dev_ratio)), len(keys) - 1) if len(keys) >= 2 else 0
    dev_keys = set(random.Random(seed).sample(keys, count))
    _split_rows(input_path, train_output, dev_output, _lm_key, dev_keys)


def _qa_key(row):
    return row["source"].removesuffix("-dev-ext"), str(row["id"])


def split_qa(input_path, train_output, dev_output, dev_size=300, seed=42):
    """抽取 dev_size 个 QA 标识，同一来源的重复题目整体划分。"""
    keys = _keys(input_path, _qa_key)
    if not 0 <= dev_size <= len(keys):
        raise ValueError("dev_size must be between 0 and the number of distinct QA IDs")
    dev_keys = set(random.Random(seed).sample(keys, dev_size))
    _split_rows(input_path, train_output, dev_output, _qa_key, dev_keys)


def main(argv=None):
    """运行本地语料解包或训练／验证切分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    unpack = commands.add_parser("unpack", help="解包原始语料")
    unpack.add_argument("--two-wiki-parquet", default="data/raw/2wikimultihopqa/train.parquet")
    unpack.add_argument("--two-wiki-output", default="data/raw/2wikimultihopqa/train.jsonl")
    unpack.add_argument("--hotpot-json", default="data/raw/hotpotqa/hotpot_train_v1.json")
    unpack.add_argument("--hotpot-output", default="data/raw/hotpotqa/hotpot_train_30k.jsonl")
    unpack.add_argument("--hotpot-limit", type=int, default=30000)
    unpack.add_argument("--fineweb-dir", default="data/raw/fineweb")
    unpack.add_argument("--fineweb-output", default="data/raw/fineweb/fineweb_30k.jsonl")
    unpack.add_argument("--fineweb-limit", type=int, default=30000)
    unpack.add_argument("--fineweb-min-chars", type=int, default=8000)
    unpack.add_argument("--wiki-dir", default="data/raw/wikipedia-en-20231101")
    unpack.add_argument("--wiki-output", default="data/raw/wikipedia-en-20231101/wiki_15k.jsonl")
    unpack.add_argument("--wiki-limit", type=int, default=15000)
    unpack.add_argument("--pwc-input", default="data/raw/pwc/PwC_train.jsonl")
    unpack.add_argument("--anchors-output", default="data/raw/pwc/anchors.jsonl")
    unpack.add_argument("--seed", type=int, default=42)
    lm = commands.add_parser("split-lm", help="按原文档切分 Stage 0 LM")
    lm.add_argument("--dev-ratio", type=float, default=0.05)
    qa = commands.add_parser("split-qa", help="按来源和题目 ID 切分 QA")
    qa.add_argument("--dev-size", type=int, default=300)
    for command in (lm, qa):
        command.add_argument("--input", required=True)
        command.add_argument("--train-output", required=True)
        command.add_argument("--dev-output", required=True)
        command.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.command == "unpack":
        unpack_two_wiki(args.two_wiki_parquet, args.two_wiki_output)
        sample_hotpot(args.hotpot_json, args.hotpot_output, args.hotpot_limit, args.seed)
        extract_fineweb(
            args.fineweb_dir,
            args.fineweb_output,
            args.fineweb_limit,
            args.fineweb_min_chars,
            args.seed,
        )
        extract_wikipedia(args.wiki_dir, args.wiki_output, args.wiki_limit, args.seed)
        build_anchors(args.pwc_input, args.anchors_output)
    elif args.command == "split-lm":
        split_lm(args.input, args.train_output, args.dev_output, args.dev_ratio, args.seed)
    else:
        split_qa(args.input, args.train_output, args.dev_output, args.dev_size, args.seed)


if __name__ == "__main__":
    main()
