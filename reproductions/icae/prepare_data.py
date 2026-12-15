"""将本地 The Pile 和 PwC 原始数据整理成 ICAE v2 的训练 JSONL。"""

import argparse
import io
import json
import random
from collections import defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import zstandard
from tqdm import tqdm
from transformers import AutoTokenizer


RAW_DATA_DIR = Path("data/raw")
DATA_DIR = Path("data/reproductions/icae")


def sample_progress(desc, total=None):
    return tqdm(desc=desc, total=total, unit="sample", mininterval=0.5, dynamic_ncols=True)


def clean_rows(paths, fields, tokenizer, progress):
    for path in paths:
        progress.set_postfix_str(path.name)
        with path.open("rb") as source:
            reader = source
            if path.suffix == ".zst":
                reader = zstandard.ZstdDecompressor().stream_reader(source, read_across_frames=True)
            with io.TextIOWrapper(reader, encoding="utf-8") as lines:
                for line_number, line in enumerate(lines, start=1):
                    if line.isspace():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path}:{line_number}: {error.msg}") from error
                    if not isinstance(row, dict) or not all(
                        isinstance(row.get(key), str) and row[key] and not row[key].isspace()
                        for key in fields
                    ):
                        continue
                    if tokenizer is not None and not tokenizer.encode(
                        row[fields[0]], add_special_tokens=False, truncation=True, max_length=1
                    ):
                        continue
                    yield {key: row[key] for key in fields}


def write_jsonl(path, rows, progress):
    count = 0
    with progress, path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
            progress.update()
    if not count:
        raise ValueError(f"No valid samples for {path.name}")
    print(f"{path.name}: {count} samples", flush=True)


def prepare_pretrain(source, target, tokenizer, max_samples):
    if source.is_dir():
        train_files = sorted((source / "train").glob("*.jsonl.zst"))
        if not train_files:
            raise FileNotFoundError(f"No training shards matching {source}/train/*.jsonl.zst")
    else:
        train_files = [source]
    splits = {"train.jsonl": train_files}
    validation = source / "val.jsonl.zst"
    if validation.is_file():
        splits["dev.jsonl"] = [validation]
    for name, paths in splits.items():
        total = max_samples if name == "train.jsonl" else None
        progress = sample_progress(f"pretrain/{name}", total)
        rows = clean_rows(paths, ("text",), tokenizer, progress)
        write_jsonl(target / name, islice(rows, max_samples), progress)


def prepare_finetune(source, target, tokenizer, dev_ratio, seed):
    progress = sample_progress("finetune/clean" if dev_ratio else "finetune/train.jsonl")
    rows = clean_rows([source], ("input", "prompt", "answer"), tokenizer, progress)
    if not dev_ratio:
        write_jsonl(target / "train.jsonl", rows, progress)
        return

    groups = defaultdict(list)
    with progress:
        for row in rows:
            groups[row["input"]].append((row["prompt"], row["answer"]))
            progress.update()
    if len(groups) < 2:
        raise ValueError("--dev-ratio requires at least two distinct valid input documents")
    dev_count = max(1, min(len(groups) - 1, round(dev_ratio * len(groups))))
    dev_documents = set(random.Random(seed).sample(sorted(groups), dev_count))
    for split in ("train", "dev"):
        documents = [doc for doc in groups if (doc in dev_documents) == (split == "dev")]
        total = sum(len(groups[doc]) for doc in documents)
        write_jsonl(
            target / f"{split}.jsonl",
            (
                {"input": document, "prompt": prompt, "answer": answer}
                for document in documents
                for prompt, answer in groups[document]
            ),
            sample_progress(f"finetune/{split}.jsonl", total),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pretrain = modes.add_parser("pretrain", help="流式整理 The Pile")
    pretrain.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_DIR / "the-pile",
        help="含 train/ 和可选 val.jsonl.zst 的目录，或单个训练分片",
    )
    pretrain.add_argument("--max-samples", type=int, help="每个划分最多写入的有效样本数")
    finetune = modes.add_parser("finetune", help="整理 PwC 并按正文划分")
    finetune.add_argument("--input", type=Path, default=RAW_DATA_DIR / "pwc/PwC_train.jsonl")
    finetune.add_argument("--dev-ratio", type=float, default=0, help="分配至验证集的正文组比例")
    finetune.add_argument("--seed", type=int, default=42)
    for name, mode in (("pretrain", pretrain), ("finetune", finetune)):
        mode.add_argument("--output", type=Path, default=DATA_DIR / name, help="JSONL 输出目录")
        mode.add_argument("--model-path", type=Path, help="使用本地 tokenizer 滤除零 token 正文")
    args = parser.parse_args(argv)
    if args.mode == "pretrain" and args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.mode == "finetune" and not 0 <= args.dev_ratio < 1:
        parser.error("--dev-ratio must be in [0, 1)")

    source = args.input.expanduser().resolve(strict=True)
    output = args.output.expanduser()
    if source in {(output / name).resolve() for name in ("train.jsonl", "dev.jsonl")}:
        parser.error("--output must keep the raw input separate from its prepared splits")
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = None
    if args.model_path is not None:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path.expanduser().resolve(strict=True), use_fast=False, local_files_only=True
        )
    with TemporaryDirectory(dir=output) as temporary:
        target = Path(temporary)
        if args.mode == "pretrain":
            prepare_pretrain(source, target, tokenizer, args.max_samples)
        else:
            prepare_finetune(source, target, tokenizer, args.dev_ratio, args.seed)
        if (output / "dev.jsonl").exists() and not (target / "dev.jsonl").exists():
            parser.error(f"{output}/dev.jsonl belongs to an earlier split; choose a new --output")
        for path in target.iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    main()
