"""按自然段组成阶段 0 文本样本；压缩倍率与监督目标在运行时选择。"""

import argparse
from collections import Counter
from hashlib import blake2b
from pathlib import Path
import time

from transformers import AutoTokenizer

from latent_working_memory.v3_1_1.io import write_json

from ..config import DEFAULT_MODEL_PATH

from .records import (
    atomic_output,
    read_rows,
    reserved_wiki_title,
    separate_output,
    wikipedia_row,
    write_row,
)


def _pieces(text, tokenizer, budget):
    def length(s):
        return len(tokenizer.encode(s + "\n\n", add_special_tokens=False))

    for line in text.splitlines():
        line = line.strip()
        while line:
            n = length(line)
            if n <= budget:
                yield line, n
                break
            # 只有单个自然段超窗才切分；优先词边界，始终保留有效 Unicode 原文。
            lo, hi = 0, len(line)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if length(line[:mid]) <= budget:
                    lo = mid
                else:
                    hi = mid
            if not lo:
                raise ValueError("token budget cannot fit one character after the title")
            cut = line.rfind(" ", 0, lo + 1)
            cut = cut if cut > lo // 2 else lo
            part = line[:cut].rstrip()
            yield part, length(part)
            line = line[cut:].lstrip()


def _groups(doc, tokenizer, maximum, header):
    paragraphs, count = [], header
    for para, size in _pieces(doc["text"], tokenizer, maximum - header):
        if count + size > maximum and paragraphs:
            yield paragraphs, count
            paragraphs, count = [], header
        paragraphs.append(para)
        count += size
    if paragraphs:
        yield paragraphs, count


def build_stage0(
    fineweb_path, wikipedia_path, output_dir, tokenizer, min_tokens=2048, max_tokens=8192
):
    if not 1 <= min_tokens <= max_tokens:
        raise ValueError("expected 1 <= min_tokens <= max_tokens")
    folder = Path(output_dir)
    separate_output(folder / "lm.jsonl", [fineweb_path, wikipedia_path])
    counts = Counter()
    with atomic_output(folder / "lm.jsonl") as stream:
        for source, path in (("fineweb", fineweb_path), ("wikipedia", wikipedia_path)):
            for row in read_rows(path, split="train"):
                if any(key in row for key in ("question", "answer", "supporting_facts")):
                    raise ValueError("stage0 requires unlabeled documents")
                doc = wikipedia_row(row) if source == "wikipedia" else row
                title = doc.get("title", "").strip()
                if source == "wikipedia" and reserved_wiki_title(title):
                    continue
                key = row.get("id")
                if key is None:
                    # 文档跨文件或换行序时仍须能检测 train/dev 重叠。
                    key = (
                        title
                        if source == "wikipedia"
                        else blake2b(doc["text"].encode(), digest_size=16).hexdigest()
                    )
                header = (
                    len(tokenizer.encode(f"[{title}]\n", add_special_tokens=False)) if title else 0
                )
                for part, (paragraphs, count) in enumerate(
                    _groups(doc, tokenizer, max_tokens, header)
                ):
                    if count >= min_tokens:
                        write_row(
                            stream,
                            {
                                "id": f"{source}:{key}:{part}",
                                "source": source,
                                "split": "train",
                                "title": title,
                                "paragraphs": paragraphs,
                                "token_count": count,
                            },
                        )
                        counts[source] += 1
    stats = {
        "sources": {"fineweb": str(fineweb_path), "wikipedia": str(wikipedia_path)},
        "samples": dict(counts),
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
    }
    write_json(folder / "preparation-lm.json", stats)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fineweb", required=True)
    parser.add_argument("--wikipedia", required=True, help="含 title、text 的 Wikipedia train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)
    output = Path(args.output_dir) / "lm.jsonl"
    start = time.perf_counter()
    print(f"[stage0] fineweb={args.fineweb} wikipedia={args.wikipedia} -> {output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.model_path).expanduser()), local_files_only=True
    )
    stats = build_stage0(
        args.fineweb, args.wikipedia, args.output_dir, tokenizer, args.min_tokens, args.max_tokens
    )
    elapsed = time.perf_counter() - start
    samples = stats["samples"]
    print(
        f"[stage0] done: samples(fineweb={samples.get('fineweb', 0):,} "
        f"wikipedia={samples.get('wikipedia', 0):,}) saved={output} ({elapsed:.1f}s)",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    main()
