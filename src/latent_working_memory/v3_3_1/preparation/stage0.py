"""按自然段组成阶段 0 文本样本；压缩倍率与监督目标在运行时选择。"""

import argparse
from collections import Counter
from hashlib import blake2b
from pathlib import Path
import time

from transformers import AutoTokenizer

from latent_working_memory.v3_1_1.io import write_json

from ..config import DEFAULT_MODEL_PATH
from .bm25 import normalized
from .corpus import iter_fineweb_docs, iter_wikipedia_docs
from .records import (
    atomic_output,
    read_rows,
    reserved_wiki_title,
    sample_rows,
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


def _excluded_fineweb_ids(paths):
    excluded = set()
    for path in paths:
        for row in read_rows(path):
            if row.get("id") is None:
                continue
            key = str(row["id"]).strip()
            if row.get("source") == "fineweb" and key.startswith("fineweb:") and key.count(":") >= 2:
                key = key.removeprefix("fineweb:").rsplit(":", 1)[0].strip()
            if key:
                excluded.add(key)
    return excluded


def _write_test_samples(stream, source, docs, tokenizer, samples_per_source, min_tokens, max_tokens):
    ids, titles = set(), set()
    for doc in docs:
        key = doc["id"]
        title = doc.get("title", "")
        title_key = normalized(title) if title else None
        if key in ids or title_key in titles:
            continue
        header = len(tokenizer.encode(f"[{title}]\n", add_special_tokens=False)) if title else 0
        if header >= max_tokens:
            continue
        group = next(_groups(doc, tokenizer, max_tokens, header), None)
        if group is None or group[1] < min_tokens:
            continue
        paragraphs, count = group
        write_row(
            stream,
            {
                "id": f"{source}:{key}:0",
                "source": source,
                "split": "test",
                "title": title,
                "paragraphs": paragraphs,
                "token_count": count,
            },
        )
        ids.add(key)
        if title_key is not None:
            titles.add(title_key)
        if len(ids) == samples_per_source:
            return len(ids)
    raise ValueError(f"{source}: found {len(ids)} eligible test documents, need {samples_per_source}")


def build_stage0_test(
    fineweb_dir,
    wikipedia_dir,
    output_dir,
    tokenizer,
    exclude_fineweb=(),
    exclude_wikipedia=(),
    samples_per_source=500,
    min_chars=8000,
    min_tokens=2048,
    max_tokens=8192,
    seed=42,
    require_reserved_wiki=True,
):
    if not 1 <= min_tokens <= max_tokens:
        raise ValueError("expected 1 <= min_tokens <= max_tokens")
    if samples_per_source < 1:
        raise ValueError("samples_per_source must be positive")
    if min_chars < 0:
        raise ValueError("min_chars must be nonnegative")

    folder = Path(output_dir)
    fineweb_files = [str(path) for path in exclude_fineweb]
    wikipedia_files = [str(path) for path in exclude_wikipedia]
    separate_output(folder / "lm.jsonl", [*fineweb_files, *wikipedia_files])
    excluded_fw = _excluded_fineweb_ids(fineweb_files)
    excluded_wiki = {
        normalized(row["title"])
        for path in wikipedia_files
        for row in read_rows(path)
        if (row.get("title") or "").strip()
    }
    fineweb_docs = (
        doc for doc in iter_fineweb_docs(fineweb_dir, min_chars=min_chars, split="test")
        if doc["id"] not in excluded_fw
    )
    wiki_docs = (
        doc for doc in iter_wikipedia_docs(wikipedia_dir, min_chars=min_chars, split="test")
        if normalized(doc["title"]) not in excluded_wiki
        and (not require_reserved_wiki or reserved_wiki_title(doc["title"]))
    )
    candidate_limit = max(samples_per_source * 4, 2000)
    counts = {}
    with atomic_output(folder / "lm.jsonl") as stream:
        for source, docs, source_seed in (
            ("fineweb", fineweb_docs, seed), ("wikipedia", wiki_docs, seed + 1),
        ):
            candidates = sample_rows(docs, candidate_limit, seed=source_seed)
            counts[source] = _write_test_samples(
                stream, source, candidates, tokenizer, samples_per_source, min_tokens, max_tokens
            )
    stats = {
        "split": "test",
        "sources": {"fineweb": str(fineweb_dir), "wikipedia": str(wikipedia_dir)},
        "excluded": {
            "fineweb_files": fineweb_files,
            "wikipedia_files": wikipedia_files,
            "fineweb_ids": len(excluded_fw),
            "wikipedia_titles": len(excluded_wiki),
        },
        "samples": counts,
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "min_chars": min_chars,
        "seed": seed,
        "require_reserved_wiki": require_reserved_wiki,
    }
    write_json(folder / "preparation-lm.json", stats)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fineweb")
    parser.add_argument("--wikipedia", help="含 title、text 的 Wikipedia train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--fineweb-dir", default="data/raw/fineweb")
    parser.add_argument("--wikipedia-dir", default="data/raw/wikipedia-en-20231101")
    parser.add_argument("--exclude-fineweb", action="append")
    parser.add_argument("--exclude-wikipedia", action="append")
    parser.add_argument("--samples-per-source", type=int, default=500)
    parser.add_argument("--min-chars", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-require-reserved-wiki", action="store_false", dest="require_reserved_wiki")
    args = parser.parse_args(argv)
    if not args.test and (not args.fineweb or not args.wikipedia):
        missing = [f"--{name}" for name in ("fineweb", "wikipedia") if not getattr(args, name)]
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    output = Path(args.output_dir) / "lm.jsonl"
    start = time.perf_counter()
    label = "stage0-test" if args.test else "stage0"
    fineweb = args.fineweb_dir if args.test else args.fineweb
    wikipedia = args.wikipedia_dir if args.test else args.wikipedia
    print(f"[{label}] fineweb={fineweb} wikipedia={wikipedia} -> {output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.model_path).expanduser()), local_files_only=True
    )
    excluded = ""
    if args.test:
        stats = build_stage0_test(
            fineweb, wikipedia, args.output_dir, tokenizer,
            exclude_fineweb=args.exclude_fineweb or ["data/v3-3-1/sources/fineweb.jsonl"],
            exclude_wikipedia=args.exclude_wikipedia or ["data/v3-3-1/sources/wikipedia.jsonl"],
            samples_per_source=args.samples_per_source,
            min_chars=args.min_chars,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            seed=args.seed,
            require_reserved_wiki=args.require_reserved_wiki,
        )
        counts = stats["excluded"]
        excluded = (
            f" excluded(fineweb_ids={counts['fineweb_ids']:,} "
            f"wikipedia_titles={counts['wikipedia_titles']:,})"
        )
    else:
        stats = build_stage0(
            fineweb, wikipedia, args.output_dir, tokenizer, args.min_tokens, args.max_tokens
        )
    elapsed = time.perf_counter() - start
    samples = stats["samples"]
    print(
        f"[{label}] done: samples(fineweb={samples.get('fineweb', 0):,} "
        f"wikipedia={samples.get('wikipedia', 0):,}){excluded} saved={output} ({elapsed:.1f}s)",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    main()
