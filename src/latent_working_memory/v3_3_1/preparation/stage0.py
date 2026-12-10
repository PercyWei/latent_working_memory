"""从 Parquet 分片或 JSONL 文档构造 Stage 0 通用长文语料。"""

import argparse
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from hashlib import blake2b
from itertools import chain, islice, zip_longest
import math
from pathlib import Path
import random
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
    separate_output,
    wikipedia_row,
    write_row,
)


_BUCKET_EDGES = (4096, 6144)
_BUCKET_RATIOS = (0.25, 0.35, 0.40)


def _token_lengths(texts, tokenizer):
    if not texts:
        return []
    if callable(tokenizer):
        return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    return [len(tokenizer.encode(text, add_special_tokens=False)) for text in texts]


def _paragraph_lengths(text, tokenizer, batch_size):
    lines = filter(None, map(str.strip, text.splitlines()))
    while batch := list(islice(lines, batch_size)):
        lengths = _token_lengths([line + "\n\n" for line in batch], tokenizer)
        yield from zip(batch, lengths, strict=True)


def _split_piece(line, tokenizer, budget):
    lo, hi, length = 0, len(line), 0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        size = _token_lengths([line[:mid].rstrip() + "\n\n"], tokenizer)[0]
        if size <= budget:
            lo, length = mid, size
        else:
            hi = mid
    if not lo:
        return None
    # 单个自然段超窗时优先在词边界切分，并保留完整 Unicode 字符。
    cut = line.rfind(" ", 0, lo + 1)
    if cut > lo // 2:
        part = line[:cut].rstrip()
        size = _token_lengths([part + "\n\n"], tokenizer)[0]
        if size <= budget:
            return part, size, line[cut:].lstrip()
    return line[:lo].rstrip(), length, line[lo:].lstrip()


def _pieces(text, tokenizer, budget):
    for line, size in _paragraph_lengths(text, tokenizer, 64):
        while size > budget:
            piece = _split_piece(line, tokenizer, budget)
            if piece is None:
                raise ValueError("token budget cannot fit one character after the title")
            part, size, line = piece
            yield part, size
            size = _token_lengths([line + "\n\n"], tokenizer)[0]
        yield line, size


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


def _first_group(doc, tokenizer, maximum, header):
    paragraphs, count = [], header
    for para, size in _paragraph_lengths(doc["text"], tokenizer, 32):
        if count + size > maximum:
            if paragraphs:
                break
            piece = _split_piece(para, tokenizer, maximum - header)
            if piece is None:
                return None
            part, size, _ = piece
            return [part], header + size
        paragraphs.append(para)
        count += size
        if count == maximum:
            break
    return (paragraphs, count) if paragraphs else None


def build_stage0(
    fineweb_path,
    wikipedia_path,
    output_dir,
    tokenizer,
    min_tokens=2048,
    max_tokens=8192,
    exclude_qa_titles=(),
):
    if not 1 <= min_tokens <= max_tokens:
        raise ValueError("expected 1 <= min_tokens <= max_tokens")
    folder = Path(output_dir)
    output = folder / "all.jsonl"
    separate_output(output, [fineweb_path, wikipedia_path, *exclude_qa_titles])
    excluded_qa = _excluded_wiki_titles(exclude_qa_titles)
    counts = Counter()
    with atomic_output(output) as stream:
        for source, path in (("fineweb", fineweb_path), ("wikipedia", wikipedia_path)):
            for row in read_rows(path, split="train"):
                if any(key in row for key in ("question", "answer", "supporting_facts")):
                    raise ValueError("stage0 requires unlabeled documents")
                doc = wikipedia_row(row) if source == "wikipedia" else row
                title = doc.get("title", "").strip()
                if source == "wikipedia" and (
                    reserved_wiki_title(title) or normalized(title) in excluded_qa
                ):
                    continue
                key = row.get("id")
                if key is None:
                    # 文档跨文件或换行序时仍须能检测 train/dev 重叠。
                    key = (
                        title
                        if source == "wikipedia"
                        else blake2b(doc["text"].encode(), digest_size=16).hexdigest()
                    )
                header = _token_lengths([f"[{title}]\n"], tokenizer)[0] if title else 0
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
        "excluded_qa_titles": len(excluded_qa),
    }
    write_json(folder / "preparation-train.json", stats)
    return stats


def _excluded_fineweb_ids(paths):
    excluded = set()
    for path in paths:
        for row in read_rows(path):
            if row.get("source", "fineweb") != "fineweb" or row.get("id") is None:
                continue
            key = str(row["id"]).strip()
            if (
                row.get("source") == "fineweb"
                and key.startswith("fineweb:")
                and key.count(":") >= 2
            ):
                key = key.removeprefix("fineweb:").rsplit(":", 1)[0].strip()
            if key:
                excluded.add(key)
    return excluded


def _excluded_wiki_titles(paths):
    excluded = set()
    for path in paths:
        for row in read_rows(path):
            titles = [row.get("title")]
            titles.extend(
                p.get("title") for p in (row.get("paragraphs") or ()) if isinstance(p, dict)
            )
            titles.extend(
                p[0] for p in (row.get("context") or ()) if isinstance(p, (list, tuple)) and p
            )
            excluded.update(normalized(t) for t in titles if isinstance(t, str) and t.strip())
    return excluded


def _parse_bucket_spec(min_tokens, max_tokens, bucket_edges, bucket_ratios):
    if not 1 <= min_tokens <= max_tokens:
        raise ValueError("expected 1 <= min_tokens <= max_tokens")
    if (
        not isinstance(bucket_edges, tuple)
        or any(
            not isinstance(edge, int) or not min_tokens < edge < max_tokens for edge in bucket_edges
        )
        or any(left >= right for left, right in zip(bucket_edges, bucket_edges[1:]))
    ):
        raise ValueError("bucket_edges must be strictly increasing integers between token limits")
    if len(bucket_ratios) != len(bucket_edges) + 1 or any(
        not isinstance(ratio, (int, float)) or not ratio >= 0 for ratio in bucket_ratios
    ):
        raise ValueError("bucket_ratios must contain one nonnegative ratio per bucket")
    if not math.isclose(sum(bucket_ratios), 1.0, rel_tol=1e-4):
        raise ValueError("bucket_ratios must sum to 1.0")
    total = math.fsum(bucket_ratios)
    bounds = tuple(zip((min_tokens, *bucket_edges), (*bucket_edges, max_tokens + 1), strict=True))
    return bounds, tuple(ratio / total for ratio in bucket_ratios)


def _bucket_quotas(total, ratios):
    # 用精确的十进制比例比较余数，避免浮点误差打破平局。
    shares = [Fraction(str(ratio)) for ratio in ratios]
    weight = sum(shares)
    exact = [total * share / weight for share in shares]
    quotas = [int(share) for share in exact]
    order = sorted(range(len(quotas)), key=lambda i: (quotas[i] - exact[i], i))
    for i in order[: total - sum(quotas)]:
        quotas[i] += 1
    return quotas


def _estimate_chars_per_token(tokenizer):
    probe = "The quick brown fox jumps over the lazy dog in the quiet valley. " * 4
    tokens = _token_lengths([probe], tokenizer)[0]
    return max(1.0, len(probe) / max(1, tokens))


def _sample_stratified_source(
    stream,
    source,
    docs,
    tokenizer,
    total_samples,
    min_tokens,
    max_tokens,
    bucket_edges,
    bucket_ratios,
    seed,
    split,
):
    if total_samples == 0:
        return {"total": 0, "buckets": {}}
    bounds, _ = _parse_bucket_spec(min_tokens, max_tokens, bucket_edges, bucket_ratios)
    quotas = _bucket_quotas(total_samples, bucket_ratios)
    cpt = _estimate_chars_per_token(tokenizer)
    char_cutoffs = [round(edge * cpt) for edge in bucket_edges]
    capacities = [max(math.ceil(quota * 2.5), quota + 256) if quota else 0 for quota in quotas]
    reservoirs = [[] for _ in bounds]
    seen = [0] * len(bounds)
    rngs = [random.Random(f"{seed}:{source}:char:{b}") for b in range(len(bounds))]
    for doc in docs:
        bucket = bisect_right(char_cutoffs, len(doc["text"]))
        capacity = capacities[bucket]
        if not capacity:
            continue
        reservoir = reservoirs[bucket]
        seen[bucket] += 1
        if len(reservoir) < capacity:
            reservoir.append(doc)
        elif (pick := rngs[bucket].randrange(seen[bucket])) < capacity:
            reservoir[pick] = doc

    for bucket, reservoir in enumerate(reservoirs):
        random.Random(f"{seed}:{source}:pick:{bucket}").shuffle(reservoir)
    filled = [[] for _ in bounds]
    ids, titles = set(), set()
    for doc in chain.from_iterable(zip_longest(*reservoirs)):
        if doc is None:
            continue
        key = doc["id"]
        title = doc.get("title", "")
        title_key = normalized(title) if title else None
        if key in ids or title_key in titles:
            continue
        header = _token_lengths([f"[{title}]\n"], tokenizer)[0] if title else 0
        if header >= max_tokens:
            continue
        group = _first_group(doc, tokenizer, max_tokens, header)
        if group is None or group[1] < min_tokens:
            continue
        paragraphs, count = group
        bucket = bisect_right(bucket_edges, count)
        if len(filled[bucket]) == quotas[bucket]:
            continue
        filled[bucket].append(
            {
                "id": f"{source}:{key}:0",
                "source": source,
                "split": split,
                "title": title,
                "paragraphs": paragraphs,
                "token_count": count,
            },
        )
        ids.add(key)
        if title_key is not None:
            titles.add(title_key)
        if len(ids) == total_samples:
            break

    buckets = {f"{lo}-{hi - 1}": len(rows) for (lo, hi), rows in zip(bounds, filled, strict=True)}
    if len(ids) < total_samples:
        counts = ", ".join(
            f"{label}: {found}/{needed}"
            for (label, found), needed in zip(buckets.items(), quotas, strict=True)
        )
        raise ValueError(
            f"{source}: insufficient {split} documents per bucket (found/needed): {counts}"
        )
    for row in chain.from_iterable(filled):
        write_row(stream, row)
    return {"total": total_samples, "buckets": buckets}


def _build_stage0_parquet(
    fineweb_dir,
    wikipedia_dir,
    output_dir,
    tokenizer,
    samples,
    min_tokens,
    max_tokens,
    bucket_edges,
    bucket_ratios,
    exclude_fineweb,
    exclude_wikipedia,
    exclude_qa_titles,
    min_chars,
    seed,
    split,
    reserved_wiki,
):
    _, ratios = _parse_bucket_spec(min_tokens, max_tokens, bucket_edges, bucket_ratios)
    if min_chars is None:
        min_chars = max(1, int(min_tokens * _estimate_chars_per_token(tokenizer) * 0.7))
    elif min_chars < 0:
        raise ValueError("min_chars must be nonnegative")

    folder = Path(output_dir)
    output = folder / ("test.jsonl" if split == "test" else "all.jsonl")
    fineweb_files = [str(path) for path in exclude_fineweb]
    wikipedia_files = [str(path) for path in exclude_wikipedia]
    qa_files = [str(path) for path in exclude_qa_titles]
    separate_output(output, [*fineweb_files, *wikipedia_files, *qa_files])
    excluded_fw = _excluded_fineweb_ids(fineweb_files)
    excluded_qa = _excluded_wiki_titles(qa_files)
    excluded_wiki = _excluded_wiki_titles(wikipedia_files) | excluded_qa
    fineweb_docs = (
        doc
        for doc in iter_fineweb_docs(fineweb_dir, min_chars=min_chars, split=split)
        if doc["id"] not in excluded_fw
    )
    wiki_docs = (
        doc
        for doc in iter_wikipedia_docs(wikipedia_dir, min_chars=min_chars, split=split)
        if (reserved_wiki is None or reserved_wiki_title(doc["title"]) == reserved_wiki)
        and (not excluded_wiki or normalized(doc["title"]) not in excluded_wiki)
    )
    results = {}
    with atomic_output(output) as stream:
        for source, docs in (("fineweb", fineweb_docs), ("wikipedia", wiki_docs)):
            results[source] = _sample_stratified_source(
                stream,
                source,
                docs,
                tokenizer,
                samples[source],
                min_tokens,
                max_tokens,
                bucket_edges,
                bucket_ratios,
                seed,
                split,
            )
    stats = {
        "split": split,
        "sources": {"fineweb": str(fineweb_dir), "wikipedia": str(wikipedia_dir)},
        "excluded": {
            "fineweb_files": fineweb_files,
            "wikipedia_files": wikipedia_files,
            "qa_files": qa_files,
            "fineweb_ids": len(excluded_fw),
            "wikipedia_titles": len(excluded_wiki),
            "qa_titles": len(excluded_qa),
        },
        "samples": {source: result["total"] for source, result in results.items()},
        "buckets": {source: result["buckets"] for source, result in results.items()},
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "bucket_edges": list(bucket_edges),
        "bucket_ratios": list(ratios),
        "min_chars": min_chars,
        "seed": seed,
    }
    if split == "test":
        stats["require_reserved_wiki"] = reserved_wiki is True
    metadata = folder / ("preparation-test.json" if split == "test" else "preparation-train.json")
    write_json(metadata, stats)
    return stats


def build_stage0_corpus(
    fineweb_dir,
    wikipedia_dir,
    output_dir,
    tokenizer,
    fineweb_samples=17500,
    wikipedia_samples=7500,
    min_tokens=2048,
    max_tokens=8192,
    bucket_edges=_BUCKET_EDGES,
    bucket_ratios=_BUCKET_RATIOS,
    exclude_fineweb=(),
    exclude_wikipedia=(),
    exclude_qa_titles=(),
    min_chars=None,
    seed=42,
):
    if fineweb_samples < 0 or wikipedia_samples < 0 or fineweb_samples + wikipedia_samples < 1:
        raise ValueError(
            "fineweb_samples and wikipedia_samples must be nonnegative, with total >= 1"
        )
    return _build_stage0_parquet(
        fineweb_dir,
        wikipedia_dir,
        output_dir,
        tokenizer,
        {"fineweb": fineweb_samples, "wikipedia": wikipedia_samples},
        min_tokens,
        max_tokens,
        bucket_edges,
        bucket_ratios,
        exclude_fineweb,
        exclude_wikipedia,
        exclude_qa_titles,
        min_chars,
        seed,
        split="train",
        reserved_wiki=False,
    )


def build_stage0_test(
    fineweb_dir,
    wikipedia_dir,
    output_dir,
    tokenizer,
    exclude_fineweb=(),
    exclude_wikipedia=(),
    samples_per_source=500,
    min_chars=None,
    min_tokens=2048,
    max_tokens=8192,
    seed=42,
    require_reserved_wiki=True,
    bucket_edges=_BUCKET_EDGES,
    bucket_ratios=_BUCKET_RATIOS,
    exclude_qa_titles=(),
):
    if samples_per_source < 1:
        raise ValueError("samples_per_source must be positive")
    return _build_stage0_parquet(
        fineweb_dir,
        wikipedia_dir,
        output_dir,
        tokenizer,
        {"fineweb": samples_per_source, "wikipedia": samples_per_source},
        min_tokens,
        max_tokens,
        bucket_edges,
        bucket_ratios,
        exclude_fineweb,
        exclude_wikipedia,
        exclude_qa_titles,
        min_chars,
        seed,
        split="test",
        reserved_wiki=True if require_reserved_wiki else None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fineweb", help="FineWeb JSONL")
    parser.add_argument("--wikipedia", help="含 title、text 的 Wikipedia train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--test", action="store_true", help="从 Parquet 分片构造独立测试集")
    parser.add_argument("--fineweb-dir", default="data/raw/fineweb")
    parser.add_argument("--wikipedia-dir", default="data/raw/wikipedia-en-20231101")
    parser.add_argument("--fineweb-samples", type=int, default=17500)
    parser.add_argument("--wikipedia-samples", type=int, default=7500)
    parser.add_argument(
        "--bucket-edges",
        default=",".join(map(str, _BUCKET_EDGES)),
        help="逗号分隔的长度桶边界，单桶模式使用空字符串",
    )
    parser.add_argument(
        "--bucket-ratios",
        default=",".join(map(str, _BUCKET_RATIOS)),
        help="逗号分隔的长度桶比例",
    )
    parser.add_argument("--exclude-fineweb", action="append")
    parser.add_argument("--exclude-wikipedia", action="append")
    parser.add_argument("--exclude-qa-titles", action="append", help="排除 QA 文件中的维基标题")
    parser.add_argument("--samples-per-source", type=int, default=500)
    parser.add_argument("--min-chars", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-require-reserved-wiki", action="store_false", dest="require_reserved_wiki"
    )
    args = parser.parse_args(argv)
    jsonl = args.fineweb is not None or args.wikipedia is not None
    if jsonl:
        if args.test:
            parser.error("--test cannot be used with --fineweb or --wikipedia")
        if not args.fineweb or not args.wikipedia:
            parser.error("--fineweb and --wikipedia must be specified together")
    else:
        try:
            bucket_edges = (
                tuple(map(int, args.bucket_edges.split(","))) if args.bucket_edges else ()
            )
            bucket_ratios = tuple(map(float, args.bucket_ratios.split(",")))
        except ValueError:
            parser.error("--bucket-edges and --bucket-ratios require comma-separated numbers")
    output = Path(args.output_dir) / ("test.jsonl" if args.test else "all.jsonl")
    start = time.perf_counter()
    label = "stage0-test" if args.test else "stage0"
    fineweb = args.fineweb if jsonl else args.fineweb_dir
    wikipedia = args.wikipedia if jsonl else args.wikipedia_dir
    print(f"[{label}] fineweb={fineweb} wikipedia={wikipedia} -> {output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.model_path).expanduser()), local_files_only=True
    )
    common = dict(
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        exclude_qa_titles=args.exclude_qa_titles or (),
    )
    if jsonl:
        stats = build_stage0(fineweb, wikipedia, args.output_dir, tokenizer, **common)
    else:
        test_default = (
            ["data/v3-3-1/lm/train.jsonl", "data/v3-3-1/lm/dev.jsonl"] if args.test else ()
        )
        parquet = dict(
            **common,
            bucket_edges=bucket_edges,
            bucket_ratios=bucket_ratios,
            exclude_fineweb=args.exclude_fineweb or test_default,
            exclude_wikipedia=args.exclude_wikipedia or test_default,
            min_chars=args.min_chars,
            seed=args.seed,
        )
        if args.test:
            stats = build_stage0_test(
                fineweb,
                wikipedia,
                args.output_dir,
                tokenizer,
                **parquet,
                samples_per_source=args.samples_per_source,
                require_reserved_wiki=args.require_reserved_wiki,
            )
        else:
            stats = build_stage0_corpus(
                fineweb,
                wikipedia,
                args.output_dir,
                tokenizer,
                **parquet,
                fineweb_samples=args.fineweb_samples,
                wikipedia_samples=args.wikipedia_samples,
            )

    samples = " ".join(
        f"{source}={stats['samples'].get(source, 0):,}" for source in ("fineweb", "wikipedia")
    )
    buckets = " ".join(
        f"{source}[" + ", ".join(f"{label}={count:,}" for label, count in counts.items()) + "]"
        for source, counts in stats.get("buckets", {}).items()
        if counts
    )
    excluded = " ".join(
        f"{key}={count:,}"
        for key, count in stats.get(
            "excluded", {"qa_titles": stats.get("excluded_qa_titles", 0)}
        ).items()
        if isinstance(count, int)
    )
    elapsed = time.perf_counter() - start
    print(
        f"[{label}] done: samples({samples}) "
        f"{f'buckets({buckets}) ' if buckets else ''}excluded({excluded}) "
        f"saved={output} ({elapsed:.1f}s)",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    main()
