"""保留原生段落标注，以同源维基 hard/random 段落扩长 QA。"""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import random
import time

from transformers import AutoTokenizer

from latent_working_memory.v3_1_1.io import write_json

from ..config import DEFAULT_MODEL_PATH

from .bm25 import BM25, normalized
from .records import (
    atomic_output,
    paragraph_text,
    read_rows,
    reserved_wiki_title,
    sample_rows,
    separate_output,
    wikipedia_row,
    write_row,
)


def _wiki_passages(path, dev_ext, tokenizer, limit, train_titles):
    path = Path(path)
    if "fineweb" in path.stem.casefold() or path.parent.name.casefold() == "fineweb":
        raise ValueError("FineWeb is ineligible for the Wikipedia negative pool")
    last_accepted = None

    def candidates():
        for index, raw in enumerate(read_rows(path, split="train")):
            p = wikipedia_row(raw)
            # 同一文章的其他段落也不能跨 train / dev-ext。
            if reserved_wiki_title(p["title"]) != dev_ext or normalized(p["title"]) in train_titles:
                continue
            for line in p["text"].splitlines():
                if index == last_accepted:
                    break
                if text := line.strip():
                    yield index, {"title": p["title"], "text": text}

    rows = candidates()
    while batch := list(islice(rows, 256)):
        ids = tokenizer([paragraph_text(p) for _, p in batch], add_special_tokens=False)["input_ids"]
        for (index, paragraph), tokens in zip(batch, ids, strict=True):
            if index != last_accepted and len(tokens) <= limit:
                last_accepted = index
                yield paragraph, len(tokens)


def _native(raw, source):
    if "fineweb" in str(raw.get("source", "")).casefold() or any(
        "fineweb" in str(p.get("source", "")).casefold() for p in raw.get("paragraphs", [])
    ):
        raise ValueError("FineWeb is ineligible for QA contexts")
    if source == "musique":
        paragraphs = [{"title": p["title"], "text": p["paragraph_text"]} for p in raw["paragraphs"]]
        indices = {p["idx"]: j for j, p in enumerate(raw["paragraphs"])}
        supports = [j for j, p in enumerate(raw["paragraphs"]) if p["is_supporting"]]
        hops = [indices[d["paragraph_support_idx"]] for d in raw["question_decomposition"]]
        entities = [d["answer"] for d in raw["question_decomposition"]]
    elif source in {"hotpotqa", "2wiki"}:
        paragraphs = [
            {"title": title, "text": " ".join(s.strip() for s in sentences)}
            for title, sentences in raw["context"]
        ]
        titles = {normalized(title) for title, _ in raw["supporting_facts"]}
        supports = [j for j, p in enumerate(paragraphs) if normalized(p["title"]) in titles]
        if {normalized(paragraphs[j]["title"]) for j in supports} != titles:
            raise ValueError("supporting_facts title missing from context")
        hops = []
        entities = [
            entity for subject, _, obj in raw.get("evidences", ()) for entity in (subject, obj)
        ]
    elif source == "unlabeled":
        paragraphs = [{"title": p["title"], "text": p["text"]} for p in raw["paragraphs"]]
        supports, hops, entities = [], [], [p["title"] for p in paragraphs]
    else:
        raise ValueError(f"unsupported QA source {source!r}")
    if not paragraphs or not set(hops) <= set(supports):
        raise ValueError("invalid native paragraphs or decomposition evidence")
    entities.extend(paragraphs[j]["title"] for j in supports)
    entities.extend(raw.get("supporting_entities", []))
    return paragraphs, supports, list(dict.fromkeys(hops)), entities


def _random_indices(n, rng):
    # 稀疏 Fisher–Yates：每题只访问实际抽取的少数候选。
    swaps = {}
    for end in range(n - 1, -1, -1):
        pick = rng.randrange(end + 1)
        value = swaps.get(pick, pick)
        swaps[pick] = swaps.get(end, end)
        yield value


def _expand(qa, wiki, lengths, entities, total, minimum, maximum, rng):
    paras = qa["paragraphs"]
    if total > maximum:
        raise ValueError(f"{qa['id']}: native paragraphs exceed max_tokens")
    target = rng.randint(minimum, maximum)
    allowed = wiki.negative_filter(
        [p["title"] for p in paras], [qa["answer"], *qa["answer_aliases"]], entities
    )
    used = set()
    counts = Counter()

    def ranked_candidates():
        query = " ".join([qa["question"], *entities])
        offset = 0
        for limit in (256, 2048, None):
            ranked = wiki.rank(query, limit=limit)
            yield from islice(ranked, offset, None)
            if limit is None or len(ranked) < limit:
                return
            offset = len(ranked)

    ranked = ranked_candidates()
    uniform = _random_indices(len(wiki.passages), rng)
    while total < target:
        kind = "hard" if counts["hard"] < round((len(used) + 1) / 4) else "random"
        candidates = ranked if kind == "hard" else uniform
        idx = next(
            (
                j
                for j in candidates
                if j not in used and allowed(j) and total + lengths[j] <= maximum
            ),
            None,
        )
        if idx is None:
            if total >= minimum:
                break
            raise ValueError(f"{qa['id']}: insufficient eligible Wikipedia {kind} negatives")
        used.add(idx)
        counts[kind] += 1
        paras.append(wiki.passages[idx])
        total += lengths[idx]
    return total, counts


def build_qa_pool(
    qa_path,
    wikipedia_path,
    output_dir,
    tokenizer,
    source,
    min_tokens=16384,
    max_tokens=32768,
    seed=42,
    dev_ext=False,
    max_paragraph_tokens=512,
    train_pool=None,
    max_per_source=None,
):
    if not 1 <= min_tokens <= max_tokens or not 1 <= max_paragraph_tokens <= 512:
        raise ValueError("invalid QA token budget")
    if max_per_source is not None:
        if max_per_source < 1:
            raise ValueError("max_per_source must be positive")
        if dev_ext:
            raise ValueError("max_per_source is only used for training QA")
    paths = [qa_path] if isinstance(qa_path, (str, Path)) else qa_path
    sources = [source] if isinstance(source, str) else source
    if dev_ext and list(sources) != ["musique"]:
        raise ValueError("dev-ext requires an isolated MuSiQue dev input")
    split = "dev" if dev_ext else "train"
    train_titles, train_ids = set(), set()
    if train_pool is not None:
        if not dev_ext:
            raise ValueError("train_pool is only used for MuSiQue-dev-ext")
        for item in read_rows(train_pool, split="train"):
            train_ids.add(str(item["id"]))
            train_titles.update(normalized(p["title"]) for p in item["paragraphs"])
    lengths_by_title = {}

    def passages():
        for paragraph, length in _wiki_passages(
            wikipedia_path, dev_ext, tokenizer, max_paragraph_tokens, train_titles
        ):
            lengths_by_title.setdefault(paragraph["title"], length)
            yield paragraph

    wiki = BM25(passages())
    lengths = [lengths_by_title[p["title"]] for p in wiki.passages]
    lengths_by_title.clear()
    folder = Path(output_dir)
    # 防止同一输出目录内以 dev-ext 覆盖训练集，反向亦然。
    metadata = folder / "preparation-qa.json"
    separate_output(
        folder / "qa.jsonl", [*paths, wikipedia_path, *([train_pool] if train_pool else [])]
    )
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8"))["split"] != split:
        raise ValueError("train and MuSiQue-dev-ext require different output directories")
    rng = random.Random(seed)
    counts, negatives = Counter(), Counter()
    with atomic_output(folder / "qa.jsonl") as stream:
        for source_index, (path, name) in enumerate(zip(paths, sources, strict=True)):
            rows = read_rows(path, split=split)
            if max_per_source is not None:
                rows = sample_rows(rows, max_per_source, f"{seed}:{source_index}:{name}")
            for raw in rows:
                paragraphs, supports, hops, entities = _native(raw, name)
                native_lengths = [
                    len(tokenizer.encode(paragraph_text(p), add_special_tokens=False))
                    for p in paragraphs
                ]
                qa = {
                    "id": str(raw["id"] if "id" in raw else raw["_id"]),
                    "source": "musique-dev-ext" if dev_ext else name,
                    "split": split,
                    "question": raw["question"],
                    "answer": raw["answer"],
                    "answer_aliases": raw.get("answer_aliases", []),
                    "paragraphs": paragraphs,
                    "native_paragraph_count": len(paragraphs),
                    "supporting_indices": supports,
                    "hop_order": hops,
                }
                if qa["id"] in train_ids:
                    raise ValueError(f"{qa['id']}: dev question also present in training pool")
                qa["token_count"], added = _expand(
                    qa, wiki, lengths, entities, sum(native_lengths), min_tokens, max_tokens, rng
                )
                negatives.update(added)
                counts[name] += 1
                write_row(stream, qa)
    stats = {
        "split": split,
        "qa_inputs": [
            {"source": name, "path": str(path)} for name, path in zip(sources, paths, strict=True)
        ],
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "train_pool": str(train_pool) if train_pool else None,
        "wikipedia": str(wikipedia_path),
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "max_per_source": max_per_source,
        "seed": seed,
        "samples": dict(counts),
        "added_negatives": dict(negatives),
    }
    write_json(metadata, stats)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", required=True, action="append", help="本地 QA 文件，可按来源重复")
    parser.add_argument(
        "--source",
        choices=("musique", "hotpotqa", "2wiki", "unlabeled"),
        required=True,
        action="append",
    )
    parser.add_argument("--wikipedia", required=True, help="含 title、text 的 Wikipedia train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-tokens", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-per-source", type=int, default=None, help="每个 QA 输入的抽样上限")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ext", action="store_true", help="单独构造 MuSiQue-dev-ext")
    parser.add_argument("--train-pool", help="dev-ext 附加去重所用的已构造训练 qa.jsonl")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)
    output = Path(args.output_dir) / "qa.jsonl"
    mode = "dev-ext" if args.dev_ext else "train"
    sources = dict.fromkeys(args.source)
    limit = f" max_per_source={args.max_per_source:,}" if args.max_per_source is not None else ""
    start = time.perf_counter()
    print(f"[qa_pool] mode={mode} sources={','.join(sources)}{limit} -> {output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.model_path).expanduser()), local_files_only=True
    )
    stats = build_qa_pool(
        args.qa,
        args.wikipedia,
        args.output_dir,
        tokenizer,
        args.source,
        args.min_tokens,
        args.max_tokens,
        args.seed,
        args.dev_ext,
        train_pool=args.train_pool,
        max_per_source=args.max_per_source,
    )
    elapsed = time.perf_counter() - start
    samples = " ".join(f"{source}={stats['samples'].get(source, 0):,}" for source in sources)
    negatives = stats["added_negatives"]
    print(
        f"[qa_pool] done: samples({samples}) negatives(hard={negatives.get('hard', 0):,} "
        f"random={negatives.get('random', 0):,}) saved={output} ({elapsed:.1f}s)",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    main()
