"""保留原生段落标注，用高相关干扰段和随机干扰段扩长 QA。"""

import argparse
from collections import Counter
from collections.abc import Sequence
from hashlib import blake2b
from itertools import islice
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

from transformers import AutoTokenizer

from latent_working_memory.v3_1_1.io import write_json

from ..config import DEFAULT_MODEL_PATH
from . import parametric_filter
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


def _token_lengths(paragraphs, tokenizer):
    ids = tokenizer([paragraph_text(p) for p in paragraphs], add_special_tokens=False)["input_ids"]
    return map(len, ids)


def _wiki_passages(path, dev_ext, tokenizer, limit, train_titles):
    path = Path(path)
    if "fineweb" in path.stem.casefold() or path.parent.name.casefold() == "fineweb":
        raise ValueError("FineWeb is ineligible for the Wikipedia distractor pool")
    compact_cap = min(limit, 512)

    def candidates():
        for raw in read_rows(path, split="train"):
            p = wikipedia_row(raw)
            title = normalized(p["title"])
            # 同一文章的其他段落也不能跨 train / dev-ext。
            if reserved_wiki_title(p["title"]) != dev_ext or title in train_titles:
                continue
            cap = limit if blake2b(title.encode(), digest_size=1).digest()[0] % 2 else compact_cap
            lines = islice((text for line in p["text"].splitlines() if (text := line.strip())), 32)
            yield p["title"], lines, cap

    rows = candidates()
    while batch := list(islice(rows, 256)):
        accepted = [None] * len(batch)
        pending = range(len(batch))
        caps = [cap for _, _, cap in batch]
        while pending:
            trials = []
            for i in pending:
                title, lines, _ = batch[i]
                if (line := next(lines, None)) is not None:
                    text = line if accepted[i] is None else accepted[i][0]["text"] + "\n\n" + line
                    trials.append((i, {"title": title, "text": text}))
            if not trials:
                break
            # 直接批量编码拼接结果，计入标题、分隔符和分词边界的开销。
            lengths = _token_lengths((p for _, p in trials), tokenizer)
            pending = []
            for (i, p), length in zip(trials, lengths, strict=True):
                if accepted[i] is None:
                    if length > limit:
                        pending.append(i)
                        continue
                    caps[i] = max(caps[i], length)
                if length <= caps[i]:
                    accepted[i] = (p, length)
                    pending.append(i)
        yield from (item for item in accepted if item is not None)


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


def _qa_distractor_passages(raw_groups, tokenizer, limit, excluded_titles, seed, max_passages):
    seen = set(excluded_titles)

    def passages():
        for name, rows in raw_groups:
            for raw in rows:
                paragraphs, _, _, _ = _native(raw, name)
                for p in paragraphs:
                    title = normalized(p["title"])
                    if title not in seen and p["text"].strip():
                        seen.add(title)
                        yield p

    rows = passages()
    candidates = []
    while batch := list(islice(rows, 256)):
        lengths = _token_lengths(batch, tokenizer)
        candidates.extend((p, n) for p, n in zip(batch, lengths, strict=True) if n <= limit)
    if max_passages and len(candidates) > max_passages:
        return sample_rows(candidates, max_passages, f"{seed}:qa-distractors")
    return candidates


def _random_indices(n, rng):
    # 稀疏 Fisher–Yates：每题只访问实际抽取的少数候选。
    swaps = {}
    for end in range(n - 1, -1, -1):
        pick = rng.randrange(end + 1)
        value = swaps.get(pick, pick)
        swaps[pick] = swaps.get(end, end)
        yield value


def _expand(qa, pool, lengths, entities, total, minimum, maximum, rng, relevant_ratio=0.5):
    if not 0 <= relevant_ratio <= 1:
        raise ValueError("relevant_ratio must be between 0 and 1")
    paras = qa["paragraphs"]
    if total > maximum:
        raise ValueError(f"{qa['id']}: native paragraphs exceed max_tokens")
    target = rng.randint(minimum, maximum)
    allowed = pool.negative_filter(
        [p["title"] for p in paras], [qa["answer"], *qa["answer_aliases"]]
    )
    used = set()
    counts = {"relevant": 0, "random": 0}

    def ranked_candidates():
        query = " ".join([qa["question"], *entities])
        offset = 0
        for limit in (256, 2048, None):
            ranked = pool.rank(query, limit=limit)
            yield from islice(ranked, offset, None)
            if limit is None or len(ranked) < limit:
                return
            offset = len(ranked)

    streams = {"relevant": ranked_candidates(), "random": _random_indices(len(pool.passages), rng)}
    while total < target:
        kinds = (
            ("relevant", "random") if counts["relevant"] < round((len(used) + 1) * relevant_ratio)
            else ("random", "relevant")
        )
        for kind in kinds:
            idx = next((
                j for j in streams[kind]
                if j not in used and allowed(j) and total + lengths[j] <= maximum
            ), None)
            if idx is not None:
                break
        else:
            if total >= minimum:
                break
            raise ValueError(f"{qa['id']}: insufficient eligible distractor passages")
        used.add(idx)
        counts[kind] += 1
        paras.append(pool.passages[idx])
        total += lengths[idx]
    return total, counts


def _filter_source(rows, seed, max_keep, model, tokenizer, model_path, device, batch_size, max_new_tokens):
    order = list(range(len(rows)))
    if max_keep is not None:
        random.Random(seed).shuffle(order)
    # 子进程按候选顺序截断配额，写出 QA 时再恢复来源行序。
    records = [
        {
            "index": i, "question": row["question"],
            "references": [row["answer"], *row.get("answer_aliases", [])],
        }
        for i, row in enumerate(rows[j] for j in order)
    ]
    if model is not None:
        kept, stats = parametric_filter.filter_parametric_records(
            records, model, tokenizer, batch_size=batch_size, max_new_tokens=max_new_tokens,
            max_keep=max_keep,
        )
        indices = [r["index"] for r in kept]
    else:
        with TemporaryDirectory(prefix="lwm-parametric-") as temp:
            input_path, output_path = Path(temp) / "candidates.jsonl", Path(temp) / "result.json"
            with input_path.open("w", encoding="utf-8") as stream:
                for record in records:
                    write_row(stream, record)
            args = [
                "--input", str(input_path), "--output", str(output_path), "--model-path", str(model_path),
                "--device", str(device), "--batch-size", str(batch_size),
                "--max-new-tokens", str(max_new_tokens),
            ]
            if max_keep is not None:
                args.extend(("--max-keep", str(max_keep)))
            parametric_filter.main(args)
            result = json.loads(output_path.read_text(encoding="utf-8"))
        indices, stats = result["kept_indices"], result["stats"]
    return [rows[i] for i in sorted(order[j] for j in indices)], stats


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
    max_paragraph_tokens=2048,
    train_pool: str | Path | Sequence[str | Path] | None = None,
    max_per_source=None,
    relevant_ratio=0.5,
    include_qa_distractors=True,
    filter_parametric=False,
    filter_model=None,
    filter_batch_size=64,
    filter_max_new_tokens=32,
    model_path=DEFAULT_MODEL_PATH,
    device="cuda",
):
    if dev_ext and filter_parametric:
        raise ValueError("parametric filtering is forbidden for dev-ext")
    if not 1 <= min_tokens <= max_tokens:
        raise ValueError("invalid QA token budget")
    if not 1 <= max_paragraph_tokens <= max_tokens:
        raise ValueError("expected 1 <= max_paragraph_tokens <= max_tokens")
    if not 0 <= relevant_ratio <= 1:
        raise ValueError("relevant_ratio must be between 0 and 1")
    if max_per_source is not None:
        if max_per_source < 1:
            raise ValueError("max_per_source must be positive")
        if dev_ext:
            raise ValueError("max_per_source is only used for training QA")
    paths = [qa_path] if isinstance(qa_path, (str, Path)) else list(qa_path)
    sources = [source] if isinstance(source, str) else list(source)
    inputs = list(zip(paths, sources, strict=True))
    if dev_ext and sources != ["musique"]:
        raise ValueError("dev-ext requires an isolated MuSiQue dev input")
    train_pools = (train_pool,) if isinstance(train_pool, (str, Path)) else train_pool or ()
    if train_pools and not dev_ext:
        raise ValueError("train_pool is only used for MuSiQue-dev-ext")
    split = "dev" if dev_ext else "train"
    folder = Path(output_dir)
    output = folder / ("dev.jsonl" if dev_ext else "all.jsonl")
    # Gold QA 与 MuSiQue-dev-ext 分别保留各自的准备记录。
    metadata = folder / "preparation.json"
    separate_output(output, [*paths, wikipedia_path, *train_pools])
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8"))["split"] != split:
        raise ValueError("train and MuSiQue-dev-ext require different output directories")
    train_titles, train_ids = set(), set()
    for pool_path in train_pools:
        for item in read_rows(pool_path):
            train_ids.add(str(item["id"]))
            train_titles.update(normalized(p["title"]) for p in item["paragraphs"])
    raw_groups = [(name, list(read_rows(path, split=split))) for path, name in inputs]
    wikipedia = {}
    for p, length in _wiki_passages(wikipedia_path, dev_ext, tokenizer, max_paragraph_tokens, train_titles):
        wikipedia.setdefault(normalized(p["title"]), (p, length))
    qa_distractors = _qa_distractor_passages(
        raw_groups, tokenizer, max_paragraph_tokens, train_titles | wikipedia.keys(), seed, len(wikipedia),
    ) if include_qa_distractors else []

    parametric_stats = Counter(evaluated=0, kept=0, filtered=0) if filter_parametric else None
    for source_index, (name, rows) in enumerate(raw_groups):
        source_seed = f"{seed}:{source_index}:{name}"
        if parametric_stats is not None:
            rows, filtered = _filter_source(
                rows, f"{source_seed}:parametric", max_per_source, filter_model, tokenizer,
                model_path, device, filter_batch_size, filter_max_new_tokens,
            )
            parametric_stats.update(filtered)
        elif max_per_source is not None:
            rows = sample_rows(rows, max_per_source, source_seed)
        raw_groups[source_index] = (name, rows)

    distractors = [*wikipedia.values(), *qa_distractors]
    pool = BM25(p for p, _ in distractors)
    lengths = [length for _, length in distractors]
    rng = random.Random(seed)
    counts, added_distractors = Counter(), Counter(relevant=0, random=0)
    with atomic_output(output) as stream:
        for name, rows in raw_groups:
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
                    qa, pool, lengths, entities, sum(native_lengths), min_tokens, max_tokens, rng,
                    relevant_ratio,
                )
                added_distractors.update(added)
                counts[name] += 1
                write_row(stream, qa)
    stats = {
        "split": split,
        "qa_inputs": [{"source": name, "path": str(path)} for path, name in inputs],
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "train_pool": [str(p) for p in train_pools],
        "wikipedia": str(wikipedia_path),
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "max_paragraph_tokens": max_paragraph_tokens,
        "max_per_source": max_per_source,
        "relevant_ratio": relevant_ratio,
        "include_qa_distractors": include_qa_distractors,
        "seed": seed,
        "samples": dict(counts),
        "distractor_pool": {"wikipedia": len(wikipedia), "qa": len(qa_distractors)},
        "added_distractors": dict(added_distractors),
        "parametric_filter": None if parametric_stats is None else dict(parametric_stats),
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
    parser.add_argument("--max-paragraph-tokens", type=int, default=2048)
    parser.add_argument("--max-per-source", type=int, default=None, help="每个 QA 输入的抽样上限")
    parser.add_argument("--relevant-ratio", type=float, default=0.5)
    parser.add_argument("--no-qa-distractors", action="store_true", help="不混入同 split QA 干扰段")
    parser.add_argument("--filter-parametric", action="store_true", help="过滤基座模型可裸答的训练题")
    parser.add_argument("--filter-batch-size", type=int, default=64)
    parser.add_argument("--filter-max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ext", action="store_true", help="单独构造 MuSiQue-dev-ext")
    parser.add_argument("--train-pool", action="append", help="dev-ext 去重所用的 Gold QA 文件，可重复")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda", help="裸答过滤设备")
    args = parser.parse_args(argv)
    if args.dev_ext and args.filter_parametric:
        raise ValueError("parametric filtering is forbidden for dev-ext")
    output = Path(args.output_dir) / ("dev.jsonl" if args.dev_ext else "all.jsonl")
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
        max_paragraph_tokens=args.max_paragraph_tokens,
        train_pool=args.train_pool,
        max_per_source=args.max_per_source,
        relevant_ratio=args.relevant_ratio,
        include_qa_distractors=not args.no_qa_distractors,
        filter_parametric=args.filter_parametric,
        filter_batch_size=args.filter_batch_size,
        filter_max_new_tokens=args.filter_max_new_tokens,
        model_path=args.model_path,
        device=args.device,
    )
    elapsed = time.perf_counter() - start
    samples = " ".join(f"{source}={stats['samples'].get(source, 0):,}" for source in sources)
    distractors = stats["added_distractors"]
    pool = stats["distractor_pool"]
    parametric = stats["parametric_filter"]
    filtered = "" if parametric is None else (
        f" parametric(kept={parametric['kept']:,}/{parametric['evaluated']:,} "
        f"filtered={parametric['filtered']:,})"
    )
    print(
        f"[qa_pool] done: samples({samples}) pool(wikipedia={pool['wikipedia']:,} qa={pool['qa']:,}) "
        f"distractors(relevant={distractors['relevant']:,} random={distractors['random']:,})"
        f"{filtered} saved={output} ({elapsed:.1f}s)",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    main()
