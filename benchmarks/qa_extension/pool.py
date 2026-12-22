"""从原生段落集构造带干扰段的 QA 池，按固定策略生成评测正文。"""

from collections import Counter
from contextlib import contextmanager
from hashlib import blake2b
from itertools import islice
import json
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

from benchmarks.io import write_json

from .bm25 import BM25, normalized
from .ordering import (
    paragraph_text, paragraph_token_lengths, qa_paragraph_order, render_ordered_paragraphs,
    reserved_wiki_title,
)


MAX_CONTEXT_TOKENS = 32768
DISPERSION_RATIO = 0.9


def separate_output(output, inputs):
    if Path(output).resolve() in {Path(path).resolve() for path in inputs}:
        raise ValueError("a separate output file is required")


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_qa_rows(path, split=None):
    path = Path(path)
    markers = set(re.split(r"[^a-z0-9]+", path.stem.casefold()))
    if split is not None:
        forbidden = {
            "train": {"test", "validation", "dev"},
            "dev": {"test", "train"},
            "test": {"train", "validation", "dev"},
        }
        if split not in forbidden:
            raise ValueError(f"unknown split: {split!r}")
        if not markers & {"train", "test", "validation", "dev"}:
            markers.add(path.parent.name.casefold())
        if markers & forbidden[split]:
            raise ValueError(f"{path} conflicts with requested {split} split")
    with path.open(encoding="utf-8") as stream:
        # MuSiQue / Wikipedia / FineWeb 使用 JSONL，HotpotQA 与 2Wiki 官方发布 JSON 数组。
        rows = json.load(stream) if path.suffix == ".json" else (json.loads(s) for s in stream)
        for row in rows:
            actual = row.get("split", split)
            if actual == "validation":
                actual = "dev"
            if split is not None and actual != split:
                raise ValueError(f"unexpected {actual!r} split in {path}, expected {split!r}")
            yield row


def sample_rows(rows, limit, seed):
    """水库抽样，返回原始顺序的样本。"""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if not limit:
        return []
    rng = random.Random(seed)
    sample = []
    for i, row in enumerate(rows):
        if i < limit:
            sample.append((i, row))
        elif (pick := rng.randrange(i + 1)) < limit:
            sample[pick] = (i, row)
    return [row for _, row in sorted(sample)]


def wikipedia_row(row):
    source = str(row.get("source", "wikipedia")).casefold()
    if "wiki" not in source or "fineweb" in source or not row["title"].strip():
        raise ValueError("expected a titled Wikipedia source passage")
    return {"title": row["title"].strip(), "text": row["text"].strip()}


def load_wiki_distractors(
    path, tokenizer, max_paragraph_tokens, *, reserved_only=False, excluded_titles=(),
):
    """按标题取预留集或训练集，过滤已归一化的排除标题。"""
    path = Path(path)
    if "fineweb" in path.stem.casefold() or path.parent.name.casefold() == "fineweb":
        raise ValueError("FineWeb is ineligible for the Wikipedia distractor pool")
    compact_cap = min(max_paragraph_tokens, 512)

    def candidates():
        for raw in read_qa_rows(path, split="train"):
            p = wikipedia_row(raw)
            title = normalized(p["title"])
            # 同一文章的其他段落也不能跨 train / dev-ext。
            if reserved_wiki_title(p["title"]) != reserved_only or title in excluded_titles:
                continue
            extended = blake2b(title.encode(), digest_size=1).digest()[0] % 2
            cap = max_paragraph_tokens if extended else compact_cap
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
            lengths = paragraph_token_lengths((p for _, p in trials), tokenizer)
            pending = []
            for (i, p), length in zip(trials, lengths, strict=True):
                if accepted[i] is None:
                    if length > max_paragraph_tokens:
                        pending.append(i)
                        continue
                    caps[i] = max(caps[i], length)
                if length <= caps[i]:
                    accepted[i] = (p, length)
                    pending.append(i)
        yield from (item for item in accepted if item is not None)


def extract_native_qa(raw, source):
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


def load_qa_distractors(
    raw_groups, tokenizer, max_paragraph_tokens, excluded_titles, seed, max_passages,
):
    seen = set(excluded_titles)

    def passages():
        for name, rows in raw_groups:
            for raw in rows:
                paragraphs, _, _, _ = extract_native_qa(raw, name)
                for p in paragraphs:
                    title = normalized(p["title"])
                    if title not in seen and p["text"].strip():
                        seen.add(title)
                        yield p

    rows = passages()
    candidates = []
    while batch := list(islice(rows, 256)):
        lengths = paragraph_token_lengths(batch, tokenizer)
        candidates.extend(
            (p, n) for p, n in zip(batch, lengths, strict=True) if n <= max_paragraph_tokens
        )
    if max_passages and len(candidates) > max_passages:
        return sample_rows(candidates, max_passages, f"{seed}:qa-distractors")
    return candidates


def random_indices(n, rng):
    # 稀疏 Fisher–Yates：每题只访问实际抽取的少数候选。
    swaps = {}
    for end in range(n - 1, -1, -1):
        pick = rng.randrange(end + 1)
        value = swaps.get(pick, pick)
        swaps[pick] = swaps.get(end, end)
        yield value


def expand_qa_sample(
    qa, pool, lengths, entities, native_tokens, min_tokens, max_tokens, rng, relevant_ratio=0.5,
):
    """就地追加完整干扰段，返回总 token 数和两种采样来源的计数。"""
    total = native_tokens
    if not 0 <= relevant_ratio <= 1:
        raise ValueError("relevant_ratio must be between 0 and 1")
    paras = qa["paragraphs"]
    if total > max_tokens:
        raise ValueError(f"{qa['id']}: native paragraphs exceed max_tokens")
    target = rng.randint(min_tokens, max_tokens)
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

    streams = {"relevant": ranked_candidates(), "random": random_indices(len(pool.passages), rng)}
    while total < target:
        kinds = (
            ("relevant", "random") if counts["relevant"] < round((len(used) + 1) * relevant_ratio)
            else ("random", "relevant")
        )
        for kind in kinds:
            idx = next((
                j for j in streams[kind]
                if j not in used and allowed(j) and total + lengths[j] <= max_tokens
            ), None)
            if idx is not None:
                break
        else:
            if total >= min_tokens:
                break
            raise ValueError(f"{qa['id']}: insufficient eligible distractor passages")
        used.add(idx)
        counts[kind] += 1
        paras.append(pool.passages[idx])
        total += lengths[idx]
    return total, counts


def build_extended_qa_pool(
    qa_path,
    wikipedia_path,
    output_dir,
    tokenizer,
    source,
    min_tokens=16384,
    max_tokens=MAX_CONTEXT_TOKENS,
    seed=42,
    split="train",
    reserved_wiki=False,
    max_paragraph_tokens=2048,
    excluded_pools=(),
    max_per_source=None,
    relevant_ratio=0.5,
    include_qa_distractors=True,
    row_filter=None,
    filter_stats=None,
):
    """先建立全量同划分干扰池，再按输入顺序筛题、扩长并写入段落池。

    row_filter(rows, source_seed) 可接管每个输入的筛选与配额，统计随 filter_stats 落盘。
    """
    if not 1 <= min_tokens <= max_tokens:
        raise ValueError("invalid QA token budget")
    if not 1 <= max_paragraph_tokens <= max_tokens:
        raise ValueError("expected 1 <= max_paragraph_tokens <= max_tokens")
    if not 0 <= relevant_ratio <= 1:
        raise ValueError("relevant_ratio must be between 0 and 1")
    if max_per_source is not None and max_per_source < 1:
        raise ValueError("max_per_source must be positive")
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"unknown split: {split!r}")
    paths = [qa_path] if isinstance(qa_path, (str, Path)) else list(qa_path)
    sources = [source] if isinstance(source, str) else list(source)
    inputs = list(zip(paths, sources, strict=True))
    folder = Path(output_dir)
    output = folder / ("all.jsonl" if split == "train" else f"{split}.jsonl")
    metadata = folder / "preparation.json"
    for target in (output, metadata):
        separate_output(target, [*paths, wikipedia_path, *excluded_pools])
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8"))["split"] != split:
        raise ValueError("train and MuSiQue-dev-ext require different output directories")

    excluded_titles, excluded_ids = set(), set()
    for pool_path in excluded_pools:
        for item in read_qa_rows(pool_path):
            excluded_ids.add(str(item["id"]))
            excluded_titles.update(normalized(p["title"]) for p in item["paragraphs"])
    raw_groups = [(name, list(read_qa_rows(path, split=split))) for path, name in inputs]
    wikipedia = {}
    for p, length in load_wiki_distractors(
        wikipedia_path, tokenizer, max_paragraph_tokens,
        reserved_only=reserved_wiki, excluded_titles=excluded_titles,
    ):
        wikipedia.setdefault(normalized(p["title"]), (p, length))
    qa_distractors = load_qa_distractors(
        raw_groups, tokenizer, max_paragraph_tokens, excluded_titles | wikipedia.keys(),
        seed, len(wikipedia),
    ) if include_qa_distractors else []

    for source_index, (name, rows) in enumerate(raw_groups):
        source_seed = f"{seed}:{source_index}:{name}"
        if row_filter is not None:
            rows = row_filter(rows, source_seed)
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
                paragraphs, supports, hops, entities = extract_native_qa(raw, name)
                native_lengths = [
                    len(tokenizer.encode(paragraph_text(p), add_special_tokens=False))
                    for p in paragraphs
                ]
                qa = {
                    "id": str(raw["id"] if "id" in raw else raw["_id"]),
                    "source": name if split == "train" else f"{name}-{split}-ext",
                    "split": split,
                    "question": raw["question"],
                    "answer": raw["answer"],
                    "answer_aliases": raw.get("answer_aliases", []),
                    "paragraphs": paragraphs,
                    "native_paragraph_count": len(paragraphs),
                    "supporting_indices": supports,
                    "hop_order": hops,
                }
                if qa["id"] in excluded_ids:
                    raise ValueError(f"{qa['id']}: dev question also present in training pool")
                qa["token_count"], added = expand_qa_sample(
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
        "train_pool": [str(p) for p in excluded_pools],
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
        **(filter_stats or {}),
    }
    write_json(metadata, stats)
    return stats


def materialize_extended_rows(
    rows, tokenizer, *, max_tokens=MAX_CONTEXT_TOKENS, seed=42,
    dispersion_ratio=DISPERSION_RATIO, max_chunk_tokens=512,
):
    """按分卡前的零基行号确定种子，独立评估每题的 multihop_index 均为 0。"""
    for index, row in enumerate(rows):
        order = qa_paragraph_order(
            row, tokenizer, max_tokens, seed + index, dispersion_ratio,
            max_chunk_tokens=max_chunk_tokens,
        )
        context, _, supporting_spans = render_ordered_paragraphs(
            row["paragraphs"], order, row["supporting_indices"],
        )
        yield {
            "id": row["id"],
            "source": row["source"],
            "split": row["split"],
            "question": row["question"],
            "context": context,
            "answer": row["answer"],
            "answer_aliases": row["answer_aliases"],
            "supporting_spans": [list(span) for span in supporting_spans],
        }
