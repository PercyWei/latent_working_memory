"""从 SQuAD v1.1/v2.0 dev 和 Wikipedia 构造按文章分折的 SQuAD-Ext-100K 题池。"""

import argparse
from collections import Counter, defaultdict, deque
from itertools import batched, islice
import json
import math
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

from transformers import AutoTokenizer

from benchmarks.io import write_json
from benchmarks.qa_extension import (
    BM25, atomic_output, load_wiki_distractors, normalized, paragraph_token_lengths,
    random_indices, separate_output, write_row,
)


def _questions(paragraph, seen):
    context = paragraph["context"]
    for qa in paragraph["qas"]:
        if qa.get("is_impossible"):
            continue
        question = qa["question"].strip()
        key = normalized(question)
        if not key or key in seen:
            continue
        # 同一归一化形式仅保留首个标注及其原始字符偏移。
        answers = {}
        for span in qa["answers"]:
            if span["text"].strip():
                answers.setdefault(normalized(span["text"]), span)
        if not answers:
            continue
        primary, *aliases = answers.values()
        answer, start = primary["text"], primary["answer_start"]
        phrase = normalized(answer)
        if (len(phrase) < 2 or phrase in {"yes", "no"} or len(answer.split()) > 12
                or (start >= 0 and context[start:start + len(answer)] != answer)):
            continue
        seen.add(key)
        yield {
            "id": f"squad_{qa['id']}", "question": question, "answer": answer,
            "answer_aliases": [span["text"] for span in aliases],
        }


def _read_squad(path, tokenizer, max_paragraph_tokens):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    version = data.get("version")
    if version not in {"1.1", "v2.0"} or not data.get("data"):
        raise ValueError(f"{path}: expected nonempty SQuAD v1.1 or v2.0 dev data, got {version!r}")
    candidates, sections = defaultdict(list), []
    seen = set()
    for article in data["data"]:
        title = article["title"].replace("_", " ").strip()
        article_key = normalized(title)
        paragraphs = article["paragraphs"]
        golds = [{"title": title, "text": p["context"]} for p in paragraphs]
        lengths = paragraph_token_lengths(golds, tokenizer)
        for p_idx, (p, gold, length) in enumerate(zip(paragraphs, golds, lengths, strict=True)):
            sections.append({
                "title": f"{title} (Section {p_idx})", "text": gold["text"],
                "article_key": article_key,
            })
            if length >= max_paragraph_tokens:
                continue
            questions = list(_questions(p, seen))
            if questions:
                gold["tokens"] = length
                candidates[title].append((p_idx, gold, questions))
    return candidates, sections, version


def _select(candidates, args, rng):
    titles = sorted(candidates)
    rng.shuffle(titles)
    mid = (len(titles) + 1) // 2
    folds = {0: titles[:mid], 1: titles[mid:]}
    if not folds[1] or set(map(normalized, folds[0])) & set(map(normalized, folds[1])):
        raise ValueError("expected two nonempty SQuAD folds with disjoint articles")

    selected, used = [], set()
    for fold, articles in folds.items():
        n = (args.num_answerable + 1 - fold) // 2
        guards = (args.num_guards + 1 - fold) // 2
        depths = [round(0.1 + 0.8 * (i + 0.5) / n, 4) for i in range(n)]
        random.Random(f"{args.seed}:depth:{fold}").shuffle(depths)
        active = deque(articles)
        for title in articles:
            rng.shuffle(candidates[title])
        # 两个 cohort 共享同一轮转队列，每次取走整个段落，只抽其中一问。
        for i in range(n + guards):
            if not active:
                raise ValueError(
                    f"fold {fold}: need {n + guards} unique eligible paragraphs, found {i}"
                )
            title = active.popleft()
            p_idx, gold, questions = candidates[title].pop()
            if candidates[title]:
                active.append(title)
            paragraph_key = (normalized(title), p_idx)
            if paragraph_key in used:
                raise ValueError(f"duplicate SQuAD paragraph: {paragraph_key}")
            used.add(paragraph_key)
            qa = rng.choice(questions)
            row = {
                **qa, "source": "squad-ext-100k", "split": "dev", "article_title": title,
                "fold": fold, "cohort": "answerable" if i < n else "guard",
                "evidence_depth": depths[i] if i < n else None,
                "gold_paragraph": gold if i < n else None,
            }
            if i >= n:
                row.update(
                    id=qa["id"] + "_abs", answer="No information available.", answer_aliases=[],
                    removed_answer=qa["answer"], removed_aliases=qa["answer_aliases"],
                )
            selected.append(row)
    if (len({row["id"] for row in selected}) != len(selected)
            or len({normalized(row["question"]) for row in selected}) != len(selected)):
        raise ValueError("duplicate SQuAD question ID or normalized question")
    return selected, folds


def _passages(args, tokenizer, sections):
    wiki_titles = set()
    for p, length in load_wiki_distractors(
        args.wikipedia_path, tokenizer, args.max_paragraph_tokens, reserved_only=args.reserved_wiki,
    ):
        key = normalized(p["title"])
        if key not in wiki_titles:
            wiki_titles.add(key)
            yield {**p, "article_key": key, "origin": "wiki", "tokens": length}
    # Section 标题也计入预算，不能复用原始证据段的长度。
    remaining = (p for p in sections if p["article_key"] not in wiki_titles)
    for batch in batched(remaining, 256):
        for p, length in zip(batch, paragraph_token_lengths(batch, tokenizer), strict=True):
            if length <= args.max_paragraph_tokens:
                yield {**p, "origin": "squad", "tokens": length}


class _DistractorPool:
    def __init__(self, passages):
        self.bm25 = BM25(passages, filter_title_answers=True)
        # BM25 会再次按展示标题去重，所有下标均以最终索引为准。
        accepted = self.bm25.passages
        self.article_keys = [p.pop("article_key") for p in accepted]
        self.lengths = [p.pop("tokens") for p in accepted]
        self.origins = [p.pop("origin") for p in accepted]
        self.raw_lower = [f"{p['title']}\n{p['text']}".casefold() for p in accepted]
        self.stats = Counter(self.origins, wiki=0, squad=0)

    def _ranked(self, query):
        offset = 0
        for limit in (512, 4096, None):
            ranked = self.bm25.rank(query, limit=limit)
            yield from islice(ranked, offset, None)
            if limit is None or len(ranked) < limit:
                return
            offset = len(ranked)

    def expand(self, row, args, rng):
        target = rng.randint(args.min_tokens, args.max_tokens)
        title = row["article_title"]
        article_key = normalized(title)
        if row["cohort"] == "answerable":
            total = row["gold_paragraph"]["tokens"]
            answers = [row["answer"], *row["answer_aliases"]]
        else:
            total = 0
            answers = [row["removed_answer"], *row["removed_aliases"]]
        base_allowed = self.bm25.negative_filter([title], answers)
        phrases = [normalized(a) for a in answers]
        patterns = [r"\W+".join(map(re.escape, phrase.split())) for phrase in phrases if phrase]
        leak = re.compile(r"(?<![a-z0-9])(?:" + "|".join(patterns) + r")(?![a-z0-9])")

        def allowed(j):
            return (self.article_keys[j] != article_key and base_allowed(j)
                    and not leak.search(self.raw_lower[j]))

        streams = {
            "relevant": self._ranked(f"{row['question']} {title}"),
            "random": random_indices(len(self.bm25.passages), rng),
        }
        selected, used = [], set()
        counts = Counter(relevant=0, random=0)
        while total < target:
            quota = round((len(selected) + 1) * args.relevant_ratio)
            kinds = ("relevant", "random") if counts["relevant"] < quota else ("random", "relevant")
            for kind in kinds:
                idx = next((
                    j for j in streams[kind]
                    if j not in used and total + self.lengths[j] <= args.max_tokens and allowed(j)
                ), None)
                if idx is not None:
                    break
            else:
                if total >= args.min_tokens:
                    break
                available = Counter(self.origins[j] for j in used)
                raise ValueError(
                    f"{row['id']}: available_tokens={total} < min_tokens={args.min_tokens}, "
                    f"wiki={available['wiki']}/{self.stats['wiki']}, "
                    f"squad={available['squad']}/{self.stats['squad']}"
                )
            used.add(idx)
            counts[kind] += 1
            length = self.lengths[idx]
            selected.append({**self.bm25.passages[idx], "tokens": length, "kind": kind})
            total += length
        row.update(distractor_paragraphs=selected, total_tokens=total)
        return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--squad-path", type=Path, default=Path(
        "data/raw/ruler-v1-source/scripts/data/synthetic/json/squad.json"
    ))
    parser.add_argument("--wikipedia-path", type=Path, default=Path("data/v3-3-1/sources/wikipedia.jsonl"))
    parser.add_argument("--model-path", type=Path, default=Path("~/models/Qwen3-4B-Instruct-2507"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/v3-3/exploration/squad-ext-100k"))
    parser.add_argument("--num-answerable", type=int, default=150)
    parser.add_argument("--num-guards", type=int, default=50)
    parser.add_argument("--min-tokens", type=int, default=100000)
    parser.add_argument("--max-tokens", type=int, default=108000)
    parser.add_argument("--max-paragraph-tokens", type=int, default=2048)
    parser.add_argument("--relevant-ratio", type=float, default=0.5)
    parser.add_argument("--reserved-wiki", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.num_answerable < 1 or args.num_guards < 0:
        parser.error("expected num_answerable >= 1 and num_guards >= 0")
    if not 1 <= args.max_paragraph_tokens <= args.min_tokens <= args.max_tokens:
        parser.error("expected 1 <= max_paragraph_tokens <= min_tokens <= max_tokens")
    if not 0 <= args.relevant_ratio <= 1:
        parser.error("relevant_ratio must be between 0 and 1")

    started = perf_counter()
    args.squad_path = args.squad_path.expanduser()
    args.wikipedia_path = args.wikipedia_path.expanduser()
    args.model_path = args.model_path.expanduser()
    output = args.output_dir.expanduser()
    for name in ("pool.jsonl", "preparation.json"):
        separate_output(output / name, [args.squad_path, args.wikipedia_path])
    print(f"[squad-ext] squad={args.squad_path} wikipedia={args.wikipedia_path} "
          f"tokenizer={args.model_path} -> {output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    candidates, sections, squad_version = _read_squad(args.squad_path, tokenizer, args.max_paragraph_tokens)
    rng = random.Random(args.seed)
    rows, folds = _select(candidates, args, rng)
    pool = _DistractorPool(_passages(args, tokenizer, sections))
    print(f"[squad-ext] distractors={dict(pool.stats)} questions={len(rows)}", flush=True)
    totals, added = [], Counter()
    with atomic_output(output / "pool.jsonl") as stream:
        for i, row in enumerate(rows, 1):
            added.update(pool.expand(row, args, rng))
            write_row(stream, row)
            totals.append(row["total_tokens"])
            if i % 25 == 0:
                print(f"[squad-ext] {i}/{len(rows)} | elapsed={perf_counter() - started:.1f}s",
                      flush=True)
    totals.sort()
    token_stats = {
        "min": totals[0], "median": median(totals), "p90": totals[math.ceil(0.9 * len(totals)) - 1],
        "max": totals[-1],
    }
    counts = {"answerable": args.num_answerable, "guard": args.num_guards}
    write_json(output / "preparation.json", {
        "squad_path": str(args.squad_path), "squad_version": squad_version,
        "wikipedia_path": str(args.wikipedia_path),
        "tokenizer": str(args.model_path), "seed": args.seed, "reserved_wiki": args.reserved_wiki,
        "min_tokens": args.min_tokens, "max_tokens": args.max_tokens,
        "max_paragraph_tokens": args.max_paragraph_tokens, "relevant_ratio": args.relevant_ratio,
        "counts": counts, "folds": folds, "pool_stats": pool.stats, "added_distractors": added,
        "token_stats": token_stats,
    })
    print(f"[squad-ext] {counts} tokens={token_stats} -> {output} "
          f"elapsed={perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
