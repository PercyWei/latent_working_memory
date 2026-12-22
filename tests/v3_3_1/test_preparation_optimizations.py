from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from itertools import count, islice
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from benchmarks.qa_extension import (
    BM25, atomic_output, expand_qa_sample, load_wiki_distractors, normalized, paragraph_text,
    read_qa_rows, reserved_wiki_title, sample_rows, wikipedia_row, write_row,
)
from benchmarks.qa_extension import pool as extension_pool
from latent_working_memory.v3_3_1 import (
    ComputeConfig, ExperimentConfig, MemoryCoupledLatentLoopModel, StageAObjectiveConfig, TrainingConfig,
    TrainingDataConfig, config_to_dict,
)
from latent_working_memory.v3_3_1.preparation import (
    _distributed, corpus, ecot, expand_gain, parametric_filter, qa_pool, stage0,
)
from latent_working_memory.v3_3_1.training.data import MixedSampleCursor
from latent_working_memory.v3_3_1.training.pools import SamplePool
import test_training_pipeline
from test_training_pipeline import local_model_config


local_model = test_training_pipeline.local_model


def _write_rows(path, rows):
    with atomic_output(path) as stream:
        for row in rows:
            write_row(stream, row)


def _byte_tokenizer(texts, add_special_tokens):
    assert not add_special_tokens
    return {"input_ids": [text.encode() for text in texts]}


def _write_shards(directory, rows):
    nested = directory / "nested"
    nested.mkdir(parents=True)
    midpoint = (len(rows) + 1) // 2
    for i, shard in enumerate((rows[:midpoint], rows[midpoint:])):
        if shard:
            pq.write_table(pa.Table.from_pylist(shard), nested / f"shard-{i}.parquet")


def _wiki_titles(prefix, size, reserved=False):
    titles = (f"{prefix} article {i}" for i in count())
    return islice((title for title in titles if reserved_wiki_title(title) == reserved), size)


def _stage0_text(sizes):
    return "\n\n".join(f"Paragraph {i}.".ljust(size, "x") for i, size in enumerate(sizes))


@pytest.fixture
def stage0_shards(tmp_path):
    fineweb_dir = tmp_path / "data/raw/fineweb"
    wikipedia_dir = tmp_path / "data/raw/wikipedia-en-20231101"
    low, middle, high = (800, 1700), (2300, 2700), (3400, 3600, 2300)
    fineweb = [
        {"id": f"<urn:uuid:{i:04d}>", "text": _stage0_text(sizes)}
        for i, sizes in enumerate([low] * 340 + [middle] * 62 + [high] * 74)
    ]
    wikipedia = []
    for reserved, sizes in (
        (False, [low] * 80 + [middle] * 33 + [high] * 35),
        (True, [low] * 15 + [middle] * 13 + [high] * 14),
    ):
        titles = _wiki_titles(f"Wiki {reserved}", len(sizes), reserved)
        wikipedia.extend(
            {"id": title, "title": title, "text": _stage0_text(parts)}
            for title, parts in zip(titles, sizes, strict=True)
        )
    _write_shards(fineweb_dir, fineweb)
    _write_shards(wikipedia_dir, wikipedia)
    return fineweb_dir, wikipedia_dir, {"fineweb": fineweb, "wikipedia": wikipedia}


def _assert_stage0_buckets(rows, stats, expected):
    labels = ("2048-4095", "4096-6143", "6144-8192")
    assert stats["samples"] == {source: sum(counts) for source, counts in expected.items()}
    assert Counter(row["source"] for row in rows) == stats["samples"]
    for source, counts in expected.items():
        buckets = [
            bisect_right((4096, 6144), row["token_count"]) for row in rows if row["source"] == source
        ]
        assert buckets == sorted(buckets)
        assert tuple(buckets.count(i) for i in range(len(labels))) == counts
        assert stats["buckets"][source] == dict(zip(labels, counts, strict=True))


def test_stage0_corpus_balances_skewed_shards_and_keeps_first_prefix(tmp_path, stage0_shards):
    fineweb, wikipedia, documents = stage0_shards
    output = tmp_path / "lm"
    args = (fineweb, wikipedia, output, _byte_tokenizer)
    stats = stage0.build_stage0_corpus(*args, fineweb_samples=140, wikipedia_samples=60, seed=7)
    lm_path = output / "all.jsonl"
    rows = list(read_qa_rows(lm_path, split="train"))
    _assert_stage0_buckets(rows, stats, {"fineweb": (35, 49, 56), "wikipedia": (15, 21, 24)})
    assert json.loads((output / "preparation-train.json").read_text()) == stats | {
        "bucket_edges": [4096, 6144], "bucket_ratios": [0.25, 0.35, 0.40],
    }
    assert stats["min_chars"] == int(2048 * 0.7)
    assert len({row["id"] for row in rows}) == len(rows)
    originals = {
        f"{source}:{doc['id']}:0": doc["text"].split("\n\n")
        for source, docs in documents.items() for doc in docs
    }
    for row in rows:
        title = row["title"]
        assert not title or not reserved_wiki_title(title)
        paragraphs = row["paragraphs"]
        original = originals[row["id"]]
        assert paragraphs and paragraphs == original[:len(paragraphs)]
        count = sum(len(p.encode()) + 2 for p in paragraphs)
        count += len(f"[{title}]\n".encode()) if title else 0
        assert 2048 <= row["token_count"] == count <= 8192
        if len(paragraphs) < len(original):
            assert count + len(original[len(paragraphs)].encode()) + 2 > 8192

    saved = lm_path.read_bytes()
    stage0.build_stage0_corpus(*args, fineweb_samples=140, wikipedia_samples=60, seed=7)
    assert lm_path.read_bytes() == saved
    stage0.build_stage0_corpus(*args, fineweb_samples=140, wikipedia_samples=60, seed=8)
    assert lm_path.read_bytes() != saved


@pytest.mark.parametrize("mode", ["parquet", "jsonl"])
def test_stage0_cli_excludes_titles_from_qa_formats(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(stage0.AutoTokenizer, "from_pretrained", lambda *_, **__: _byte_tokenizer)
    titles = list(_wiki_titles("Evaluation", 4))
    rows = [
        {"id": str(i), "title": title, "text": _stage0_text((60,))}
        for i, title in enumerate(titles)
    ]
    musique = tmp_path / "musique-dev.jsonl"
    hotpot = tmp_path / "hotpot-dev.json"
    top_level = tmp_path / "titles.jsonl"
    _write_rows(musique, [{"paragraphs": [{"title": f" {titles[0].upper()} "}, 0, {}]}])
    hotpot.write_text(json.dumps([{"context": [[titles[1].upper(), ["A sentence."]]]}]))
    _write_rows(top_level, [{"title": titles[2]}, {"title": " "}, {"title": titles[0]}])

    output = tmp_path / "output"
    args = ["--output-dir", str(output), "--min-tokens", "16", "--max-tokens", "128"]
    for path in (musique, hotpot, top_level):
        args.extend(["--exclude-qa-titles", str(path)])
    if mode == "parquet":
        wikipedia = tmp_path / "wikipedia"
        _write_shards(wikipedia, rows)
        args.extend([
            "--fineweb-samples", "0", "--wikipedia-samples", "1", "--wikipedia-dir", str(wikipedia),
            "--bucket-edges", "", "--bucket-ratios", "1",
        ])
    else:
        fineweb = tmp_path / "fineweb.jsonl"
        wikipedia = tmp_path / "wikipedia.jsonl"
        _write_rows(fineweb, [])
        _write_rows(wikipedia, rows)
        args.extend(["--fineweb", str(fineweb), "--wikipedia", str(wikipedia)])
    stats = stage0.main(args)
    assert [row["title"] for row in read_qa_rows(output / "all.jsonl")] == titles[3:]
    assert json.loads((output / "preparation-train.json").read_text()) == stats
    if mode == "parquet":
        assert stats["excluded"]["qa_titles"] == 3
        assert stats["buckets"] == {"fineweb": {}, "wikipedia": {"16-128": 1}}
        with pytest.raises(ValueError, match=r"16-128.*1/2"):
            stage0.main([*args, "--wikipedia-samples", "2"])
        assert [row["title"] for row in read_qa_rows(output / "all.jsonl")] == titles[3:]
    else:
        assert stats["excluded_qa_titles"] == 3


def test_stage0_cli_build_split_and_test_are_disjoint(tmp_path, monkeypatch, capsys, stage0_shards):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage0.AutoTokenizer, "from_pretrained", lambda *_, **__: _byte_tokenizer)
    output = tmp_path / "data/v3-3-1/lm"
    train_stats = stage0.main([
        "--output-dir", str(output), "--fineweb-samples", "140", "--wikipedia-samples", "60",
    ])
    all_path = output / "all.jsonl"
    train_path, dev_path = output / "train.jsonl", output / "dev.jsonl"
    corpus.main([
        "split-lm", "--input", str(all_path), "--train-output", str(train_path),
        "--dev-output", str(dev_path), "--dev-ratio", "0.2", "--seed", "7",
    ])
    all_path.unlink()
    train = list(read_qa_rows(train_path, split="train"))
    dev = list(read_qa_rows(dev_path, split="dev"))
    stats = stage0.main(["--test", "--output-dir", str(output), "--samples-per-source", "20"])
    test_path = output / "test.jsonl"
    test = list(read_qa_rows(test_path, split="test"))
    _assert_stage0_buckets(test, stats, {"fineweb": (5, 7, 8), "wikipedia": (5, 7, 8)})
    default_exclusions = ["data/v3-3-1/lm/train.jsonl", "data/v3-3-1/lm/dev.jsonl"]
    assert stats["excluded"]["fineweb_files"] == stats["excluded"]["wikipedia_files"] == default_exclusions
    assert stats["excluded"]["fineweb_ids"] == 140
    assert stats["excluded"]["wikipedia_titles"] == 60
    assert json.loads((output / "preparation-train.json").read_text()) == train_stats
    assert json.loads((output / "preparation-test.json").read_text()) == stats

    pools = [
        (
            {row["id"].rsplit(":", 1)[0] for row in split if row["source"] == "fineweb"},
            {normalized(row["title"]) for row in split if row["source"] == "wikipedia"},
        )
        for split in (train, dev, test)
    ]
    for train_keys, dev_keys, test_keys in zip(*pools, strict=True):
        assert train_keys and dev_keys and test_keys
        assert train_keys.isdisjoint(dev_keys)
        assert (train_keys | dev_keys).isdisjoint(test_keys)
    assert all(reserved_wiki_title(row["title"]) for row in test if row["title"])
    log = capsys.readouterr().out
    assert "data/raw/fineweb" in log
    assert f"-> {all_path}" in log
    assert f"-> {test_path}" in log

    held_out = next(row["title"] for row in test if row["source"] == "wikipedia")
    qa_path = tmp_path / "qa.jsonl"
    _write_rows(qa_path, [{"context": [[held_out.upper(), []]]}])
    fineweb, wikipedia, _ = stage0_shards
    stats = stage0.build_stage0_test(
        fineweb, wikipedia, output, _byte_tokenizer,
        exclude_fineweb=(train_path, dev_path), exclude_wikipedia=(train_path, dev_path),
        exclude_qa_titles=(qa_path,), samples_per_source=20,
    )
    test = list(read_qa_rows(test_path, split="test"))
    _assert_stage0_buckets(test, stats, {"fineweb": (5, 7, 8), "wikipedia": (5, 7, 8)})
    assert held_out not in {row["title"] for row in test}
    assert stats["excluded"]["qa_titles"] == 1


@pytest.mark.parametrize("source_args", [
    ["--fineweb", "fw.jsonl"],
    ["--wikipedia", "wiki.jsonl"],
    ["--test", "--fineweb", "fw.jsonl", "--wikipedia", "wiki.jsonl"],
])
def test_stage0_cli_rejects_incompatible_source_modes(source_args):
    with pytest.raises(SystemExit) as error:
        stage0.main(["--output-dir", "unused", *source_args])
    assert error.value.code == 2


@pytest.mark.parametrize(
    ("minimum", "maximum", "edges", "ratios", "error"),
    [
        (0, 100, (50,), (0.5, 0.5), "min_tokens"),
        (16, 100, (16,), (0.5, 0.5), "bucket_edges"),
        (16, 100, (100,), (0.5, 0.5), "bucket_edges"),
        (16, 100, (50, 40), (0.3, 0.3, 0.4), "bucket_edges"),
        (16, 100, (50, 50), (0.3, 0.3, 0.4), "bucket_edges"),
        (16, 100, (50.5,), (0.5, 0.5), "bucket_edges"),
        (16, 100, (50,), (1.0,), "bucket_ratios"),
        (16, 100, (50,), (-0.2, 1.2), "bucket_ratios"),
        (16, 100, (50,), (0.0, 0.0), "bucket_ratios"),
        (16, 100, (50,), (0.6, 0.5), "bucket_ratios"),
    ],
)
def test_stage0_rejects_invalid_bucket_specs(minimum, maximum, edges, ratios, error):
    with pytest.raises(ValueError, match=error):
        stage0._parse_bucket_spec(minimum, maximum, edges, ratios)


def test_stage0_hamilton_quotas_break_ties_by_bucket_index():
    _, ratios = stage0._parse_bucket_spec(16, 100, (40, 70), (0.17, 0.67, 0.16))
    assert tuple(stage0._bucket_quotas(2, ratios)) == (1, 1, 0)


def test_stage0_reports_short_buckets(tmp_path):
    fineweb = tmp_path / "fineweb"
    _write_shards(fineweb, [{"id": "low", "text": _stage0_text((28,))}])
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=r"fineweb.*16-39.*1/1.*40-80.*0/1"):
        stage0.build_stage0_corpus(
            fineweb, tmp_path / "unused", output, _byte_tokenizer,
            fineweb_samples=2, wikipedia_samples=0, min_tokens=16, max_tokens=80,
            bucket_edges=(40,), bucket_ratios=(0.5, 0.5),
        )
    assert not (output / "all.jsonl").exists()


def test_stage0_deduplicates_ids_and_titles_across_token_bucket_edges(tmp_path):
    first, second, shared = _wiki_titles("Duplicate", 3)
    wikipedia = tmp_path / "wikipedia"
    _write_shards(wikipedia, [
        {"id": key, "title": title, "text": _stage0_text((tokens - len(title) - 5,))}
        for key, title, tokens in (
            ("same-id", first, 39), ("same-id", second, 39),
            ("original", shared, 40), ("copy", shared.upper(), 40),
        )
    ])
    args = (tmp_path / "unused", wikipedia, tmp_path / "output", _byte_tokenizer)
    options = dict(
        fineweb_samples=0, min_tokens=16, max_tokens=41, bucket_edges=(40,),
        bucket_ratios=(0.5, 0.5),
    )
    stats = stage0.build_stage0_corpus(*args, **options, wikipedia_samples=2)
    assert stats["buckets"]["wikipedia"] == {"16-39": 1, "40-41": 1}
    with pytest.raises(ValueError, match=r"16-39.*1/2.*40-41.*1/2"):
        stage0.build_stage0_corpus(*args, **options, wikipedia_samples=4)


def test_stage0_batches_lines_and_stops_tokenizing_after_first_group():
    paragraphs = [f"line {i:03}" for i in range(129)]
    text = "\n \n".join(paragraphs)
    batches = []

    def tokenizer(texts, add_special_tokens):
        batches.append(len(texts))
        return _byte_tokenizer(texts, add_special_tokens)

    assert list(stage0._pieces(text, tokenizer, 100)) == [(p, 10) for p in paragraphs]
    assert batches == [64, 64, 1]
    batches.clear()
    assert stage0._first_group({"text": text}, tokenizer, 353, 3) == (paragraphs[:35], 353)
    assert batches == [32, 32]
    assert stage0._first_group(
        {"text": "four five six seven\nTail."}, tokenizer, 15, 4,
    ) == (["four five"], 15)


def test_extract_fineweb_samples_nested_shards_and_preserves_urns(tmp_path):
    fineweb_dir = tmp_path / "fineweb"
    shards = fineweb_dir / "sample" / "10BT"
    shards.mkdir(parents=True)
    output_path = tmp_path / "sources" / "fineweb.jsonl"
    expected = [
        {
            "id": f"<urn:uuid:{i:04d}>",
            "source": "fineweb",
            "split": "train",
            "text": f"First paragraph {i}.\nSecond paragraph {i}.",
        }
        for i in range(6)
    ]
    valid = [{"id": f" {row['id']} ", "text": f" {row['text']} "} for row in expected]
    content = expected[0]["text"]
    invalid = [
        {"id": None, "text": content},
        {"id": " \t", "text": content},
        {"id": "null-text", "text": None},
        {"id": "blank-text", "text": " " * len(content)},
        {"id": "short", "text": f" {content[:-1]} "},
    ]
    pq.write_table(pa.Table.from_pylist(valid[3:]), shards / "001_00000.parquet")
    pq.write_table(pa.Table.from_pylist([*invalid, *valid[:3]]), shards / "000_00000.parquet")

    with pytest.raises(ValueError, match="min_chars"):
        corpus.extract_fineweb(fineweb_dir, output_path, min_chars=-1)
    with pytest.raises(ValueError, match="separate output file"):
        corpus.extract_fineweb(fineweb_dir, shards / "000_00000.parquet")

    corpus.extract_fineweb(fineweb_dir, output_path, limit=3, min_chars=len(content), seed=7)
    sample = output_path.read_bytes()
    sampled = list(read_qa_rows(output_path, split="train"))
    assert len({row["id"] for row in sampled}) == len(sampled) == 3
    assert all(row in expected for row in sampled)
    assert sampled != expected[:3]
    corpus.extract_fineweb(fineweb_dir, output_path, limit=3, min_chars=len(content), seed=7)
    assert output_path.read_bytes() == sample
    corpus.extract_fineweb(fineweb_dir, output_path, limit=3, min_chars=len(content), seed=42)
    assert output_path.read_bytes() != sample

    corpus.extract_fineweb(fineweb_dir, output_path, min_chars=len(content))
    assert list(read_qa_rows(output_path, split="train")) == expected

    wiki_path = tmp_path / "wikipedia.jsonl"
    _write_rows(wiki_path, [])
    stage0_dir = tmp_path / "lm"
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text.encode())
    stage0.build_stage0(output_path, wiki_path, stage0_dir, tokenizer, min_tokens=1, max_tokens=24)
    lm_path = stage0_dir / "all.jsonl"
    assert [row["id"] for row in read_qa_rows(lm_path, split="train")] == [
        f"fineweb:{row['id']}:{part}" for row in expected for part in range(2)
    ]

    train_path, dev_path = stage0_dir / "train.jsonl", stage0_dir / "dev.jsonl"
    corpus.split_lm(lm_path, train_path, dev_path, dev_ratio=0.5, seed=7)
    config = ExperimentConfig()
    data = TrainingDataConfig(lm_path=str(train_path), dev_lm_path=str(dev_path))
    cursor = MixedSampleCursor(replace(config, training=replace(config.training, data=data)), None)
    try:
        train, dev = cursor.train_pools["lm"], cursor.dev_pools["lm"]
        assert not train.ids & dev.ids
        assert train.ids | dev.ids == {("fineweb", f"fineweb:{row['id']}") for row in expected}
        assert len(train.offsets) == len(dev.offsets) == 6
    finally:
        cursor.close()


@pytest.mark.parametrize("source", ["FineWeb", "Wikipedia"])
def test_extract_corpus_requires_parquet_shards(tmp_path, source):
    extract = {"FineWeb": corpus.extract_fineweb, "Wikipedia": corpus.extract_wikipedia}[source]
    output_path = tmp_path / "output.jsonl"
    with pytest.raises(FileNotFoundError) as error:
        extract(tmp_path, output_path)
    assert str(error.value) == f"no {source} Parquet files found in {tmp_path}"
    assert not output_path.exists()


def test_extract_wikipedia_samples_nested_parquet(tmp_path):
    wiki_dir = tmp_path / "wikipedia-en-20231101"
    shards = wiki_dir / "20231101.en"
    shards.mkdir(parents=True)
    output_path = tmp_path / "sources" / "wikipedia.jsonl"
    valid = [
        {"id": i, "title": f" Title {i} ", "text": f" Text {i}\nSecond paragraph. "}
        for i in range(6)
    ]
    pq.write_table(pa.Table.from_pylist(valid[3:]), shards / "train-00001.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"id": 6, "title": " ", "text": "text"},
        {"id": 7, "title": "Title", "text": None},
        *valid[:3],
    ]), shards / "train-00000.parquet")

    corpus.extract_wikipedia(wiki_dir, output_path, limit=3, seed=7)
    sample = output_path.read_bytes()
    sampled = list(read_qa_rows(output_path, split="train"))
    assert len({row["id"] for row in sampled}) == len(sampled) == 3
    assert {row["id"] for row in sampled} <= {str(row["id"]) for row in valid}
    corpus.extract_wikipedia(wiki_dir, output_path, limit=3, seed=7)
    assert output_path.read_bytes() == sample

    corpus.extract_wikipedia(wiki_dir, output_path, limit=20)
    rows = list(read_qa_rows(output_path, split="train"))
    expected = {
        str(row["id"]): {
            "id": str(row["id"]), "source": "wikipedia", "split": "train", **wikipedia_row(row),
        }
        for row in valid
    }
    assert {row["id"]: row for row in rows} == expected


def test_prepare_instruct_deduplicates_and_splits_disjoint_pools(tmp_path):
    input_path = tmp_path / "PwC_train.jsonl"
    train_path = tmp_path / "instruct/train.jsonl"
    dev_path = tmp_path / "instruct/dev.jsonl"
    raw = {"input": "  Context. ", "prompt": " Who? ", "answer": " A "}
    _write_rows(input_path, [
        raw,
        dict(raw, input="Context."),
        {"prompt": "Who?", "answer": "A"},
        dict(raw, prompt=" "),
        dict(raw, answer=None),
        dict(raw, input="Context.!"),
        dict(raw, answer="B"),
        dict(raw, input="Else.", prompt="X\n\nY?"),
        dict(raw, input="Else.\n\nX", prompt="Y?"),
    ])
    original = input_path.read_bytes()
    expected = [
        {"id": f"pwc:{i}", "source": "pwc", "context": context, "question": question, "answer": answer}
        for i, context, question, answer in (
            (0, "Context.", "Who?", "A"), (6, "Context.", "Who?", "B"),
            (7, "Else.", "X\n\nY?", "A"), (8, "Else.\n\nX", "Y?", "A"),
        )
    ]
    max_chars = len(expected[0]["context"]) + 2 + len(expected[0]["question"])

    for train, dev in ((input_path, dev_path), (train_path, input_path), (train_path, train_path)):
        with pytest.raises(ValueError, match="separate output file"):
            corpus.prepare_instruct(input_path, train, dev, dev_size=2)
    with pytest.raises(ValueError, match="max_chars"):
        corpus.prepare_instruct(input_path, train_path, dev_path, dev_size=0, max_chars=0)
    for dev_size in (-1, len(expected) + 1):
        with pytest.raises(
            ValueError, match="dev_size must be between 0 and the number of valid distinct instruct samples",
        ):
            corpus.prepare_instruct(input_path, train_path, dev_path, dev_size, max_chars)
    assert input_path.read_bytes() == original
    assert not train_path.exists() and not dev_path.exists()

    corpus.prepare_instruct(input_path, train_path, dev_path, 2, max_chars, seed=7)
    saved = train_path.read_bytes(), dev_path.read_bytes()
    corpus.prepare_instruct(input_path, train_path, dev_path, 2, max_chars, seed=7)
    assert (train_path.read_bytes(), dev_path.read_bytes()) == saved

    config = ExperimentConfig(
        stage="stage_a",
        training=TrainingConfig.for_stage(
            "stage_a",
            data=TrainingDataConfig.for_stage(
                "stage_a", instruct_path=str(train_path), dev_instruct_path=str(dev_path),
            ),
            objective=StageAObjectiveConfig(qa_ratio=0, zero_expand_ratio=0, instruct_ratio=1),
        ),
    )
    cursor = MixedSampleCursor(config, None)
    try:
        train, dev = cursor.train_pools["instruct"], cursor.dev_pools["instruct"]
        assert not train.ids & dev.ids
        assert train.ids | dev.ids == {("pwc", row["id"]) for row in expected}
        assert dev.ids == {("pwc", row["id"]) for row in random.Random(7).sample(expected, 2)}
        assert len(train.offsets) == len(dev.offsets) == 2
        for split, pool in (("train", train), ("dev", dev)):
            assert isinstance(pool, SamplePool)
            assert [pool[i] for i in range(len(pool.offsets))] == [
                dict(row, split=split) for row in expected if ("pwc", row["id"]) in pool.ids
            ]
    finally:
        cursor.close()


def test_corpus_prepare_subcommands_run_independently(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(corpus, "_OUTPUT_ROOT", tmp_path)
    input_path = tmp_path / "PwC_train.jsonl"
    _write_rows(input_path, [
        {"input": "Context.", "prompt": "Who?", "answer": answer} for answer in ("A", "B")
    ])
    corpus.main(["prepare-instruct", "--input", str(input_path), "--dev-size", "1"])
    train = list(read_qa_rows(tmp_path / "instruct/train.jsonl", split="train"))
    dev = list(read_qa_rows(tmp_path / "instruct/dev.jsonl", split="dev"))
    assert len(train) == len(dev) == 1
    assert {train[0]["answer"], dev[0]["answer"]} == {"A", "B"}
    assert not (tmp_path / "sources").exists()
    input_path.unlink()

    fineweb_dir, wiki_dir = tmp_path / "fineweb", tmp_path / "wikipedia"
    fineweb_dir.mkdir()
    wiki_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist([{"id": "fw", "text": "FineWeb text."}]), fineweb_dir / "data.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"id": "wk", "title": "Title", "text": "Wiki text."}]),
        wiki_dir / "data.parquet",
    )
    corpus.main([
        "prepare-sources", "--fineweb-dir", str(fineweb_dir), "--fineweb-min-chars", "1",
        "--wiki-dir", str(wiki_dir),
    ])
    for source, doc_id in (("fineweb", "fw"), ("wikipedia", "wk")):
        assert [row["id"] for row in read_qa_rows(tmp_path / f"sources/{source}.jsonl")] == [doc_id]

    with pytest.raises(SystemExit) as error:
        corpus.main(["prepare"])
    assert error.value.code == 2
    assert "invalid choice: 'prepare'" in capsys.readouterr().err


@pytest.mark.parametrize(("dev_ratio", "dev_documents"), [(0.05, 1), (0.95, 2)])
def test_split_lm_keeps_complete_documents_in_disjoint_cursor_pools(
    tmp_path, dev_ratio, dev_documents,
):
    output = tmp_path / "lm"
    input_path = output / "all.jsonl"
    train_path, dev_path = output / "train.jsonl", output / "dev.jsonl"
    rows = [
        {"id": f"{source}:doc:{document}:{part}", "source": source, "split": "train",
         "title": "", "paragraphs": ["A paragraph."], "token_count": 3}
        for source, document in [("fineweb", 0), ("fineweb", 1), ("wikipedia", 0)]
        for part in range(2)
    ]
    _write_rows(input_path, rows)

    corpus.split_lm(input_path, train_path, dev_path, dev_ratio=dev_ratio, seed=7)
    split = train_path.read_bytes(), dev_path.read_bytes()
    corpus.split_lm(input_path, train_path, dev_path, dev_ratio=dev_ratio, seed=7)
    assert (train_path.read_bytes(), dev_path.read_bytes()) == split

    config = ExperimentConfig()
    data = TrainingDataConfig(lm_path=str(train_path), dev_lm_path=str(dev_path))
    cursor = MixedSampleCursor(replace(config, training=replace(config.training, data=data)), None)
    try:
        train, dev = cursor.train_pools["lm"], cursor.dev_pools["lm"]
        assert not train.ids & dev.ids
        assert len(dev.ids) == dev_documents
        assert train.ids | dev.ids == {(r["source"], r["id"].rsplit(":", 1)[0]) for r in rows}
        assert len(dev.offsets) == 2 * dev_documents
        loaded_train = list(read_qa_rows(train_path, split="train"))
        loaded_dev = list(read_qa_rows(dev_path, split="dev"))
        train_row_ids = {r["id"] for r in loaded_train}
        assert loaded_train == [r for r in rows if r["id"] in train_row_ids]
        assert [dict(r, split="train") for r in loaded_dev] == [
            r for r in rows if r["id"] not in train_row_ids
        ]
    finally:
        cursor.close()


@pytest.mark.parametrize("duplicate_identity", [False, True])
def test_split_qa_counts_and_keeps_source_ids_disjoint(tmp_path, duplicate_identity):
    output = tmp_path / "multihop-gold-qa"
    input_path = output / "all.jsonl"
    train_path, dev_path = output / "train.jsonl", output / "dev.jsonl"
    rows = [
        {"id": str(i), "source": source, "split": "train", "question": "Who?", "answer": "A"}
        for source in ("musique", "hotpotqa")
        for i in range(4)
    ]
    if duplicate_identity:
        rows.append(dict(rows[0], id=0, question="Which person?"))
    _write_rows(input_path, rows)

    corpus.split_qa(input_path, train_path, dev_path, dev_size=3, seed=1)
    split = train_path.read_bytes(), dev_path.read_bytes()
    corpus.split_qa(input_path, train_path, dev_path, dev_size=3, seed=1)
    assert (train_path.read_bytes(), dev_path.read_bytes()) == split

    train = SamplePool(train_path, "qa", limit=None, dev=False)
    dev = SamplePool(dev_path, "qa", limit=None, dev=True)
    assert not train.ids & dev.ids
    assert train.ids | dev.ids == {(row["source"], str(row["id"])) for row in rows}
    assert len(dev.ids) == 3
    assert len(train.offsets) + len(dev.offsets) == len(rows)
    assert len(list(read_qa_rows(dev_path, split="dev"))) == len(dev.offsets)
    assert len(dev.offsets) == 3 + duplicate_identity


def test_bm25_top_k_and_stopword_fallback():
    tiny = BM25([
        {"title": "A", "text": "The river"},
        {"title": "B", "text": "The basin"},
        {"title": "C", "text": "A river"},
    ])
    assert tiny.rank("the river") == tiny.rank("river") == [0, 2]
    assert tiny.rank("the unknown") == tiny.rank("the") == [0, 1]
    assert tiny.rank("unknown", limit=2) == []

    large = BM25([
        {"title": f"Document {i}", "text": "common rare" if i >= 995 else "common"}
        for i in range(1000)
    ])
    assert large.rank("common rare") == list(range(995, 1000))
    assert len(large.rank("common")) == 1000
    for index, query in ((tiny, "the river"), (large, "common"), (large, "common rare")):
        for k in (0, 1, 3, 1000):
            assert index.rank(query, limit=k) == index.rank(query)[:k]


def test_bm25_distractors_exclude_original_titles_and_body_answer_leaks():
    bm25 = BM25([
        {"title": "Original Title", "text": "Unrelated body."},
        {"title": "Associated place", "text": "Contains the supporting entity, River Avon."},
        {"title": "Leaked answer", "text": "It happened in NEW-YORK."},
        {"title": "Leaked alias", "text": "It happened in the Big Apple."},
        {"title": "Binary words", "text": "No rain was forecast. They said yes."},
        {"title": "New York", "text": "The answer only occurs in the title."},
    ])
    allowed = bm25.negative_filter([" original TITLE "], ["New York", "Big Apple", "YES!", " no ", " "])
    assert [i for i in range(len(bm25.passages)) if allowed(i)] == [1, 4, 5]


def test_wikipedia_passages_batch_lengths(tmp_path, monkeypatch):
    path = tmp_path / "wiki.jsonl"
    with atomic_output(path) as stream:
        write_row(stream, {"title": "A", "text": "long " * 10 + "\nfirst\n\nsecond\nthird"})
        write_row(stream, {"title": "a", "text": "duplicate"})
        write_row(stream, {"title": "B", "text": "third paragraph"})

    calls = []

    def tokenizer(texts, add_special_tokens):
        assert not add_special_tokens
        calls.append(texts)
        return {"input_ids": [[0] * len(text.split()) for text in texts]}

    monkeypatch.setattr(extension_pool, "reserved_wiki_title", lambda _: False)
    assert list(load_wiki_distractors(path, tokenizer, 3)) == [
        ({"title": "A", "text": "first\n\nsecond"}, 3),
        ({"title": "a", "text": "duplicate"}, 2),
        ({"title": "B", "text": "third paragraph"}, 3),
    ]
    assert any(len(batch) > 1 for batch in calls)
    assert any(paragraph_text({"title": "A", "text": "first\n\nsecond"}) in batch for batch in calls)


@pytest.mark.parametrize("dev_ext", [False, True])
def test_wikipedia_passages_mix_compact_and_extended_articles(tmp_path, dev_ext):
    path = tmp_path / "wiki.jsonl"
    titles = list(_wiki_titles("Length", 100, reserved=dev_ext))
    long, oversized, excluded = _wiki_titles("Special", 3, reserved=dev_ext)
    other_split, = _wiki_titles("Other split", 1, reserved=not dev_ext)
    first, second, third, fourth = ("a" * 300, "b" * 300, "c" * 1000, "d" * 600)
    long_text = "x" * (2048 - len(paragraph_text({"title": long, "text": ""}).encode()))
    _write_rows(path, [
        *({"title": title, "text": "\n".join((first, second, third, fourth))} for title in titles),
        {"title": long, "text": f"{long_text}\ntail"},
        {"title": oversized, "text": "q" * 2049},
        {"title": excluded, "text": first},
        {"title": other_split, "text": first},
    ])
    passages = list(load_wiki_distractors(
        path, _byte_tokenizer, 2048, reserved_only=dev_ext, excluded_titles={normalized(excluded)},
    ))
    assert [p["title"] for p, _ in passages] == [*titles, long]
    compact = sum(p["text"] == first for p, _ in passages)
    assert 30 <= compact <= 70
    assert {p["text"] for p, _ in passages} == {first, "\n\n".join((first, second, third)), long_text}
    assert all(n == len(paragraph_text(p).encode()) <= 2048 for p, n in passages)
    assert passages[-1][1] == 2048


@pytest.mark.parametrize(("relevant_index", "limits"), [(7, [256]), (2048, [256, 2048, None])])
def test_qa_expansion_extends_bm25_search(monkeypatch, relevant_index, limits):
    calls = []

    def rank(query, limit):
        assert query == "Question Entity"
        calls.append(limit)
        return range(2049)[:limit]

    wiki = SimpleNamespace(
        passages=list(range(2049)), rank=rank,
        negative_filter=lambda titles, answers: lambda i: i in (0, 1, relevant_index),
    )
    qa = {"question": "Question", "paragraphs": [], "answer": "Answer", "answer_aliases": []}
    monkeypatch.setattr(extension_pool, "random_indices", lambda *_: iter((0, 1)))
    total, counts = expand_qa_sample(
        qa, wiki, [1] * 2049, ["Entity"], 0, 3, 3, random.Random(0), 0.25,
    )
    assert calls == limits
    assert total == 3 and counts == {"random": 2, "relevant": 1}
    assert qa["paragraphs"] == [0, 1, relevant_index]


@pytest.mark.parametrize(("ratio", "relevant"), [(0.0, 0), (0.5, 2), (1.0, 4)])
def test_qa_expansion_respects_relevant_ratio(monkeypatch, ratio, relevant):
    pool = BM25([
        {"title": f"Passage {i}", "text": "River." if i < 4 else "Train."} for i in range(8)
    ])
    qa = {"question": "River?", "paragraphs": [], "answer": "Unknown", "answer_aliases": []}
    monkeypatch.setattr(extension_pool, "random_indices", lambda *_: iter(range(4, 8)))
    total, counts = expand_qa_sample(qa, pool, [1] * 8, [], 0, 4, 4, random.Random(0), ratio)
    assert total == 4 and counts == {"relevant": relevant, "random": 4 - relevant}
    assert sum(p["text"] == "River." for p in qa["paragraphs"]) == relevant


def test_qa_expansion_falls_back_when_relevant_candidates_exhausted(monkeypatch):
    pool = BM25([
        {"title": "Allowed", "text": "River and existing entity."},
        {"title": "Leaking", "text": "River and alias."},
        {"title": "Oversized", "text": "River and unrelated words."},
        {"title": "Random", "text": "Train and station."},
    ])
    qa = {"id": "qa", "question": "River?", "paragraphs": [], "answer": "Unknown", "answer_aliases": ["alias"]}
    monkeypatch.setattr(extension_pool, "random_indices", lambda *_: iter(range(4)))
    rng = SimpleNamespace(randint=lambda minimum, maximum: maximum)
    total, counts = expand_qa_sample(qa, pool, [1, 1, 5, 1], [], 0, 2, 3, rng, 1.0)
    assert total == 2 and counts == {"relevant": 1, "random": 1}
    assert [p["title"] for p in qa["paragraphs"]] == ["Allowed", "Random"]
    with pytest.raises(ValueError, match="insufficient eligible distractor passages"):
        expand_qa_sample(dict(qa, paragraphs=[]), pool, [1, 1, 5, 1], [], 0, 3, 3, rng, 1.0)


def test_qa_pool_max_per_source_balances_and_validates(tmp_path, monkeypatch):
    paths = [tmp_path / f"{stem}.jsonl" for stem in ("hotpot", "2wiki", "hotpot-extra")]
    sources = ["hotpotqa", "2wiki", "hotpotqa"]
    native = {
        "question": "Who?", "answer": "A",
        "context": [["Title", ["A sentence."]]], "supporting_facts": [["Title", 0]],
    }
    source_ids = [
        [f"{path.stem}:{i}" for i in range(size)]
        for path, size in zip(paths, (10, 8, 2), strict=True)
    ]
    for path, ids in zip(paths, source_ids, strict=True):
        _write_rows(path, [dict(native, id=identifier) for identifier in ids])
    wiki = tmp_path / "wikipedia.jsonl"
    _write_rows(wiki, [])
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text.split())
    output = tmp_path / "multihop-gold-qa"
    qa_path = output / "all.jsonl"
    metadata = output / "preparation.json"

    seen = []
    expand_draws = 0
    original_native = extension_pool.extract_native_qa

    def track_native(raw, source):
        seen.append(raw["id"])
        return original_native(raw, source)

    def expand(qa, _wiki, _lengths, _entities, total, _minimum, _maximum, rng, relevant_ratio):
        assert relevant_ratio == 0.75
        if qa["id"] == seen[0]:
            assert rng.getstate() == random.Random(7).getstate()
        for _ in range(expand_draws):
            rng.random()
        return total, {"relevant": 0, "random": 0}

    monkeypatch.setattr(extension_pool, "extract_native_qa", track_native)
    monkeypatch.setattr(extension_pool, "expand_qa_sample", expand)
    monkeypatch.setattr(qa_pool.AutoTokenizer, "from_pretrained", lambda *_, **__: tokenizer)

    args = (paths, wiki, output, tokenizer, sources)
    options = {"include_qa_distractors": False, "relevant_ratio": 0.75, "max_paragraph_tokens": 256}
    for cap in (0, -1):
        with pytest.raises(ValueError, match="max_per_source"):
            qa_pool.build_qa_pool(*args, max_per_source=cap, **options)
    with pytest.raises(ValueError, match="max_per_source"):
        qa_pool.build_qa_pool(
            paths[0], wiki, output, tokenizer, "musique", dev_ext=True, max_per_source=3,
        )
    with pytest.raises(ValueError, match="train_pool is only used for MuSiQue-dev-ext"):
        qa_pool.build_qa_pool(*args, train_pool=paths, **options)

    stats = qa_pool.build_qa_pool(*args, seed=7, max_per_source=3, **options)
    assert stats["samples"] == {"hotpotqa": 5, "2wiki": 3}
    assert stats["train_pool"] == []
    assert json.loads(metadata.read_text(encoding="utf-8")) == stats
    with pytest.raises(ValueError, match="train and MuSiQue-dev-ext require different output directories"):
        qa_pool.build_qa_pool(paths[0], wiki, output, tokenizer, "musique", dev_ext=True)
    assert all(stats[key] == value for key, value in options.items())
    selected_ids = [row["id"] for row in read_qa_rows(qa_path, split="train")]
    assert selected_ids == seen
    assert selected_ids != [*source_ids[0][:3], *source_ids[1][:3], *source_ids[2]]
    for candidates, selected in zip(
        source_ids, (selected_ids[:3], selected_ids[3:6], selected_ids[6:]), strict=True,
    ):
        assert selected == [identifier for identifier in candidates if identifier in selected]
    assert selected_ids[6:] == source_ids[2]

    saved = qa_path.read_bytes()
    seen.clear()
    expand_draws = 13
    cli = [
        "--wikipedia", str(wiki), "--output-dir", str(output), "--seed", "7", "--max-per-source", "3",
        "--no-qa-distractors", "--relevant-ratio", "0.75", "--max-paragraph-tokens", "256",
    ]
    for path, source in zip(paths, sources, strict=True):
        cli.extend(["--qa", str(path), "--source", source])
    assert qa_pool.main(cli) == stats
    assert qa_path.read_bytes() == saved
    assert seen == selected_ids

    seen.clear()
    stats = qa_pool.build_qa_pool(*args, seed=7, **options)
    assert stats["max_per_source"] is None
    assert seen == [identifier for ids in source_ids for identifier in ids]


class _QATokenizer:
    padding_side = "right"
    pad_token_id = None
    eos_token_id = 1

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def __call__(self, texts, add_special_tokens, padding=False, return_tensors=None):
        ids = [self.encode(text, add_special_tokens) for text in texts]
        if not padding:
            return {"input_ids": ids}
        assert self.padding_side == "left" and self.pad_token_id == self.eos_token_id
        assert return_tensors == "pt"
        width = max(map(len, ids))
        return {
            "input_ids": torch.tensor([[self.pad_token_id] * (width - len(row)) + row for row in ids]),
            "attention_mask": torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in ids]),
        }

    def batch_decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return [bytes(token for token in row.tolist() if token != self.pad_token_id).decode() for row in ids]


class _BareAnswerModel:
    device = torch.device("cpu")

    def __init__(self, answers):
        self.answers = {parametric_filter.parametric_prompt(q): answer for q, answer in answers.items()}
        self.batches = []

    def generate(self, input_ids, attention_mask, do_sample, max_new_tokens, pad_token_id):
        assert torch.is_inference_mode_enabled() and not do_sample
        prompts = [
            bytes(row[mask.bool()].tolist()).decode()
            for row, mask in zip(input_ids, attention_mask, strict=True)
        ]
        self.batches.append(prompts)
        generated = [list(self.answers[prompt].encode()) for prompt in prompts]
        width = max(map(len, generated))
        assert width <= max_new_tokens
        padded = torch.tensor([row + [pad_token_id] * (width - len(row)) for row in generated])
        return torch.cat((input_ids, padded), dim=1)


def _hotpot_row(index, title):
    return {
        "id": str(index), "question": f"Question {index} mentions Dana?", "answer": "Dana",
        "context": [[title, ["A sentence."]]], "supporting_facts": [[title, 0]],
    }


@pytest.fixture
def indexed_passages(monkeypatch):
    seen = []

    def capture(passages):
        index = BM25(passages)
        seen[:] = index.passages
        return index

    monkeypatch.setattr(extension_pool, "BM25", capture)
    return seen


@pytest.mark.parametrize(("wiki_size", "include"), [(2, True), (0, True), (2, False)])
def test_qa_pool_mixes_same_split_distractors(tmp_path, indexed_passages, wiki_size, include):
    qa, wiki = tmp_path / "qa-train.jsonl", tmp_path / "wiki.jsonl"
    output = tmp_path / "output"
    titles = list(_wiki_titles("Wikipedia", 2))
    _write_rows(wiki, [{"title": title, "text": "Wiki passage."} for title in titles[:wiki_size]])
    qa_titles = [titles[0], "First QA", "  first QA ", "Second QA", "Third QA", "Overlong QA"]
    rows = [_hotpot_row(i, title) for i, title in enumerate(qa_titles)]
    rows[-1]["context"][0][1] = ["x" * 81]
    _write_rows(qa, rows)

    stats = qa_pool.build_qa_pool(
        qa, wiki, output, _QATokenizer(), "hotpotqa", min_tokens=1, max_tokens=512,
        max_paragraph_tokens=80, include_qa_distractors=include, max_per_source=1, seed=7,
    )
    candidates = [qa_titles[i] for i in (0, 1, 3, 4) if qa_titles[i] not in titles[:wiki_size]]
    if not include:
        candidates = []
    elif wiki_size:
        candidates = sample_rows(candidates, wiki_size, "7:qa-distractors")
    assert [p["title"] for p in indexed_passages] == [*titles[:wiki_size], *candidates]
    assert stats["distractor_pool"] == {"wikipedia": wiki_size, "qa": len(candidates)}
    assert stats["samples"] == {"hotpotqa": 1}
    assert stats["parametric_filter"] is None


@pytest.mark.parametrize("train_pool_input", ["path", "str", "cli"])
def test_qa_dev_ext_distractors_exclude_train_pool_titles(
    tmp_path, monkeypatch, capsys, indexed_passages, train_pool_input,
):
    train = tmp_path / "multihop-gold-qa/train.jsonl"
    pool_dev = tmp_path / "multihop-gold-qa/dev.jsonl"
    dev, wiki = tmp_path / "musique-dev.jsonl", tmp_path / "sources/wikipedia.jsonl"
    output = tmp_path / "musique-dev-ext"
    _write_rows(train, [
        {"id": "train-id", "split": "train", "paragraphs": [{"title": "Training Title"}]},
    ])
    _write_rows(pool_dev, [
        {"id": "pool-dev-id", "split": "dev", "paragraphs": [{"title": "Validation Title"}]},
    ])
    _write_rows(dev, [
        {
            "id": "dev-id", "question": "Who?", "answer": "Dana", "question_decomposition": [],
            "paragraphs": [
                {"idx": i, "title": title, "paragraph_text": "A sentence.", "is_supporting": True}
                for i, title in enumerate((" training TITLE ", "validation TITLE", "Held-out source"))
            ],
        },
    ])
    _write_rows(wiki, [])
    tokenizer = _QATokenizer()
    expected_titles = ["Held-out source"]
    expected_paths = [str(train)]
    if train_pool_input == "cli":
        monkeypatch.setattr(qa_pool.AutoTokenizer, "from_pretrained", lambda *_, **__: tokenizer)
        stats = qa_pool.main([
            "--qa", str(dev), "--source", "musique", "--wikipedia", str(wiki),
            "--output-dir", str(output), "--dev-ext", "--min-tokens", "1", "--max-tokens", "512",
            "--max-paragraph-tokens", "80", "--train-pool", str(train), "--train-pool", str(pool_dev),
        ])
        expected_paths.append(str(pool_dev))
        assert f"-> {output / 'dev.jsonl'}" in capsys.readouterr().out
    else:
        stats = qa_pool.build_qa_pool(
            dev, wiki, output, tokenizer, "musique", min_tokens=1, max_tokens=512,
            max_paragraph_tokens=80, dev_ext=True, train_pool=train if train_pool_input == "path" else str(train),
        )
        expected_titles.insert(0, "validation TITLE")
    assert [p["title"] for p in indexed_passages] == expected_titles
    assert stats["distractor_pool"] == {"wikipedia": 0, "qa": len(expected_titles)}
    assert stats["train_pool"] == expected_paths
    assert json.loads((output / "preparation.json").read_text()) == stats
    row, = read_qa_rows(output / "dev.jsonl", split="dev")
    assert row["id"] == "dev-id"


@pytest.mark.parametrize(
    ("prediction", "references", "expected"),
    [
        ("The River Thames.", ["river thames"], True),
        ("It was the River Thames, according to records.", ["", "river thames"], True),
        ("About 100 people", ["10"], False),
        ("The Thames is a river", ["river thames"], False),
        ("yes", ["Yes.", "No!"], False),
        ("No, certainly not.", ["no"], False),
        ("Nothing", ["", "..."], False),
    ],
)
def test_is_parametric_answer(prediction, references, expected):
    assert parametric_filter.is_parametric_answer(prediction, references) is expected


def test_parametric_filter_quota_stops_batches_and_restores_padding():
    questions = ["Known?", "Question contains Dana?", "Another question?", "Spare?", "Unseen?"]
    records = [
        {"question": questions[0], "answer": "Diana", "answer_aliases": ["Dana"]},
        *({"question": q, "references": ["Dana"]} for q in questions[1:]),
    ]
    tokenizer = _QATokenizer()
    model = _BareAnswerModel(dict(zip(questions[:4], ("Dana", "Wrong", "Wrong", "Wrong"), strict=True)))
    kept, stats = parametric_filter.filter_parametric_records(
        records, model, tokenizer, batch_size=2, max_new_tokens=5, max_keep=2,
    )
    assert kept == records[1:3]
    assert stats == {"evaluated": 4, "kept": 2, "filtered": 2}
    assert model.batches == [
        [parametric_filter.parametric_prompt(q) for q in questions[:2]],
        [parametric_filter.parametric_prompt(q) for q in questions[2:4]],
    ]
    assert tokenizer.padding_side == "right" and tokenizer.pad_token_id is None


def test_parametric_prompt():
    assert parametric_filter.parametric_prompt("Who?") == (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nAnswer the question directly with only a short answer.\n"
        "Who?<|im_end|>\n<|im_start|>assistant\n"
    )


@pytest.mark.parametrize("via_cli", [False, True])
def test_qa_pool_filter_refills_source_quota_and_keeps_all_distractors(tmp_path, monkeypatch, via_cli):
    qa, wiki = tmp_path / "qa-train.jsonl", tmp_path / "wiki.jsonl"
    output = tmp_path / "output"
    rows = [dict(_hotpot_row(i, f"Document {i}"), answer_aliases=["Dane"]) for i in range(8)]
    _write_rows(qa, rows)
    _write_rows(wiki, [])
    order = list(range(len(rows)))
    random.Random("9:0:hotpotqa:parametric").shuffle(order)
    tokenizer = _QATokenizer()
    model = _BareAnswerModel({
        rows[i]["question"]: answer
        for i, answer in zip(order[:4], ("Dane", "Wrong", "Wrong", "Dana"), strict=True)
    })

    def run_cli(argv):
        args = dict(zip(argv[::2], argv[1::2], strict=True))
        assert args["--model-path"] == "local-model" and args["--device"] == "cpu"
        candidates = list(read_qa_rows(args["--input"]))
        assert candidates == [
            {"index": j, "question": rows[i]["question"], "references": ["Dana", "Dane"]}
            for j, i in enumerate(order)
        ]
        kept, stats = parametric_filter.filter_parametric_records(
            candidates, model, tokenizer, batch_size=int(args["--batch-size"]),
            max_new_tokens=int(args["--max-new-tokens"]), max_keep=int(args["--max-keep"]),
        )
        path = Path(args["--output"])
        path.write_text(json.dumps({"kept_indices": [row["index"] for row in kept], "stats": stats}), encoding="utf-8")
        return path

    monkeypatch.setattr(parametric_filter, "main", run_cli)
    native_tokens = len(paragraph_text({"title": "Document 0", "text": "A sentence."}).encode())
    stats = qa_pool.build_qa_pool(
        qa, wiki, output, tokenizer, "hotpotqa", min_tokens=native_tokens, max_tokens=native_tokens,
        max_paragraph_tokens=native_tokens, max_per_source=2, seed=9,
        filter_parametric=True, filter_model=None if via_cli else model,
        filter_batch_size=2, filter_max_new_tokens=5, model_path="local-model", device="cpu",
    )
    ids = [row["id"] for row in read_qa_rows(output / "all.jsonl")]
    assert ids == [str(i) for i in sorted(order[1:3])]
    assert stats["parametric_filter"] == {"evaluated": 4, "kept": 2, "filtered": 2}
    assert stats["distractor_pool"] == {"wikipedia": 0, "qa": 8}
    assert json.loads((output / "preparation.json").read_text()) == stats


@pytest.mark.parametrize("rank", [0, 1])
def test_parametric_filter_shards_and_stops_after_synchronized_wave(monkeypatch, rank):
    records = [{"index": i} for i in range(513)]
    gathered = [([4, 6], 256), ([1, 3, 9], 256)]
    calls = []

    def filter_records(shard, _model, _tokenizer, batch_size, max_new_tokens):
        assert batch_size == 2 and max_new_tokens == 5
        assert shard == records[rank:512:2]
        calls.append(shard)
        return [records[i] for i in gathered[rank][0]], {"evaluated": 256}

    def gather(result, local):
        assert local == gathered[rank]
        result[:] = gathered

    monkeypatch.setattr(parametric_filter, "filter_parametric_records", filter_records)
    monkeypatch.setattr(parametric_filter.dist, "all_gather_object", gather)
    indices, evaluated = parametric_filter._distributed_filter(records, None, None, rank, 2, 2, 5, 3)
    assert indices == [1, 3, 4] and evaluated == 512
    assert len(calls) == 1


def test_qa_pool_dev_ext_forbids_parametric_filter(tmp_path):
    with pytest.raises(ValueError, match="^parametric filtering is forbidden for dev-ext$"):
        qa_pool.build_qa_pool(
            tmp_path / "missing-qa", tmp_path / "missing-wiki", tmp_path / "output",
            None, "musique", dev_ext=True, filter_parametric=True,
        )


def _qa_row(index, length, supports=(0,)):
    return {
        "id": index % 3,
        "question": "Which river?" + " Where?" * index,
        "answer": "Nile",
        "answer_aliases": ["River Nile"],
        "native_paragraph_count": 2,
        "supporting_indices": list(supports),
        "paragraphs": [
            {"title": "Map", "text": "Nile."},
            {"title": "Archive", "text": "A travel guide. " * length},
        ],
    }


@pytest.fixture
def stage_a_scorer(local_model):
    config, tokenizer, backbone = local_model
    config = replace(
        config, stage="stage_a", model=local_model_config("stage_a", config.model.encoding),
        training=TrainingConfig.for_stage("stage_a"),
    )
    return MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer), tokenizer


@pytest.mark.parametrize(("ids", "expected"), [
    ([17, 18, 1], [17, 18]),
    ([17, 1, 18], [17, 1, 18]),
    ([1], [1]),
])
def test_expand_gain_content_answer_ids(ids, expected):
    assert expand_gain._content_answer_ids(ids, SimpleNamespace(eos_token_id=1)) == expected


@pytest.mark.parametrize("ratio", [None, 0.0])
def test_expand_gain_scores_gold_content_tokens(monkeypatch, ratio):
    config = SimpleNamespace(
        stage="stage_a", seed=7, training=SimpleNamespace(data=TrainingDataConfig(dispersion_ratio=ratio)),
    )
    tokenizer = SimpleNamespace(eos_token_id=1)
    row = {"id": 92}
    chunks, system_ids, question_ids, memory, prefix = (object() for _ in range(5))
    prefilled, views = [], []

    def pack(record, tok, cfg, max_tokens, multihop_index, seed, dispersion_ratio):
        assert (record, tok, cfg, max_tokens) == (row, tokenizer, config, 64)
        assert (multihop_index, seed) == (0, config.seed + 3)
        assert dispersion_ratio == (0.9 if ratio is None else ratio)
        return dict(chunks=chunks, system_ids=system_ids, question_ids=question_ids,
                    evidence=[3, 1, 3], answer_ids=[17, 18, 1])

    def prefill(blocks, system, coarse=None):
        assert (blocks, system) == (chunks, system_ids)
        prefilled.append(memory)
        return memory

    def view(current_memory, expanded):
        assert current_memory is memory
        views.append(expanded)
        return expanded

    def predict(expanded, question, targets):
        assert torch.is_inference_mode_enabled()
        assert question is prefix and list(targets) == [17, 18]
        p = torch.tensor([0.8, 0.9] if expanded else [0.4, 0.5])
        logits = torch.full((2, 19), -torch.inf)
        logits[:, 0] = (-p).log1p()
        logits[[0, 1], targets] = p.log()
        return logits

    model = SimpleNamespace(
        config=config, eval=lambda: None, prefill_memory=prefill,
        _question=lambda ids: prefix if ids is question_ids else None,
        _view=view, _predict=predict, _ids=torch.as_tensor,
    )
    monkeypatch.setattr(expand_gain, "pack_qa", pack)
    score = expand_gain.score_expand_gain(model, tokenizer, row, max_tokens=64, index=3)
    zero_ll, gold_ll = (math.log(0.4 * 0.5) / 2, math.log(0.8 * 0.9) / 2)
    assert score == pytest.approx({
        "index": 3, "id": "92", "zero_expand_ll": zero_ll,
        "gold_expand_ll": gold_ll, "expand_gain": gold_ll - zero_ll,
    })
    assert prefilled == [memory] and views == [set(), {1, 3}]


def test_expand_gain_batch_parity_and_shard_order(tmp_path, stage_a_scorer, monkeypatch):
    model, tokenizer = stage_a_scorer
    rows = [_qa_row(i, i + 1, supports=() if i == 2 else (0,)) for i in range(5)]
    source, batched, merged = (tmp_path / f"{name}.jsonl" for name in ("input", "batched", "merged"))
    _write_rows(source, rows)
    expected = [
        expand_gain.score_expand_gain(model, tokenizer, row, index=i)
        for i, row in enumerate(rows)
    ]
    assert expected[2]["expand_gain"] == 0.0
    assert expected[2]["zero_expand_ll"] == expected[2]["gold_expand_ll"]

    calls = Counter()
    batch_sizes = []
    encode_batch, prefill, predict = model.encode_chunks_batch, model.prefill_memory, model._predict

    def track_encoding(groups):
        batch_sizes.append(len(groups))
        return encode_batch(groups)

    def track_prefill(*args, **kwargs):
        calls["prefill"] += 1
        return prefill(*args, **kwargs)

    def track_prediction(*args, **kwargs):
        calls["predict"] += 1
        return predict(*args, **kwargs)

    monkeypatch.setattr(model, "encode_chunks_batch", track_encoding)
    monkeypatch.setattr(model, "prefill_memory", track_prefill)
    monkeypatch.setattr(model, "_predict", track_prediction)
    expand_gain.score_expand_gain_file(model, tokenizer, source, batched, batch_size=2)
    assert [size for size in batch_sizes if size > 1] == [2, 2]
    assert calls == {"prefill": 5, "predict": 9}

    paths = [
        expand_gain.score_expand_gain_file(
            model, tokenizer, source, merged, shard_index=i, num_shards=2, batch_size=2,
        )
        for i in range(2)
    ]
    for i, path in enumerate(paths):
        assert [row["index"] for row in read_qa_rows(path)] == list(range(i, len(rows), 2))
    expand_gain._merge_shards(paths[::-1], merged)
    for path in (batched, merged):
        for actual, reference in zip(read_qa_rows(path), expected, strict=True):
            assert set(actual) == {"index", "id", "zero_expand_ll", "gold_expand_ll", "expand_gain"}
            assert actual == pytest.approx(reference, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("stage", ["stage0", "stage_b"])
def test_expand_gain_requires_stage_a(tmp_path, stage):
    config = ExperimentConfig(stage=stage)
    model = SimpleNamespace(config=config)
    with pytest.raises(ValueError, match="stage_a"):
        expand_gain.score_expand_gain(model, None, {})
    checkpoint = tmp_path / "state.pt"
    torch.save({"config": config_to_dict(config)}, checkpoint)
    with pytest.raises(ValueError, match="stage_a"):
        expand_gain.main([
            "--input", "qa.jsonl", "--output", str(tmp_path / "gain.jsonl"),
            "--checkpoint", str(checkpoint), "--device", "cpu",
        ])


@pytest.mark.parametrize("batch_size", [0, -1])
def test_expand_gain_rejects_nonpositive_batch_size(tmp_path, capsys, batch_size):
    model = SimpleNamespace(config=ExperimentConfig(stage="stage_a"))
    output = tmp_path / "out.jsonl"
    with pytest.raises(ValueError, match="batch_size"):
        expand_gain.score_expand_gain_file(model, None, "qa.jsonl", output, batch_size=batch_size)
    with pytest.raises(SystemExit) as error:
        expand_gain.main([
            "--input", "qa.jsonl", "--output", str(output),
            "--checkpoint", "state.pt", "--batch-size", str(batch_size),
        ])
    assert error.value.code == 2
    assert "--batch-size" in capsys.readouterr().err


def test_expand_gain_rejects_overwriting_input(tmp_path):
    source = tmp_path / "qa.jsonl"
    _write_rows(source, [{"id": "qa"}])
    model = SimpleNamespace(config=ExperimentConfig(stage="stage_a"))
    with pytest.raises(ValueError, match="separate output file"):
        expand_gain.score_expand_gain_file(model, None, source, source)
    assert list(read_qa_rows(source)) == [{"id": "qa"}]


def test_expand_gain_cuda_shards_merge_and_report_summary(tmp_path, monkeypatch, capsys):
    config = ExperimentConfig(
        stage="stage_a", compute=ComputeConfig(dtype="float32", attention_implementation="sdpa"),
    )
    source, output, checkpoint, local, peer = (
        tmp_path / name for name in ("qa.jsonl", "gain.jsonl", "state.pt", "local.jsonl", "peer.jsonl")
    )
    torch.save({"config": config_to_dict(config), "model": {"weights": 42}}, checkpoint)
    dummy_tokenizer = object()
    events = []
    rows = [
        {"index": i, "id": str(i), "zero_expand_ll": ll, "gold_expand_ll": ll, "expand_gain": 0.0}
        for i, ll in enumerate([-0.10, -0.36])
    ]
    _write_rows(peer, [rows[1]])

    def load_model(cfg, tokenizer, device):
        assert cfg.compute.dtype == "bfloat16"
        assert cfg.compute.attention_implementation == "flash_attention_2"
        assert tokenizer is dummy_tokenizer and device == torch.device("cuda:0")
        return SimpleNamespace(load_trainable_state_dict=events.append)

    def score(model, tokenizer, input_path, output_path, max_tokens, index, count, batch_size):
        assert tokenizer is dummy_tokenizer and (input_path, output_path) == (source, output)
        assert (max_tokens, index, count, batch_size) == (32768, 0, 2, 8)
        _write_rows(local, [rows[index]])
        return local

    def gather(paths, path):
        assert events == [{"weights": 42}, "empty_cache"] and path == str(local)
        paths[:] = [path, str(peer)]
        events.append("gather")

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("LWM_ALLOWED_PHYSICAL_GPUS", "0,1")
    monkeypatch.setattr(expand_gain, "initialize_device", lambda _: torch.device("cuda:0"))
    monkeypatch.setattr(expand_gain.AutoTokenizer, "from_pretrained", lambda *_, **__: dummy_tokenizer)
    monkeypatch.setattr(expand_gain, "MemoryCoupledLatentLoopModel", load_model)
    monkeypatch.setattr(expand_gain, "score_expand_gain_file", score)
    monkeypatch.setattr(_distributed.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_distributed.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(_distributed.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(_distributed.dist, "all_gather_object", gather)
    monkeypatch.setattr(_distributed.dist, "destroy_process_group", lambda: events.append("destroy"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    assert expand_gain.main([
        "--input", str(source), "--output", str(output), "--checkpoint", str(checkpoint.parent),
    ]) == output.resolve()
    assert list(read_qa_rows(output)) == rows
    assert events[-2:] == ["gather", "destroy"]
    log = capsys.readouterr().out
    assert "samples=2" in log and "elapsed=" in log
    assert "zero_expand_ll(p50/p90)=" in log and "expand_gain(p10/p50/p90)=" in log
    assert "no_expand(p_min=0.75/0.65,delta=0.10)=50.0%/100.0%" in log


@pytest.mark.parametrize("module", [expand_gain, ecot])
def test_preparation_launches_torchrun_with_allowed_devices(tmp_path, monkeypatch, module):
    output = tmp_path / "out.jsonl"
    args = ["--input", "qa.jsonl", "--output", str(output), "--checkpoint", "state.pt"]
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LWM_ALLOWED_PHYSICAL_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    with pytest.raises(ValueError, match="physical GPUs"):
        module.main(args)

    monkeypatch.setenv("LWM_ALLOWED_PHYSICAL_GPUS", " 3, , 5 ")
    calls = []

    def launch(command, check):
        assert check is True
        calls.append(command)

    monkeypatch.setattr(_distributed.subprocess, "run", launch)
    assert module.main(args) == output.resolve()
    (command,) = calls
    assert "torch.distributed.run" in command and "--nproc-per-node=2" in command
    assert command[-len(args) - 1:] == [module.__name__, *args]


def test_verify_ecot_actions():
    first = "<think>Check the archive.</think><expand>2</expand>"
    second = "<think>Find the river.</think><expand>1</expand>"
    final = "<answer>River Nile</answer>"
    text = first + second + final
    answers = ["Nile", "River Nile"]
    assert ecot.verify_actions(text, [0, 1], answers, 3) == [first, second, final]
    assert ecot.verify_actions(final, [], answers, 1) == [final]
    assert ecot.verify_actions(text, [0, 1], answers, 2) is None
    for rejected in (
        text.replace("River Nile", "Thames"),
        text.replace(">2<", ">1<"),
        text.replace(">2<", ">3<"),
        "<expand>2</expand><expand>1</expand>" + final,
        first + final,
        text + " Extra text",
    ):
        assert ecot.verify_actions(rejected, [0, 1], answers) is None


def _ecot_teacher(tokenizer):
    seen = []
    tokenizer.add_special_tokens({"additional_special_tokens": ["<think>"]})

    def generate(input_ids, attention_mask, do_sample, max_new_tokens):
        assert not do_sample and torch.is_inference_mode_enabled()
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        assert max_new_tokens == 256
        prompt = tokenizer.decode(input_ids[0].tolist())
        assert "Passage 1: [Map]" in prompt and "Passage 2: [Archive]" in prompt
        question = prompt.split("Question: ", 1)[1].split("<|im_end|>", 1)[0]
        seen.append(question)
        answer = "Thames" if "Wrong?" in question else "River Nile"
        text = f"<think>Read the map.</think><expand>1</expand><answer>{answer}</answer>"
        output_ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        return torch.cat([input_ids, torch.tensor([output_ids])], dim=1)

    teacher = SimpleNamespace(
        device=torch.device("cpu"),
        generation_config=SimpleNamespace(eos_token_id=[tokenizer.eos_token_id]),
        eval=lambda: None, generate=generate,
    )
    return teacher, seen


def test_synthesize_ecot_actions_preserves_tags_and_respects_budget(local_model):
    _, tokenizer, _ = local_model
    teacher, calls = _ecot_teacher(tokenizer)
    row = _qa_row(0, 1)
    assert ecot.synthesize_actions(teacher, tokenizer, row, min_tokens=1, max_rounds=2) == [
        "<think>Read the map.</think><expand>1</expand>", "<answer>River Nile</answer>",
    ]
    assert ecot.synthesize_actions(teacher, tokenizer, row, min_tokens=1, max_rounds=1) is None
    assert ecot.synthesize_actions(teacher, tokenizer, row, min_tokens=1, max_tokens=1) is None
    assert len(calls) == 1


def test_synthesize_ecot_file_shard_order_and_round_budget(tmp_path, local_model):
    _, tokenizer, _ = local_model
    teacher, calls = _ecot_teacher(tokenizer)
    rows = [_qa_row(i, i + 1) for i in range(7)]
    rows[1]["question"] += " Wrong?"
    rows[3]["supporting_indices"] = [0, 1]
    source, single, merged = (tmp_path / f"{name}.jsonl" for name in ("qa", "single", "merged"))
    _write_rows(source, rows)

    ecot.synthesize_ecot_file(teacher, tokenizer, source, single, min_tokens=1, max_rounds=2)
    assert calls == [row["question"] for i, row in enumerate(rows) if i != 3]
    actions = ["<think>Read the map.</think><expand>1</expand>", "<answer>River Nile</answer>"]
    assert list(read_qa_rows(single)) == [
        {**row, "actions": actions} for i, row in enumerate(rows) if i not in {1, 3}
    ]

    paths = [
        ecot.synthesize_ecot_file(
            teacher, tokenizer, source, merged, min_tokens=1, max_rounds=2,
            shard_index=i, num_shards=2,
        )
        for i in range(2)
    ]
    ecot._merge_shards(paths[::-1], merged)
    assert merged.read_bytes() == single.read_bytes()


@pytest.mark.parametrize("checkpoint_form", ["base", "directory", "file"])
def test_ecot_cli_uses_frozen_base_model(tmp_path, local_model, monkeypatch, checkpoint_form):
    base_config, _, _ = local_model
    source, output = tmp_path / "qa.jsonl", tmp_path / "ecot.jsonl"
    row = _qa_row(0, 1)
    _write_rows(source, [row])
    if checkpoint_form == "base":
        checkpoint = Path(base_config.model_name_or_path)
    else:
        config = ExperimentConfig(stage="stage_a", model_name_or_path=base_config.model_name_or_path)
        directory = tmp_path / "checkpoint"
        directory.mkdir()
        checkpoint = directory / "state.pt"
        torch.save({"config": config_to_dict(config)}, checkpoint)
        if checkpoint_form == "directory":
            checkpoint = directory
    actions = ["<think>Read the map.</think><expand>1</expand>", "<answer>Nile</answer>"]

    def synthesize(teacher, tokenizer, qa, min_tokens, max_tokens, max_rounds):
        assert (min_tokens, max_tokens, max_rounds) == (1, 128, 2)
        assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
        assert not getattr(teacher, "_hf_peft_config_loaded", False)
        assert tokenizer.eos_token == "<eos>" and qa == row
        return actions

    monkeypatch.setattr(ecot, "synthesize_actions", synthesize)
    assert ecot.main([
        "--input", str(source), "--output", str(output), "--checkpoint", str(checkpoint),
        "--device", "cpu", "--min-tokens", "1", "--max-tokens", "128", "--max-rounds", "2",
    ]) == output.resolve()
    assert list(read_qa_rows(output)) == [{**row, "actions": actions}]


@pytest.mark.parametrize("max_rounds", [0, -1])
def test_synthesize_ecot_rejects_nonpositive_round_budget(tmp_path, capsys, max_rounds):
    output = tmp_path / "out.jsonl"
    with pytest.raises(ValueError, match="max_rounds"):
        ecot.synthesize_ecot_file(None, None, "qa.jsonl", output, max_rounds=max_rounds)
    with pytest.raises(SystemExit) as error:
        ecot.main([
            "--input", "qa.jsonl", "--output", str(output),
            "--checkpoint", "state.pt", "--max-rounds", str(max_rounds),
        ])
    assert error.value.code == 2
    assert "--max-rounds" in capsys.readouterr().err
