from contextlib import nullcontext
from dataclasses import replace
import json
import random
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from latent_working_memory.v3_3_1 import (
    ExperimentConfig, StageAObjectiveConfig, TrainingConfig, TrainingDataConfig,
)
from latent_working_memory.v3_3_1.preparation import bucketing, corpus, qa_pool, stage0
from latent_working_memory.v3_3_1.preparation.bm25 import BM25
from latent_working_memory.v3_3_1.preparation.records import (
    atomic_output, read_rows, wikipedia_row, write_row,
)
from latent_working_memory.v3_3_1.training.data import MixedSampleCursor, _Pool


def _write_rows(path, rows):
    with atomic_output(path) as stream:
        for row in rows:
            write_row(stream, row)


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
    sampled = list(read_rows(output_path, split="train"))
    assert len({row["id"] for row in sampled}) == len(sampled) == 3
    assert all(row in expected for row in sampled)
    assert sampled != expected[:3]
    corpus.extract_fineweb(fineweb_dir, output_path, limit=3, min_chars=len(content), seed=7)
    assert output_path.read_bytes() == sample
    corpus.extract_fineweb(fineweb_dir, output_path, limit=3, min_chars=len(content), seed=42)
    assert output_path.read_bytes() != sample

    corpus.extract_fineweb(fineweb_dir, output_path, min_chars=len(content))
    assert list(read_rows(output_path, split="train")) == expected

    wiki_path = tmp_path / "wikipedia.jsonl"
    _write_rows(wiki_path, [])
    stage0_dir = tmp_path / "stage0"
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text.encode())
    stage0.build_stage0(output_path, wiki_path, stage0_dir, tokenizer, min_tokens=1, max_tokens=24)
    lm_path = stage0_dir / "lm.jsonl"
    assert [row["id"] for row in read_rows(lm_path, split="train")] == [
        f"fineweb:{row['id']}:{part}" for row in expected for part in range(2)
    ]

    train_path, dev_path = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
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
    sampled = list(read_rows(output_path, split="train"))
    assert len({row["id"] for row in sampled}) == len(sampled) == 3
    assert {row["id"] for row in sampled} <= {str(row["id"]) for row in valid}
    corpus.extract_wikipedia(wiki_dir, output_path, limit=3, seed=7)
    assert output_path.read_bytes() == sample

    corpus.extract_wikipedia(wiki_dir, output_path, limit=20)
    rows = list(read_rows(output_path, split="train"))
    expected = {
        str(row["id"]): {
            "id": str(row["id"]), "source": "wikipedia", "split": "train", **wikipedia_row(row),
        }
        for row in valid
    }
    assert {row["id"]: row for row in rows} == expected


def test_prepare_instruct_deduplicates_and_splits_disjoint_pools(tmp_path):
    input_path = tmp_path / "PwC_train.jsonl"
    train_path = tmp_path / "train" / "instruct.jsonl"
    dev_path = tmp_path / "dev" / "instruct.jsonl"
    raw = {"input": "  Context. ", "prompt": " Who? ", "answer": " A "}
    _write_rows(input_path, [
        raw,
        dict(raw, input="Context."),
        {"prompt": "Who?", "answer": "A"},
        dict(raw, prompt=" "),
        dict(raw, answer=None),
        dict(raw, input="Longer context."),
        dict(raw, answer="B"),
        dict(raw, input="Else."),
        dict(raw, input="Here."),
    ])
    original = input_path.read_bytes()
    expected = [
        {"id": f"pwc:{i}", "source": "pwc", "question": f"{context}\n\nWho?", "answer": answer}
        for i, context, answer in (
            (0, "Context.", "A"), (6, "Context.", "B"), (7, "Else.", "A"), (8, "Here.", "A"),
        )
    ]
    max_chars = len(expected[0]["question"])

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
            assert isinstance(pool, _Pool)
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
    train = list(read_rows(tmp_path / "train/instruct.jsonl", split="train"))
    dev = list(read_rows(tmp_path / "dev/instruct.jsonl", split="dev"))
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
        assert [row["id"] for row in read_rows(tmp_path / f"sources/{source}.jsonl")] == [doc_id]

    with pytest.raises(SystemExit) as error:
        corpus.main(["prepare"])
    assert error.value.code == 2
    assert "invalid choice: 'prepare'" in capsys.readouterr().err


@pytest.mark.parametrize(("dev_ratio", "dev_documents"), [(0.05, 1), (0.95, 2)])
def test_split_lm_keeps_complete_documents_in_disjoint_cursor_pools(
    tmp_path, dev_ratio, dev_documents,
):
    input_path = tmp_path / "all.jsonl"
    train_path, dev_path = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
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
        loaded_train = list(read_rows(train_path, split="train"))
        loaded_dev = list(read_rows(dev_path, split="dev"))
        train_row_ids = {r["id"] for r in loaded_train}
        assert loaded_train == [r for r in rows if r["id"] in train_row_ids]
        assert [dict(r, split="train") for r in loaded_dev] == [
            r for r in rows if r["id"] not in train_row_ids
        ]
    finally:
        cursor.close()


@pytest.mark.parametrize("duplicate_identity", [False, True])
def test_split_qa_counts_and_keeps_source_ids_disjoint(tmp_path, duplicate_identity):
    input_path = tmp_path / "all.jsonl"
    train_path, dev_path = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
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

    train = _Pool(train_path, "qa", limit=None, dev=False)
    dev = _Pool(dev_path, "qa", limit=None, dev=True)
    assert not train.ids & dev.ids
    assert train.ids | dev.ids == {(row["source"], str(row["id"])) for row in rows}
    assert len(dev.ids) == 3
    assert len(train.offsets) + len(dev.offsets) == len(rows)
    assert len(list(read_rows(dev_path, split="dev"))) == len(dev.offsets)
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


def test_wikipedia_passages_batch_lengths(tmp_path, monkeypatch):
    path = tmp_path / "wiki.jsonl"
    with atomic_output(path) as stream:
        write_row(stream, {"title": "A", "text": "long " * 10 + "\nfirst\nsecond"})
        write_row(stream, {"title": "a", "text": "duplicate"})
        write_row(stream, {"title": "B", "text": "third paragraph"})

    calls = []

    def tokenizer(texts, add_special_tokens):
        assert not add_special_tokens
        calls.append(texts)
        return {"input_ids": [[0] * len(text.split()) for text in texts]}

    monkeypatch.setattr(qa_pool, "reserved_wiki_title", lambda _: False)
    assert list(qa_pool._wiki_passages(path, False, tokenizer, 4, set())) == [
        ({"title": "A", "text": "first"}, 2),
        ({"title": "a", "text": "duplicate"}, 2),
        ({"title": "B", "text": "third paragraph"}, 3),
    ]
    assert len(calls) == 1


@pytest.mark.parametrize(("hard_index", "limits"), [(7, [256]), (2048, [256, 2048, None])])
def test_qa_expansion_falls_back_when_hard_candidates_exhausted(monkeypatch, hard_index, limits):
    calls = []

    def rank(query, limit):
        assert query == "Question"
        calls.append(limit)
        return range(2049)[:limit]

    wiki = SimpleNamespace(
        passages=list(range(2049)), rank=rank,
        negative_filter=lambda *_: lambda i: i in (0, 1, hard_index),
    )
    qa = {"question": "Question", "paragraphs": [], "answer": "Answer", "answer_aliases": []}
    monkeypatch.setattr(qa_pool, "_random_indices", lambda *_: iter((0, 1)))
    total, counts = qa_pool._expand(qa, wiki, [1] * 2049, [], 0, 3, 3, random.Random(0))
    assert calls == limits
    assert total == 3 and counts == {"random": 2, "hard": 1}
    assert qa["paragraphs"] == [0, 1, hard_index]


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
    output = tmp_path / "gold-all"
    qa_path = output / "qa.jsonl"
    metadata = output / "preparation-qa.json"

    seen = []
    expand_draws = 0
    original_native = qa_pool._native

    def track_native(raw, source):
        seen.append(raw["id"])
        return original_native(raw, source)

    def expand(qa, _wiki, _lengths, _entities, total, _minimum, _maximum, rng):
        if qa["id"] == seen[0]:
            assert rng.getstate() == random.Random(7).getstate()
        for _ in range(expand_draws):
            rng.random()
        return total, {}

    monkeypatch.setattr(qa_pool, "_native", track_native)
    monkeypatch.setattr(qa_pool, "_expand", expand)
    monkeypatch.setattr(qa_pool.AutoTokenizer, "from_pretrained", lambda *_, **__: tokenizer)

    args = (paths, wiki, output, tokenizer, sources)
    for cap in (0, -1):
        with pytest.raises(ValueError, match="max_per_source"):
            qa_pool.build_qa_pool(*args, max_per_source=cap)
    with pytest.raises(ValueError, match="max_per_source"):
        qa_pool.build_qa_pool(
            paths[0], wiki, output, tokenizer, "musique", dev_ext=True, max_per_source=3,
        )

    stats = qa_pool.build_qa_pool(*args, seed=7, max_per_source=3)
    assert stats["samples"] == {"hotpotqa": 5, "2wiki": 3}
    assert json.loads(metadata.read_text(encoding="utf-8"))["max_per_source"] == 3
    selected_ids = [row["id"] for row in read_rows(qa_path, split="train")]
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
    ]
    for path, source in zip(paths, sources, strict=True):
        cli.extend(["--qa", str(path), "--source", source])
    assert qa_pool.main(cli) == stats
    assert qa_path.read_bytes() == saved
    assert seen == selected_ids

    seen.clear()
    stats = qa_pool.build_qa_pool(*args, seed=7)
    assert stats["max_per_source"] is None
    assert seen == [identifier for ids in source_ids for identifier in ids]


@pytest.mark.parametrize("ecot", [False, True])
def test_bucketing_shards_merge_in_source_order(tmp_path, monkeypatch, ecot):
    source = tmp_path / "input.jsonl"
    single = tmp_path / "single.jsonl"
    merged = tmp_path / "merged.jsonl"
    with atomic_output(source) as stream:
        for i in [7, 5, 6, 1, 2, 5, 4]:
            write_row(stream, {"id": str(i)})

    model = SimpleNamespace(
        config=ExperimentConfig(),
        backbone=SimpleNamespace(disable_adapter=nullcontext, get_base_model=lambda: None),
    )
    monkeypatch.setattr(bucketing, "bucket_sample", lambda _m, _t, row, *_: dict(row, bucket="easy"))
    monkeypatch.setattr(bucketing, "pack_qa", lambda *args, **kwargs: {"evidence": [0]})
    monkeypatch.setattr(
        bucketing, "synthesize_actions",
        lambda _m, _t, row, *_: None if row["id"] in {"5", "7"} else ["action"],
    )
    bucketing.bucket_file(model, None, source, single, ecot=ecot)
    paths = [
        bucketing.bucket_file(model, None, source, merged, ecot=ecot, shard_index=i, num_shards=2)
        for i in range(2)
    ]
    bucketing._merge_shards(paths[::-1], merged)
    assert merged.read_bytes() == single.read_bytes()


def test_bucketing_launches_torchrun_with_allowed_devices(tmp_path, monkeypatch):
    output = tmp_path / "out.jsonl"
    args = ["--input", "qa.jsonl", "--output", str(output), "--checkpoint", "state.pt"]
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LWM_ALLOWED_PHYSICAL_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    with pytest.raises(ValueError, match="physical GPUs"):
        bucketing.main(args)

    monkeypatch.setenv("LWM_ALLOWED_PHYSICAL_GPUS", " 3, , 5 ")
    calls = []
    monkeypatch.setattr(bucketing.subprocess, "run", lambda command, check: calls.append(command))
    assert bucketing.main(args) == output.resolve()
    (command,) = calls
    assert "torch.distributed.run" in command and "--nproc-per-node=2" in command
    assert command[-len(args):] == args
