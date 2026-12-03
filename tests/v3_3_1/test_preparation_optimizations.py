from contextlib import nullcontext
import random
from types import SimpleNamespace

import pytest

from latent_working_memory.v3_3_1 import ExperimentConfig
from latent_working_memory.v3_3_1.preparation import bucketing, qa_pool
from latent_working_memory.v3_3_1.preparation.bm25 import BM25
from latent_working_memory.v3_3_1.preparation.records import atomic_output, write_row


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
