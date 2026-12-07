"""验证分段打包与各 rank 的游标同步。"""

from dataclasses import replace
import json
import math
import random

import pytest

from latent_working_memory.v3_3_1 import (
    STAGES, EncodingConfig, ExpansionConfig, ExperimentConfig, ModelConfig, TrainingConfig,
    TrainingDataConfig, TrainingLoopConfig,
)
from latent_working_memory.v3_3_1.chunking import chunk_text
from latent_working_memory.v3_3_1.preparation.records import paragraph_text
from latent_working_memory.v3_3_1.training import data as cursor_data
from latent_working_memory.v3_3_1.training.data import MixedSampleCursor
from latent_working_memory.v3_3_1.training.samples import (
    ContextBudgetError, _supporting_lengths, chat_prompt, compressed_instruct_sample,
    continuation_sample, instruct_ids, lm_chunks, pack_qa, reconstruction_sample,
)


class ByteTokenizer:
    eos_token_id = 256

    def __init__(self):
        self.batches = []

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())

    def __call__(self, texts, add_special_tokens=False):
        self.batches.append(texts)
        return {"input_ids": [self.encode(text, add_special_tokens) for text in texts]}


def qa_row(paragraphs, supports, **fields):
    return {
        "split": "train", "bucket": "hard", "question": "Which river?", "answer": "Nile",
        "paragraphs": paragraphs, "supporting_indices": supports, **fields,
    }


def test_instruct_ids_and_compressed_instruct_sample():
    tokenizer = ByteTokenizer()
    config = ExperimentConfig(stage="stage_a", model=ModelConfig(
        encoding=EncodingConfig(max_chunk_tokens=16, min_chunk_tokens=14),
    ))
    row = {"question": "Which river?", "answer": "Nile"}
    context = "A bridge crosses the Nile. The map shows its route."
    contextual = {**row, "context": f" {context}\n"}
    target = [*b"Nile", tokenizer.eos_token_id]
    assert instruct_ids(row, tokenizer) == {
        **chat_prompt(tokenizer, row["question"]), "answer_ids": target,
    }
    assert instruct_ids(contextual, tokenizer) == {
        **chat_prompt(tokenizer, f"{context}\n\n{row['question']}"), "answer_ids": target,
    }

    sample = compressed_instruct_sample(contextual, tokenizer, config, 35)
    assert sample == {
        "kind": "zero_expand_reg",
        "chunks": chunk_text(context, tokenizer, 16, 14, max_tokens=35),
        "evidence": [],
        **chat_prompt(tokenizer, row["question"]),
        "answer_ids": target,
    }
    with pytest.raises(ValueError, match="compressed instruct sample requires nonempty context"):
        compressed_instruct_sample(row, tokenizer, config, 35)


@pytest.mark.parametrize("index", [-1, 2, True, "0"])
def test_pack_rejects_invalid_support_before_encoding(index):
    tokenizer = ByteTokenizer()
    evidence = {"title": "evidence", "text": "x" * 24}
    distractor = {"title": "map", "text": "short"}
    with pytest.raises(ValueError, match="index out of range"):
        pack_qa(
            qa_row([evidence, distractor], [index]), tokenizer, ExperimentConfig(stage="stage_a"), 42,
        )
    assert tokenizer.batches == []


def test_pack_counts_unique_support_before_distractors():
    tokenizer = ByteTokenizer()
    evidence = {"title": "evidence", "text": "x" * 24}
    distractor = {"title": "map", "text": "short"}
    row = qa_row([evidence, distractor], [0, 0])
    rendered = paragraph_text(evidence)
    assert _supporting_lengths(row, tokenizer, len(rendered)) == ({0: len(rendered)}, len(rendered))
    with pytest.raises(ContextBudgetError, match="supporting paragraphs"):
        pack_qa(row, tokenizer, ExperimentConfig(stage="stage_a"), len(rendered) - 1)
    assert tokenizer.batches == [[rendered], [rendered]]


@pytest.mark.parametrize(("budget", "batch_sizes"), [(14, [1, 32]), (float("inf"), [1, 100])])
def test_pack_batches_distractors(budget, batch_sizes):
    cfg = ExperimentConfig(stage="stage_a")
    tokenizer = ByteTokenizer()
    evidence = {"title": "E", "text": "answer"}
    noise = [{"title": str(i), "text": "distractor"} for i in range(100)]
    sample = pack_qa(qa_row([evidence, *noise], [0]), tokenizer, cfg, budget)
    assert [len(batch) for batch in tokenizer.batches] == batch_sizes
    actual_length = sum(len(chunk.token_ids) for chunk in sample["chunks"])
    selected = [evidence] if budget == 14 else [evidence, *noise]
    assert actual_length == sum(len(paragraph_text(p)) for p in selected)


def test_pack_qa_multihop_dispersion_quota():
    width, ratio = 32, 0.9
    cfg = ExperimentConfig(stage="stage_a", model=ModelConfig(
        encoding=EncodingConfig(max_chunk_tokens=width),
    ))
    supports = [{"title": letter, "text": letter.lower()} for letter in "ABC"]
    noise = [{"title": str(i), "text": "x" * (width - 6)} for i in range(8)]
    row = qa_row([*supports, *noise], [0, 1, 2])
    tokenizer = ByteTokenizer()
    dispersed = 0
    for index in range(20):
        sample = pack_qa(row, tokenizer, cfg, float("inf"), index, seed=31, dispersion_ratio=ratio)
        hops = [set(hop) for hop in sample["evidence_hops"]]
        separated = len(set.union(*hops)) == sum(map(len, hops))
        assert separated == (math.ceil((index + 1) * ratio) > math.ceil(index * ratio))
        dispersed += separated
        text = bytes(token for chunk in sample["chunks"] for token in chunk.token_ids).decode()
        assert sorted(text.removesuffix("\n\n").split("\n\n")) == sorted(
            paragraph_text(p).rstrip("\n") for p in row["paragraphs"]
        )
    assert dispersed == 18


@pytest.mark.parametrize(
    ("body_length", "hops", "evidence", "scores"),
    [
        (28, [(2,), (0, 1)], [2, 0, 1], [0.4, 0.4, 0.9]),
        (25, [(1, 2), (0, 1)], [1, 2, 0], [0.4, 0.9, 0.9]),
    ],
)
def test_pack_maps_only_positive_paragraph_overlap(body_length, hops, evidence, scores):
    cfg = ExperimentConfig(stage="stage_a", model=ModelConfig(
        encoding=EncodingConfig(max_chunk_tokens=16, min_chunk_tokens=16),
    ))
    paragraphs = [{"title": "A", "text": "a" * body_length}, {"title": "B", "text": "b"}]
    row = qa_row(paragraphs, [0, 1], hop_order=[1, 0], loo_scores=[0.4, 0.9])
    sample = pack_qa(row, ByteTokenizer(), cfg, 64, dispersion_ratio=0)
    text = "".join(map(paragraph_text, paragraphs))
    assert [chunk.token_ids for chunk in sample["chunks"]] == [
        tuple(text[i : i + 16].encode()) for i in range(0, len(text), 16)
    ]
    assert sample["evidence_hops"] == hops
    assert sample["evidence"] == evidence
    assert sample["loo_scores"] == scores


@pytest.mark.parametrize(
    ("max_rounds", "expansions"),
    [(4, [1, 2, 3]), (2, [2]), (1, [])],
)
def test_pack_explicit_actions_fall_back_to_largest_overlap(max_rounds, expansions):
    cfg = ExperimentConfig(stage="stage_b_explicit", model=ModelConfig(
        encoding=EncodingConfig(max_chunk_tokens=16, min_chunk_tokens=16),
        expansion=ExpansionConfig(max_rounds=max_rounds),
    ))
    paragraphs = [{"title": "A", "text": "a" * 30}, {"title": "D", "text": "z" * 8}]
    answer = "<answer>Nile</answer>"
    row = qa_row(paragraphs, [0], actions=[
        "Read this. <expand>1</expand>", "Read again. <expand>1</expand>", answer,
    ])
    if not expansions:
        with pytest.raises(ValueError, match="packed E-CoT actions exceed max_rounds"):
            pack_qa(row, ByteTokenizer(), cfg, 64, seed=1)
        return
    sample = pack_qa(row, ByteTokenizer(), cfg, 64, seed=1)
    assert sample["evidence_hops"] == [(0, 1, 2)]
    actions = [f"<expand>{i}</expand>" for i in expansions]
    actions[0] = "Read this. " + actions[0]
    assert sample["actions"] == [*actions, answer]


def test_byte_tokenizer_preserves_character_boundaries():
    text = "abc你def🙂ghi"
    tokenizer = ByteTokenizer()
    chunks = chunk_text(text, tokenizer, 5, 5)
    assert [(c.char_start, c.char_end) for c in chunks] == [(0, 3), (3, 6), (6, 8), (8, 11)]
    assert [bytes(c.token_ids).decode() for c in chunks] == ["abc", "你de", "f🙂", "ghi"]
    assert b"".join(bytes(c.token_ids) for c in chunks) == text.encode()

    capped = chunk_text(text, tokenizer, 5, 5, max_tokens=12)
    assert b"".join(bytes(c.token_ids) for c in capped) == "abc你def".encode()
    assert capped[-1].char_end == 7
    first_byte = chunk_text("你", tokenizer, max_tokens=1)
    assert [bytes(c.token_ids) for c in first_byte] == ["你".encode()[:1]]


@pytest.mark.parametrize(("title", "cap"), [("T", 53), (None, 65)])
def test_lm_chunks_preserve_original_tokens_and_cap(title, cap):
    cfg = ExperimentConfig(stage="stage0", model=ModelConfig(
        encoding=EncodingConfig(max_chunk_tokens=16),
    ))
    tokenizer = ByteTokenizer()
    texts = [f"p{i:03d} text" for i in range(10)]
    chunks = lm_chunks({"title": title, "paragraphs": texts}, tokenizer, cfg, cap)
    prefix = "[T]\n" if title else ""
    expected = prefix + "".join(text + "\n\n" for text in texts)
    assert [token for chunk in chunks for token in chunk.token_ids] == list(expected.encode()[:cap])
    assert all(1 <= len(c.token_ids) <= 16 for c in chunks)
    assert tokenizer.batches == []


def test_short_lm_chunks_and_supervision():
    cfg = ExperimentConfig(stage="stage0")
    tokenizer = ByteTokenizer()
    row = {"paragraphs": ["abcd"]}
    chunks = lm_chunks(row, tokenizer, cfg, 16)
    assert [bytes(c.token_ids) for c in chunks] == [b"abc", b"d\n\n"]
    reconstruction = reconstruction_sample(chunks, tokenizer, random.Random(0))
    assert reconstruction["chunks"] == chunks
    assert reconstruction["answer_ids"] == list(b"abcd\n\n")
    continuation = continuation_sample(chunks, tokenizer)
    assert continuation["chunks"] == chunks[:1]
    assert continuation["answer_ids"] == tuple(b"d\n\n")
    with pytest.raises(ValueError, match="too short for continuation supervision"):
        lm_chunks(row, tokenizer, cfg, 1)
    with pytest.raises(ValueError, match="prefix and a continuation"):
        lm_chunks({"paragraphs": []}, tokenizer, cfg, 16)


@pytest.mark.parametrize("stage", STAGES)
def test_cursor_rank_materialization_matches_global_cursor(tmp_path, stage, monkeypatch):
    def pool(name, rows):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    evidence = [{"title": "map", "text": "bridge"}, {"title": "river", "text": "Nile"}]
    large = {"title": "evidence", "text": "x" * 48}
    noise = [{"title": "elsewhere", "text": "a detail"}]
    data = TrainingDataConfig.for_stage(
        stage,
        lm_path=pool("lm", [{"split": "train", "paragraphs": ["First item. Second item." * 4]}]),
    )
    if stage != "stage0":
        data = replace(
            data,
            qa_path=pool("qa", [
                qa_row([*evidence, *noise], [0, 1], id="multihop"),
                qa_row([large, *noise], [0], id="deferred-support"),
                qa_row([large], [], id="deferred-no-support"),
                qa_row([*evidence, *noise], [1], id="easy", bucket="easy"),
            ]),
            instruct_path=pool("instruct", [{"split": "train", "question": "Say A.", "answer": "A"}]),
        )
    deferred_ids = set()
    if stage == "stage_a":
        data = replace(data, length_curriculum=(42, 1024))

        def record_deferral(check):
            def checked(row, *args):
                try:
                    return check(row, *args)
                except ContextBudgetError:
                    deferred_ids.add(row["id"])
                    raise
            return checked

        for name in ("_supporting_lengths", "_select_qa_paragraphs"):
            monkeypatch.setattr(cursor_data, name, record_deferral(getattr(cursor_data, name)))
    cfg = ExperimentConfig(
        stage=stage,
        model=ModelConfig(encoding=EncodingConfig(max_chunk_tokens=32)),
        training=TrainingConfig.for_stage(
            stage, data=data,
            loop=TrainingLoopConfig(total_steps=4, micro_batch_size=2, gradient_accumulation_steps=8),
        ),
    )
    global_cursor, *workers = [MixedSampleCursor(cfg, ByteTokenizer()) for _ in range(3)]
    try:
        for _ in range(cfg.training.loop.total_steps):
            expected = global_cursor.next_step(world_size=2, rank=None)
            for rank, worker in enumerate(workers):
                step = worker.next_step(world_size=2, rank=rank)
                assert step == [
                    [sample if stage == "stage0" or i % 2 == rank else None
                     for i, sample in enumerate(batch)]
                    for batch in expected
                ]
                assert worker.state_dict() == global_cursor.state_dict()
        if stage != "stage0":
            assert all(
                len(worker.tokenizer.batches) < len(global_cursor.tokenizer.batches)
                for worker in workers
            )
        if stage == "stage_a":
            assert deferred_ids == {"deferred-support", "deferred-no-support"}
    finally:
        for cursor in (global_cursor, *workers):
            cursor.close()
