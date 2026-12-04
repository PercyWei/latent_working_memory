"""验证分段打包与各 rank 的游标同步。"""

from dataclasses import replace
import json

import pytest

from latent_working_memory.v3_3_1 import (
    STAGES, EncodingConfig, ExperimentConfig, ModelConfig, TrainingConfig,
    TrainingDataConfig, TrainingLoopConfig,
)
from latent_working_memory.v3_3_1.preparation.records import paragraph_text
from latent_working_memory.v3_3_1.training.data import MixedSampleCursor
from latent_working_memory.v3_3_1.training.samples import ContextBudgetError, pack_qa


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


def test_pack_validates_support_and_counts_continuation_headers_before_distractors():
    cfg = ExperimentConfig(stage="stage_a", model=ModelConfig(
        encoding=EncodingConfig(max_chunk_tokens=32),
    ))
    tokenizer = ByteTokenizer()
    evidence = {"title": "evidence", "text": "x" * 24}
    distractor = {"title": "map", "text": "short"}
    assert len(paragraph_text(evidence)) < 42
    with pytest.raises(ValueError, match="index out of range"):
        pack_qa(qa_row([evidence, distractor], [2]), tokenizer, cfg, 42)
    assert tokenizer.batches == []
    with pytest.raises(ContextBudgetError, match="supporting paragraphs"):
        pack_qa(qa_row([evidence, distractor], [0]), tokenizer, cfg, 42)
    assert tokenizer.batches == [[paragraph_text(evidence)]]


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


@pytest.mark.parametrize("stage", STAGES)
def test_cursor_rank_materialization_matches_global_cursor(tmp_path, stage):
    def pool(name, rows):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    evidence = [{"title": "map", "text": "bridge"}, {"title": "river", "text": "Nile"}]
    large = {"title": "evidence", "text": "x" * 24}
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
    if stage == "stage_a":
        data = replace(data, length_curriculum=(42, 1024))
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
    finally:
        for cursor in (global_cursor, *workers):
            cursor.close()
