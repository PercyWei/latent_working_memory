"""验证分段打包与各 rank 的游标同步。"""

from dataclasses import replace
import json
import math
import random

import pytest

from latent_working_memory.v3_3_1 import (
    STAGES, EncodingConfig, ExpansionConfig, ExperimentConfig, ModelConfig,
    OnlineStageCObjectiveConfig, StageAObjectiveConfig, TrainingConfig, TrainingDataConfig,
    TrainingLoopConfig,
)
from latent_working_memory.v3_3_1.chunking import Chunk, chunk_text
from latent_working_memory.v3_3_1.config import MULTIHOP_SOURCES, QA_LENGTHS, QA_SOURCES, SINGLEHOP_SOURCES
from latent_working_memory.v3_3_1.preparation.records import paragraph_text
from latent_working_memory.v3_3_1.training import sampling
from latent_working_memory.v3_3_1.training.data import MixedSampleCursor
from latent_working_memory.v3_3_1.training.samples import (
    AE_PROMPTS, DEFAULT_SYSTEM_PROMPT, QA_SYSTEM_PROMPT, ContextBudgetError, _supporting_lengths,
    chat_prompt, compressed_instruct_sample, continuation_sample, instruct_ids,
    interleaved_lm_sample, lm_chunks, memory_prompt, ntp_span_indices, pack_qa, qa_ids,
    reconstruction_sample,
)


class ByteTokenizer:
    eos_token_id = 256

    def __init__(self):
        self.batches = []

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()

    def __call__(self, texts, add_special_tokens=False):
        self.batches.append(texts)
        return {"input_ids": [self.encode(text, add_special_tokens) for text in texts]}


def qa_row(paragraphs, supports, **fields):
    return {
        "split": "train", "question": "Which river?", "answer": "Nile",
        "paragraphs": paragraphs, "supporting_indices": supports, **fields,
    }


def test_instruct_ids_and_compressed_instruct_sample():
    tokenizer = ByteTokenizer()
    config = ExperimentConfig(stage="stage_a", model=ModelConfig.for_stage(
        "stage_a",
        encoding=EncodingConfig(max_chunk_tokens=16, min_chunk_tokens=14),
    ))
    row = {"question": "\n\nWhich river?", "answer": "Nile"}
    context = "A bridge crosses the Nile. The map shows its route."
    contextual = {**row, "context": f" {context}\n"}
    target = [*b"Nile", tokenizer.eos_token_id]
    system = list(b"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n")
    question = b"Which river?<|im_end|>\n<|im_start|>assistant\n"
    assert instruct_ids(row, tokenizer) == {
        "system_ids": system, "question_ids": list(question), "answer_ids": target,
    }
    assert instruct_ids(contextual, tokenizer) == {
        "system_ids": system, "question_ids": [*context.encode(), *b"\n\n", *question],
        "answer_ids": target,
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


def test_qa_prompt_and_packing_keep_context_inside_the_user_turn():
    tokenizer = ByteTokenizer()
    paragraph = {"title": "map", "text": "A bridge across the Nile."}
    row = qa_row([paragraph], [0])
    ids = qa_ids(row, tokenizer)
    assert bytes(ids["system_ids"]).decode() == (
        "<|im_start|>system\nAnswer the question using the provided context. Give only a short answer."
        "<|im_end|>\n<|im_start|>user\nContext:\n"
    )
    assert bytes(ids["question_ids"]) == b"\n\nQuestion: Which river?<|im_end|>\n<|im_start|>assistant\n"
    assert ids["answer_ids"] == [*b"Nile", tokenizer.eos_token_id]
    packed = pack_qa(row, tokenizer, ExperimentConfig(stage="stage_a"), 128)
    assert {key: packed[key] for key in ids} == ids
    tokenizer.eos_token_id = None
    assert qa_ids(row, tokenizer)["answer_ids"] == list(b"Nile")


def test_chat_prompt_uses_and_caches_rendered_template_bounds():
    class TemplateTokenizer(ByteTokenizer):
        chat_template = "test-template"
        bos_token = "<bos>"
        eos_token = "<eos>"

        def __init__(self):
            super().__init__()
            self.system_prompts = []

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert not tokenize and add_generation_prompt and not enable_thinking
            system, user = messages
            assert system["role"] == "system" and user == {
                "role": "user", "content": "<|lwm_memory_slot_placeholder|>",
            }
            self.system_prompts.append(system["content"])
            return f"{self.bos_token}{self.chat_template}/{system['content']}/{user['content']}{self.eos_token}"

    first, second = TemplateTokenizer(), TemplateTokenizer()
    prompt = chat_prompt(first, "Nile?")
    assert bytes(prompt["system_ids"]).decode() == f"<bos>test-template/{QA_SYSTEM_PROMPT}/Context:\n"
    assert bytes(prompt["question_ids"]) == b"\n\nQuestion: Nile?<eos>"
    assert chat_prompt(second, "Nile?") == prompt
    assert second.system_prompts == []
    memory_prompt(first, "Continue the passage.")
    assert first.system_prompts == [QA_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT]

    for field, value in (("bos_token", "<b>"), ("eos_token", "<e>"), ("chat_template", "other-template")):
        setattr(second, field, value)
        updated = chat_prompt(second, "Nile?")
        assert updated != prompt
        prompt = updated
    assert second.system_prompts == [QA_SYSTEM_PROMPT] * 3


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
    cfg = ExperimentConfig(stage="stage_a", model=ModelConfig.for_stage(
        "stage_a",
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
        (28, [(0, 1), (2,)], [2, 0, 1], [0.4, 0.4, 0.9]),
        (25, [(0, 1), (1, 2)], [1, 2, 0], [0.4, 0.9, 0.9]),
    ],
)
def test_pack_maps_only_positive_paragraph_overlap(body_length, hops, evidence, scores):
    cfg = ExperimentConfig(stage="stage_a", model=ModelConfig.for_stage(
        "stage_a",
        encoding=EncodingConfig(max_chunk_tokens=16, min_chunk_tokens=16),
    ))
    # 第 1 段在上下文和跳序中均排在前面，训练仍先取第 0 段的块。
    paragraphs = [{"title": "A", "text": "a"}, {"title": "B", "text": "b" * body_length}]
    row = qa_row(paragraphs, [1, 0], hop_order=[1, 0], loo_scores=[0.9, 0.4])
    sample = pack_qa(row, ByteTokenizer(), cfg, 64, seed=1, dispersion_ratio=0)
    text = "".join(map(paragraph_text, reversed(paragraphs)))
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
    cfg = ExperimentConfig(stage="stage_b_explicit", model=ModelConfig.for_stage(
        "stage_b_explicit",
        encoding=EncodingConfig(max_chunk_tokens=16, min_chunk_tokens=16),
        expansion=replace(ExpansionConfig.for_stage("stage_b_explicit"), max_rounds=max_rounds),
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
    cfg = ExperimentConfig(stage="stage0", model=ModelConfig.for_stage(
        "stage0",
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
    continuation = continuation_sample(chunks, tokenizer)
    assert continuation == {
        "kind": "zero_expand_reg", "chunks": chunks[:1], "evidence": [],
        **memory_prompt(tokenizer, "Continue the passage."), "answer_ids": tuple(b"d\n\n"),
    }
    with pytest.raises(ValueError, match="too short for continuation supervision"):
        lm_chunks(row, tokenizer, cfg, 1)
    with pytest.raises(ValueError, match="prefix and a continuation"):
        lm_chunks({"paragraphs": []}, tokenizer, cfg, 16)


@pytest.mark.parametrize("eos", [256, None])
def test_reconstruction_selects_contiguous_chunks_before_choosing_ae_prompt(eos):
    chunks = [Chunk((i,)) for i in range(8)]
    tokenizer = ByteTokenizer()
    tokenizer.eos_token_id = eos
    rng = random.Random(9)
    count = rng.randint(1, 2)
    start = rng.randrange(len(chunks) - count + 1)
    prompt = rng.choice(AE_PROMPTS)
    assert len(set(AE_PROMPTS)) == 8
    assert reconstruction_sample(chunks, tokenizer, random.Random(9)) == {
        "kind": "ae", "chunks": chunks[start : start + count],
        **memory_prompt(tokenizer, prompt),
        "answer_ids": [*range(start, start + count), *([eos] if eos is not None else [])],
    }


@pytest.mark.parametrize(("size", "spans", "compressed", "raw"), [
    (2, ((1, 1),), (0,), ((1, 2),)),
    (3, ((2, 1),), (0, 1), ((2, 3),)),
    (12, ((1, 1), (2, 1), (1, 1), (4, 1)), (0, 2, 3, 5, 7, 8, 9, 10),
     ((1, 2), (4, 5), (6, 7), (11, 12))),
])
def test_interleaved_lm_uses_positive_spans_and_no_chatml(size, spans, compressed, raw):
    chunks = [Chunk((i,)) for i in range(size)]
    assert interleaved_lm_sample(chunks, random.Random(0)) == {
        "kind": "ntp", "chunks": chunks, "spans": spans,
    }
    assert ntp_span_indices(chunks, spans) == (compressed, raw)


@pytest.mark.parametrize("spans", [(), (2,), ((1,),), ((1, 1, 1),), ((0, 3),), ((True, 2),), ((1, 1),)])
def test_ntp_span_indices_reject_malformed_spans(spans):
    with pytest.raises(ValueError, match="spans"):
        ntp_span_indices([Chunk((i,)) for i in range(3)], spans)


def test_interleaved_lm_requires_both_prefix_and_continuation():
    with pytest.raises(ValueError, match="prefix and a continuation"):
        interleaved_lm_sample([Chunk((0,))], random.Random(0))


@pytest.fixture
def pool(tmp_path):
    def write_pool(name, rows):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    return write_pool


@pytest.mark.parametrize("stage", STAGES)
def test_cursor_rank_materialization_matches_global_cursor(pool, stage, monkeypatch):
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
                qa_row([*evidence, *noise], [1], id="single-hop"),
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
            monkeypatch.setattr(sampling, name, record_deferral(getattr(sampling, name)))
    cfg = ExperimentConfig(
        stage=stage,
        model=ModelConfig.for_stage(stage, encoding=EncodingConfig(max_chunk_tokens=32)),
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


@pytest.mark.parametrize(("n", "gold", "limit"), [
    (5, 5, 0), (5, 3, 1), (6, 2, 4), (10, 3, 5), (11, 2, 9), (64, 2, 10), (64, 13, 0),
])
def test_dat_clips_tiers_and_renormalizes(n, gold, limit):
    rng = random.Random(42)
    counts = [sampling._dat_extra_count(n, gold, rng) for _ in range(6000)]
    assert set(counts) == set(range(limit + 1))
    groups = [(0, 0, 2), (1, 2, 2), (3, 5, 1), (6, limit, 1)]
    total = sum(weight for low, _, weight in groups if low <= limit)
    for low, high, weight in groups:
        for k in range(low, min(high, limit) + 1):
            expected = weight / total / (min(high, limit) - low + 1)
            assert counts.count(k) / len(counts) == pytest.approx(expected, abs=0.02)


def test_dat_mixed_samples_top_hits_and_fills_shortfalls():
    texts = ["river", "river river", "river river", "river river", "river river",
             "river mouth", "bridge", "plain", "hill", "town", "port", "lake"]
    sample = {"chunks": [Chunk(tuple(text.encode())) for text in texts], "evidence": [0]}
    # 这些种子均抽到 k=2 的 BM25 分支。重复的原文块作为独立候选。
    for seed in (4, 8, 15, 28, 46, 75):
        hits = sampling._stage_a_extras(sample, "river", ByteTokenizer(), "mixed", seed)
        assert len(set(hits)) == 2 and set(hits) <= {1, 2, 3, 4}
        partial = sampling._stage_a_extras(sample, "bridge", ByteTokenizer(), "mixed", seed)
        assert len(set(partial)) == 2 and 6 in partial and 0 not in partial
        missing = sampling._stage_a_extras(sample, "desert", ByteTokenizer(), "mixed", seed)
        assert len(set(missing)) == 2 and 0 not in missing


def test_stage_a_dat_paired_sampling_and_rank_resume(pool):
    paragraphs = [
        {"title": f"{i:02}", "text": ("river " if i % 3 else "field ") * 4 + "."}
        for i in range(24)
    ]
    data = TrainingDataConfig.for_stage(
        "stage_a", length_curriculum=(192, 512, 1024),
        lm_path=pool("lm", [{"split": "train", "paragraphs": ["First item. Second item." * 4]}]),
        qa_path=pool("qa", [
            qa_row(paragraphs, [1, 2], question="Which river?"),
            qa_row(paragraphs, [0, 3], question="Which field?"),
        ]),
        instruct_path=pool("instruct", [{"split": "train", "question": "Say A.", "answer": "A"}]),
    )
    model = ModelConfig.for_stage("stage_a", encoding=EncodingConfig(max_chunk_tokens=32))
    loop = TrainingLoopConfig(total_steps=3, gradient_accumulation_steps=32)

    def cursor(strategy):
        training = TrainingConfig.for_stage(
            "stage_a", data=data, loop=loop, objective=StageAObjectiveConfig(dat_strategy=strategy),
        )
        cfg = ExperimentConfig(stage="stage_a", model=model, training=training)
        return MixedSampleCursor(cfg, ByteTokenizer())

    cursors = [cursor(s) for s in ("baseline", "random", "mixed", "mixed")]
    baseline, uniform, mixed, worker = cursors
    counts, changed = set(), False
    try:
        for rank in (0, 1, 0):
            worker.load_state_dict(mixed.state_dict())
            batches = mixed.next_step(2)
            assert worker.next_step(2, rank) == [
                [sample if i == rank else None for i, sample in enumerate(batch)] for batch in batches
            ]
            for batch in zip(baseline.next_step(2), uniform.next_step(2), batches, strict=True):
                for base, rand, mix in zip(*batch, strict=True):
                    if base["kind"] == "qa_collab":
                        gold = set(base["evidence"])
                        original = set(base.pop("expanded"))
                        assert gold <= original and len(original - gold) <= 2
                        a, b = rand.pop("expanded"), mix.pop("expanded")
                        assert len(a) == len(set(a)) == len(b) == len(set(b))
                        assert gold.issubset(a) and gold.issubset(b)
                        counts.add(len(a) - len(gold))
                        changed |= set(a) != set(b)
                    assert base == rand == mix
            assert all(c.state_dict() == baseline.state_dict() for c in (uniform, mixed, worker))
        assert 0 in counts and max(counts) >= 6 and changed
    finally:
        for c in cursors:
            c.close()


def test_continuous_gain_rank_order_and_roll_in(tmp_path):
    paragraphs = [{"title": str(i), "text": "Chunk. " * 33} for i in range(76)]

    def pool(name, sources, supports):
        path = tmp_path / f"{name}.jsonl"
        rows = [
            qa_row(paragraphs, supports, id=s, source=s, answer=s, native_paragraph_count=3)
            for s in sources
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    training = TrainingConfig.for_stage(
        "stage_c",
        objective=OnlineStageCObjectiveConfig(
            halt_supervision="continuous_gain", qa_ratio=1, zero_expand_ratio=0, instruct_ratio=0,
        ),
        data=TrainingDataConfig.for_stage(
            "stage_c",
            qa_path=pool("multi", MULTIHOP_SOURCES, [0, 1]),
            qa_singlehop_path=pool("single", SINGLEHOP_SOURCES, [0]),
            qa_source_ratios=dict.fromkeys(QA_SOURCES, 0.2),
            qa_length_ratios=dict.fromkeys(QA_LENGTHS, 0.2),
        ),
        loop=TrainingLoopConfig(total_steps=5, micro_batch_size=1, gradient_accumulation_steps=1),
    )
    config = ExperimentConfig(stage="stage_c", seed=42, training=training)
    # 重构前固定种子下，各列依次是 rank 0–4 的数据来源与自主展开标记。
    expected = [
        ("original", ["nq", "hotpotqa", "2wiki", "musique", "squad"], [False, True, True, True, False]),
        ("4k", ["2wiki", "musique", "hotpotqa", "squad", "nq"], [False, True, True, False, False]),
        ("8k", ["2wiki", "hotpotqa", "musique", "squad", "nq"], [True, False, False, False, False]),
        ("8k-16k", ["2wiki", "musique", "nq", "hotpotqa", "squad"], [True, False, False, True, True]),
        ("16k-32k", ["2wiki", "hotpotqa", "squad", "musique", "nq"], [True, False, False, False, False]),
    ]
    workers = [MixedSampleCursor(config, ByteTokenizer()) for _ in QA_SOURCES]
    try:
        for length, sources, self_expand in expected:
            for rank, cursor in enumerate(workers):
                (batch,) = cursor.next_step(world_size=len(workers), rank=rank)
                sample = batch[rank]
                assert sample["qa_length"] == length
                source = bytes(sample["answer_ids"][:-1]).decode()
                assert source == sources[rank]
                assert sample["self_expand"] == self_expand[rank]
            assert all(w.state_dict() == workers[0].state_dict() for w in workers[1:])
    finally:
        for cursor in workers:
            cursor.close()
