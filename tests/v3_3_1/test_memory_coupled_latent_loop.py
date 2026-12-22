"""离线双层 Qwen3 上的 Route 2 核心不变量。"""

from collections import Counter
from dataclasses import replace
from itertools import product
import json
import random

import pytest
import torch
from tensordict import TensorDict
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.runtime import capture_rng, restore_rng
from latent_working_memory.v3_3_1 import (
    AdapterLoraConfig,
    Chunk,
    ComputeConfig,
    EncodingConfig,
    ExpansionConfig,
    ExperimentConfig,
    MemoryCoupledLatentLoopModel,
    ModelConfig,
    ModelLoraConfig,
    StageAObjectiveConfig,
    StageCObjectiveConfig,
    TrainingConfig,
    TrainingEngine,
    WrappingConfig,
    chunk_text,
    config_to_dict,
    honest_ecr,
    load_config,
)
from latent_working_memory.v3_3_1 import attention
from latent_working_memory.v3_3_1.attention import suffix_forward
from latent_working_memory.v3_3_1.generation import ACTION_PATTERN
from latent_working_memory.v3_3_1.modules import AdaptiveMeanPoolCompressor
from latent_working_memory.v3_3_1.training.balancing import local_samples, sample_work
from latent_working_memory.v3_3_1.training.dev import validate
from latent_working_memory.v3_3_1.training.samples import (
    interleaved_lm_sample,
    lm_chunks,
    ntp_span_indices,
    reconstruction_sample,
)
from latent_working_memory.v3_3_1.training.schedule import context_cap


WRAPPING_PRESETS = (
    WrappingConfig(wrap_coarse=False, wrap_fine=True, wrap_memory=True, num_sink_tokens=4),
    WrappingConfig(wrap_coarse=True, wrap_fine=True, wrap_memory=False),
    WrappingConfig(wrap_coarse=False, wrap_fine=False, wrap_memory=False, num_sink_tokens=2),
)


def tiny_model(
    stage="stage_c", *, encoding=None, wrapping=None, expansion=None, compute=None,
    encoder_dropout=0.0, decoder_dropout=0.0, decoder_rank=4, objective=None, num_hidden_layers=2,
):
    torch.manual_seed(21)
    cfg = Qwen3Config(
        num_hidden_layers=num_hidden_layers,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        attn_implementation="sdpa",
    )
    exp = ExperimentConfig(
        stage=stage,
        model=ModelConfig.for_stage(
            stage,
            encoding=encoding or EncodingConfig(num_coarse_tokens=3),
            wrapping=wrapping or WrappingConfig.for_stage(stage),
            expansion=expansion or ExpansionConfig.for_stage(stage),
            lora=ModelLoraConfig(
                encoder=AdapterLoraConfig(rank=4, alpha=8, dropout=encoder_dropout),
                decoder=(
                    AdapterLoraConfig(rank=decoder_rank, alpha=8, dropout=decoder_dropout)
                    if stage != "stage0" else None
                ),
            ),
        ),
        compute=compute or ComputeConfig(dtype="float32", attention_implementation="sdpa"),
        training=TrainingConfig.for_stage(stage, **({"objective": objective} if objective else {})),
    )
    return MemoryCoupledLatentLoopModel(exp, Qwen3ForCausalLM(cfg))


def tiny_sample(n=4):
    chunks = [Chunk(tuple(range(i + 7, i + 12))) for i in range(n)]
    return dict(
        kind="qa_collab",
        chunks=chunks,
        system_ids=(1, 2),
        question_ids=(4, 5),
        answer_ids=(6, 3),
        evidence=(0, 1),
    )


@pytest.mark.parametrize(
    ("wrapping", "coarse_drop", "fine_drop", "parameter_names"),
    [
        (WRAPPING_PRESETS[0], 4, 0, {"fine_start", "fine_end", "mem_start", "mem_end", "sink"}),
        (WRAPPING_PRESETS[1], 0, 0, {"coarse_start", "coarse_end", "fine_start", "fine_end"}),
        (WRAPPING_PRESETS[2], 2, 2, {"sink"}),
    ],
)
@torch.no_grad()
def test_compact_rope_against_full_sequence(wrapping, coarse_drop, fine_drop, parameter_names):
    model = tiny_model(wrapping=wrapping).eval()
    decoder, markers = model.decoder, model.m4
    assert set(dict(markers.named_parameters())) == parameter_names
    chunks = [Chunk(tuple(range(20, 27))), Chunk(tuple(range(30, 38)))]
    system_ids, question_ids = tuple(range(1, 13)), (14, 15, 16, 17)
    coarse = torch.randn(2, 3, decoder.config.hidden_size)
    memory = model.prefill_memory(chunks, system_ids, coarse)
    view = model._view(memory, {0})
    # An expansion moves the remaining coarse unit without rebuilding its KV.
    assert view.units[-1] is memory.coarse_kv[-1]
    assert view.remaining == [1]

    system, question = model._embed(system_ids), model._embed(question_ids)
    if wrapping.wrap_memory:
        system = torch.cat((system, markers.mem_start))
        question = torch.cat((markers.mem_end, question))
    suffix = model._question(question_ids)[None]
    torch.testing.assert_close(suffix[0], question)
    units = [system, markers.fine(model._embed(chunks[0].token_ids)), markers.coarse(coarse[1])]
    drops = [0, fine_drop, coarse_drop]
    lengths = [len(u) for u in units]
    kept_lengths = [len(system), 7 + 2 * int(wrapping.wrap_fine), 3 + 2 * int(wrapping.wrap_coarse)]
    assert [unit[0][0].size(2) for unit in view.units] == kept_lengths
    assert model._ecr(memory, {0}) == 15 / (sum(kept_lengths) + int(wrapping.wrap_memory))
    coarse_start = sum(kept_lengths[:2]) + int(wrapping.wrap_coarse)
    assert view.columns == list(range(coarse_start, coarse_start + 3))
    columns = torch.tensor(view.columns)
    rows = torch.tensor([1, 3])
    actual, slices = suffix_forward(decoder, view.units, suffix, (0,), rows, columns)
    # HF native Qwen forward: the unit-local mask includes ephemeral sinks; suffix rows cannot see them.
    suffix_length = suffix.size(1)
    mask = torch.block_diag(*[torch.ones(n, n) for n in [*lengths, suffix_length]]).tril().bool()
    kept = torch.cat([torch.arange(n) >= cut for n, cut in zip(lengths, drops, strict=True)])
    mask[-suffix_length:, :-suffix_length] = kept
    pos, compact_start = [], 0
    for n, cut in zip(lengths, drops, strict=True):
        pos.append(torch.arange(n) + compact_start - cut)
        compact_start += n - cut
    pos.append(torch.arange(suffix_length) + compact_start)
    decoder.set_attn_implementation("eager")
    mask4d = torch.zeros_like(mask, dtype=torch.float).masked_fill(~mask, -torch.inf)
    reference = decoder(
        inputs_embeds=torch.cat([*units, suffix[0]])[None],
        attention_mask=mask4d[None, None],
        position_ids=torch.cat(pos)[None],
        use_cache=False,
        output_attentions=True,
    )
    torch.testing.assert_close(actual, reference.last_hidden_state[:, -suffix_length:])
    # Physical reference indices include the ephemeral sinks discarded from the compact KV.
    ref_cols = columns + sum(drops)
    ref_probs = reference.attentions[0][:, :, -suffix_length:][:, :, rows[:, None], ref_cols]
    torch.testing.assert_close(slices[0], ref_probs)


def test_wrapping_disables_sink_when_both_chunk_types_are_wrapped():
    wrapping = WrappingConfig(wrap_coarse=True, wrap_fine=True, num_sink_tokens=4)
    assert wrapping.num_sink_tokens == 0
    assert wrapping.enable_sink is False


def test_inner_attention_router_layers():
    assert tiny_model(num_hidden_layers=4).router_layers == (2, 3)
    model = tiny_model(expansion=ExpansionConfig(router_layers=(0, 1)))
    assert model.router_layers == (0, 1)
    with pytest.raises(ValueError, match="router_layers"):
        tiny_model(expansion=ExpansionConfig(router_layers=(2,)))


@torch.no_grad()
def test_candidate_matrix():
    pool = AdaptiveMeanPoolCompressor(4)
    for length in (2, 11, 512):
        x = torch.arange(length, dtype=torch.float).unsqueeze(-1)
        expected = []
        for i in range(4):
            start = i * length // 4
            expected.append(x[start : max(start + 1, (i + 1) * length // 4)].mean(0))
        torch.testing.assert_close(pool(x), torch.stack(expected))

    chunks = [Chunk(tuple(range(n))) for n in (3, 7)]
    for m2, wrapping, router, readout in product(
        ("mean_pool", "gist"),
        WRAPPING_PRESETS[:2],
        ("inner_attention", "similarity"),
        ("last_token", "all_mean", "all_weighted"),
    ):
        model = tiny_model(
            encoding=EncodingConfig(num_coarse_tokens=3, pooling_type=m2),
            wrapping=wrapping,
            expansion=ExpansionConfig(router_type=router, latent_readout=readout),
        ).eval()
        assert model.router_layers == ((1,) if router == "inner_attention" else ())
        assert (model.m9.weights is not None) == (readout == "all_weighted")
        memory = model.prefill_memory(chunks, system_ids=(1, 2))
        if wrapping.wrap_coarse and router == "inner_attention":
            # Two system tokens, then [start, three content positions, end] per chunk.
            assert model._view(memory, set()).columns == [3, 4, 5, 8, 9, 10]
        result = model.read_loop(memory, (11, 12), max_new_tokens=1)
        assert len(result["token_ids"]) == 1 and result["ecr"] > 0


class ActionCodec:
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("ascii"))

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(text, add_special_tokens) for text in texts]}

    def decode(self, ids, skip_special_tokens=True):
        return bytes(ids).decode("ascii")


@torch.no_grad()
def test_read_loops_and_ecr():
    chunks = [Chunk((10, 11, 12)), Chunk((90, 91, 20, 21, 22, 23)), Chunk((30, 31))]
    model = tiny_model(
        encoding=EncodingConfig(num_coarse_tokens=2),
        expansion=ExpansionConfig(
            cum_prob_threshold=1.0, max_expand_per_round=2,
            max_expand_ratio_per_round=None, max_total_expanded=3,
        ),
        compute=ComputeConfig(
            dtype="float32", attention_implementation="sdpa", max_cached_expanded=1,
        ),
    ).eval()
    system, question = (1, 2), (5, 6)
    memory = model.prefill_memory(chunks, system)
    # The system and two outer boundaries add 4 visible positions to the 11-token history.
    model.m9.head.weight.zero_()
    model.m9.head.bias.fill_(20)
    stopped = model.read_loop(memory, question, 1)
    assert stopped["expansions"] == () and stopped["ecr"] == 11 / (4 + 3 * 2)
    model.m9.head.bias.fill_(-20)
    expanded = model.read_loop(memory, question, 1)
    assert len(memory.expanded_kv) == 1
    rounds = expanded["expansions"]
    assert tuple(map(len, rounds)) == (2, 1) and sorted(rounds[0] + rounds[1]) == [0, 1, 2]
    assert expanded["ecr"] == 11 / (4 + 11 + 3 * 2)

    model.tokenizer = ActionCodec()
    numbered = model.prefill_memory(chunks, system, explicit=True)
    assert numbered.id_lengths == (3, 3, 3)
    for second, status in [
        ("<answer>OK</answer>", "answer"),
        ("<expand>2</expand>", "invalid_expansion"),
    ]:
        # Drive only the LM head; every token still traverses suffix generation and action parsing.
        script = iter(("<expand>2</expand>" + second).encode("ascii"))

        def scripted_token(module, inputs, logits):
            result = torch.full_like(logits, -torch.inf)
            result[..., next(script)] = 0
            return result

        with model.lm_head.register_forward_hook(scripted_token):
            result = model.explicit_read_loop(numbered, question, max_new_tokens=24)
        assert result["status"] == status and result["expansions"] == ((1,),)
        assert result["answer"] == ("OK" if status == "answer" else None)
        # Two unexpanded [id] labels remain, each with its actual encoded width.
        assert result["ecr"] == 11 / (4 + 2 * (3 + 2) + 6 + 2)


@torch.no_grad()
def test_select_respects_optional_total_cap_and_round_ratio():
    model = tiny_model(
        expansion=ExpansionConfig(
            max_rounds=5, cum_prob_threshold=1.0, max_expand_per_round=2,
            max_expand_ratio_per_round=None, max_total_expanded=None,
        ),
    ).eval()
    model.m9.head.weight.zero_()
    model.m9.head.bias.fill_(-20)
    sample = tiny_sample(9)
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"])
    result = model.read_loop(memory, sample["question_ids"], max_new_tokens=1)
    rounds = result["expansions"]
    assert tuple(map(len, rounds)) == (2, 2, 2, 2)
    assert len({chunk for round_chunks in rounds for chunk in round_chunks}) == 8

    model = tiny_model(
        expansion=ExpansionConfig(
            cum_prob_threshold=1.0, max_expand_per_round=3, max_expand_ratio_per_round=0.2,
        ),
    ).eval()
    for num_chunks, expected in ((5, 1), (6, 2), (25, 3)):
        sample = tiny_sample(num_chunks)
        memory = model.prefill_memory(sample["chunks"], sample["system_ids"])
        assert model._select(memory, set(), torch.zeros(num_chunks)) == tuple(range(expected))
        assert model._teacher_step(memory, {0}, (0, 2, 1)) == (2,)
        assert model._teacher_step(memory, {0, 1}, (1, 0)) == ()


@pytest.mark.parametrize("m2_type", ("mean_pool", "gist"))
@torch.no_grad()
def test_contextualized_mask_matches_4d_reference(m2_type):
    chunks = [Chunk((10, 11, 12)), Chunk((20, 21, 22, 23, 24)), Chunk((30, 31))]
    m = 2
    model = tiny_model(
        encoding=EncodingConfig(
            num_coarse_tokens=m, mask_type="chunk_contextualized", pooling_type=m2_type,
        ),
    ).eval()
    decoder = model.decoder
    decoder.set_attn_implementation("eager")
    actual = model.encode_chunks(chunks)
    assert torch.allclose(model.encode_chunks(chunks, (0, 2)), actual[[0, 2]], atol=1e-6, rtol=1e-5)

    model._activate("encoder")
    raw = [model._embed(c.token_ids) for c in chunks]
    if m2_type == "mean_pool":
        hidden = decoder(inputs_embeds=torch.cat(raw)[None], use_cache=False).last_hidden_state[0]
        offsets = [0, 3, 8, 10]
        pooled = [model.m2(hidden[a:b]) for a, b in zip(offsets, offsets[1:])]
        expected = model.m3(torch.stack(pooled))
        torch.testing.assert_close(actual, expected)
        return

    # Gist contextualized: raw sees all prior raw (never prior gist); gist sees only its own chunk.
    gist = model.m2.weight.to(decoder.embed_tokens.weight.dtype)
    parts, pos, raw_cols, spans = [], [], [], []
    cursor, raw_pos = 0, 0
    for r_emb in raw:
        n = len(r_emb)
        parts.extend([r_emb, gist])
        pos.extend([torch.arange(raw_pos, raw_pos + n), torch.arange(raw_pos + n, raw_pos + n + m)])
        r_slice = slice(cursor, cursor + n)
        g_slice = slice(cursor + n, cursor + n + m)
        raw_cols.extend(range(cursor, cursor + n))
        spans.append((r_slice, g_slice))
        cursor += n + m
        raw_pos += n
    mask = torch.zeros(cursor, cursor, dtype=torch.bool)
    for r_slice, g_slice in spans:
        mask[r_slice, : r_slice.stop] = torch.tril(
            torch.ones(r_slice.stop, r_slice.stop, dtype=torch.bool)
        )[r_slice]
        for row in range(r_slice.start, r_slice.stop):
            allowed = torch.tensor([c in raw_cols and c <= row for c in range(cursor)])
            mask[row] = allowed
        mask[g_slice, r_slice] = True
        mask[g_slice, g_slice] = torch.tril(torch.ones(m, m, dtype=torch.bool))
    mask4d = torch.zeros_like(mask, dtype=torch.float).masked_fill(~mask, -torch.inf)
    out = decoder(
        inputs_embeds=torch.cat(parts)[None],
        attention_mask=mask4d[None, None],
        position_ids=torch.cat(pos)[None],
        use_cache=False,
    ).last_hidden_state[0]
    expected = model.m3(torch.stack([out[g_slice] for _, g_slice in spans]))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("kind", "dropout", "n", "mask_type", "m2_type"),
    [
        ("qa_collab", 0.2, 4, "chunk_independent", "mean_pool"),
        ("zero_expand_reg", 0.15, 9, "chunk_independent", "mean_pool"),
        ("qa_collab", 0.0, 9, "chunk_independent", "mean_pool"),
        ("qa_collab", 0.2, 7, "chunk_contextualized", "gist"),
        ("qa_collab", 0.0, 7, "chunk_contextualized", "mean_pool"),
    ],
)
def test_gradcache_matches_autograd(kind, dropout, n, mask_type, m2_type):
    model = tiny_model(
        encoding=EncodingConfig(num_coarse_tokens=3, mask_type=mask_type, pooling_type=m2_type),
        expansion=ExpansionConfig(router_type="similarity"),
        encoder_dropout=dropout,
    )
    engine = TrainingEngine(model)
    sample = {**tiny_sample(n), "kind": kind}
    start = capture_rng(engine.device)
    coarse = model.encode_chunks(sample["chunks"])
    loss = model.forward_stage_c(sample, coarse)
    if n >= 6 and kind == "qa_collab":
        # The sparse estimator equals direct autograd stopped only at omitted C_j rows.
        g = torch.autograd.grad(loss, coarse, retain_graph=True)[0]
        negatives = [i for i in range(n) if i not in sample["evidence"]]
        top = sorted(negatives, key=lambda i: -float(g[i].norm()))[:4]
        mask = torch.zeros_like(g)
        mask[[*sample["evidence"], *top]] = 1
        coarse.register_hook(lambda grad: grad * mask)
    loss.backward()
    expected = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.module_parameters()["m1"])
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.module_parameters()["m5"])
    after = torch.get_rng_state()
    model.zero_grad(set_to_none=True)
    restore_rng(start, engine.device)
    torch.testing.assert_close(engine.backward_stage_c(sample), loss.detach())
    actual = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=3e-4, atol=3e-6)
    assert torch.equal(torch.get_rng_state(), after)


@pytest.mark.parametrize(("stage", "router_type"), [
    ("stage0", None), ("stage_a", None), ("stage_b_explicit", None),
    *product(("stage_b", "stage_c"), ("inner_attention", "similarity")),
])
@pytest.mark.parametrize("mask_type", ("chunk_independent", "chunk_contextualized"))
def test_gradient_checkpointing_parity(monkeypatch, stage, mask_type, router_type):
    expansion = ExpansionConfig.for_stage(stage)
    if expansion is not None:
        expansion = replace(expansion, router_type=router_type, max_rounds=3)
    model = tiny_model(
        stage,
        encoding=EncodingConfig(num_coarse_tokens=3, mask_type=mask_type, pooling_type="gist"),
        expansion=expansion,
        encoder_dropout=0.1,
        decoder_dropout=0.15,
    )
    if stage == "stage0":
        model.configure_stage(stage0_phase=2)
    model.tokenizer = ActionCodec()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B." in name:
                p.normal_(std=0.03)

    sample = tiny_sample()
    if stage == "stage0":
        sample = {"kind": "ntp", "chunks": sample["chunks"], "spans": ((1, 1), (1, 1))}
        # Exercise the chunked LM head and the frozen decoder across a long target.
        sample["chunks"][1::2] = [Chunk((17,) * 257), Chunk((18,) * 256)]
    elif stage == "stage_b_explicit":
        sample["actions"] = ("<expand>1</expand>", "<answer>OK</answer>")
    initial = capture_rng(model.device)
    config = model.config
    calls = Counter()
    checkpoint, encode = attention.checkpoint, model.encode_chunks
    encoding = False

    def counted_encode(*args, **kwargs):
        nonlocal encoding
        encoding = True
        try:
            return encode(*args, **kwargs)
        finally:
            encoding = False

    def counted_checkpoint(*args, **kwargs):
        calls["encoder" if encoding else "decoder"] += 1
        return checkpoint(*args, **kwargs)

    monkeypatch.setattr(model, "encode_chunks", counted_encode)
    monkeypatch.setattr(attention, "checkpoint", counted_checkpoint)
    modes = (False, True, "encoder", "decoder") if stage in {"stage0", "stage_c"} else (False, True)
    results = {}
    for enabled in modes:
        model.config = replace(config, compute=replace(config.compute, gradient_checkpointing=enabled))
        model.zero_grad(set_to_none=True)
        restore_rng(initial, model.device)
        calls.clear()
        loss = model(sample)
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        assert grads
        results[enabled] = loss.detach(), grads, torch.get_rng_state(), dict(calls)
    direct_loss, direct_grads, direct_rng, direct_calls = results.pop(False)
    assert not direct_calls
    for loss, grads, rng, _ in results.values():
        torch.testing.assert_close(loss, direct_loss)
        torch.testing.assert_close(grads, direct_grads, rtol=3e-4, atol=3e-6)
        assert torch.equal(rng, direct_rng)
    if stage in {"stage0", "stage_c"}:
        both = results[True][3]
        for side in ("encoder", "decoder"):
            assert both[side] > 0
            assert results[side][3] == {side: both[side]}


@pytest.mark.parametrize("expanded", ((0, 2), (0, 1, 2, 3)), ids=("partial", "all"))
def test_stage_a_skips_expanded_coarse_chunks(monkeypatch, expanded):
    model = tiny_model("stage_a", wrapping=WrappingConfig(wrap_coarse=True), decoder_dropout=0.0)
    sample = {**tiny_sample(), "expanded": expanded}
    chunks = sample["chunks"]
    params = model.module_parameters()
    trained = params["m4"] + params["m5"]
    memory = model.prefill_memory(chunks, sample["system_ids"])
    expected = model.forward_stage_a(sample, memory=memory)
    expected_grads = torch.autograd.grad(expected, trained, allow_unused=True)
    assert any(g is not None and g.norm() > 0 for g in expected_grads[:len(params["m4"])])
    assert any(g is not None and g.norm() > 0 for g in expected_grads[len(params["m4"]):])

    encode_chunks = model.encode_chunks
    calls = []

    def track_encode(chunks, chunk_indices=None):
        calls.append(tuple(range(len(chunks)) if chunk_indices is None else chunk_indices))
        return encode_chunks(chunks, chunk_indices)

    monkeypatch.setattr(model, "encode_chunks", track_encode)
    actual = model.forward_stage_a(sample)
    actual_grads = torch.autograd.grad(actual, trained, allow_unused=True)
    unexpanded = tuple(j for j in range(len(chunks)) if j not in expanded)
    assert calls == ([unexpanded] if unexpanded else [])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=3e-4, atol=3e-6)


def test_long_general_instruct_checkpointing_parity():
    model = tiny_model(
        "stage_a", compute=ComputeConfig(dtype="float32", attention_implementation="eager")
    )
    sample = {
        "kind": "general_instruct",
        "question_ids": (3, 4),
        "answer_ids": tuple(range(5, 55)) * 11,
    }
    params = model.module_parameters()["m5"]
    loss = model(sample)
    grads = torch.autograd.grad(loss, params)
    model.config = replace(model.config, compute=replace(model.config.compute, gradient_checkpointing=False))
    expected = model(sample)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, params), rtol=3e-4, atol=3e-6)


@pytest.mark.parametrize("wrap_coarse", (False, True))
@torch.no_grad()
def test_stage0_input_layout(wrap_coarse):
    model = tiny_model("stage0", wrapping=WrappingConfig.for_stage("stage0", wrap_coarse=wrap_coarse))
    chunks = [Chunk((i, i + 1)) for i in range(10, 22, 2)]
    ntp = {"kind": "ntp", "chunks": chunks, "spans": ((2, 1), (1, 2))}
    coarse = model.encode_chunks(chunks, (0, 1, 3))
    m4 = model.m4
    units = [m4.coarse(c) if wrap_coarse else c for c in coarse]
    x, labels = model._stage0_inputs(ntp, coarse)
    first, second = (14, 15), (18, 19, 20, 21)
    torch.testing.assert_close(x, torch.cat((
        m4.mem_start, *units[:2], m4.mem_end, model._embed(first),
        m4.mem_start, units[2], m4.mem_end, model._embed(second),
    )))
    assert labels.tolist() == [
        *([-100] * (2 + 2 * len(units[0]))), *first,
        *([-100] * (2 + len(units[2]))), *second,
    ]
    assert model.stage0_token_count(ntp) == len(first) + len(second)

    system, question, answer = (1, 2), (4, 5), (6, 3)
    ae = dict(kind="ae", chunks=chunks[:3], system_ids=system, question_ids=question, answer_ids=answer)
    x, labels = model._stage0_inputs(ae, coarse)
    torch.testing.assert_close(x, torch.cat((
        model._embed(system), m4.mem_start, *units, m4.mem_end,
        model._embed(question), model._embed(answer),
    )))
    assert labels.tolist() == [-100] * (len(x) - len(answer)) + list(answer)
    assert model.stage0_token_count(ae) == len(answer)

    with pytest.raises(ValueError, match="does not accept system_ids"):
        model._stage0_inputs(dict(ntp, system_ids=system), coarse)
    with pytest.raises(ValueError, match="coarse length does not match compressed Stage 0 spans"):
        model._stage0_inputs(ntp, coarse[:-1])
    with pytest.raises(ValueError, match="coarse length does not match chunks"):
        model._stage0_inputs(ae, coarse[:-1])


def test_stage0_rejects_block_attention_prefill():
    model = tiny_model("stage0")
    with pytest.raises(ValueError, match="stage0 uses causal generation"):
        model.prefill_memory(tiny_sample()["chunks"])
    with pytest.raises(ValueError, match="stage0 uses causal generation"):
        model.prefill_generate_batch([], [])


@pytest.mark.parametrize("mask_type", ("chunk_independent", "chunk_contextualized"))
@torch.no_grad()
def test_stage0_validation_reuses_coarse(tmp_path, monkeypatch, mask_type):
    model = tiny_model(
        "stage0", encoding=EncodingConfig(max_chunk_tokens=16, num_coarse_tokens=3, mask_type=mask_type),
    ).eval()
    model.tokenizer = ActionCodec()
    path = tmp_path / "dev.jsonl"
    row = {"split": "dev", "source": "fineweb", "paragraphs": [chr(65 + i) * 14 for i in range(6)]}
    path.write_text(json.dumps(row) + "\n")
    training = model.config.training
    model.config = cfg = replace(
        model.config, seed=0, training=replace(training, data=replace(training.data, dev_lm_path=str(path))),
    )
    chunks = lm_chunks(row, model.tokenizer, cfg, context_cap(cfg, 0))
    rng = random.Random(cfg.seed)
    ae = reconstruction_sample(chunks, model.tokenizer, rng)
    ntp = interleaved_lm_sample(chunks, rng)
    comp_indices, _ = ntp_span_indices(chunks, ntp["spans"])
    assert ae["chunks"][0] is chunks[3]
    ntp_loss, ae_loss = model(ntp), model(ae)
    encode = model.encode_chunks
    coarse = encode(chunks)
    contextualized = mask_type == "chunk_contextualized"
    ae_coarse = encode(ae["chunks"]) if contextualized else coarse[3:5]

    inputs = []

    def counted_encode(chunks, indices=None):
        inputs.append((chunks, indices))
        return encode(chunks, indices)

    monkeypatch.setattr(model, "encode_chunks", counted_encode)
    torch.testing.assert_close(model.forward_stage0(ntp, coarse=coarse[list(comp_indices)]), ntp_loss)
    torch.testing.assert_close(model(ae, coarse=ae_coarse), ae_loss)
    with pytest.raises(ValueError, match="coarse tensor must have shape"):
        model(ntp, coarse=coarse)
    with pytest.raises(ValueError, match="coarse tensor must have shape"):
        model(ae, coarse=ae_coarse[..., :-1])
    assert not inputs

    share = cfg.training.objective.ntp_token_share
    metrics = validate(model, completed_steps=0)
    assert metrics["dev/loss"] == pytest.approx(float(share * ntp_loss + (1 - share) * ae_loss))
    expected_inputs = [(chunks, None)]
    if contextualized:
        expected_inputs.append((ae["chunks"], None))
    assert inputs == expected_inputs


@pytest.mark.parametrize("name", ("decoder", None))
def test_layer_local_adapter_scope(monkeypatch, name):
    model = tiny_model()
    model._activate("encoder")
    first, second = model._decoder_layer_loras
    initial = [layer._active_adapter for layer in second]
    writes = []
    cls = type(second[0])
    set_attr = cls.__setattr__

    def track(layer, key, value):
        if key in {"_active_adapter", "_disable_adapters"}:
            writes.append(layer)
        set_attr(layer, key, value)

    monkeypatch.setattr(cls, "__setattr__", track)
    with model._adapter_scope(name, layer_index=1):
        assert set(writes) == set(second)
        assert all(layer._active_adapter == ["encoder"] and not layer._disable_adapters for layer in first)
        assert all(layer._active_adapter == [name or "encoder"] for layer in second)
        assert all(layer._disable_adapters == (name is None) for layer in second)
        writes.clear()
        with model._adapter_scope(name, layer_index=1):
            assert not writes
    assert set(writes) == set(second)
    for layer, active in zip(second, initial, strict=True):
        assert layer._active_adapter is active and not layer._disable_adapters


@pytest.mark.parametrize("stage", ("stage_a", "stage_b", "stage_b_explicit", "stage_c"))
@torch.no_grad()
def test_reuse_validation_memory(monkeypatch, stage):
    model = tiny_model(stage).eval()
    model.tokenizer = ActionCodec()
    sample = tiny_sample()
    coarse = model.encode_chunks(sample["chunks"])
    memory = model.prefill_memory(
        sample["chunks"], sample["system_ids"], coarse, explicit=stage == "stage_b_explicit"
    )
    expected = model(sample)

    def unexpected_call(*args, **kwargs):
        pytest.fail("validation should reuse the supplied memory")

    monkeypatch.setattr(model, "encode_chunks", unexpected_call)
    torch.testing.assert_close(model(sample, coarse=coarse), expected)
    monkeypatch.setattr(model, "prefill_memory", unexpected_call)
    torch.testing.assert_close(model(sample, memory=memory), expected)
    assert not memory.expanded_kv


@pytest.mark.parametrize("backend", ("eager", "sdpa"))
@pytest.mark.parametrize("empty", (False, True))
@pytest.mark.parametrize("explicit", (False, True))
@torch.no_grad()
def test_incremental_generation_parity(monkeypatch, backend, empty, explicit):
    model = tiny_model(
        compute=ComputeConfig(dtype="float32", attention_implementation=backend),
        expansion=ExpansionConfig(router_type="similarity"),
    ).eval()
    model.backbone.get_base_model().generation_config.eos_token_id = None
    sample = tiny_sample()

    class Tokenizer(ActionCodec):
        def decode(self, ids, skip_special_tokens=True):
            return f"<answer>{ids}</answer>" if len(ids) == 4 else str(ids)

    model.tokenizer = Tokenizer()
    make_view = model._view
    if empty:
        def empty_view(*args, **kwargs):
            return replace(make_view(*args, **kwargs), units=[])

        monkeypatch.setattr(model, "_view", empty_view)

    def naive(view, prefix, max_new_tokens, action=False):
        tokens = []
        for _ in range(max_new_tokens):
            hidden, _ = suffix_forward(model.decoder, view.units, prefix[None])
            token = int(model.lm_head(hidden[0, -1]).argmax())
            tokens.append(token)
            if action and ACTION_PATTERN.fullmatch(model.tokenizer.decode(tokens, skip_special_tokens=False)):
                break
            prefix = torch.cat((prefix, model._embed([token])))
        return tokens

    memory = model.prefill_memory(sample["chunks"], sample["system_ids"], explicit=explicit)
    read = model.explicit_read_loop if explicit else model.read_loop
    actual = read(memory, sample["question_ids"], max_new_tokens=6)
    assert len(actual["token_ids"]) == (4 if explicit else 6)
    with monkeypatch.context() as patch:
        patch.setattr(model, "_generate", naive)
        assert actual == read(memory, sample["question_ids"], max_new_tokens=6)

    view = model._view(memory, set())
    prefix = model._question(sample["question_ids"])
    first = model._generate(view, prefix, 6)
    cached = view.rotated_kv
    assert cached is not None and bool(cached) != empty
    originals = [(k.clone(), v.clone()) for k, v in cached]
    assert model._generate(view, prefix, 6) == first == naive(view, prefix, 6)
    assert view.rotated_kv is cached
    torch.testing.assert_close(cached, tuple(originals), rtol=0, atol=0)


@pytest.mark.parametrize("template", [
    "stage_b/cr8_mean-pool_r64_bs64_s1600",
    "stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard",
])
@pytest.mark.parametrize("variant", ["online-gain", "continuous-gain"])
@torch.no_grad()
def test_online_qa_and_auxiliary_loss_weights(template, variant):
    cfg = load_config(f"configs/v3_3_1/{template}_{variant}.json")
    stage, training = cfg.stage, cfg.training
    if stage == "stage_c":
        # 正式配置两项权重相同，测试时用不同值区分指令与续写。
        training = replace(training, objective=replace(training.objective, instruct_weight=0.5))
    obj = training.objective
    model = tiny_model(stage).eval()
    model.config = replace(model.config, training=training)
    sample = tiny_sample()
    metrics = {}
    loss = model(sample, metrics)
    expected = metrics["ans_loss"] + obj.r0_answer_weight * metrics["r0_answer_loss"]
    expected = (expected + obj.route_weight * metrics["route_loss"]
                + obj.halt_weight * metrics["halt_loss"])
    assert torch.equal(loss, expected)
    if stage == "stage_b" and variant == "continuous-gain":
        assert metrics["qa_expanded_tokens"] == sum(len(sample["chunks"][i].token_ids) for i in sample["evidence"])

    for kind in ("general_instruct", "zero_expand_reg"):
        aux = dict(sample, kind=kind)
        nll = model.forward_stage_a(aux)
        if stage == "stage_c":
            weight = obj.instruct_weight if kind == "general_instruct" else obj.zero_expand_weight
            nll = weight * (nll / len(aux["answer_ids"]))
        assert torch.equal(model(aux), nll)


def test_c2_blocks_route_gradients():
    # The first decision gates all candidates, the second supervises hard coverage only.
    for control in ("full", "c2_no_route_grad"):
        model = tiny_model(
            expansion=ExpansionConfig(max_rounds=2),
            objective=StageCObjectiveConfig(
                attribution_control=control, halt_weight=0.0, route_weight=0.0,
            ),
        )
        sample = tiny_sample(4)
        coarse = model.encode_chunks(sample["chunks"]).detach().requires_grad_()
        loss = model.forward_stage_c(sample, coarse)
        gradient = torch.autograd.grad(loss, coarse, allow_unused=True)[0]
        assert (gradient is not None and bool(gradient.norm())) == (control == "full")
        direct = model.forward_stage_c({**sample, "kind": "zero_expand_reg"}, coarse)
        assert torch.autograd.grad(direct, coarse)[0].norm() > 0


@pytest.mark.parametrize(
    ("control", "expected_m7_rows", "expected_m9_rows"),
    [("full", [3, 3], [3, 3, 3]), ("c3_single_step_q", [], [1])],
)
@torch.no_grad()
def test_stage_c_decision_readout(control, expected_m7_rows, expected_m9_rows):
    model = tiny_model(
        expansion=ExpansionConfig(num_latent_tokens=3),
        objective=StageCObjectiveConfig(attribution_control=control),
    ).eval()
    m7_rows, m9_rows = [], []
    with (
        model.m7.register_forward_pre_hook(lambda _, args: m7_rows.append(args[0].size(0))),
        model.m9.register_forward_pre_hook(lambda _, args: m9_rows.append(args[0].size(1))),
    ):
        model.forward_stage_c(tiny_sample())
    assert m7_rows == expected_m7_rows
    assert m9_rows == expected_m9_rows


def test_stage0_rank_load_balancing(monkeypatch):
    model = tiny_model(
        "stage0",
        encoding=EncodingConfig(num_coarse_tokens=3, pooling_type="gist"),
        compute=ComputeConfig(
            dtype="float32", attention_implementation="sdpa", gradient_checkpointing="encoder",
        ),
    )
    engine = TrainingEngine(model)
    engine._configure_optimizer(2)
    samples = [
        {
            "chunks": [Chunk((7 + i,) * size) for size in (length, length + 1, 5)],
            **(
                dict(kind="ae", system_ids=(1, 2), question_ids=(4, 5), answer_ids=(6, 3))
                if i % 2 else dict(kind="ntp", spans=((2, 1),))
            ),
        }
        for i, length in enumerate((35, 5, 6, 7, 35, 8, 9, 10))
    ]
    batches = [samples[:4], samples[4:]]
    costs = {id(sample): sample_work(model, sample) for sample in samples}
    assert (costs[id(samples[0])], costs[id(samples[1])]) == (260, 115)
    order = {id(sample): i for i, sample in enumerate(samples)}
    assert [id(s) for s in local_samples(model, batches, 0, 1)] == list(order)

    # Integer-valued gradients allow exact comparison across different reduction orders.
    parameter = engine.parameters[0]
    monkeypatch.setattr(
        model, "forward", lambda sample, _: parameter.flatten()[0] * sample["chunks"][0].token_ids[0],
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda _: None)
    data = TensorDict({}, batch_size=[])
    data.set_non_tensor("microbatches", batches)
    engine.forward_backward_batch(data)
    single_grad, single_count = parameter.grad.clone(), engine._normalizer

    # 保留原贪心分配的同成本优先级和每卡反传顺序。
    expected = {
        2: [[0, 1, 6, 7], [2, 3, 4, 5]],
        4: [[0, 6], [2, 4], [1, 7], [3, 5]],
    }
    for world_size, partitions in expected.items():
        engine.world_size = world_size
        assigned, loads, baseline_loads, partial_grads = [], [], [], []
        count = 0
        for rank in range(world_size):
            engine.rank = rank
            local = local_samples(model, batches, rank, world_size)
            indices = [order[id(sample)] for sample in local]
            assert indices == partitions[rank]
            assigned.extend(indices)
            loads.append(sum(costs[id(sample)] for sample in local))
            strided = [sample for batch in batches for sample in batch[rank::world_size]]
            baseline_loads.append(sum(costs[id(sample)] for sample in strided))
            partial = [
                [sample if i % world_size == rank else None for i, sample in enumerate(batch)]
                for batch in batches
            ]
            assert local_samples(model, partial, rank, world_size) == strided
            engine.optimizer_zero_grad()
            engine.forward_backward_batch(data)
            partial_grads.append(parameter.grad.clone())
            count += engine._normalizer
        assert sorted(assigned) == list(range(len(samples)))
        assert max(loads) < max(baseline_loads)
        assert count == single_count
        assert torch.equal(sum(partial_grads), single_grad)


def test_dat_full_view_exceeds_cache_without_changing_update():
    sample = tiny_sample(16) | {"expanded": list(range(12))}
    results = []
    for strategy, capacity in (("baseline", 12), ("random", 8), ("mixed", 8)):
        model = tiny_model(
            "stage_a", objective=StageAObjectiveConfig(dat_strategy=strategy),
            compute=ComputeConfig(dtype="float32", attention_implementation="sdpa",
                                  max_cached_expanded=capacity, gradient_checkpointing=True),
        )
        engine = TrainingEngine(model)
        metrics = engine.step([sample, dict(sample, kind="zero_expand_reg")])
        assert metrics["qa_expanded_tokens"] == 12 * 5
        results.append((metrics, model.trainable_state_dict()))
    for actual in results[1:]:
        torch.testing.assert_close(actual, results[0], atol=0, rtol=0)


def test_engine_step_and_stage_checkpoints(tmp_path):
    sample = tiny_sample()
    path = None
    previous = None
    for stage in ("stage0", "stage_a", "stage_b", "stage_c"):
        model = tiny_model(stage)
        engine = TrainingEngine(model)
        if path is not None:
            assert engine.load_checkpoint(path) == 0
            assert not engine.optimizer.state
            inherited = model.trainable_state_dict()
            for name, weight in previous.items():
                assert torch.equal(weight, inherited[name])
        row = (
            dict(kind="ntp", chunks=sample["chunks"], spans=((2, 2),))
            if stage == "stage0" else sample
        )
        metrics = engine.step([row])
        assert metrics["grad_norm"] > 0 and torch.isfinite(torch.tensor(metrics["loss"]))
        previous = model.trainable_state_dict()
        path = engine.save_checkpoint(tmp_path / stage)
        assert torch.load(path, weights_only=False)["config"] == config_to_dict(model.config)
        resumed = TrainingEngine(tiny_model(stage))
        assert resumed.load_checkpoint(path) == 1 and resumed.optimizer.state
        for name, weight in resumed.model.trainable_state_dict().items():
            assert torch.equal(weight, previous[name])


@pytest.mark.parametrize(
    ("text", "width", "min_width", "first_end"),
    [
        ("Done. aa bb cc dd", 11, 5, 6),
        ('Done!") \tword word', 11, 4, 9),
        ("abc\ndef ghijkl", 8, 4, 4),
        ("a 3.14xxxxxxxx", 8, 4, 8),
        ("example.comxxxx", 10, 8, 10),
        ("aaaa,bc;deffff", 10, 5, 8),
        ("aaaa bbbbb bbb", 9, 4, 5),
        ("aa,bbbbbbbbbbbb", 8, 5, 8),
        ("abcdefghijklmno", 8, 5, 8),
    ],
)
def test_chunk_text_boundary_priorities(text, width, min_width, first_end):
    tokenizer = ActionCodec()
    chunks = chunk_text(text, tokenizer, width, min_width)
    assert chunks[0].char_end == first_end
    assert all(min_width <= len(chunk.token_ids) <= width for chunk in chunks[:-1])
    assert chunks[0].char_start == 0 and chunks[-1].char_end == len(text)
    assert all(left.char_end == right.char_start for left, right in zip(chunks, chunks[1:]))
    for chunk in chunks:
        assert chunk.token_ids == tuple(tokenizer.encode(text[chunk.char_start:chunk.char_end]))
    assert [token for chunk in chunks for token in chunk.token_ids] == tokenizer.encode(text)


@pytest.mark.parametrize(("newline_at", "first_end"), ((12, 16), (13, 14)))
def test_chunk_text_default_min_width(newline_at, first_end):
    text = "x" * newline_at + "\n" + "x" * 20
    assert chunk_text(text, ActionCodec(), max_chunk_tokens=16)[0].char_end == first_end


def test_chunk_text_fast_tokenizer_multibyte_boundaries():
    vocab = {token: i for i, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    text = "x🙂中abcd"
    chunks = chunk_text(text, tokenizer, max_chunk_tokens=6, min_chunk_tokens=6)
    assert [(chunk.char_start, chunk.char_end) for chunk in chunks] == [(0, 2), (2, 6), (6, 7)]
    assert [tokenizer.decode(chunk.token_ids) for chunk in chunks] == ["x🙂", "中abc", "d"]
    assert [token for chunk in chunks for token in chunk.token_ids] == tokenizer.encode(text)
    assert chunk_text(text, tokenizer, max_tokens=7) == chunks[:1]


def test_chunk_text_character_fallback():
    class CharacterTokenizer:
        def __call__(self, text, add_special_tokens, return_offsets_mapping):
            assert not add_special_tokens and return_offsets_mapping
            return {"input_ids": self.encode(text, add_special_tokens)}

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return list(map(ord, text))

    assert chunk_text("", None) == []
    tokenizer = CharacterTokenizer()
    text = "甲。】乙、甲乙丙"
    chunks = chunk_text(text, tokenizer, 5, 2)
    assert chunks == [Chunk(tuple(map(ord, text[:3])), 0, 3), Chunk(tuple(map(ord, text[3:])), 3, 8)]
    assert chunk_text(text, tokenizer, max_tokens=4) == [Chunk(tuple(map(ord, text[:4])), 0, 4)]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_chunk_tokens": True}, "max_chunk_tokens"),
        ({"max_chunk_tokens": 513}, "max_chunk_tokens"),
        ({"min_chunk_tokens": 0}, "min_chunk_tokens"),
        ({"max_chunk_tokens": 4, "min_chunk_tokens": 5}, "min_chunk_tokens"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": 2.0}, "max_tokens"),
    ],
)
def test_chunk_text_rejects_invalid_widths(kwargs, match):
    with pytest.raises(ValueError, match=match):
        chunk_text("", None, **kwargs)


def test_chunk_text_rejects_non_text_and_unsupported_tokenizer():
    class OffsetlessTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [0]

    with pytest.raises(TypeError, match="text"):
        chunk_text(None, None)
    with pytest.raises(TypeError, match="offsets"):
        chunk_text("longer", OffsetlessTokenizer())


@pytest.mark.parametrize("ids", ((), [1], (1,) * 513, (-1,), (True,)))
def test_chunk_rejects_invalid_tokens(ids):
    with pytest.raises(ValueError, match="token"):
        Chunk(ids)


@pytest.mark.parametrize("span", ((None, 2), (0, None), (-1, 0), (2, 1), (False, 1), (0, 1.0)))
def test_chunk_rejects_invalid_character_span(span):
    with pytest.raises(ValueError, match="char_start"):
        Chunk((5,), *span)


def test_honest_ecr():
    chunks = chunk_text("x" * 41, ActionCodec(), 16)
    for wrapping, width, fine_extra in zip(WRAPPING_PRESETS, (4, 6, 4), (2, 2, 0), strict=True):
        cfg_model = ModelConfig(
            encoding=EncodingConfig(num_coarse_tokens=4),
            wrapping=wrapping,
        )
        mixed = (len(chunks) - 1) * width + len(chunks[1].token_ids) + fine_extra
        assert honest_ecr(
            chunks, {1}, cfg_model.coarse_unit_tokens, id_tokens=3, wrap_fine=wrapping.wrap_fine,
        ) == 41 / (mixed + 3)
    with pytest.raises(ValueError, match="wrap_fine"):
        honest_ecr(chunks, {1}, 4, wrap_fine=0)


@pytest.mark.parametrize("mode", ("overwrite", "append"))
def test_latent_update_overwrite_and_append(mode):
    assert ExpansionConfig().latent_update == "overwrite"
    k = 2
    model = tiny_model(
        "stage_b",
        expansion=ExpansionConfig(
            num_latent_tokens=k,
            latent_update=mode,
            max_rounds=3,
            cum_prob_threshold=1.0,
            max_expand_per_round=1,
            max_total_expanded=3,
        ),
    ).train()
    with torch.no_grad():
        torch.nn.init.normal_(model.m7.mlp[-1].weight, std=0.1)
    sample = tiny_sample(4)
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"])
    q = model._question(sample["question_ids"])
    q_len = len(q)

    prefix, z = q, None
    history = []
    for r in range(3):
        prefix, z, _, _ = model._decision(memory, set(), prefix, z)
        expected_lat = model.m6.weight if r == 0 else model.m6.weight + model.m7(history[-1][0])
        history.append(z)
        torch.testing.assert_close(prefix[:q_len], q)
        expected_len = q_len + (k if mode == "overwrite" else (r + 1) * k)
        assert len(prefix) == expected_len
        torch.testing.assert_close(prefix[-k:], expected_lat)
        if mode == "append" and r > 0:
            torch.testing.assert_close(prefix[q_len : q_len + k], model.m6.weight)

    model.m9.head.bias.data.fill_(-20.0)
    with torch.no_grad():
        res = model.eval().read_loop(memory, sample["question_ids"], max_new_tokens=1)
    assert len(res["expansions"]) == 2

    loss = model.train().forward_stage_b({**sample, "self_probability": 0.0})
    loss.backward()
    assert model.m6.weight.grad is not None and model.m6.weight.grad.norm() > 0
    assert model.m7.mlp[-1].weight.grad is not None and model.m7.mlp[-1].weight.grad.norm() > 0


def test_bf16_compute_keeps_fp32_lora_weights_and_grads(monkeypatch):
    model = tiny_model(
        "stage_a", compute=ComputeConfig(dtype="bfloat16", attention_implementation="sdpa"),
    ).train()
    with torch.no_grad():
        for layer in model._lora_layers:
            assert layer.base_layer.weight.dtype == torch.bfloat16
            assert layer.cast_input_dtype_enabled is False
            assert set(layer.lora_variant) == {"encoder", "decoder"}
            for name in layer.lora_A:
                assert layer.lora_A[name].weight.dtype == torch.float32
                assert layer.lora_B[name].weight.dtype == torch.float32
                layer.lora_B[name].weight.normal_(std=0.05)

    assert all(tensor.dtype == torch.float32 for tensor in model.trainable_state_dict().values())
    TrainingEngine(model)

    calls = []
    real_linear = torch.nn.functional.linear

    def tracked_linear(input, weight, bias=None):
        calls.append((input.dtype, weight.dtype))
        return real_linear(input, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", tracked_linear)

    sample = tiny_sample(2)
    loss = model.forward_stage_a(sample)
    loss.backward()

    assert calls and all(pair == (torch.bfloat16, torch.bfloat16) for pair in calls)
    for layer in model._lora_layers:
        for param in (layer.lora_A["decoder"].weight, layer.lora_B["decoder"].weight):
            assert param.dtype == torch.float32
            assert param.grad is not None and param.grad.dtype == torch.float32
            assert torch.isfinite(param.grad).all() and param.grad.abs().max() > 0

    model.eval()
    model._activate("encoder")
    original_weight = model._lora_layers[0].base_layer.weight.detach().clone()
    with torch.no_grad():
        unmerged = model.encode_chunks(sample["chunks"])
        model.backbone.merge_adapter(["encoder"], safe_merge=True)
        assert model._lora_layers[0].base_layer.weight.dtype == torch.bfloat16
        merged_safe = model.encode_chunks(sample["chunks"])
        model.backbone.unmerge_adapter()
        torch.testing.assert_close(
            model._lora_layers[0].base_layer.weight, original_weight, atol=1e-3, rtol=2e-2,
        )
        model.backbone.merge_adapter(["encoder"], safe_merge=False)
        merged_unsafe = model.encode_chunks(sample["chunks"])
        model.backbone.unmerge_adapter()

    torch.testing.assert_close(
        model._lora_layers[0].base_layer.weight, original_weight, atol=1e-3, rtol=2e-2,
    )
    torch.testing.assert_close(merged_safe, unmerged, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(merged_unsafe, unmerged, atol=2e-2, rtol=2e-2)
