"""离线双层 Qwen3 上的 Route 2 核心不变量。"""

from itertools import product

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.runtime import capture_rng, restore_rng
from latent_working_memory.v3_3_1 import (
    Chunk,
    ChunkingConfig,
    ExperimentConfig,
    LoopConfig,
    MemoryCoupledLatentLoopModel,
    ModelConfig,
    TrainingConfig,
    TrainingEngine,
    chunk_document,
    honest_ecr,
    pack_multihop,
)
from latent_working_memory.v3_3_1.attention import (
    prefill_units,
    suffix_forward,
)
from latent_working_memory.v3_3_1.modules import AdaptiveMeanPoolCompressor


def tiny_model(
    stage="stage_c", *, model_options=None, loop_options=None, training_options=None, tokenizer=None
):
    torch.manual_seed(21)
    cfg = Qwen3Config(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        attn_implementation="sdpa",
    )
    options = {
        "num_coarse_tokens": 3,
        "backbone_dtype": "float32",
        "m1_lora_rank": 4,
        "m5_lora_rank": 4,
        "m1_lora_alpha": 8,
        "m5_lora_alpha": 8,
        "m5_lora_dropout": 0.0,
        **(model_options or {}),
    }
    exp = ExperimentConfig(
        model=ModelConfig(**options),
        loop=LoopConfig(**(loop_options or {})),
        training=TrainingConfig(stage=stage, **(training_options or {})),
    )
    return MemoryCoupledLatentLoopModel(exp, Qwen3ForCausalLM(cfg), tokenizer)


def tiny_sample(n=4):
    chunks = [Chunk(tuple(range(i + 7, i + 12)), 5) for i in range(n)]
    return dict(
        kind="qa_collab",
        chunks=chunks,
        system_ids=(1, 2),
        question_ids=(4, 5),
        answer_ids=(6, 3),
        evidence=(0, 1),
    )


@pytest.mark.parametrize(
    "kind,drop", [("private_sink", False), ("symmetric_bounds", False), ("symmetric_bounds", True)]
)
@torch.no_grad()
def test_compact_rope_against_full_sequence(kind, drop):
    options = {"m4_type": kind, "drop_coarse_start_kv": drop, "num_sink_tokens": 4}
    model = tiny_model(model_options=options).eval()
    decoder, bounds = model.decoder, model.m4
    d = decoder.config.hidden_size
    units = [torch.randn(13, d)] + [bounds.coarse(torch.randn(3, d)) for _ in range(2)]
    drops = [0, bounds.drop_prefix, bounds.drop_prefix]
    original = prefill_units(decoder, units, drops)
    units[1], drops[1] = bounds.fine(torch.randn(7, d)), 0
    recomputed = prefill_units(decoder, units, drops)
    for (old_k, old_v), (new_k, new_v) in zip(original[-1], recomputed[-1], strict=True):
        assert torch.equal(old_k, new_k) and torch.equal(old_v, new_v)

    suffix = torch.randn(1, 4, d)
    lengths = [len(u) for u in units]
    columns = sum(lengths[:2]) + bounds.content_offset + torch.arange(3)
    rows = torch.tensor([1, 3])
    # Reuse the unexpanded unit's original cache after moving it to a new compact position.
    mixed = [original[0], recomputed[1], original[2]]
    actual, slices = suffix_forward(decoder, mixed, suffix, (0,), rows, columns)
    # HF native Qwen forward: the unit-local mask includes sinks; suffix rows cannot see them.
    mask = torch.block_diag(*[torch.ones(n, n) for n in [*lengths, 4]]).tril().bool()
    kept = torch.cat([torch.arange(n) >= cut for n, cut in zip(lengths, drops, strict=True)])
    mask[-4:, :-4] = kept
    pos, compact_start = [], 0
    for n, cut in zip(lengths, drops, strict=True):
        pos.append(torch.arange(n) + compact_start - cut)
        compact_start += n - cut
    pos.append(torch.arange(4) + compact_start)
    decoder.set_attn_implementation("eager")
    mask4d = torch.zeros_like(mask, dtype=torch.float).masked_fill(~mask, -torch.inf)
    reference = decoder(
        inputs_embeds=torch.cat([*units, suffix[0]])[None],
        attention_mask=mask4d[None, None],
        position_ids=torch.cat(pos)[None],
        use_cache=False,
        output_attentions=True,
    )
    torch.testing.assert_close(actual, reference.last_hidden_state[:, -4:])
    # Physical reference indices exclude the four private sinks or the symmetric start marker.
    ref_cols = sum(lengths[:2]) + (4 if kind == "private_sink" else 1) + torch.arange(3)
    ref_probs = reference.attentions[0][:, :, -4:][:, :, rows[:, None], ref_cols]
    torch.testing.assert_close(slices[0], ref_probs)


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

    chunks = [Chunk(tuple(range(n)), n) for n in (3, 7)]
    for m2, m4, m8, scope in product(
        ("mean_pool", "gist"),
        ("private_sink", "symmetric_bounds"),
        ("attention", "dual_tower"),
        ("last_token", "all_tokens"),
    ):
        options = {
            "m2_type": m2,
            "m4_type": m4,
            "m8_type": m8,
            "readout_scope": scope,
            "num_latent_tokens": 0 if m2 == "gist" and m8 == "dual_tower" else 2,
            "halt_pool": "attention" if m8 == "attention" else "mean",
        }
        model = tiny_model(model_options=options).eval()
        memory = model.prefill_memory(chunks, system_ids=(1, 2))
        if m4 == "symmetric_bounds" and m8 == "attention":
            # Two system tokens, then [start, three content positions, end] per chunk.
            assert model._view(memory, set()).columns == [3, 4, 5, 8, 9, 10]
        result = model.read_loop(memory, (11, 12), max_new_tokens=1)
        assert len(result["token_ids"]) == 1 and result["ecr"] > 0


class ActionCodec:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode("ascii"))

    def decode(self, ids, skip_special_tokens=True):
        return bytes(ids).decode("ascii")


@torch.no_grad()
def test_read_loops_and_ecr():
    chunks = [Chunk((10, 11, 12), 3), Chunk((90, 91, 20, 21, 22, 23), 4), Chunk((30, 31), 2)]
    model = tiny_model(
        model_options={"m4_type": "private_sink", "num_coarse_tokens": 2},
        loop_options={
            "max_rounds": 3,
            "cum_prob_threshold": 1.0,
            "max_expand_per_round": 2,
            "max_total_expanded": 3,
            "max_cached_expanded": 1,
            "halt_threshold": 0.5,
        },
    ).eval()
    system, question = (1, 2), (5, 6)
    memory = model.prefill_memory(chunks, system)
    # Raw history has 9 tokens. The system and two outer boundaries add 4 visible positions.
    model.m9.head.weight.zero_()
    model.m9.head.bias.fill_(20)
    stopped = model.read_loop(memory, question, 1)
    assert stopped["expansions"] == () and stopped["ecr"] == 9 / (4 + 3 * 2)
    model.m9.head.bias.fill_(-20)
    expanded = model.read_loop(memory, question, 1)
    assert len(memory.expanded_kv) == 1
    rounds = expanded["expansions"]
    assert tuple(map(len, rounds)) == (2, 1) and sorted(rounds[0] + rounds[1]) == [0, 1, 2]
    assert expanded["ecr"] == 9 / (4 + 11 + 3 * 2)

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
        assert result["ecr"] == 9 / (4 + 2 * (3 + 2) + 6 + 2)


@pytest.mark.parametrize("m2_type", ("mean_pool", "gist"))
@torch.no_grad()
def test_contextualized_mask_matches_4d_reference(m2_type):
    chunks = [Chunk((10, 11, 12), 3), Chunk((20, 21, 22, 23, 24), 5), Chunk((30, 31), 2)]
    m = 2
    model = tiny_model(
        model_options={"encoding_mask_type": "contextualized", "m2_type": m2_type, "num_coarse_tokens": m}
    ).eval()
    decoder = model.decoder
    decoder.set_attn_implementation("eager")
    actual = model.encode_chunks(chunks)
    assert torch.allclose(model.encode_chunks(chunks, (0, 2)), actual[[0, 2]], atol=1e-6, rtol=1e-5)

    model._activate("compressor")
    raw = [model._embed(c.token_ids) for c in chunks]
    if m2_type == "mean_pool":
        hidden = decoder(inputs_embeds=torch.cat(raw)[None], use_cache=False).last_hidden_state[0]
        offsets = [0, 3, 8, 10]
        expected = model.m3(torch.stack([model.m2(hidden[a:b]) for a, b in zip(offsets, offsets[1:])]))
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
        mask[r_slice, : r_slice.stop] = torch.tril(torch.ones(r_slice.stop, r_slice.stop, dtype=torch.bool))[r_slice]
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
        ("qa_collab", 0.2, 7, "contextualized", "gist"),
        ("qa_collab", 0.0, 7, "contextualized", "mean_pool"),
    ],
)
def test_gradcache_matches_autograd(kind, dropout, n, mask_type, m2_type):
    model = tiny_model(
        model_options={
            "m1_lora_dropout": dropout,
            "encoding_mask_type": mask_type,
            "m2_type": m2_type,
            "m8_type": "dual_tower",
        }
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


def test_c2_blocks_route_gradients():
    # With raw KV for all candidates, answer CE reaches C only through the soft gate.
    for control in ("full", "c2_no_route_grad"):
        model = tiny_model(
            loop_options={"max_rounds": 1},
            training_options={
                "attribution_control": control,
                "halt_weight": 0.0,
                "route_weight": 0.0,
            },
        )
        sample = tiny_sample(4)
        coarse = model.encode_chunks(sample["chunks"]).detach().requires_grad_()
        loss = model.forward_stage_c(sample, coarse)
        gradient = torch.autograd.grad(loss, coarse, allow_unused=True)[0]
        assert (gradient is not None and bool(gradient.norm())) == (control == "full")
        direct = model.forward_stage_c({**sample, "kind": "zero_expand_reg"}, coarse)
        assert torch.autograd.grad(direct, coarse)[0].norm() > 0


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
            for name, weight in model.trainable_state_dict().items():
                assert torch.equal(weight, previous[name])
        row = {**sample, "kind": "ntp"} if stage == "stage0" else sample
        metrics = engine.step([row])
        assert metrics["grad_norm"] > 0 and torch.isfinite(torch.tensor(metrics["loss"]))
        previous = model.trainable_state_dict()
        path = engine.save_checkpoint(tmp_path / stage)
        resumed = TrainingEngine(tiny_model(stage))
        assert resumed.load_checkpoint(path) == 1 and resumed.optimizer.state
        for name, weight in resumed.model.trainable_state_dict().items():
            assert torch.equal(weight, previous[name])


def test_chunk_boundaries_ecr_and_dispersion():
    cfg = ChunkingConfig(max_chunk_tokens=16)
    paragraphs = [list(range(9)), list(range(9, 21)), list(range(21, 41))]
    header = (90, 91, 92, 93)
    chunks = chunk_document(paragraphs, cfg, continuation_header=header)
    assert all(len(chunk.token_ids) <= 16 for chunk in chunks)
    assert chunks[0].token_ids == tuple(paragraphs[0])
    assert all(chunk.token_ids[:4] == header for chunk in chunks[1:])
    original = [token for chunk in chunks for token in chunk.token_ids[-chunk.raw_token_count :]]
    assert original == list(range(41))
    assert chunk_document(paragraphs[:2], cfg)[1].token_ids == tuple(paragraphs[1])

    for m4, drop, width in (
        ("private_sink", False, 4),
        ("symmetric_bounds", False, 6),
        ("symmetric_bounds", True, 5),
    ):
        cfg_model = ModelConfig(num_coarse_tokens=4, m4_type=m4, drop_coarse_start_kv=drop)
        mixed = (len(chunks) - 1) * width + len(chunks[1].token_ids) + 2
        assert honest_ecr(chunks, {1}, cfg_model.coarse_unit_tokens, id_tokens=3) == 41 / (
            mixed + 3
        )

    paragraphs = [(i,) * 3 for i in range(10)]
    dispersed = 0
    for index in range(20):
        packed, evidence = pack_multihop(paragraphs, [2, 6, 8], index, cfg)
        assert all(len(chunk.token_ids) <= 16 for chunk in packed)
        tokens = [token for chunk in packed for token in chunk.token_ids]
        assert sorted(tokens) == [i for i in range(10) for _ in range(3)]
        assert all(chunk.token_ids.count(i) in (0, 3) for chunk in packed for i in range(10))
        assert evidence == {j for j, chunk in enumerate(packed) if {2, 6, 8} & set(chunk.token_ids)}
        dispersed += len(evidence) == 3
    assert dispersed == 18
