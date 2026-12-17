from math import ceil
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from latent_working_memory.v3_3.exploration.backends import ICAEBackend, SDCCBackend
from latent_working_memory.v3_3.exploration.soft_inputs import (
    SoftHistory,
    assemble_input,
    compare_evidence,
    isolate_evidence,
    pooled_span,
    session_slot_spans,
    session_tokenization,
)
from reproductions.sdcc.evaluation.model import SDCCForEvaluation


@pytest.mark.parametrize("length", [1, 7, 8, 9, 17, 24])
@pytest.mark.parametrize("pool", [1, 4, 8])
def test_pooled_span_matches_explicit_left_padded_windows(length, pool):
    padded = [None] * ((-length) % pool) + list(range(length))
    groups = [padded[i:i + pool] for i in range(0, len(padded), pool)]
    for start in range(length):
        for end in range(start + 1, length + 1):
            touched = [n for n, g in enumerate(groups)
                       if any(t is not None and start <= t < end for t in g)]
            assert pooled_span(start, end, length, pool) == (touched[0], touched[-1] + 1)


def test_isolate_shared_slots_and_compare_per_session_at_common_length():
    values = torch.arange(1, 17, dtype=torch.float).view(8, 2)
    history = SoftHistory(values, {0: (1, 3), 1: (2, 4), 2: (6, 8)}, [], {})
    isolated = isolate_evidence(history)
    torch.testing.assert_close(isolated.slots, values[[1, 2, 3, 6, 7]], rtol=0, atol=0)
    assert isolated.evidence_spans == {0: (0, 2), 1: (1, 3), 2: (3, 5)}
    reference = SoftHistory(values / 2, {0: (1, 3), 1: (2, 4), 2: (6, 7)}, [], {})
    comparison = compare_evidence(history, reference)
    assert comparison["aligned_slots"] == 5
    assert comparison["mean_slot_cosine"] == pytest.approx(1)
    assert comparison["l2_norm_ratio"] == pytest.approx(2)
    expected = values[[1, 2, 3, 6, 7]].norm() / reference.slots[[1, 2, 3, 6]].norm()
    assert comparison["full_l2_norm_ratio"] == pytest.approx(expected.item())
    assert comparison["sessions"][2]["slots"] == 2
    assert comparison["sessions"][2]["oracle_slots"] == 1
    assert comparison["sessions"][2]["slot_l2_norm_ratios"] == pytest.approx([2])


def test_control_replaces_only_distractor_slots_and_reuses_real_ids_cyclically():
    slots = torch.arange(10, dtype=torch.float32).view(10, 1)
    history = SoftHistory(slots, {3: (2, 4), 9: (5, 7)}, [55, 56], {})
    sink, suffix = torch.tensor([[-1.]]), torch.tensor([[-2.], [-3.]])

    def embed(ids):
        return ids.float().view(-1, 1)

    original, _, _ = assemble_input(history, sink, suffix, embed)
    replaced, q, areas = assemble_input(history, sink, suffix, embed, control=True)
    assert areas == {
        "sink_or_system": [(0, 1)], "evidence_soft": [(3, 5), (6, 8)],
        "distractor_soft": [(1, 3), (5, 6), (8, 11)], "question_suffix": [(11, 13)],
    }
    assert original.flatten().tolist() == [-1, *range(10)]
    assert replaced.flatten().tolist() == [-1, 55, 56, 2, 3, 55, 5, 6, 56, 55, 56]
    torch.testing.assert_close(q, suffix)


class Tokenizer:
    eos_token_id = 1
    all_special_ids = [0, 1]

    def encode(self, text, add_special_tokens=False, truncation=False):
        return list(text.encode("ascii"))

    def build_inputs_with_special_tokens(self, ids):
        return [0, *ids]

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens and return_offsets_mapping
        return {"input_ids": self.build_inputs_with_special_tokens(self.encode(text)),
                "offset_mapping": [(0, 0), *((i, i + 1) for i in range(len(text)))]}


def test_session_offsets_respect_token_crossing_separator():
    # 一个 BPE 词元覆盖最后一个分隔换行和下一会话的开头。
    tokenize = Mock(return_value={
        "input_ids": [0, 3, 4, 5, 6],
        "offset_mapping": [(0, 0), (0, 2), (2, 3), (3, 5), (5, 6)],
    })
    ids, bodies = session_tokenization(tokenize, ["ab", "cd"], 1)
    assert ids == [0, 3, 4, 5, 6, 1]
    assert bodies == [(1, 2), (3, 5)]
    assert session_slot_spans(bodies, len(ids), 1, True) == [(0, 3), (3, 6)]
    tokenize.assert_called_once_with(
        "ab\n\ncd", add_special_tokens=True, return_offsets_mapping=True,
    )


@pytest.mark.parametrize("fixed", [False, True])
def test_sdcc_whole_document_once_native_pool_and_single_placeholder(fixed):
    config = Qwen3Config(vocab_size=128, hidden_size=8, head_dim=4, num_attention_heads=2,
                         num_key_value_heads=1, intermediate_size=12, num_hidden_layers=1,
                         attn_implementation="eager")
    encoder, decoder = Qwen3Model(config).eval(), Qwen3ForCausalLM(config).eval()
    with pytest.warns(UserWarning, match="is_causal to False"):
        bridge = SDCCForEvaluation(
            encoder, decoder, placeholder_token_id=4, comp_ratio_or_len=[0.25],
            mlp_converter_hidden_dim=8, feature_extract_method="mean_pooling",
        )
    bridge.projector = torch.nn.Identity()
    encoder_calls = []
    hook = encoder.register_forward_hook(lambda _module, _args, out:
                                         encoder_calls.append(out.last_hidden_state.detach()))
    adapter = SimpleNamespace(
        bridge=bridge, decoder=decoder, tokenizer=Tokenizer(), writer_eos_id=1,
        prefix_ids=[2, 3, 4], question_ids=Mock(return_value=[10, 11]),
    )
    backend = SDCCBackend(adapter)
    texts = {7: "AB", 5: "CDE"}
    history = backend.encode(texts, [7, 5], {5}, {}, 0.25 if fixed else None)
    hook.remove()
    assert len(encoder_calls) == 1
    hidden = encoder_calls[0][0]  # BOS, A, B, NL, NL, C, D, E, EOS
    if fixed:
        expected = torch.stack((hidden[0] / 4, hidden[1:5].mean(0), hidden[5:].mean(0)))
    else:
        expected = torch.stack((hidden[:4].mean(0), hidden[4:8].mean(0), hidden[8]))
    torch.testing.assert_close(history.slots, expected)
    assert history.metadata["session_token_spans"] == {7: (1, 3), 5: (5, 8)}
    assert history.metadata["session_slot_spans"][7] == ((0, 2) if fixed else (0, 1))
    assert history.evidence_spans == {5: (2, 3) if fixed else (1, 3)}
    assert history.distractor_ids == [65, 66]
    prefix, suffix, _ = backend.prepare(history, "question", 2)
    frame = torch.tensor([[2, 3, 4, 10, 11]])
    expanded = bridge.replace_placeholder_tokens_expand_one(
        frame, expected[None], torch.ones((1, 3), dtype=torch.bool), torch.ones_like(frame),
    )[0][0]
    torch.testing.assert_close(torch.cat((prefix, suffix)), expanded)
    adapter.question_ids.assert_called_once_with((None, 5), "question", 2)


@pytest.mark.parametrize("ratios", [(None, 0.5, 0.25, 0.125), (0.25, 0.125), (None, 0.3, None)])
def test_sdcc_encode_ratios_shares_single_encoder_pass(ratios):
    config = Qwen3Config(vocab_size=128, hidden_size=8, head_dim=4, num_attention_heads=2,
                         num_key_value_heads=1, intermediate_size=12, num_hidden_layers=1,
                         attn_implementation="eager")
    encoder, decoder = Qwen3Model(config).eval(), Qwen3ForCausalLM(config).eval()
    with pytest.warns(UserWarning, match="is_causal to False"):
        bridge = SDCCForEvaluation(
            encoder, decoder, placeholder_token_id=4, comp_ratio_or_len=[0.5, 0.25, 0.125, 0.0625],
            mlp_converter_hidden_dim=8, feature_extract_method="mean_pooling",
        ).eval()
    backend = SDCCBackend(SimpleNamespace(
        bridge=bridge, decoder=decoder, tokenizer=Tokenizer(), writer_eos_id=1,
    ))
    texts, order, core = {7: "AB", 5: "CDE"}, [7, 5], {5}
    calls = []
    with (
        encoder.register_forward_hook(lambda *_: calls.append("encoder")),
        bridge.compress_ratio_head.register_forward_hook(lambda *_: calls.append("head")),
    ):
        histories = backend.encode_ratios(texts, order, core, ratios)
    assert calls == (["encoder", "head"] if None in ratios else ["encoder"])
    for history, ratio in zip(histories, ratios, strict=True):
        expected = backend.encode(texts, order, core, {}, ratio)
        torch.testing.assert_close(history.slots, expected.slots, rtol=0, atol=0)
        assert history.evidence_spans == expected.evidence_spans
        assert history.distractor_ids == expected.distractor_ids
        assert history.metadata == expected.metadata


def test_icae_independently_segments_and_reuses_bit_identical_evidence():
    writer = Mock(side_effect=lambda inputs_embeds, **kwargs: SimpleNamespace(
        last_hidden_state=inputs_embeds.cumsum(1)))

    def embed(ids):
        return ids.float().unsqueeze(-1)

    model = SimpleNamespace(
        tokenizer=Tokenizer(), vocab_size=129, mem_size=2,
        append_sequence=torch.tensor([[129, 130]]),
        compute_num_segments=lambda length: ceil(length / 4), tokens_to_embeddings=embed,
    )
    adapter = SimpleNamespace(
        model=model, decoder=SimpleNamespace(model=writer, get_input_embeddings=lambda: embed),
        token_tensor=lambda ids: torch.tensor([ids]), eos_id=1, prefix_ids=[7],
        question_ids=lambda text: [134, 2, 3],
    )
    backend = ICAEBackend(adapter)
    texts, cache = {0: "ABCDEFGH", 1: "IJKL"}, {}
    oracle = backend.encode(texts, [0], {0}, cache)
    assert writer.call_count == 3  # 9 tokens (with BOS), three balanced pieces of width 3
    mixed = backend.encode(texts, [1, 0], {0}, cache)
    assert writer.call_count == 5
    assert torch.equal(mixed.slots[4:].view(torch.uint8), oracle.slots.view(torch.uint8))
    assert backend.encode(texts, [0, 1], {0}, cache).evidence_spans == {0: (0, 6)}
    assert writer.call_count == 5
    prefix, suffix, regions = backend.prepare(mixed, "question", 8)
    assert torch.equal(prefix[5:].view(torch.uint8), oracle.slots.view(torch.uint8))
    assert suffix.squeeze(-1).tolist() == [134, 2, 3]
    assert backend.vocab_size == 128
    assert regions["evidence_soft"] == [(5, 11)]
