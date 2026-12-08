from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config, Qwen3Model

from latent_working_memory.v3_3_1.attention import (
    forward_decoder_layers,
    prefill_units,
    prepare_context_kv,
    suffix_forward,
)
from latent_working_memory.v3_3_1.losses import chunked_cross_entropy


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("chunk_size", [5, 23])
def test_chunked_cross_entropy_gradients(reduction, chunk_size):
    torch.manual_seed(43)
    hidden = torch.randn(23, 12, requires_grad=True)
    labels = torch.randint(29, (len(hidden),))
    lm_head = torch.nn.Linear(hidden.size(1), 29, bias=False)
    inputs = (hidden, lm_head.weight)

    expected = F.cross_entropy(lm_head(hidden).float(), labels, reduction=reduction)
    expected_grad = torch.autograd.grad(expected, inputs)
    actual = chunked_cross_entropy(hidden, labels, lm_head, reduction, chunk_size)
    actual_grad = torch.autograd.grad(actual, inputs)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)
    with torch.no_grad():
        torch.testing.assert_close(
            chunked_cross_entropy(hidden, labels, lm_head, reduction, chunk_size), expected
        )
        assert chunked_cross_entropy(hidden[:0], labels[:0], lm_head).shape == ()
        assert chunked_cross_entropy(hidden[:0], labels[:0], lm_head).item() == 0


@pytest.fixture
def decoder():
    torch.manual_seed(43)
    return Qwen3Model(Qwen3Config(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        attn_implementation="eager",
    ))


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_checkpointed_decoder_layers_match_qwen3(decoder, backend):
    decoder.set_attn_implementation(backend)
    embeds = torch.randn(2, 5, decoder.config.hidden_size, requires_grad=True)
    signal = torch.randn_like(embeds)
    expected = decoder(inputs_embeds=embeds, use_cache=False).last_hidden_state
    actual = forward_decoder_layers(decoder, embeds, use_checkpoint=True)
    torch.testing.assert_close(actual, expected)
    inputs = (embeds, *decoder.layers.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, signal), torch.autograd.grad(expected, inputs, signal)
    )


def test_partial_checkpointing_matches_full_checkpointing(decoder):
    embeds = torch.randn(1, 5, decoder.config.hidden_size, requires_grad=True)
    suffix = torch.randn(1, 3, decoder.config.hidden_size, requires_grad=True)
    parameters = tuple(decoder.layers.parameters())
    results = []
    for keep_layers in (0, 1):
        options = {"use_checkpoint": True, "checkpoint_keep_layers": keep_layers}
        checkpointed_layers = len(decoder.layers) - keep_layers
        with patch("latent_working_memory.v3_3_1.attention.checkpoint", wraps=checkpoint) as spy:
            hidden = forward_decoder_layers(decoder, embeds, **options)
            assert spy.call_count == checkpointed_layers
            units = prefill_units(decoder, [embeds[0, :2], embeds[0, 2:]], **options)
            assert spy.call_count == 2 * checkpointed_layers
            decoded, slices = suffix_forward(
                decoder, units, suffix, (1,), torch.tensor([0, 2]), torch.tensor([1, 3]), **options
            )
            assert spy.call_count == 3 * checkpointed_layers

        cache_loss = sum(t.square().sum() for unit in units for pair in unit for t in pair)
        suffix_loss = decoded.sum() + slices[1].square().sum()
        gradients = (
            torch.autograd.grad(hidden.sum(), (embeds, *parameters)),
            torch.autograd.grad(cache_loss, (embeds, *parameters), retain_graph=True, allow_unused=True),
            torch.autograd.grad(suffix_loss, (embeds, suffix, *parameters)),
        )
        results.append((hidden, units, decoded, slices, gradients))

    torch.testing.assert_close(results[0], results[1])


@pytest.mark.parametrize(
    ("unit_lengths", "length", "route", "biased"),
    [((2, 3), 4, False, False), ((2, 3), 4, True, False), ((2, 3), 4, True, True),
     ((2, 3), 4, False, True), ((2, 3), 1, True, False), ((), 4, False, False)],
)
def test_suffix_sdpa_eager_parity(decoder, unit_lengths, length, route, biased):
    suffix = torch.randn(2, length, decoder.config.hidden_size, requires_grad=True)
    units = [
        tuple(
            tuple(torch.randn(1, 2, size, 8, requires_grad=True) for _ in range(2))
            for _ in decoder.layers
        )
        for size in unit_lengths
    ]
    context_length = sum(unit_lengths)
    bias = torch.randn(context_length, requires_grad=True) if biased else None
    router_layers = (0, 1) if route else ()
    rows = torch.tensor([0, 2] if length > 1 else [0])
    columns = torch.tensor([1, context_length - 1])
    inputs = (suffix, *(x for unit in units for kv in unit for x in kv), *decoder.layers.parameters())
    if biased:
        inputs = (*inputs, bias)
    signal = torch.randn_like(suffix)
    outputs = []
    for backend in ("eager", "sdpa"):
        decoder.set_attn_implementation(backend)
        hidden, slices = suffix_forward(
            decoder, units, suffix, router_layers, rows, columns, bias,
            use_checkpoint=backend == "sdpa",
        )
        loss = (hidden * signal).sum() + sum(p.square().sum() for p in slices.values())
        grads = torch.autograd.grad(loss, inputs)
        if biased:
            assert grads[-1].abs().sum() > 0
        outputs.append((hidden, slices, grads))

        with torch.no_grad():
            rotated = prepare_context_kv(decoder, units)
            cached = suffix_forward(decoder, units, suffix, router_layers, rows, columns, bias, rotated)
        torch.testing.assert_close(cached, (hidden, slices))

    torch.testing.assert_close(outputs[0], outputs[1], atol=2e-5, rtol=2e-5)
