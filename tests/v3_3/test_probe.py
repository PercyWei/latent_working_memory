from contextlib import nullcontext

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import MistralConfig, MistralForCausalLM, Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.v3_3.exploration.probe import (
    REGIONS,
    decode,
    eos_margin,
    prefill,
    value_bias_ratio,
)


REGION_SPANS = {
    "sink_or_system": [(0, 2)],
    "evidence_soft": [(2, 4), (6, 7)],
    "distractor_soft": [(4, 6), (7, 9)],
    "question_suffix": [(9, 12)],
}


def tiny_model(kind, impl="eager", window=None, positions=48):
    config_type, model_type = (
        (MistralConfig, MistralForCausalLM) if kind == "mistral"
        else (Qwen3Config, Qwen3ForCausalLM)
    )
    config = config_type(
        hidden_size=32, intermediate_size=52, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, vocab_size=43, max_position_embeddings=positions,
        sliding_window=window, attn_implementation=impl,
    )
    torch.manual_seed(729)
    return model_type(config).eval()


@torch.inference_mode()
def native_greedy(model, embeds, eos, budget, vocab):
    tokens = []
    for _ in range(budget):
        outputs = model(inputs_embeds=embeds[None], use_cache=False, output_hidden_states=True)
        logits = outputs.logits[0, -1, :vocab]
        if not tokens:
            first, hidden = logits, outputs.hidden_states[-1][0, -1]
        token = logits.argmax().item()
        tokens.append(token)
        if token == eos:
            break
        nxt = model.get_input_embeddings()(torch.tensor([token]))
        embeds = torch.cat((embeds, nxt))
    return first, hidden, tokens


@pytest.mark.parametrize("kind,impl,lora,disabled,window", [
    ("mistral", "eager", False, False, None),
    ("qwen3", "sdpa", False, False, None),
    ("qwen3", "eager", True, False, None),
    ("mistral", "sdpa", True, True, None),
    ("mistral", "eager", False, False, 5),
])
def test_matches_native_full_logits_hidden_and_greedy(kind, impl, lora, disabled, window):
    model = tiny_model(kind, impl, window)
    if lora:
        model = get_peft_model(model, LoraConfig(
            r=3, lora_alpha=7, target_modules=["q_proj", "v_proj", "o_proj", "down_proj"],
            task_type="CAUSAL_LM", init_lora_weights=False,
        )).eval()
    embeds = torch.randn(12, 32)
    with model.disable_adapter() if disabled else nullcontext():
        # EOS 取非首选五步续写中未出现的项，保证这里确实测试跨步缓存。
        _, _, greedy = native_greedy(model, embeds, -1, 5, 36)
        eos = next(i for i in range(36) if i not in greedy)
        logits, last, tokens = native_greedy(model, embeds, eos, 5, 36)
        result = decode(model, embeds[:9], embeds[9:], REGION_SPANS, eos, 5, vocab_size=36)
    assert result.token_ids == tokens and len(tokens) == 5
    assert result.stop_reason == "max_new_tokens"
    torch.testing.assert_close(result.first_logits, logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(result.hidden_state, last, atol=2e-6, rtol=2e-5)
    assert result.delta_eos == pytest.approx(eos_margin(logits, eos), abs=2e-6)
    for row in result.layers:
        assert sum(row[name] for name in REGIONS) == 1.0
        assert 0 <= row["r_bias"] <= 1.0


@torch.inference_mode()
def test_layer_probe_measures_native_attention_and_projected_norms():
    model = tiny_model("qwen3")
    embeds = torch.randn(12, 32)
    pre_post = []

    def capture(_, inputs, output):
        pre_post.append((inputs[0][0, -1].view(4, 8).norm(dim=-1).mean(), output[0, -1].norm()))

    handles = [
        layer.self_attn.o_proj.register_forward_hook(capture) for layer in model.model.layers
    ]
    output = model(inputs_embeds=embeds[None], use_cache=True, output_attentions=True)
    for handle in handles:
        handle.remove()
    result = decode(model, embeds[:9], embeds[9:], REGION_SPANS, 7, 1)
    for i, row in enumerate(result.layers):
        attention = output.attentions[i][0, :, -1].mean(dim=0)
        for name, spans in REGION_SPANS.items():
            expected = sum(attention[start:end].sum().item() for start, end in spans)
            assert row[name] == pytest.approx(expected, abs=1e-6)
        assert row["pre_o_norm"] == pytest.approx(pre_post[i][0].item(), rel=1e-6)
        assert row["post_o_norm"] == pytest.approx(pre_post[i][1].item(), rel=1e-6)
        expected = value_bias_ratio(output.past_key_values[i][1][0, :, 2:9])
        assert row["r_bias"] == pytest.approx(expected.item(), abs=1e-6)


@pytest.mark.parametrize("kind", ["mistral", "qwen3"])
def test_calibration_mass_and_private_cache(kind):
    model = tiny_model(kind)
    embeds = torch.randn(12, 32)
    prefix, suffix = embeds[:9], embeds[9:]
    original = embeds.clone()
    cache = prefill(model, prefix)
    original_values = [layer.values.clone() for layer in cache.layers]
    runs = [
        decode(model, prefix, suffix, REGION_SPANS, 7, 3, m0=1, gamma=gamma,
               start_layer=1, prefix_cache=cache)
        for gamma in (0, 0.5, 1, 1.5)
    ]
    for before, after in zip(runs, runs[1:]):
        assert before.layers[0] == after.layers[0]
        b, a = before.layers[1], after.layers[1]
        assert a["evidence_soft"] + a["distractor_soft"] < b["evidence_soft"] + b["distractor_soft"]
        assert a["sink_or_system"] > b["sink_or_system"]
        assert a["question_suffix"] > b["question_suffix"]
        assert sum(a[name] for name in REGIONS) == 1.0
    centered = decode(model, prefix, suffix, REGION_SPANS, 7, 3, demean_soft_values=True,
                      start_layer=1, prefix_cache=cache)
    assert centered.layers[0] == runs[0].layers[0]
    assert centered.layers[1]["r_bias"] < 1e-6
    assert not torch.equal(centered.first_logits, runs[0].first_logits)
    assert torch.equal(embeds, original)
    for layer, values in zip(cache.layers, original_values, strict=True):
        assert torch.equal(layer.values, values)


def test_text_control_uses_only_actual_soft_slots_for_value_statistics_and_bias():
    model = tiny_model("qwen3")
    prefix, suffix = torch.randn(9, 32), torch.randn(3, 32)
    cache = prefill(model, prefix)
    baseline = decode(model, prefix, suffix, REGION_SPANS, 0, 1, text_control=True,
                      prefix_cache=cache)
    # 控制组实际保留三个证据软槽，M=M0 时无论 gamma 取值均无平移。
    control = decode(model, prefix, suffix, REGION_SPANS, 0, 1, m0=3, gamma=1.5, start_layer=0,
                     text_control=True, prefix_cache=cache)
    assert torch.equal(control.first_logits, baseline.first_logits)
    for i, row in enumerate(control.layers):
        expected = value_bias_ratio(cache[i][1][0].index_select(1, torch.tensor([2, 3, 6])))
        assert row["r_bias"] == pytest.approx(expected.item())
    amplified = decode(model, prefix, suffix, REGION_SPANS, 0, 1, m0=20, gamma=1.5, start_layer=1,
                       text_control=True, clamp_ratio=False, prefix_cache=cache)
    assert amplified.layers[1]["evidence_soft"] > baseline.layers[1]["evidence_soft"]


def test_eos_margin_stopping_vocab_and_bias_ratio():
    assert eos_margin(torch.tensor([2.0, -1.0, 0.5]), 0) == 1.5
    assert eos_margin(torch.tensor([2.0, -1.0, 0.5]), 2) == -1.5
    assert eos_margin(torch.tensor([2.0, 2.0]), 1) == 0.0
    # 一头完全抵消，一头完全同向；按头求比值再平均等于 1/2。
    values = torch.tensor([[[1., 0.], [-1., 0.]], [[0., 8.], [0., 4.]]])
    assert value_bias_ratio(values) == 0.5
    model = tiny_model("mistral")
    embeds = torch.randn(12, 32)
    logits = model(inputs_embeds=embeds[None]).logits[0, -1, :7]
    eos = logits.argmax().item()
    result = decode(model, embeds[:9], embeds[9:], REGION_SPANS, eos, 4, vocab_size=7,
                    collect_metrics=False)
    assert result.token_ids == [eos] and result.stop_reason == "eos"
    assert result.delta_eos > 0 and result.first_logits.numel() == 7
    assert result.layers == [] and result.hidden_state is None


def test_complete_prefix_uses_true_positions_beyond_nominal_window():
    model = tiny_model("mistral", positions=8)
    embeds = torch.randn(12, 32)
    expected, _, tokens = native_greedy(model, embeds, 4, 3, 43)
    result = decode(model, embeds[:9], embeds[9:], REGION_SPANS, 4, 3)
    torch.testing.assert_close(result.first_logits, expected)
    assert result.token_ids == tokens
