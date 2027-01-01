"""用原生 Qwen3 和 Mistral 的前向与逐层 KV 对照检验只读干预。"""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, GPT2Tokenizer,
    DynamicCache, MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast,
    Qwen3Config, Qwen3ForCausalLM, Qwen3Model,
)
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb as mistral_rotary
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from benchmarks import answer_judge, judge_score
from benchmarks.io import write_json, write_jsonl
from benchmarks.musique.data import QUESTION_FORMAT, SYSTEM_PROMPT
from benchmarks.vendor.musique import score_answer
from latent_working_memory.prompts import qa_input_format
from latent_working_memory.v3_3.exploration.backends import COCOMBackend, ICAEBackend, SDCCBackend
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.benchmarks import (
    BehaviorItem, get_benchmark,
)
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.decode import greedy_decode
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
)
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection import summarize
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection.cache import (
    _FoldMoments, assign_stratified_folds, cache_fixed_histories, cache_sdcc_histories,
    extract_d0_prefix, fit_oos_basis, load_cached_history, prefill_with_positions, prepare_prefixes,
    select_stratified_ids,
)
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection.read_engine import (
    ReadSpec, _Reader, _debias_keys, build_presets, greedy_decode_with_spec, prepare_rotary_prefix,
    score_teacher_forced,
)
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection.run import (
    _load_cross_basis, _read_question, main, parse_args,
)
from latent_working_memory.v3_3.exploration.probe import eos_margin, prefill
from latent_working_memory.v3_3.exploration.results import generation_metrics
from reproductions.cocom.evaluation.locomo_adapter import COCOMLoCoMo
from reproductions.cocom.modeling import COCOMModel
from reproductions.icae.evaluation import model as icae_model
from reproductions.sdcc.evaluation.locomo_adapter import SDCCLoCoMo, sdcc_input_format
from reproductions.sdcc.evaluation.model import SDCCForEvaluation
from test_lclm_exploration import tiny_tokenizer
import test_pisco_exploration
from test_subset import row, write_question_pool, write_rows


REGIONS = {
    "sink_or_system": [(0, 2)],
    "evidence_soft": [(2, 3), (7, 10)],
    "distractor_soft": [(3, 7), (10, 13)],
    "question_suffix": [(13, 17)],
}
GOLD, REFUSAL = [5, 12, 1, 63], [41, 15, 8]
pisco_checkpoint = test_pisco_exploration.tiny_checkpoint


def _sample(sliding=False):
    lm = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, attn_implementation="sdpa",
        use_sliding_window=sliding, sliding_window=5, max_window_layers=1,
    )).eval()
    embeds = lm.get_input_embeddings()(torch.arange(17))
    return lm, embeds[:13], embeds[13:]


@pytest.mark.parametrize("sliding", [False, True])
@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_baseline_matches_native_teacher_forcing_and_greedy(sliding):
    torch.manual_seed(831)
    lm, prefix, suffix = _sample(sliding)
    if sliding:
        cache = lm.model(inputs_embeds=prefix[None], past_key_values=DynamicCache(config=lm.config),
                         use_cache=True).past_key_values
        assert cache.layers[1].keys.size(2) < len(prefix)
    else:
        cache = prefill(lm, prefix, chunk_size=3)
    spec = build_presets(2)["B"]
    score = score_teacher_forced(lm, cache, suffix, GOLD, REFUSAL, 63, REGIONS, spec, chunk_size=3)
    for name, target in (("gold", GOLD), ("refusal", REFUSAL)):
        ids = torch.tensor(target)
        inputs = torch.cat((prefix, suffix, lm.get_input_embeddings()(ids[:-1])))
        out = lm.model(inputs_embeds=inputs[None], use_cache=False)
        logits = lm.lm_head(out.last_hidden_state[0, -len(ids):])
        nll = F.cross_entropy(logits, ids, reduction="none")
        assert abs(score[f"{name}_nll_mean"] - nll.mean()) < 1e-5
        if name == "gold":
            assert score["gold_tokens"] == len(ids)
            assert abs(score["gold_nll_sum"] - nll.sum()) < 1e-5
            assert abs(score["first_eos_logprob"] - logits[0].log_softmax(0)[63]) < 1e-5
            assert abs(score["delta_eos"] - eos_margin(logits[0], 63)) < 1e-5
    with pytest.raises(ValueError):
        score_teacher_forced(lm, cache, suffix, [], REFUSAL, 63, REGIONS, spec)
    expected = greedy_decode(lm, prefix, suffix, 63, 4, chunk_size=3)
    result = greedy_decode_with_spec(lm, cache, suffix, 63, 4, REGIONS, spec, chunk_size=3)
    assert result.token_ids == expected.token_ids and result.stop_reason == expected.stop_reason
    assert abs(result.delta_eos - expected.delta_eos) < 1e-5
    stopped = greedy_decode_with_spec(lm, cache, suffix, expected.token_ids[0], 4, REGIONS, spec)
    assert stopped.token_ids == expected.token_ids[:1] and stopped.stop_reason == "eos"


def _pre_keys(layer, hidden):
    # 独立取原生前向的层输入，直接算 RoPE 之前的 K，绕开缓存逆旋转。
    attn = layer.self_attn
    k = attn.k_proj(layer.input_layernorm(hidden)).view(1, -1, 2, 8)
    return attn.k_norm(k)[0].transpose(0, 1)


def _native_intervention(lm, prefix, spec, basis):
    """在原生预填完成后改写对照缓存，保留后续位置的原始因果历史。"""
    out = lm.model(inputs_embeds=prefix[None], use_cache=True, output_hidden_states=True)
    rotary = lm.model.rotary_emb(prefix, torch.arange(len(prefix))[None])
    for i, layer in enumerate(out.past_key_values.layers):
        if i in spec.mask_layers:
            keep = [0, 1, 2, 7, 8, 9]
            layer.keys, layer.values = layer.keys[:, :, keep], layer.values[:, :, keep]
        if i in spec.v_recenter_layers:
            shift = basis["v_mean_soft"][i] - basis["v_mean_text"][i]
            layer.values[0, :, 2:] -= spec.v_lambda * shift[:, None]
        if i in spec.k_debias_layers:
            k = _pre_keys(lm.model.layers[i], out.hidden_states[i])
            centered = k - basis["k_pre_mean_soft"][i, :, None]
            u = basis["k_pre_top4_soft"][i]
            residual = centered - torch.einsum("htd,hdc,hec->hte", centered, u, u)
            if spec.k_mode in ("proj_mean", "proj_top4"):
                changed = torch.lerp(k, centered if spec.k_mode == "proj_mean" else residual,
                                     spec.k_lambda)
            else:
                if spec.k_mode == "recenter_norm_restore":
                    residual += basis["k_pre_mean_text"][i, :, None]
                changed = F.normalize(residual, dim=-1, eps=1e-6) * k.norm(dim=-1, keepdim=True)
            _, rotated = apply_rotary_pos_emb(changed[None], changed[None], *rotary)
            layer.keys[:, :, 2:] = rotated[:, :, 2:]
    return out.past_key_values


def _native_read(lm, cache, inputs, offset, bias):
    positions = torch.arange(offset, offset + len(inputs))
    mask = None
    if bias:
        # 仅给原始软位置加偏置，原生模型接受完整的四维加性因果掩码。
        mask = torch.zeros(len(inputs), offset + len(inputs))
        mask[:, 2:13] = bias
        mask.masked_fill_(torch.arange(mask.size(1)) > positions[:, None], -torch.inf)
        mask = mask[None, None]
    out = lm.model(inputs_embeds=inputs[None], past_key_values=cache, use_cache=True,
                   position_ids=positions[None], attention_mask=mask)
    return lm.lm_head(out.last_hidden_state[0])


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_mistral_gqa_reader_and_key_recenter_match_native() -> None:
    torch.manual_seed(450)
    lm = MistralForCausalLM(MistralConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128,
        sliding_window=None, attn_implementation="sdpa",
    )).eval()
    layer = lm.model.layers[0]
    attn = layer.self_attn
    assert not hasattr(attn, "q_norm") and not hasattr(attn, "k_norm")
    prefix, suffix = lm.get_input_embeddings()(torch.arange(17)).split((13, 4))
    cache = prefill(lm, prefix, chunk_size=3)
    specs = build_presets(1)
    reader = _Reader(lm, cache, suffix, REGIONS, specs["B"], None, None, 3)
    expected = lm(torch.arange(17)[None]).logits[0, 13:]
    torch.testing.assert_close(reader.advance(suffix, DynamicCache(), 0, None), expected)

    rotary = prepare_rotary_prefix(lm, len(prefix), prefix.device, prefix.dtype)
    for angle in prepare_rotary_prefix(lm, len(prefix), prefix.device, torch.bfloat16):
        assert angle.shape == (13, 128) and angle.dtype == torch.bfloat16
    stats = _FoldMoments(lm, prefix.device)
    stats.update("soft", cache, torch.arange(2, 13), rotary, 3)
    stats.update("text", cache, torch.arange(2), rotary, 3)
    basis = stats.basis()
    # 从原生 K 投影独立计算回正，再用 Mistral 的 RoPE 写入对照缓存。
    k = attn.k_proj(layer.input_layernorm(prefix)).view(13, 8, 128).transpose(0, 1)
    mean = k[:, 2:].mean(dim=1)
    torch.testing.assert_close(basis["k_pre_mean_soft"][0], mean)
    centered = k - mean[:, None]
    u = basis["k_pre_top4_soft"][0]
    edited = centered - torch.einsum("htd,hdc,hec->hte", centered, u, u)
    edited += k[:, :2].mean(dim=1, keepdim=True)
    angles = lm.model.rotary_emb(prefix, torch.arange(13)[None])
    _, rotated = mistral_rotary(edited[None], edited[None], *angles)
    spec = specs["QK-s-top4-recenter"]
    actual = _debias_keys(cache.layers[0].keys[0], *rotary, basis, 0, spec)
    torch.testing.assert_close(actual, rotated[0])
    native = deepcopy(cache)
    native.layers[0].keys[:, :, 2:] = rotated[:, :, 2:]
    reader = _Reader(lm, cache, suffix, REGIONS, spec, basis, rotary, 3)
    expected = _native_read(lm, native, suffix, len(prefix), 0)
    torch.testing.assert_close(reader.advance(suffix, DynamicCache(), 0, None), expected)


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_all_steps_match_physically_edited_kv_and_leave_shared_prefix_untouched():
    torch.manual_seed(452)
    lm, prefix, suffix = _sample()
    cache = prefill(lm, prefix, chunk_size=3)
    original = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    rotary = prepare_rotary_prefix(lm, len(prefix), prefix.device, prefix.dtype)
    basis = {f"{space}_mean_{kind}": torch.randn(2, 2, 8) * 0.3
             for space in ("k_pre", "v") for kind in ("soft", "text")}
    basis["k_pre_top4_soft"] = torch.linalg.qr(torch.randn(2, 2, 8, 4)).Q
    specs = build_presets(2)
    assert specs["QB-all"].mask_layers == specs["QB-s"].mask_layers == {0, 1}
    assert specs["QR-s"].k_debias_layers == specs["QR-s"].v_recenter_layers == {0, 1}
    assert specs["QR-s"].k_mode == "proj_top4"
    assert specs["QC-d"].k_mode == "contrast_norm_restore"
    assert specs["QV-s"].v_recenter_layers == {0, 1}
    assert specs["QV-all-zero"].v_mode == "zero"
    assert specs["QV-all-rand"].v_mode == "random"
    assert specs["QV-all-0.5"].v_lambda == 0.5
    # 微型模型没有第 7 层，显式把 QV-d 和 QC-d 映到末层以实际触发干预。
    deep = frozenset({1})
    conditions = [
        specs["QB-all"], specs["QB-s"], specs["QB-d"],
        specs["QR-s"], replace(specs["QR-s-mean"], k_lambda=0.5, v_lambda=0.75),
        replace(specs["QV-d"], v_recenter_layers=deep),
        replace(specs["QC-d"], k_debias_layers=deep),
        replace(specs["QC-d"], k_debias_layers=deep, k_mode="recenter_norm_restore"),
        specs["QKV-all"],
        ReadSpec("bias", soft_logit_bias_layers=frozenset({0, 1}), soft_logit_bias=-2.0),
    ]
    for spec in conditions:
        native = _native_intervention(lm, prefix, spec, basis)
        ids = torch.tensor(GOLD)
        inputs = torch.cat((suffix, lm.get_input_embeddings()(ids[:-1])))
        logits = _native_read(lm, deepcopy(native), inputs, len(prefix), spec.soft_logit_bias)
        nll = F.cross_entropy(logits[-len(ids):], ids)
        score = score_teacher_forced(
            lm, cache, suffix, GOLD, [], 63, REGIONS, spec, basis, rotary, chunk_size=3,
        )
        assert abs(score["gold_nll_mean"] - nll) < 1e-4, spec
        expected, tokens = [], []
        inputs = suffix
        offset = len(prefix)
        for _ in range(4):
            last = _native_read(lm, native, inputs, offset, spec.soft_logit_bias)[-1]
            expected.append(last)
            tokens.append(last.argmax().item())
            offset += len(inputs)
            inputs = lm.get_input_embeddings()(last.argmax().view(1))
        eos = next(i for i in range(64) if i not in tokens)
        actual = []
        with lm.lm_head.register_forward_hook(
            lambda _, args, out: actual.append(out.reshape(-1, 64)[-1])
        ):
            result = greedy_decode_with_spec(
                lm, cache, suffix, eos, 4, REGIONS, spec, basis, rotary, chunk_size=3,
            )
        assert result.token_ids == tokens and result.stop_reason == "max_new_tokens", spec
        assert abs(result.delta_eos - eos_margin(expected[0], eos)) < 1e-4
        assert (torch.stack(actual) - torch.stack(expected)).abs().max() < 1e-4, spec
        for layer, (keys, values) in zip(cache.layers, original, strict=True):
            assert torch.equal(layer.keys, keys) and torch.equal(layer.values, values), spec


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_v_mode_zero_and_random_controls():
    torch.manual_seed(911)
    lm, prefix, suffix = _sample()
    cache = prefill(lm, prefix, chunk_size=3)
    original = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    basis = {f"{space}_mean_{kind}": torch.randn(2, 2, 8) * 0.3
             for space in ("k_pre", "v") for kind in ("soft", "text")}
    specs = build_presets(2)

    r_rec = _Reader(lm, cache, suffix, REGIONS, specs["QV-all"], basis, None, 3)
    r_zero = _Reader(lm, cache, suffix, REGIONS, specs["QV-all-zero"], basis, None, 3)
    r_rand = _Reader(lm, cache, suffix, REGIONS, specs["QV-all-rand"], basis, None, 3)
    r_half = _Reader(lm, cache, suffix, REGIONS, specs["QV-all-0.5"], basis, None, 3)

    torch.testing.assert_close(r_zero.v_shift[:, :, 0], basis["v_mean_soft"])
    torch.testing.assert_close(r_half.v_shift, 0.5 * r_rec.v_shift)
    torch.testing.assert_close(r_rand.v_shift.norm(dim=-1), r_rec.v_shift.norm(dim=-1))
    assert not torch.allclose(r_rand.v_shift, r_rec.v_shift)

    # 验证实际打分/解码不修改 prefix_cache，并拒绝未知 v_mode。
    for name in ("QV-all-zero", "QV-all-rand", "QV-all-0.5", "QV-s"):
        score_teacher_forced(
            lm, cache, suffix, GOLD, [], 63, REGIONS, specs[name], basis, None, chunk_size=3,
        )
    for layer, (keys, values) in zip(cache.layers, original, strict=True):
        assert torch.equal(layer.keys, keys) and torch.equal(layer.values, values)
    with pytest.raises(ValueError, match="unknown v_mode"):
        _Reader(
            lm, cache, suffix, REGIONS,
            ReadSpec("bad", v_recenter_layers=frozenset({0}), v_mode="bogus"),
            basis, None, 3,
        )


@pytest.mark.parametrize("name,region", [
    ("QV-di", "distractor_soft"), ("QV-ev", "evidence_soft"), ("QK-s-top8", None),
])
@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_scoped_v_and_top8_match_physical_cache_edits(name, region):
    torch.manual_seed(453)
    lm, prefix, suffix = _sample()
    cache = prefill(lm, prefix, chunk_size=3)
    original = deepcopy(cache)
    native = deepcopy(cache)
    basis = {key: torch.randn(2, 2, 8) for key in ("v_mean_soft", "v_mean_text", "k_pre_mean_soft")}
    basis["k_pre_top8_soft"] = torch.linalg.qr(torch.randn(2, 2, 8, 8)).Q
    for i, layer in enumerate(native.layers):
        if region:
            shift = basis["v_mean_soft"][i] - basis["v_mean_text"][i]
            for start, end in REGIONS[region]:
                layer.values[0, :, start:end] -= shift[:, None]
        else:
            # head_dim=8，去掉全部八个正交方向后软位置的 K 应为零。
            layer.keys[:, :, 2:] = 0
    expected = _native_read(lm, native, suffix, len(prefix), 0)
    reader = _Reader(lm, cache, suffix, REGIONS, build_presets(2)[name], basis, None, 3)
    actual = reader.advance(suffix, DynamicCache(), 0, None)
    assert (actual - expected).abs().max() < 1e-4
    for layer, old in zip(cache.layers, original.layers, strict=True):
        assert torch.equal(layer.keys, old.keys) and torch.equal(layer.values, old.values)


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_d0_slice_and_pos_match_native_positions_and_greedy():
    torch.manual_seed(831)
    lm, full, suffix = _sample()
    prefix, positions, regions = extract_d0_prefix(full, suffix, REGIONS)
    assert positions.tolist() == [0, 1, 2, 7, 8, 9]
    assert torch.equal(prefix, full[positions])
    assert regions == {
        "sink_or_system": [(0, 2)], "evidence_soft": [(2, 3), (3, 6)],
        "distractor_soft": [], "question_suffix": [(6, 10)],
    }
    with pytest.raises(ValueError):
        extract_d0_prefix(full, suffix, {**REGIONS, "evidence_soft": []})
    first_logits = {}
    for name in ("D0-slice", "D0-pos"):
        spec = build_presets(2)[name]
        if name == "D0-pos":
            cache = prefill_with_positions(lm, prefix, positions)
            prefix_ids, offset = positions, len(full)
            options = dict(prefix_positions=positions, prefix_pos_offset=offset)
        else:
            cache = prefill(lm, prefix, chunk_size=3)
            prefix_ids, offset = torch.arange(len(prefix)), len(prefix)
            options = {}
        inputs = torch.cat((prefix, suffix))
        expected, tokens = [], []
        for step in range(4):
            pos = torch.cat((prefix_ids, torch.arange(offset, offset + len(suffix) + step)))
            out = lm.model(inputs_embeds=inputs[None], position_ids=pos[None], use_cache=False,
                           attention_mask=torch.ones_like(pos[None]))
            logits = lm.lm_head(out.last_hidden_state[0, -1])
            expected.append(logits)
            tokens.append(logits.argmax().item())
            inputs = torch.cat((inputs, lm.get_input_embeddings()(logits.argmax().view(1))))
        eos = next(i for i in range(64) if i not in tokens)
        actual = []
        with lm.lm_head.register_forward_hook(lambda _, args, out: actual.append(out[-1])):
            result = greedy_decode_with_spec(
                lm, cache, suffix, eos, 4, regions, spec, chunk_size=3, **options,
            )
        assert result.token_ids == tokens
        assert (torch.stack(actual) - torch.stack(expected)).abs().max() < 1e-4
        first_logits[name] = actual[0]
        score = score_teacher_forced(
            lm, cache, suffix, tokens, [], eos, regions, spec, chunk_size=3, **options,
        )
        nll = F.cross_entropy(torch.stack(expected), torch.tensor(tokens))
        assert abs(score["gold_nll_mean"] - nll) < 1e-4
    assert (first_logits["D0-pos"] - first_logits["D0-slice"]).abs().max() > 1e-4


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_refban_only_affects_step_zero():
    torch.manual_seed(831)
    lm, prefix, suffix = _sample()
    cache = prefill(lm, prefix, chunk_size=3)
    original = deepcopy(cache)
    native = deepcopy(cache)
    logits = _native_read(lm, native, suffix, len(prefix), 0)[-1]
    best, alternate = logits.topk(2).indices.tolist()
    inputs = lm.get_input_embeddings()(torch.tensor([alternate]))
    second = _native_read(lm, native, inputs, len(prefix) + len(suffix), 0)[-1].argmax().item()
    # 连同下一步本应生成的 token 一起禁用，验证后续步骤恢复原词表。
    banned = (best, second)
    logits[list(banned)] = -torch.inf
    first, eos = logits.topk(2).indices.tolist()
    assert first == alternate
    result = greedy_decode_with_spec(
        lm, cache, suffix, eos, 2, REGIONS, build_presets(2)["RefBan"],
        ban_first_token_ids=banned, chunk_size=3,
    )
    assert result.token_ids == [first, second]
    assert abs(result.delta_eos - eos_margin(logits, eos)) < 1e-5
    for layer, old in zip(cache.layers, original.layers, strict=True):
        assert torch.equal(layer.keys, old.keys) and torch.equal(layer.values, old.values)


def test_stratified_selection_and_alternating_folds():
    ids = [f"{kind}{i}" for i in range(9) for kind, count in zip("abc", (9, 6, 4)) if i < count]
    alignment = {"questions": {qid: {"question_type": qid[0]} for qid in ids}}
    for n in [None, len(ids), len(ids) + 1]:
        assert select_stratified_ids(alignment, ids, n) == ids
    for n in range(1, len(ids)):
        sample = select_stratified_ids(alignment, ids, n)
        assert len(sample) == n and sample == [qid for qid in ids if qid in sample]
        counts = Counter(qid[0] for qid in sample)
        for kind, size in zip("abc", (9, 6, 4)):
            assert abs(counts[kind] - n * size / len(ids)) < 1
        folds = assign_stratified_folds(alignment, sample)
        assert folds == assign_stratified_folds(alignment, sample)
        assert set(folds) == set(sample) and set(folds.values()) <= {0, 1}
        for kind in counts:
            group = [folds[qid] for qid in sample if qid[0] == kind]
            assert group[::2] == [group[0]] * len(group[::2])
            assert group[1::2] == [1 - group[0]] * len(group[1::2])
    assert select_stratified_ids(alignment, ids, 8) == [
        "a0", "b0", "c0", "a2", "c2", "b3", "a4", "a6",
    ]


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_shared_sdcc_encoder_and_oos_basis_against_opposite_fold_svd(tmp_path):
    torch.manual_seed(106)
    lm, _, _ = _sample()
    symbols = ["<pad>", "<eos>", *"abcdefghijklmnopqrstuvwxyz0123456789 /.:-\n"]
    vocab = {s: i for i, s in enumerate(symbols)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<pad>")),
        pad_token="<pad>", eos_token="<eos>", additional_special_tokens=["<memory>"],
        chat_template="{% for m in messages %}{{ m.content }}{% endfor %}",
    )
    marker = tokenizer.convert_tokens_to_ids("<memory>")
    decoder = get_peft_model(lm, LoraConfig(r=2, task_type="CAUSAL_LM"))
    with pytest.warns(UserWarning, match="is_causal to False"):
        bridge = SDCCForEvaluation(
            Qwen3Model(lm.config), decoder, placeholder_token_id=marker,
            comp_ratio_or_len=[0.125, 0.0625], mlp_converter_hidden_dim=16,
            feature_extract_method="mean_pooling",
        ).eval()
    adapter = SDCCLoCoMo(bridge, tokenizer, 0.0, sdcc_input_format(tokenizer, marker), "qa")
    backend = SDCCBackend(adapter)
    ids = list("abcd")
    kind = "single-session-user"
    items = [BehaviorItem(qid, "answerable", "detail",
                          {"question_type": kind, "core": [0], "distractors": [1]}) for qid in ids]
    core = ("core", "2023/04/02", "detail")
    write_rows(tmp_path / "longmemeval_oracle.json", [row(q, kind, [core], ["core"]) for q in ids])
    write_rows(tmp_path / "longmemeval_s_cleaned.json", [
        row(q, kind, [core, ("noise", f"2023/04/0{i + 3}", q * (31 + i * 8))], ["core"])
        for i, q in enumerate(ids)
    ])
    args = SimpleNamespace(benchmark_data=tmp_path, source="s", position="chronological")
    calls = []
    with bridge.encoder.register_forward_hook(lambda *_: calls.append(1)):
        for _ in range(2):
            cache_sdcc_histories(args, backend, items, [0.125, 0.0625], tmp_path)
        assert len(calls) == len(ids)
        (tmp_path / "ratio0.0625/a.pt").unlink()
        cache_sdcc_histories(args, backend, items, [0.125, 0.0625], tmp_path)
        assert len(calls) == len(ids) + 1

    folds = dict(zip(ids, [0, 1, 0, 1], strict=True))
    fit_oos_basis(lm, backend, tmp_path, 0.125, ids, folds, "tiny", chunk_size=3)
    state = torch.load(tmp_path / "ratio0.125/oos_basis_tiny.pt", weights_only=True)
    assert state["question_ids"] == ids and state["folds"] == folds
    assert set(state["basis"]) == {0, 1}
    for fold, basis in state["basis"].items():
        vectors = defaultdict(list)
        for qid in ids:
            if folds[qid] == fold:
                continue
            history, data = load_cached_history(tmp_path, 0.125, qid)
            assert history.slots.dtype == torch.bfloat16
            history = replace(history, slots=history.slots.float())
            for space in ("soft", "text"):
                # 只有一场干扰会话，原生明文替换与按会话对齐结果应一致。
                prefix, _, regions = backend.prepare(
                    history, data["question_prompt"], 4, control=space == "text",
                )
                start = (regions["sink_or_system"][0][1] if space == "soft"
                         else regions["distractor_soft"][0][0])
                out = lm.model(
                    inputs_embeds=prefix[None], output_hidden_states=True, use_cache=True,
                )
                vectors[f"k_pre_mean_{space}"].append(torch.stack([
                    _pre_keys(layer, out.hidden_states[i])[:, start:]
                    for i, layer in enumerate(lm.model.layers)
                ]))
                vectors[f"v_mean_{space}"].append(torch.stack([
                    layer.values[0, :, start:] for layer in out.past_key_values.layers
                ]))
        for name, chunks in vectors.items():
            x = torch.cat(chunks, dim=2).double()
            torch.testing.assert_close(basis[name], x.mean(dim=2).float(), atol=1e-5, rtol=0)
            if name == "k_pre_mean_soft":
                _, _, vh = torch.linalg.svd(x - x.mean(dim=2, keepdim=True), full_matrices=False)
                u = vh[..., :4, :].mT
                fitted = basis["k_pre_top4_soft"]
                assert fitted.shape == (2, 2, 8, 4)
                torch.testing.assert_close(
                    fitted @ fitted.mT, (u @ u.mT).float(), atol=1e-4, rtol=0,
                )


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_fixed_cocom_histories_and_oos_basis(tmp_path):
    torch.manual_seed(106)
    base = tmp_path / "tiny-qwen3"
    tokenizer = tiny_tokenizer()
    tokenizer.save_pretrained(base)
    lm, _, _ = _sample()
    lm.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    lm.save_pretrained(base)
    model = COCOMModel(base, torch.device("cpu"), compr_rate=4, lora_r=2).eval()
    backend = COCOMBackend(COCOMLoCoMo(model, qa_input_format(tokenizer), enc_window=16))
    ids, kind = ["a", "b"], "single-session-user"
    items = [BehaviorItem(qid, "answerable", "detail",
                          {"question_type": kind, "core": [0], "distractors": [1]}) for qid in ids]
    core = ("core", "2023/04/02", "detail")
    write_rows(tmp_path / "longmemeval_oracle.json", [row(q, kind, [core], ["core"]) for q in ids])
    write_rows(tmp_path / "longmemeval_s_cleaned.json", [
        row(q, kind, [core, ("noise", "2023/04/03", q * 64)], ["core"]) for q in ids
    ])
    args = SimpleNamespace(benchmark_data=tmp_path, source="s", position="chronological")
    cache_fixed_histories(args, backend, items, "cr4", tmp_path)
    history, payload = load_cached_history(tmp_path, "cr4", "a")
    assert history.slots.dtype == torch.bfloat16 and history.metadata["compression_ratio"] == 4
    assert payload["order"] == [0, 1] and payload["core"] == [0]
    folds = {"a": 0, "b": 1}
    fit_oos_basis(backend.decoder, backend, tmp_path, "cr4", ids, folds, "tiny", chunk_size=64)
    state = torch.load(tmp_path / "cr4/oos_basis_tiny.pt", weights_only=True)
    assert state["question_ids"] == ids and state["folds"] == folds
    for fold in (0, 1):
        basis = state["basis"][fold]
        top8 = basis["k_pre_top8_soft"]
        assert top8.shape == (2, 2, 8, 8)
        torch.testing.assert_close(top8[..., :4], basis["k_pre_top4_soft"])

    # 词表外的普通 token 不在 special_ids 中，对齐文本只能保留基座词表内的 a。
    backend.tokenizer.add_tokens(["ψ"])
    payload["texts"][1] = "ψa"
    _, text, _, regions = prepare_prefixes(backend, history, payload, 0, True)
    start, end = regions["distractor_soft"][0]
    token = backend.tokenizer.convert_tokens_to_ids("a")
    expected = backend.decoder.get_input_embeddings().weight[token]
    torch.testing.assert_close(text[start:end], expected.expand(end - start, -1))


def test_d0_and_key_recenter_presets() -> None:
    specs = build_presets(10)
    shallow = frozenset(range(7))
    for name, mode in (("D0-Rec", "proj_top4_recenter"), ("D0-NoRec", "proj_top4")):
        assert specs[name] == ReadSpec(name, prefix_kind="d0", k_debias_layers=shallow,
                                       k_mode=mode, v_recenter_layers=shallow)
    assert specs["QK-s-top4-recenter"] == ReadSpec(
        "QK-s-top4-recenter", k_debias_layers=shallow, k_mode="proj_top4_recenter",
    )
    all_layers = frozenset(range(10))
    assert specs["QKV-all-top4-recenter"] == ReadSpec(
        "QKV-all-top4-recenter", k_debias_layers=shallow, k_mode="proj_top4_recenter",
        v_recenter_layers=all_layers,
    )
    assert specs["QKV-full-top4-recenter"] == ReadSpec(
        "QKV-full-top4-recenter", k_debias_layers=all_layers, k_mode="proj_top4_recenter",
        v_recenter_layers=all_layers,
    )


def test_lclm_sufficiency_presets_and_multimethod_cli(tmp_path):
    specs = build_presets(10)
    shallow = frozenset(range(7))
    all_layers = frozenset(range(10))
    for bias in (2, 3):
        assert specs[f"Bias+{bias}"].soft_logit_bias == float(bias)
        assert specs[f"Bias+{bias}"].soft_logit_bias_layers == shallow
        assert specs[f"Bias+{bias}"].v_recenter_layers == frozenset()
        assert specs[f"Bias+{bias}-QV"].v_recenter_layers == all_layers
        assert specs[f"Bias+{bias}-QV"].v_mode == "recenter"
        assert specs[f"Bias+{bias}-QV-rand"].v_mode == "random"
    assert specs["QV-amp2"].v_lambda == -1.0 and specs["QV-amp2"].v_recenter_layers == all_layers
    assert specs["QV-amp4"].v_lambda == -3.0 and specs["QV-amp4"].v_recenter_layers == all_layers

    base = ["--stage", "cache", "--checkpoint", str(tmp_path), "--cache-dir", str(tmp_path)]
    lclm = parse_args([*base, "--method", "lclm"])
    assert lclm.model_path == tmp_path / "decoder" and lclm.ratios is None
    icae = parse_args([*base, "--method", "icae", "--model-path", str(tmp_path)])
    assert icae.method == "icae" and icae.enc_window is None
    lp = parse_args([*base, "--method", "latentpress", "--model-path", str(tmp_path)])
    assert lp.method == "latentpress" and lp.enc_window is None
    gmsa = parse_args([
        *base, "--method", "gmsa", "--model-path", str(tmp_path),
        "--donor-basis", str(tmp_path / "donor.pt"),
    ])
    assert gmsa.method == "gmsa" and gmsa.donor_basis == tmp_path / "donor.pt"

    assert specs["QKV-s-top4-vrand"].v_mode == "random"
    assert specs["QKV-s-top4-recenter"].k_mode == "proj_top4_recenter"
    assert specs["Donor-V"].v_lambda == -1.0 and specs["Donor-V"].v_recenter_layers == all_layers
    assert specs["Donor-V-rand"].v_mode == "random" and specs["Donor-V-rand"].v_lambda == -1.0
    assert specs["Donor-Vs"].v_lambda == -1.0 and specs["Donor-Vs"].v_recenter_layers == shallow


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_proj_top4_recenter_matches_native_and_preserves_cache():
    torch.manual_seed(721)
    lm, prefix, suffix = _sample()
    cache = prefill(lm, prefix, chunk_size=3)
    original = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    rotary = prepare_rotary_prefix(lm, len(prefix), prefix.device, prefix.dtype)
    basis = {f"{space}_mean_{kind}": torch.randn(2, 2, 8) * 0.3
             for space in ("k_pre", "v") for kind in ("soft", "text")}
    basis["k_pre_top4_soft"] = torch.linalg.qr(torch.randn(2, 2, 8, 4)).Q
    spec = build_presets(2)["QKV-s-top4-recenter"]

    # 独立计算原生 RoPE 前回正 K + V 回正，核对 logits。
    out = lm.model(inputs_embeds=prefix[None], use_cache=True, output_hidden_states=True)
    pos_rot = lm.model.rotary_emb(prefix, torch.arange(len(prefix))[None])
    for i, layer in enumerate(out.past_key_values.layers):
        shift = basis["v_mean_soft"][i] - basis["v_mean_text"][i]
        layer.values[0, :, 2:] -= shift[:, None]
        k = _pre_keys(lm.model.layers[i], out.hidden_states[i])
        centered = k - basis["k_pre_mean_soft"][i, :, None]
        u = basis["k_pre_top4_soft"][i]
        residual = centered - torch.einsum("htd,hdc,hec->hte", centered, u, u)
        changed = residual + basis["k_pre_mean_text"][i, :, None]
        _, rotated = apply_rotary_pos_emb(changed[None], changed[None], *pos_rot)
        layer.keys[:, :, 2:] = rotated[:, :, 2:]
    ids = torch.tensor(GOLD)
    inputs = torch.cat((suffix, lm.get_input_embeddings()(ids[:-1])))
    expected = F.cross_entropy(_native_read(lm, out.past_key_values, inputs, len(prefix), 0)[-len(ids):], ids)
    score = score_teacher_forced(lm, cache, suffix, GOLD, [], 63, REGIONS, spec, basis, rotary, chunk_size=3)
    assert abs(score["gold_nll_mean"] - expected) < 1e-4
    for layer, (keys, values) in zip(cache.layers, original, strict=True):
        assert torch.equal(layer.keys, keys) and torch.equal(layer.values, values)


def _musique_row(hops, index):
    evidence = [char * 150 for char in "bcde"[:hops]]
    blocks = ["x" * 397, evidence[0], "y" * 80, *evidence[1:], "z" * 414]
    context = "\n\n".join(blocks) + "\n"
    return {
        "id": f"{hops}hop_{index}", "source": "musique-dev-ext", "split": "dev",
        "question": f"Which city {index}?", "answer": "NYC", "answer_aliases": ["New York"],
        "context": context,
        "supporting_spans": [[context.index(s), context.index(s) + len(s)] for s in evidence],
    }


def test_musique_ext_loader_stratification_and_official_score(tmp_path):
    rows = [_musique_row(h, i) for h in (2, 3, 4) for i in range(4)]
    path = tmp_path / "musique_dev_ext.jsonl"
    write_jsonl(path, rows)
    benchmark = get_benchmark("musique_ext")
    args = SimpleNamespace(benchmark_data=tmp_path, max_questions=None)
    items, pool = benchmark.plan_items(args, {})
    assert pool == {"pool": "musique-dev-ext", "pool_kind": "musique_ext"}
    job = {"args": vars(args), "items": items}
    load = benchmark.build_loader(job)
    for item, raw in zip(items, rows, strict=True):
        sample = load(item, "all")
        assert item.question_id == raw["id"] and item.cohort == "answerable"
        assert item.reference == raw["answer"] and item.data["references"] == ["NYC", "New York"]
        assert item.data["question_type"] == f"{item.data['hops']}hop" == raw["id"][:4]
        assert item.data["supporting_spans"] == raw["supporting_spans"]
        assert sample.question_prompt == QUESTION_FORMAT.format(question=raw["question"])
        assert "\n\n".join(sample.texts[i] for i in sample.order) == raw["context"].rstrip("\n")
        assert [sample.texts[i] for i in sorted(sample.core)] == [
            raw["context"][a:b] for a, b in raw["supporting_spans"]
        ]
    assert benchmark.extra_score(items[0], "the York!") == pytest.approx(2 / 3)
    alignment = {"questions": {item.question_id: item.data for item in items}}
    ids = select_stratified_ids(alignment, list(alignment["questions"]), 6)
    folds = assign_stratified_folds(alignment, ids)
    assert Counter((qid[:4], folds[qid]) for qid in ids) == {
        (f"{hop}hop", fold): 1 for hop in (2, 3, 4) for fold in (0, 1)
    }
    args.max_questions = 1
    assert benchmark.plan_items(args, {})[0] == items[:1]
    args.max_questions = 0
    with pytest.raises(ValueError, match="max-questions"):
        benchmark.plan_items(args, {})

    rows[0]["context"] = rows[0]["context"].replace("\n\n", "\n", 1)
    rows[0]["supporting_spans"] = [[s - 1, e - 1] for s, e in rows[0]["supporting_spans"]]
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match=items[0].question_id):
        benchmark.build_loader(job)(items[0], "all")


def _tiny_icae(tmp_path, monkeypatch, slow=False):
    tokenizer = tiny_tokenizer()
    if slow:
        # 本地 GPT-2 词表按字节切分，额外的 BOS 使首个证据恰好落在第二块开头。
        vocab = tokenizer.get_vocab()
        vocab["Ċ"], vocab["Ġ"] = vocab.pop("\n"), vocab.pop(" ")
        write_json(tmp_path / "vocab.json", vocab)
        (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        tokenizer = GPT2Tokenizer(
            str(tmp_path / "vocab.json"), str(tmp_path / "merges.txt"), add_bos_token=True,
            bos_token="<pad>", eos_token="<eos>", unk_token="<pad>",
            chat_template=tokenizer.chat_template,
        )
    lm, _, _ = _sample()
    lm.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: lm)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    return icae_model.ICAE(
        icae_model.ModelArguments(train=False),
        icae_model.TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        LoraConfig(r=2, task_type="CAUSAL_LM"), mean_resizing=False,
    ).eval()


@pytest.mark.parametrize("slow", [False, True])
@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_musique_icae_whole_document_matches_native_compression(tmp_path, monkeypatch, slow):
    torch.manual_seed(812)
    model = _tiny_icae(tmp_path, monkeypatch, slow)
    adapter = icae_model.ICAELoCoMo(model, "finetuned", SYSTEM_PROMPT)
    backend = ICAEBackend(adapter, whole_document=True)
    row = _musique_row(2, 0)
    context = row["context"].rstrip("\n")
    texts = dict(enumerate(context.split("\n\n")))
    order, core = tuple(texts), {1, 3}
    history = backend.encode(texts, order, core, {})
    plan = adapter.plan_history(context)
    ids = [token for segment in plan.segments for token in segment]
    assert len(history.slots) == plan.stats["memory_tokens"] == 3 * 128
    assert history.metadata["encoder_tokens"] == len(ids)
    assert history.metadata["mode"] == "icae_whole_doc"
    torch.testing.assert_close(history.slots, model._compress(adapter.token_tensor(ids)),
                               atol=1e-5, rtol=1e-5)
    assert history.metadata["session_token_spans"][1] == ((399, 549) if slow else (398, 548))
    assert history.evidence_spans == {1: (128 if slow else 0, 256), 3: (128, 256)}
    assert history.metadata["session_slot_spans"][4][1] == len(history.slots)
    assert history.distractor_ids == [
        token for i in order if i not in core
        for token in backend.tokenizer.encode(texts[i], add_special_tokens=False)
    ]
    payload = dict(texts=texts, order=order, core=core, question_prompt="Which city?")
    full, text, _, regions = prepare_prefixes(backend, history, payload, 2, True)
    spans = assign_disjoint_session_spans(history, order, core, regions)
    assert all(span.pos_idx is None for span in spans.values())
    assert sum(len(span.positions) for span in spans.values()) == len(history.slots)
    for start, end in regions["evidence_soft"]:
        torch.testing.assert_close(text[start:end], full[start:end])
    z = backend.tokenizer.convert_tokens_to_ids("z")
    expected = backend.decoder.get_input_embeddings().weight[z]
    torch.testing.assert_close(text[-128:], expected.expand(128, -1))


@torch.random.fork_rng(devices=[])
def test_cross_basis_checks_both_folds_and_geometry(tmp_path):
    lm, _, _ = _sample()
    basis = {f"{space}_mean_{kind}": torch.zeros(2, 2, 8)
             for space in ("k_pre", "v") for kind in ("soft", "text")}
    basis["k_pre_top4_soft"] = torch.zeros(2, 2, 8, 4)
    path = tmp_path / "external.pt"
    torch.save({"basis": {0: basis, 1: basis}}, path)
    assert set(_load_cross_basis(path, lm, "cpu")) == {0, 1}
    torch.save({"basis": {0: basis, 2: basis}}, path)
    with pytest.raises(ValueError, match="fold"):
        _load_cross_basis(path, lm, "cpu")
    for key in basis:
        invalid = {**basis, key: basis[key][..., :-1]}
        torch.save({"basis": {0: basis, 1: invalid}}, path)
        with pytest.raises(ValueError, match="shape"):
            _load_cross_basis(path, lm, "cpu")


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_musique_ext_stages_share_prefill_and_export_judge_inputs(tmp_path, monkeypatch):
    torch.manual_seed(812)
    model = _tiny_icae(tmp_path, monkeypatch)
    adapter = icae_model.ICAELoCoMo(model, "finetuned", SYSTEM_PROMPT)

    def load_adapter(path, checkpoint, stage, rate, size, system_prompt):
        assert (stage, rate, size, system_prompt) == ("finetuned", 4, 128, SYSTEM_PROMPT)
        return adapter

    monkeypatch.setattr(icae_model, "load_adapter", load_adapter)
    rows = [_musique_row(2, i) for i in (1, 0)]
    write_jsonl(tmp_path / "musique_dev_ext.jsonl", rows)
    argv = [
        "--benchmark", "musique_ext", "--benchmark-data", str(tmp_path),
        "--method", "icae", "--model-path", str(tmp_path), "--checkpoint", str(tmp_path),
        "--cache-dir", str(tmp_path / "cache"), "--output-root", str(tmp_path / "out"),
        "--max-new-tokens", "2",
    ]
    [cache] = main([*argv, "--stage", "cache"])
    [path] = main([*argv, "--stage", "basis"])
    local = torch.load(path, weights_only=True)
    qids = [row["id"] for row in rows]
    assert local["question_ids"] == qids
    history, payload = load_cached_history(cache.parent, "cr4", qids[0])
    assert history.metadata["mode"] == "icae_whole_doc"
    assert payload["question"] == rows[0]["question"] and payload["hops"] == 2
    assert payload["references"] == ["NYC", "New York"]

    original, cross = "QKV-s-top4-recenter", "QKV-s-top4-recenter-cross"
    argv.extend(["--conditions", original, cross])
    with pytest.raises(ValueError, match="--cross-basis"):
        main([*argv, "--stage", "screen"])
    external = tmp_path / "external.pt"
    bases = deepcopy(local["basis"])
    for fold, basis in bases.items():
        basis["v_mean_text"] += 1 + fold
    torch.save({"question_ids": ["other"], "folds": {"other": 0}, "basis": bases}, external)
    argv.extend(["--cross-basis", str(external)])
    calls = []
    with adapter.decoder.model.register_forward_hook(lambda *_: calls.append(1)):
        [screen] = main([*argv, "--stage", "screen"])
        [decode] = main([*argv, "--stage", "decode"])
        main([*argv, "--stage", "decode", "--resume"])
    assert len(calls) == len(rows) * 2
    plan = json.loads((decode / "plan.json").read_text())
    assert plan["source"] == "ext" and plan["cross_basis"] == str(external.resolve())
    assert "use_cross_basis" not in plan["conditions"][original]
    assert plan["conditions"][cross]["use_cross_basis"] is True

    # 分别以两套基运行同一个普通条件，对照共享预填时的快筛与解码。
    backend = ICAEBackend(adapter, whole_document=True)
    args = parse_args([*argv, "--stage", "screen"])
    items, _ = get_benchmark(args.benchmark).plan_items(args, {})
    spec = build_presets(2)[original]
    screened = [json.loads(s) for s in (screen / "screen_records.jsonl").read_text().splitlines()]
    assert screened[0]["conditions"][original]["delta_eos"] != screened[0]["conditions"][cross]["delta_eos"]
    for name, bank in ((original, local["basis"]), (cross, bases)):
        folder = decode / name
        records = [json.loads(s) for s in (folder / "records.jsonl").read_text().splitlines()]
        details = [json.loads(s) for s in (folder / "details.jsonl").read_text().splitlines()]
        assert [row["question_id"] for row in details] == qids
        for item, scores, record, detail in zip(items, screened, records, details, strict=True):
            with backend.read_mode():
                expected, _ = _read_question(args, backend, "cr4", item, {original: spec},
                                             bank[local["folds"][item.question_id]])
            expected = expected[original]
            assert scores["conditions"][name]["gold_nll_mean"] == pytest.approx(expected["gold_nll_mean"])
            assert record["delta_eos"] == pytest.approx(expected["delta_eos"], abs=1e-5)
            refs = item.data["references"]
            f1, em = score_answer(record["hypothesis"], refs)
            assert (record["musique_f1"], record["musique_em"]) == (f1, em)
            assert detail == {
                "question_id": item.question_id, "question": item.data["question"], "hops": 2,
                "references": refs, "predicted_answer": record["hypothesis"],
                "score": f1, "exact_match": em,
            }
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["benchmark"] == "musique" and summary["split"] == "dev"
        assert summary["data"]["fingerprint"] == hashlib.sha256("\n".join(qids).encode()).hexdigest()
        metrics = summary["metrics"]
        assert metrics["metric"] == "answer_f1" and metrics["coverage"] == 1
        assert [(g["hops"], g["samples"]) for g in metrics["groups"]] == [(2, 2), (3, 0), (4, 0)]
        for key in ("score", "exact_match"):
            assert metrics[key] == sum(row[key] for row in details) / len(details)
            assert metrics["groups"][0][key] == metrics[key]
            assert all(g[key] is None for g in metrics["groups"][1:])

    # 仅替代外部裁判服务，直接走 judge_score 的完整产物校验。
    reply = {"finish_reason": "stop", "message": {"content": '{"correct":false,"reason":"No."}'}}
    monkeypatch.setattr(answer_judge, "chat_completion", lambda *a, **kw: {"choices": [reply]})
    assert judge_score.score_run(decode / cross)["metrics"]["samples"] == len(rows)


def test_pisco_distractors_cache_and_decode(tmp_path, monkeypatch, pisco_checkpoint) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, checkpoint = pisco_checkpoint
    core = ("core", "2023/04/02", "detail")
    noise = [(f"other{i}", "2023/04/03", "noise") for i in range(33)]
    kind = "single-session-user"
    for source, sessions in (("oracle", [core]), ("s_cleaned", [core, *noise])):
        write_rows(tmp_path / f"longmemeval_{source}.json", [row("q", kind, sessions, ["core"])])
    entry = {"question_type": kind, "core": [0], "distractors": list(range(1, 34))}
    alignment, pools = write_question_pool(tmp_path, "tiny", ["q"], {"q": entry})
    argv = [
        "--method", "pisco", "--model-path", str(model), "--checkpoint", str(checkpoint),
        "--enc-window", "15", "--alignment", str(alignment), "--pools-dir", str(pools),
        "--pool", "tiny", "--benchmark-data", str(tmp_path), "--output-root", str(tmp_path),
        "--max-new-tokens", "2",
    ]
    parent = tmp_path / "decode/longmemeval/tiny/pisco" / checkpoint.name
    root = tmp_path / "cache"
    for options, count, label in (([], "all", "cr4_s"), (["--distractors", "32"], 32, "cr4_s_d32")):
        args = [*argv, "--cache-dir", str(root), *options]
        [cache] = main([*args, "--stage", "cache"])
        assert cache == (root if count == "all" else root / "s_d32") / "cr4"
        history, payload = load_cached_history(cache.parent, "cr4", "q")
        assert history.metadata["mode"] == "pisco"
        assert history.metadata["encoder_window_size"] == 15
        assert payload["order"] == list(range(34 if count == "all" else 33))
        [directory] = main([*args, "--stage", "decode"])
        assert directory == parent / label
        plan = json.loads((directory / "plan.json").read_text())
        assert plan["compression_factor"] == 4 and plan["enc_window"] == 15
        for settings in (plan, plan["conditions"]["B"]):
            assert settings["source"] == "s" and settings["distractors"] == count
        if count == "all":
            # 显式 all 可直接沿用默认计划，续跑会逐项校验路径和计划。
            assert main([*args, "--stage", "decode", "--distractors", "all", "--resume"]) == [directory]


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_icae_cr16_whole_document_cli(tmp_path, monkeypatch) -> None:
    model = _tiny_icae(tmp_path, monkeypatch)

    def load_adapter(path, checkpoint, stage, rate, size, system_prompt):
        assert (stage, rate, size, system_prompt) == ("finetuned", 16, 128, SYSTEM_PROMPT)
        model.mean_compression_rate = rate
        return icae_model.ICAELoCoMo(model, stage, system_prompt)

    monkeypatch.setattr(icae_model, "load_adapter", load_adapter)
    sample = _musique_row(2, 0)
    write_jsonl(tmp_path / "musique_dev_ext.jsonl", [sample])
    args = [
        "--method", "icae", "--model-path", str(tmp_path), "--checkpoint", str(tmp_path),
        "--benchmark", "musique_ext", "--benchmark-data", str(tmp_path),
        "--icae-compression-rate", "16", "--max-new-tokens", "2",
        "--cache-dir", str(tmp_path / "cache"), "--output-root", str(tmp_path),
    ]
    [cache] = main([*args, "--stage", "cache"])
    history, _ = load_cached_history(cache.parent, "cr16", sample["id"])
    assert history.metadata["mode"] == "icae_whole_doc"
    assert history.metadata["compression_ratio"] == 16 and len(history.slots) == 128
    [directory] = main([*args, "--stage", "decode"])
    assert directory.name == "cr16_ext"
    assert json.loads((directory / "plan.json").read_text())["compression_factor"] == 16


@pytest.mark.parametrize("options", [
    ["--distractors", "0"], ["--distractors", "-1"], ["--distractors", "2.5"],
    ["--distractors", "32", "--benchmark", "musique_ext"],
    ["--distractors", "32", "--benchmark", "squad_ext"],
    ["--icae-compression-rate", "16"], ["--enc-window", "0"],
])
def test_pisco_rejects_invalid_options(options, capsys) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--method", "pisco", "--model-path", "base", "--checkpoint", "tiny",
                    "--stage", "cache", "--cache-dir", "cache", *options])
    assert options[0] in capsys.readouterr().err


def test_decode_paired_statistics() -> None:
    assert summarize.mcnemar(0, 0) == summarize.mcnemar(5, 5) == 1
    assert summarize.mcnemar(1, 5) == summarize.mcnemar(5, 1) == 14 / 64
    assert summarize.holm([0.03, 0.02, 0.9, 0.01]) == pytest.approx([0.06, 0.06, 0.9, 0.04])
    assert summarize.bootstrap_ci([0.25] * 3) == [0.25, 0.25]
    assert summarize.bootstrap_ci([-0.5, 0.25]) == [-0.5, 0.25]


def _record(qid, text="Paris", ids=(1, 2), reason="eos") -> dict:
    return {
        "question_id": qid, "hypothesis": text, "token_ids": list(ids),
        **generation_metrics(ids, reason, text, "Paris"),
    }


def test_decode_summary_longmemeval_judgments_and_holm(tmp_path, capsys) -> None:
    root, output = tmp_path / "decode", tmp_path / "report"
    records = [
        _record("a", "", [2]), _record("b", "loop", [3] * 10, "max_new_tokens"),
        _record("c", "No information available."), _record("d", "I don't know."),
        _record("e", ids=range(10)), _record("f"), _record("f_abs_1"),
    ]
    for model, count in (("m1", 6), ("m2", 4)):
        directory = root / "longmemeval" / model / "cr4_s"
        directory.mkdir(parents=True)
        write_json(directory / "plan.json", {"benchmark": "longmemeval", "max_new_tokens": 10})
        for name in ("B", "QKV-s-top4-recenter", "D0-Rec"):
            path = directory / name
            path.mkdir()
            write_jsonl(path / "records.jsonl", records if name == "B" else reversed(records))
            if name == "D0-Rec":
                continue
            write_jsonl(path / "details.jsonl", [
                {"question_id": r["question_id"], "hypothesis": r["hypothesis"],
                 "autoeval_label": {"label": name != "B" or "_abs" in r["question_id"]},
                 "refusal_label": {"label": r["question_id"] in ("c", "f_abs_1")}}
                for r in (records if name == "B" else records[:count])
            ])
    summarize.main(["--decode-root", str(root), "--output-dir", str(output)])
    first, second = json.loads((output / "summary.json").read_text())["runs"]
    assert "judge_acc" in capsys.readouterr().out
    report = (output / "report.md").read_text()
    assert "p_holm" in report and "QKV-s-top4-recenter" in report
    conditions = first["conditions"]
    assert conditions["B"]["answerable"] == {
        "n": 6, "judge_n": 6, "judge_acc": 0, "semantic_refusal": 1 / 6,
        "template_refusal": 1 / 6, "lexRef": 2 / 6, "abn": 2 / 6, "first_eos": 1 / 6,
        "rep": 1 / 6, "trunc": 2 / 6,
    }
    assert conditions["B"]["guard"]["judge_acc"] == 1
    missing = conditions["D0-Rec"]["answerable"]
    assert missing["judge_n"] == 0 and missing["judge_acc"] is missing["semantic_refusal"] is None
    assert missing["abn"] == 2 / 6
    assert first["paired"]["answerable"]["judge_acc"] == {
        "n": 6, "delta": 1, "n01": 6, "n10": 0, "p": 1 / 32, "p_holm": 1 / 16,
    }
    assert first["paired"]["answerable"]["abn"]["n01"] == 0
    assert second["paired"]["answerable"]["judge_acc"]["n"] == 4
    assert second["paired"]["answerable"]["judge_acc"]["p_holm"] == 1 / 8
    stale = root / "longmemeval/m1/cr4_s/B"
    write_jsonl(stale / "records.jsonl", [_record("a", "changed"), *records[1:]])
    with pytest.raises(ValueError, match="mismatched hypothesis"):
        summarize.main(["--run-dir", str(stale.parent), "--output-dir", str(output)])


def test_decode_summary_musique_and_squad(tmp_path) -> None:
    musique, squad, output = tmp_path / "music", tmp_path / "squad", tmp_path / "out"
    for name, gain in (("base", 0), ("edit", 0.25)):
        for directory in (musique, squad):
            (directory / name).mkdir(parents=True)
        hops = (2, 3, 4) if name == "base" else (4, 3, 2)
        write_jsonl(musique / name / "records.jsonl", [
            {"question_id": str(h), "hops": h, "musique_f1": (h - 1) / 4 + gain,
             "musique_em": int(h == 4 and name == "edit")} for h in hops
        ])
        write_jsonl(musique / name / "judge_details.jsonl", [
            {"question_id": str(h), "correct": h == 4 or name == "edit"} for h in hops
        ])
        write_jsonl(squad / name / "records.jsonl", [
            {**_record("q"), "cohort": "answerable", "squad_f1": 0.5 + gain,
             "squad_em": 0, "contains_answer": name == "edit"},
            {**_record("g", "No information available."), "cohort": "guard",
             "squad_f1": 1, "squad_em": 1, "contains_answer": None},
        ])
    meta = {"target_tokens": 3000, "position": "back", "source": "t3k"}
    write_json(squad / "plan.json", {"benchmark": "squad_ext", **meta})
    args = ["--run-dir", str(musique), str(squad), "--baseline", "base",
            "--compare", "edit", "--output-dir", str(output)]
    music, reading = summarize.main(args)["runs"]
    assert music["benchmark"] == "musique_ext"
    scores = music["conditions"]["edit"]
    assert scores["all"] == {"n": 3, "musique_f1": 0.75, "musique_em": 1 / 3,
                             "judge_n": 3, "judge_acc": 1}
    assert [scores[f"{h}hop"]["musique_f1"] for h in (2, 3, 4)] == [0.5, 0.75, 1]
    assert music["paired"]["all"]["musique_f1"]["ci95"] == [0.25, 0.25]
    assert music["paired"]["all"]["judge_acc"]["p"] == 0.5
    assert reading["plan"] == meta
    groups = reading["conditions"]["base"]
    assert groups["guard"]["lexRef"] == groups["guard"]["squad_em"] == 1
    assert groups["guard"]["contains_answer"] is None
    assert groups["answerable"]["squad_f1"] == 0.5 and groups["answerable"]["squad_em"] == 0
    assert reading["paired"]["answerable"]["contains_answer"]["n01"] == 1
    assert reading["paired"]["answerable"]["squad_f1"]["ci95"] == [0.25, 0.25]
    assert "contains_answer" not in reading["paired"]["guard"]
    assert summarize.main([*args, "--benchmark", "squad_ext"])["runs"] == [reading]
