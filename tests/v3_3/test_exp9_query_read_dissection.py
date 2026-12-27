"""用原生 Qwen3 的前向与逐层 KV 对照检验只读干预。"""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models
from transformers import (
    DynamicCache, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3Model,
)
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from latent_working_memory.v3_3.exploration.backends import SDCCBackend
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.benchmarks import BehaviorItem
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.decode import greedy_decode
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection.cache import (
    assign_stratified_folds, cache_sdcc_histories, fit_oos_basis, load_cached_history,
    select_stratified_ids,
)
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection.read_engine import (
    ReadSpec, _Reader, build_presets, greedy_decode_with_spec, prepare_rotary_prefix,
    score_teacher_forced,
)
from latent_working_memory.v3_3.exploration.probe import eos_margin, prefill
from reproductions.sdcc.evaluation.locomo_adapter import SDCCLoCoMo, sdcc_input_format
from reproductions.sdcc.evaluation.model import SDCCForEvaluation
from test_subset import row, write_rows


REGIONS = {
    "sink_or_system": [(0, 2)],
    "evidence_soft": [(2, 3), (7, 10)],
    "distractor_soft": [(3, 7), (10, 13)],
    "question_suffix": [(13, 17)],
}
GOLD, REFUSAL = [5, 12, 1, 63], [41, 15, 8]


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
