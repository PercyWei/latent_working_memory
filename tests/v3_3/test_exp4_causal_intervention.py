from contextlib import nullcontext
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from benchmarks.longmemeval.data import format_history, format_question, load_longmemeval
from latent_working_memory.v3_3.exploration import REGIONS, load_question_pool, score_subset
from latent_working_memory.v3_3.exploration.build_subset import assemble_sessions
from latent_working_memory.v3_3.exploration.exp4_causal_intervention import basis, run, summarize
from latent_working_memory.v3_3.exploration.exp4_causal_intervention.interventions import (
    PRESETS,
    OnlineKVIntervention,
    apply_l0_intervention,
    default_groups,
    scope_layers,
)
from latent_working_memory.v3_3.exploration.exp4_causal_intervention.probe import (
    decode_with_diagnostics,
    prefill_with_intervention,
)
from latent_working_memory.v3_3.exploration.probe import decode, prefill
from test_exp3_soft_token_geometry import TinyGeometryBackend, strict_json
from test_probe import REGION_SPANS, tiny_model
from test_subset import write_question_pool


SOFT = torch.arange(2, 9)
EVIDENCE = torch.tensor([2, 3, 6])
DISTRACTORS = torch.tensor([4, 5, 7, 8])


def make_basis(lm):
    n_layers = len(lm.model.layers)
    h_kv, d = lm.config.num_key_value_heads, lm.model.layers[0].self_attn.head_dim
    generator = torch.Generator().manual_seed(734)
    k_mean = torch.randn(n_layers, h_kv, d, generator=generator, dtype=torch.float64) * 0.08
    v_mean = torch.randn(n_layers, h_kv, d, generator=generator, dtype=torch.float64)
    v_mean[:, 0] = 0
    u = torch.linalg.qr(torch.randn(n_layers, h_kv, d, d, generator=generator)).Q[..., :4]
    return {
        "h0_mean": torch.zeros(lm.config.hidden_size, dtype=torch.float64),
        "h0_mean_norm": 2.0,
        "h0_slot_template": None,
        "k_mean": k_mean,
        "k_top4": u.double(),
        "v_mean": v_mean,
    }


def manual_forward(lm, inputs, soft, spec, fold):
    """Independent full causal pass with no cache, forward hooks or diagnostic helpers."""
    hidden = inputs
    positions = torch.arange(len(inputs))
    rotary = lm.model.rotary_emb(inputs[None], positions[None])
    distance = positions[:, None] - positions
    states = []
    for index, layer in enumerate(lm.model.layers):
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (len(x), -1, attn.head_dim)
        q, k, v = [projection(x).view(shape) for projection in (attn.q_proj, attn.k_proj, attn.v_proj)]
        if lm.config.model_type == "qwen3":
            q, k = attn.q_norm(q), attn.k_norm(k)
        k, v = k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous()

        if spec.k_mode != "none":
            center = fold["k_mean"][index].float()[:, None]
            shift = center
            if spec.k_mode == "top4":
                axes = fold["k_top4"][index].float()
                shift = shift + ((k[:, soft] - center) @ axes) @ axes.mT
            k[:, soft] = k[:, soft] - spec.lambda_k * shift

        if spec.v_mode != "none":
            axis = F.normalize(fold["v_mean"][index].float(), dim=-1)[..., None]
            vectors = v[:, soft]
            v[:, soft] = vectors - spec.lambda_v * (vectors @ axis) @ axis.mT

        query, keys = apply_rotary_pos_emb(q.transpose(0, 1)[None], k[None], *rotary)
        groups = attn.num_key_value_groups
        scores = query[0] @ keys[0].repeat_interleave(groups, 0).mT * attn.scaling
        masked = distance < 0
        window = getattr(attn, "sliding_window", lm.config.sliding_window)
        if window is not None:
            masked = masked | (distance >= window)
        scores = scores.masked_fill(masked, -torch.inf)
        weights = scores.softmax(-1)
        attended = weights @ v.repeat_interleave(groups, 0)
        projected = attn.o_proj(attended.transpose(0, 1).flatten(1))
        residual = hidden + projected
        output = residual + layer.mlp(layer.post_attention_layernorm(residual))
        states.append({
            "input": hidden, "output": output, "k_pre": k, "k": keys[0], "v": v,
            "weights": weights, "scores": scores, "attended": attended, "projected": projected,
        })
        hidden = output
    return states, lm.get_output_embeddings()(lm.model.norm(hidden[-1]))


def assert_layer_diagnostics(actual, telemetry, reference, prefix):
    weights = reference["weights"][:, -1].mean(0)
    for name, spans in REGION_SPANS.items():
        mass = sum(weights[start:end].sum().item() for start, end in spans)
        assert actual[name] == pytest.approx(mass, abs=1e-6)

    pre = reference["attended"][:, -1].norm(dim=-1).mean()
    post = reference["projected"][-1].norm()
    assert actual["pre_o_norm"] == pytest.approx(pre.item(), abs=1e-6)
    assert actual["post_o_norm"] == pytest.approx(post.item(), abs=1e-6)
    query_states = reference["input"][len(prefix):]
    units = F.normalize(query_states, dim=-1)
    intra = (units @ units.mT)[~torch.eye(len(units), dtype=torch.bool)].mean()
    assert actual["q_norm"] == pytest.approx(query_states.norm(dim=-1).mean().item())
    assert actual["q_intra_cosine"] == pytest.approx(intra.item(), abs=1e-6)

    hidden = reference["input"][SOFT].double()
    cosine = F.cosine_similarity(hidden, prefix[SOFT].double(), dim=-1)
    delta = (reference["output"][SOFT].double() - hidden).norm(dim=-1) / hidden.norm(dim=-1)
    assert telemetry["soft_cos_to_l0"] == pytest.approx(cosine.mean().item(), abs=1e-6)
    assert telemetry["soft_rel_layer_delta"] == pytest.approx(delta.mean().item(), abs=1e-6)
    assert telemetry["soft_residual_norm"] == pytest.approx(hidden.norm(dim=-1).mean().item())
    for name, positions in (("soft", SOFT), ("evidence", EVIDENCE), ("distractor", DISTRACTORS)):
        value = reference["v"][:, positions].double()
        ratio = value.mean(1).norm(dim=-1) / value.norm(dim=-1).mean(1)
        assert actual[f"r_bias_{name}"] == pytest.approx(ratio.mean().item())
        if name == "soft":
            continue
        short = name[:2]
        assert telemetry[f"{short}_cos_to_l0"] == pytest.approx(cosine[positions - 2].mean().item())
        lse = reference["scores"][:, -1, positions].logsumexp(-1).mean().item()
        observed = actual[f"{short}_eff_per_token_logit"]
        if math.isfinite(lse):
            assert observed == pytest.approx(lse - math.log(len(positions)), abs=1e-6)
        else:
            assert observed is None


@pytest.mark.parametrize("kind", ["mistral", "qwen3"])
@torch.inference_mode()
def test_rms_pre_norm_preserves_l0_kv_while_scale_changes_deeper_residual(kind):
    lm = tiny_model(kind)
    prefix = torch.randn(9, lm.config.hidden_size) * 4
    fold = make_basis(lm)
    fold["h0_mean_norm"] = prefix[SOFT].norm(dim=-1).mean().item()
    target = fold["h0_mean_norm"] / 8
    spec = replace(PRESETS["norm_scale"], norm_target=target)
    adjusted, metadata = apply_l0_intervention(prefix, SOFT, spec, fold, 1.0)
    assert metadata == pytest.approx({
        "l0_norm_scale": 0.125, "l0_target_norm": target,
        "l0_soft_norm_before": fold["h0_mean_norm"], "l0_soft_norm_after": target,
    })
    assert torch.equal(adjusted[:2], prefix[:2])
    assert torch.equal(adjusted[SOFT], prefix[SOFT] / 8)
    raw_cache, raw = prefill_with_intervention(
        lm, prefix, REGION_SPANS, PRESETS["baseline"], fold, chunk_size=3,
    )
    cache, telemetry = prefill_with_intervention(
        lm, adjusted, REGION_SPANS, spec, fold, chunk_size=3,
    )
    for actual, expected in zip(cache[0], raw_cache[0], strict=True):
        torch.testing.assert_close(actual, expected, atol=4e-6, rtol=2e-5)
    assert telemetry[1]["soft_cos_to_l0"] < raw[1]["soft_cos_to_l0"] - 2e-5


@pytest.mark.parametrize("period", [None, 3], ids=["sdcc", "icae"])
def test_residual_plus_static_exactly_reconstructs_original_soft_inputs(period):
    prefix = torch.arange(36, dtype=torch.float32).view(9, 4)
    original = prefix.clone()
    mean = torch.tensor([0.0, 1.0, -2.0, 3.0], dtype=torch.float64)
    template = None if period is None else torch.stack([mean + i for i in range(period)])
    fold = {"h0_mean": mean, "h0_slot_template": template}
    residual, static = [
        apply_l0_intervention(prefix, SOFT, PRESETS[name], fold, 1.0, period)[0]
        for name in ("residual", "static")
    ]
    expected = mean.expand(7, -1) if period is None else template[torch.arange(7) % period]
    assert torch.equal(static[SOFT], expected)
    assert torch.equal(residual[SOFT] + static[SOFT], prefix[SOFT])
    assert torch.equal(residual[:2], prefix[:2])
    assert torch.equal(static[:2], prefix[:2])
    assert torch.equal(prefix, original)


@pytest.mark.parametrize("kind", ["mistral", "qwen3"])
@pytest.mark.parametrize("disabled", [False, True], ids=["active", "disabled"])
@pytest.mark.parametrize("mode,strength", [("v", 1.0), ("v", 0.5), ("mean", 1.0), ("top4", 0.5)])
@torch.inference_mode()
def test_chunked_online_debias_matches_independent_forward(kind, disabled, mode, strength):
    lm = tiny_model(kind, window=5 if kind == "mistral" else None)
    decoder = get_peft_model(lm, LoraConfig(
        r=3, lora_alpha=7, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
        task_type="CAUSAL_LM", init_lora_weights=False,
    )).eval()
    inputs = torch.randn(12, lm.config.hidden_size)
    prefix, suffix = inputs[:9], inputs[9:]
    fold = make_basis(lm)
    baseline = PRESETS["baseline"]
    spec = (replace(PRESETS["v_all"], lambda_v=strength) if mode == "v"
            else replace(PRESETS["k_l0_6"], k_mode=mode, lambda_k=strength))
    with decoder.disable_adapter() if disabled else nullcontext():
        raw, _ = manual_forward(lm, inputs, SOFT, baseline, fold)
        expected, logits = manual_forward(lm, inputs, SOFT, spec, fold)

        attention_chunks = []
        layer_inputs = []

        def capture_attention(_, args, output):
            weights = output[1][0]
            attention_chunks.append(F.pad(weights, (0, len(prefix) - weights.shape[-1])))

        def capture_hidden(_, args, kwargs):
            layer_inputs.append((args[0] if args else kwargs["hidden_states"])[0])

        attention = lm.model.layers[0].self_attn
        handle = attention.register_forward_hook(capture_attention)
        hidden_handle = lm.model.layers[1].register_forward_pre_hook(capture_hidden, with_kwargs=True)
        try:
            cache, telemetry = prefill_with_intervention(
                decoder, prefix, REGION_SPANS, spec, fold, chunk_size=3,
            )
        finally:
            handle.remove()
            hidden_handle.remove()
        observed_hidden = torch.cat(layer_inputs)
        observed_weights = torch.cat(attention_chunks, dim=-2)
        if mode == "v":
            torch.testing.assert_close(observed_weights, raw[0]["weights"][:, :9, :9])
            torch.testing.assert_close(cache[0][0][0], raw[0]["k"][:, :9])
            assert not torch.allclose(cache[0][1][0], raw[0]["v"][:, :9])
        else:
            torch.testing.assert_close(cache[0][1][0], raw[0]["v"][:, :9])
            assert not torch.allclose(cache[0][0][0], raw[0]["k"][:, :9])
        torch.testing.assert_close(observed_weights, expected[0]["weights"][:, :9, :9])
        torch.testing.assert_close(observed_hidden, expected[1]["input"][:9])
        assert not torch.allclose(observed_hidden, raw[1]["input"][:9])

        result = decode_with_diagnostics(
            decoder, prefix, suffix, REGION_SPANS, 0, 1, spec=spec, fold_basis=fold,
            vocab_mean_norm=1.0, capture_q_hidden=True, chunk_size=3,
        )

    torch.testing.assert_close(result.first_logits, logits)
    for index, row in enumerate(expected):
        keys, values = cache[index]
        torch.testing.assert_close(keys[0], row["k"][:, :9])
        torch.testing.assert_close(values[0], row["v"][:, :9])
        torch.testing.assert_close(result.q_hidden_states[index], row["input"][9:])
        assert_layer_diagnostics(result.layers[index], telemetry[index], row, prefix)


def test_hook_context_removes_handles_after_exception():
    lm = tiny_model("qwen3")
    spec = PRESETS["kv_all"].resolve_for_method("sdcc")
    attn = lm.model.layers[0].self_attn
    with pytest.raises(RuntimeError, match="stop prefill"):
        with OnlineKVIntervention(lm, SOFT, spec, make_basis(lm)) as online:
            online.set_chunk(2, 4)
            assert attn.k_norm._forward_hooks and attn.v_proj._forward_hooks
            assert not attn.k_proj._forward_hooks
            raise RuntimeError("stop prefill")
    for layer in lm.model.layers:
        assert not layer.self_attn.k_norm._forward_hooks
        assert not layer.self_attn.v_proj._forward_hooks


@pytest.mark.parametrize("kind,window", [("mistral", None), ("mistral", 5), ("qwen3", None)])
def test_baseline_matches_shared_decode_bit_for_bit(kind, window):
    lm = tiny_model(kind, window=window)
    inputs = torch.randn(12, lm.config.hidden_size)
    prefix, suffix = inputs[:9], inputs[9:]
    cache = prefill(lm, prefix, chunk_size=3)
    raw = decode(lm, prefix, suffix, REGION_SPANS, 7, 4, vocab_size=31, gamma=0.0, prefix_cache=cache)
    actual = decode_with_diagnostics(
        lm, prefix, suffix, REGION_SPANS, 7, 4, spec=PRESETS["baseline"],
        fold_basis=make_basis(lm), vocab_mean_norm=1.0, vocab_size=31, chunk_size=3,
    )
    assert actual.token_ids == raw.token_ids
    assert actual.delta_eos == raw.delta_eos
    assert actual.stop_reason == raw.stop_reason
    assert torch.equal(actual.first_logits, raw.first_logits)
    for left, right in zip(actual.layers, raw.layers, strict=True):
        assert [left[name] for name in REGIONS] == [right[name] for name in REGIONS]


def test_regions_cannot_affect_the_joint_intervention():
    lm = tiny_model("qwen3")
    inputs = torch.randn(12, lm.config.hidden_size)
    fold = make_basis(lm)
    fold["h0_slot_template"] = inputs[:3].double()
    spec = replace(PRESETS["kv_all"].resolve_for_method("icae"), l0_mode="l0_residual")
    repartitioned = {**REGION_SPANS, "evidence_soft": [(2, 9)], "distractor_soft": []}
    results = [
        decode_with_diagnostics(
            lm, inputs[:9], inputs[9:], regions, 7, 3, spec=spec, fold_basis=fold,
            vocab_mean_norm=1.0, slot_period=3, capture_q_hidden=True, chunk_size=3,
        )
        for regions in (REGION_SPANS, repartitioned)
    ]
    a, b = results
    assert a.token_ids == b.token_ids
    assert a.delta_eos == b.delta_eos
    assert torch.equal(a.first_logits, b.first_logits)
    for i, (left, right) in enumerate(zip(a.layers, b.layers, strict=True)):
        assert torch.equal(a.q_hidden_states[i], b.q_hidden_states[i])
        for field in ("soft_cos_to_l0", "soft_residual_norm", "soft_rel_layer_delta", "r_bias_soft"):
            assert left[field] == right[field]
        assert left["distractor_soft"] > 0 and right["distractor_soft"] == 0


class TinyInterventionBackend(TinyGeometryBackend):
    def __init__(self, method):
        super().__init__(method)
        self.eos_id = 3
        self.model = SimpleNamespace(mem_size=4)
        self.tokenizer = self.Tokenizer()

    class Tokenizer:
        def decode(self, token_ids, skip_special_tokens):
            assert token_ids and skip_special_tokens
            return "April"


@pytest.fixture
def intervention_data(tmp_path):
    answerable, guards = ["q0", "q1", "q2", "q3"], ["g0_abs", "g1_abs"]
    sessions = {
        "q0": ["core 0", "shared answers", "with guard 1", "kept distractor", "with later answer"],
        "q1": ["with guard 0", "shared answers", "kept distractor"],
        "q2": ["core 2", "distractor 2"],
        "q3": ["with later answer", "distractor 3"],
        "q4": ["unselected", "core 0"],
        "g0_abs": ["guard core", "with guard 0"],
        "g1_abs": ["with guard 1", "guard distractor"],
    }
    questions = {}
    oracle, full = [], []
    for index, (qid, contents) in enumerate(sessions.items()):
        turns = [[{"role": "assistant" if (qid, j) == ("q1", 2) else "user", "content": text}]
                 for j, text in enumerate(contents)]
        dates = [f"2026/04/{index + j + 1:02d}" for j in range(len(turns))]
        category = "single-session-user"
        row = {
            "question_id": qid, "question": f"When did {qid} happen?", "question_type": category,
            "answer": "April", "question_date": "2026/05/20",
        }
        questions[qid] = {
            "core": [0], "distractors": list(range(1, len(turns))), "question_type": category,
        }
        oracle.append(dict(row, haystack_sessions=turns[:1], haystack_dates=["2026/04/01"]))
        full.append(dict(row, haystack_sessions=turns, haystack_dates=dates))
    for name, records in (("oracle", oracle), ("s_cleaned", full)):
        (tmp_path / f"longmemeval_{name}.json").write_text(json.dumps(records), encoding="utf-8")
    write_question_pool(tmp_path, "tiny-icae", answerable, questions, guards)
    return write_question_pool(tmp_path, "tiny-sdcc", answerable, questions, guards)


def fixture_assembler(directory, alignment):
    oracle, full = [
        {sample.id: sample for sample in load_longmemeval(split, directory)}
        for split in ("longmemeval_oracle", "longmemeval_s_cleaned")
    ]

    def assemble(qid, distractors):
        return assemble_sessions(oracle[qid], full[qid], alignment["questions"][qid], distractors, source="s")

    return assemble


def assert_covariance_basis(fold, name, index, expected):
    mean = fold[f"{name}_mean"][index]
    u = fold[f"{name}_top4"][index]
    torch.testing.assert_close(mean, expected.mean(dim=1), atol=5e-7, rtol=0)
    assert mean.dtype == u.dtype == torch.float64
    torch.testing.assert_close(u.mT @ u, torch.eye(4, dtype=u.dtype).expand_as(u.mT @ u))
    centered = expected - expected.mean(dim=1, keepdim=True)
    covariance = centered.mT @ centered / centered.shape[1]
    actual = (u.mT @ covariance @ u).diagonal(dim1=-2, dim2=-1)
    values = torch.linalg.eigvalsh(covariance)[:, -4:].flip(-1)
    torch.testing.assert_close(actual, values, atol=5e-7, rtol=0)


@pytest.mark.parametrize("method", ["icae", "sdcc"])
@torch.inference_mode()
def test_oos_basis_fits_only_disjoint_positions_and_roundtrips(method, tmp_path, intervention_data):
    backend = TinyInterventionBackend(method)
    checkpoint = f"tiny-{method}"
    alignment, answerable_ids, guard_ids, _ = load_question_pool(
        *intervention_data, {"checkpoint": checkpoint},
    )
    assemble = fixture_assembler(tmp_path, alignment)
    compression = "cr4" if method == "icae" else "dynamic"
    bundle = basis.fit_basis(
        backend, alignment, answerable_ids, guard_ids, assemble, method, "tiny", checkpoint, compression, "s",
        basis_max_questions=1, chunk_size=4,
    )
    assert bundle["format_version"] == 1
    assert bundle["summary"]["answerable_folds"] == [["q0", "q2"], ["q1", "q3"]]
    assert bundle["summary"]["guard_folds"] == [["g0_abs"], ["g1_abs"]]
    assert bundle["summary"]["fit_ids"] == [["q0"], ["q1"]]
    assert bundle["summary"]["fold_soft_token_counts"] == [6, 3]
    assert len(bundle["summary"]["overlap_hashes"]) == 4
    assert len(backend.encoded) == 2
    assert bundle["question_to_fold"] == {
        "q0": 0, "q2": 0, "g0_abs": 0, "q1": 1, "q3": 1, "g1_abs": 1,
    }
    complete, fold_map, _ = basis.basis_split(alignment, answerable_ids, guard_ids, assemble)
    assert complete["fit_ids"] == [["q0", "q2"], ["q1", "q3"]]
    assert complete["overlap_hashes"] == bundle["summary"]["overlap_hashes"]
    assert fold_map == bundle["question_to_fold"]
    for qid, eval_fold in fold_map.items():
        assert basis.basis_for_question(bundle, qid) is bundle["folds"][1 - eval_fold]

    folds = bundle["folds"]
    for qid, fold, allowed_positions in (
        ("q0", folds[0], [2, 3, 4, 11, 12, 13]),
        ("q1", folds[1], [8, 9, 10]),
    ):
        item, order = assemble(qid, "all")
        texts = {i: format_history(replace(item, sessions=(s,)))
                 for i, s in zip(order, item.sessions, strict=True)}
        history = backend.encode(texts, order, {0}, {}, None)
        prefix, _, _ = backend.prepare(history, format_question(item), 0)
        selected = prefix[allowed_positions].double()
        assert fold["h0_mean"].dtype == torch.float64
        torch.testing.assert_close(fold["h0_mean"], selected.mean(0))
        assert fold["h0_mean_norm"] == pytest.approx(selected.norm(dim=-1).mean().item())
        if method == "icae":
            assert bundle["slot_period"] == 4
            expected = torch.cat((selected.view(-1, 3, selected.shape[-1]).mean(0),
                                  selected.mean(0, keepdim=True)))
            torch.testing.assert_close(fold["h0_slot_template"], expected)
        else:
            assert bundle["slot_period"] is None and fold["h0_slot_template"] is None

        reference, _ = manual_forward(backend.decoder, prefix, (), PRESETS["baseline"], {})
        for layer, row in enumerate(reference):
            assert_covariance_basis(fold, "k", layer, row["k_pre"][:, allowed_positions].double())
            assert_covariance_basis(fold, "v", layer, row["v"][:, allowed_positions].double())

    embed = backend.decoder.get_input_embeddings().weight[:backend.vocab_size]
    assert bundle["vocab_mean_norm"] == pytest.approx(embed.float().norm(dim=-1).mean().item())
    stability = bundle["summary"]["stability"]
    assert stability["h0_mean"] == pytest.approx(
        F.cosine_similarity(folds[0]["h0_mean"], folds[1]["h0_mean"], dim=0).item(),
    )
    for key in ("k_mean", "v_mean"):
        layer_scores = F.cosine_similarity(folds[0][key], folds[1][key], dim=-1).mean(-1)
        assert stability[key]["per_layer"] == pytest.approx(layer_scores.tolist())
        assert stability[key]["mean"] == pytest.approx(layer_scores.mean().item())

    path = tmp_path / "basis" / "basis.pt"
    basis.save_basis(path, bundle)
    weights_only = torch.load(path, map_location="cpu", weights_only=True)
    loaded = basis.load_basis(path)
    assert loaded["question_to_fold"] == weights_only["question_to_fold"] == fold_map
    for left, right in zip(loaded["folds"], folds, strict=True):
        for key, value in left.items():
            if isinstance(value, torch.Tensor):
                assert value.device.type == "cpu" and torch.equal(value, right[key])
            else:
                assert value == right[key]
    summary_json = strict_json(path.with_name("basis_summary.json").read_text(encoding="utf-8"))
    assert summary_json["fold_soft_token_counts"] == [6, 3]
    metadata = basis.basis_metadata(backend, method, "tiny", checkpoint, compression, "s")
    assert metadata["source"] == summary_json["source"] == "s"
    assert all("clock" not in row for row in (loaded, metadata, summary_json))
    basis.validate_basis_bundle(loaded, **metadata)
    for field, value in {"format_version": 1, **metadata}.items():
        other = value + 1 if isinstance(value, int) else f"{value}-different"
        with pytest.raises(ValueError, match=field):
            basis.validate_basis_bundle({**loaded, field: other}, **metadata)


def test_empty_fit_and_single_answerable_fold_are_rejected(tmp_path, intervention_data):
    backend = TinyInterventionBackend("sdcc")
    alignment, answerable_ids, guard_ids, _ = load_question_pool(
        *intervention_data, {"checkpoint": "tiny-sdcc"},
    )
    all_questions = fixture_assembler(tmp_path, alignment)
    with pytest.raises(ValueError, match="at least two"):
        basis.split_two_folds(["q0"], [], {"q0": []})
    with pytest.raises(ValueError, match="fold 0.*non-overlap"):
        basis.fit_basis(
            backend, alignment, answerable_ids, guard_ids,
            lambda qid, distractors: all_questions("q0", distractors),
            "sdcc", "tiny", "tiny-sdcc", "dynamic", "s", basis_max_questions=1,
        )


def test_preset_registry_and_layer_scopes():
    expected = {
        "baseline": ("none", "none", "none", "none"),
        "norm_scale": ("norm_scale", "none", "none", "none"),
        "residual": ("l0_residual", "none", "none", "none"),
        "static": ("l0_static", "none", "none", "none"),
        "v_l0_6": ("none", "l0_6", "none", "none"),
        "v_all": ("none", "all", "none", "none"),
        "k_l0": ("none", "none", "l0", "auto"),
        "k_l0_6": ("none", "none", "l0_6", "auto"),
        "k_l0_mean_only": ("none", "none", "l0", "mean"),
        "k_l0_6_mean_only": ("none", "none", "l0_6", "mean"),
        "kv_l0_6": ("none", "l0_6", "l0_6", "auto"),
        "kv_all": ("none", "all", "all", "auto"),
    }
    assert list(PRESETS) == list(expected)
    for name, spec in PRESETS.items():
        assert spec.condition_name() == name
        assert spec.distractors == 0
        assert (spec.l0_mode, spec.v_scope, spec.k_scope, spec.k_mode) == expected[name]
        assert spec.v_mode == ("none" if spec.v_scope == "none" else "mean")

    d0 = [
        "baseline", "norm_scale", "residual", "static", "v_l0_6", "v_all",
        "k_l0", "k_l0_6", "kv_l0_6", "kv_all",
    ]
    assert default_groups(0, "icae") == default_groups(0, "sdcc") == d0
    assert default_groups("all", "icae") == [
        "baseline", "v_l0_6", "v_all", "k_l0", "k_l0_6",
        "k_l0_mean_only", "kv_l0_6", "kv_all", "norm_scale",
    ]
    assert default_groups("all", "sdcc") == [
        "baseline", "v_l0_6", "v_all", "k_l0", "k_l0_6", "kv_l0_6", "kv_all",
    ]
    assert PRESETS["k_l0"].resolve_for_method("icae").k_mode == "top4"
    assert PRESETS["k_l0"].resolve_for_method("sdcc").k_mode == "mean"
    assert PRESETS["k_l0_mean_only"].resolve_for_method("icae").k_mode == "mean"
    assert scope_layers("none", 9) == frozenset()
    assert scope_layers("l0", 9) == frozenset({0})
    assert scope_layers("l0_6", 9) == frozenset(range(7))
    assert scope_layers("l0_6", 2) == frozenset(range(2))
    assert scope_layers("all", 9) == frozenset(range(9))
    assert replace(PRESETS["kv_all"], lambda_v=0.5, lambda_k=0.3).condition_name() == (
        "kv_all_lv0.5_lk0.3"
    )
    assert replace(PRESETS["norm_scale"], norm_target=2.0).condition_name() == "norm_scale_nt2"


def read_json(path):
    return strict_json(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [strict_json(row) for row in path.read_text(encoding="utf-8").splitlines()]


def test_common_pool_controls_basis_and_evaluation_guards(tmp_path, intervention_data, monkeypatch):
    alignment, pools_dir = intervention_data
    write_question_pool(tmp_path, "common-a2-g1", ["q0", "q1"], read_json(alignment)["questions"],
                        ["g1_abs"], pool_kind="common")
    backend = TinyInterventionBackend("sdcc")
    monkeypatch.setattr(run, "load_backend", lambda *_: backend)
    args = [
        "--method", "sdcc", "--model-path", "models/tiny", "--checkpoint", "checkpoints/tiny-sdcc",
        "--output-root", str(tmp_path), "--alignment", str(alignment), "--pools-dir", str(pools_dir),
        "--benchmark-data", str(tmp_path), "--pool", "common-a2-g1", "--max-new-tokens", "2",
    ]
    root = tmp_path / "longmemeval/common-a2-g1/sdcc/tiny-sdcc/dynamic_s"
    assert run.main([*args, "--phase", "basis"]) == root / "basis/basis.pt"
    assert read_json(root / "basis/basis_summary.json")["guard_folds"] == [["g1_abs"], []]
    directory = run.main([*args, "--phase", "d0", "--groups", "baseline", "--include-guard"])
    assert directory == root / "d0"
    assert read_json(directory / "plan.json")["question_ids"] == ["q0", "q1", "g1_abs"]
    condition = read_json(directory / "baseline/condition.json")
    assert (condition["pool"], condition["pool_kind"]) == ("common-a2-g1", "common")


def test_cli_basis_d0_dall_resume_scoring_and_summary(tmp_path, intervention_data, monkeypatch):
    backend = TinyInterventionBackend("sdcc")
    monkeypatch.setattr(run, "load_backend", lambda *_: backend)
    output = tmp_path / "output"
    alignment_path, pools_dir = intervention_data
    common = [
        "--method", "sdcc", "--model-path", "models/tiny", "--checkpoint", "checkpoints/tiny-sdcc",
        "--output-root", str(output), "--alignment", str(alignment_path), "--pools-dir", str(pools_dir),
        "--benchmark-data", str(tmp_path), "--chunk-size", "4", "--max-new-tokens", "2",
    ]
    root = output / "longmemeval/independent/sdcc/tiny-sdcc/dynamic_s"
    run.main([*common, "--phase", "basis", "--max-questions", "1", "--basis-max-questions", "1"])
    basis_path = root / "basis" / "basis.pt"
    bundle = basis.load_basis(basis_path)
    assert set(bundle["question_to_fold"]) == {"q0", "q1", "q2", "q3", "g0_abs", "g1_abs"}
    assert read_json(basis_path.with_name("basis_summary.json"))["fit_ids"] == [["q0"], ["q1"]]

    groups_d0 = ["baseline", "norm_scale", "residual", "static"]
    run_d0 = run.main([
        *common, "--phase", "d0", "--run-tag", "d0-80-20", "--max-questions", "1",
        "--groups", *groups_d0,
    ])
    assert run_d0 == root / "d0-80-20"
    plan_d0 = read_json(run_d0 / "plan.json")
    assert plan_d0["alignment"] == str(alignment_path.resolve())
    assert plan_d0["pool_path"] == str((pools_dir / "tiny-sdcc.json").resolve())
    assert (plan_d0["pool"], plan_d0["pool_kind"]) == ("tiny-sdcc", "independent")
    assert (plan_d0["phase"], plan_d0["source"]) == ("d0", "s")
    assert set(plan_d0["conditions"]) == set(groups_d0)
    assert plan_d0["question_ids"] == ["q0"]
    for group in groups_d0:
        path = run_d0 / group
        info = read_json(path / "condition.json")
        assert (info["pool"], info["pool_kind"]) == (plan_d0["pool"], plan_d0["pool_kind"])
        assert info["distractors"] == 0
        assert not {"clock", "k", "module"} & info.keys()
        record, = read_jsonl(path / "records.jsonl")
        assert record["regions"]["distractor_soft"] == []

    calls = []
    actual_probe = run.decode_with_diagnostics

    def capture_probe(decoder, prefix, suffix, regions, eos_id, budget, **kwargs):
        result = actual_probe(decoder, prefix, suffix, regions, eos_id, budget, **kwargs)
        calls.append((regions, budget, kwargs, result))
        return result

    monkeypatch.setattr(run, "decode_with_diagnostics", capture_probe)
    args_dall = [
        *common, "--phase", "dall", "--run-tag", "dall-80-20", "--max-questions", "1", "--include-guard",
        "--groups", "baseline", "v_l0_6", "--lambda-v", "0.5", "1.0",
    ]
    run_dall = run.main(args_dall)
    assert run_dall == root / "dall-80-20"
    plan_dall = read_json(run_dall / "plan.json")
    assert (plan_dall["phase"], plan_dall["source"]) == ("dall", "s")
    groups_dall = {"baseline", "v_l0_6_lv0.5", "v_l0_6"}
    ids = ["q0", "g0_abs", "g1_abs"]
    assert plan_dall["question_ids"] == ids
    assert set(plan_dall["conditions"]) == groups_dall
    assert len(calls) == len(ids) * (1 + len(groups_dall))
    for reference, first, second, third in zip(
        calls[::4], calls[1::4], calls[2::4], calls[3::4], strict=True,
    ):
        regions, budget, options, result = reference
        assert regions["distractor_soft"] == [] and budget == 0 and options["capture_q_hidden"]
        assert options["spec"] == PRESETS["baseline"]
        assert result.token_ids == [] and result.q_hidden_states.dtype == torch.float32
        assert result.first_logits is None and result.delta_eos is None
        assert result.q_hidden_states.device.type == "cpu"
        for regions, budget, options, result_dall in (first, second, third):
            assert regions["distractor_soft"] and budget == 2
            assert options["spec"].distractors == "all"
            assert options["baseline_q_hidden"] is result.q_hidden_states
            for layer in result_dall.layers:
                for field in ("q_drift_cosine_mean", "q_drift_cosine_last", "q_norm_ratio_vs_d0"):
                    assert layer[field] is not None
            assert result_dall.layers[0]["q_norm_ratio_vs_d0"] == 1.0

    records_dall = {}
    for group in groups_dall:
        path = run_dall / group
        info = read_json(path / "condition.json")
        assert (info["benchmark"], info["source"], info["distractors"]) == ("longmemeval", "s", "all")
        assert not {"clock", "k", "module"} & info.keys()
        records = read_jsonl(path / "records.jsonl")
        records_dall[group] = records
        assert [row["question_id"] for row in records] == ids
        assert len(records[0]["layers"]) == 9
        assert read_jsonl(path / "predictions.jsonl") == [
            {"question_id": row["question_id"], "hypothesis": row["hypothesis"]} for row in records
        ]

    resumed = run_dall / "v_l0_6_lv0.5"
    records_path = resumed / "records.jsonl"
    complete = records_path.read_bytes()
    records_path.write_bytes(b"\n".join(complete.splitlines()[:-1]) + b'\n{"question_id":')
    (resumed / "predictions.jsonl").unlink()
    (run_dall / "done.json").unlink()
    calls.clear()
    run.main([*args_dall, "--resume"])
    assert len(calls) == 2 and calls[0][1] == 0 and calls[1][2]["spec"].lambda_v == 0.5
    assert records_path.read_bytes() == complete
    assert read_json(run_dall / "done.json")["records"] == 9
    for group, expected in records_dall.items():
        assert read_jsonl(run_dall / group / "records.jsonl") == expected
    assert [row["question_id"] for row in read_jsonl(resumed / "predictions.jsonl")] == ids

    with pytest.raises(ValueError, match="settings differ"):
        run.main([*args_dall, "--max-questions", "2", "--resume"])

    def semantic_refusal(sample, hypothesis):
        assert (sample.id, hypothesis) == ("q0", "April")
        return {"model": score_subset.JUDGE_MODEL, "label": True}

    monkeypatch.setattr(score_subset, "judge_refusal", semantic_refusal)
    for group, correct_abstention in (("baseline", True), ("v_l0_6_lv0.5", False)):
        def judge(sample, hypothesis, expected_abstention=correct_abstention):
            assert hypothesis == "April"
            return {
                "model": score_subset.JUDGE_MODEL,
                "label": ("_abs" in sample.id) == expected_abstention,
            }

        monkeypatch.setattr(score_subset, "judge_answer", judge)
        score_subset.score_subset(run_dall / group / "predictions.jsonl", tmp_path, concurrency=1)

    result_path = resumed / "judge_summary.json"
    saved = read_json(result_path)
    saved["refusal"]["overall"]["rate"] = 1.0
    result_path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="summary differs from details.jsonl"):
        summarize._judgments(resumed, set(ids))
    result_path.unlink()
    unfinished = root / "unfinished-\u69fd-\u8bcd\u5143"
    unfinished.mkdir()
    (unfinished / "plan.json").write_text("{}", encoding="utf-8")
    summarize.main(["--root", str(output)])
    summary = read_json(output / "report" / "summary.json")
    assert len(summary["conditions"]) == 7
    assert len(summary["runs"]) == 2 and len(summary["bases"]) == 1
    relative = run_dall.relative_to(output)
    base = summary["conditions"][str(relative / "baseline")]
    assert base["judge_samples"] == base["refusal_samples"] == 3
    assert base["judge_overall_acc"] == pytest.approx(2 / 3)
    assert base["judge_answerable_acc"] == 0.0 and base["judge_abstention_acc"] == 1.0
    assert all(base[field] == 1.0 for field in summarize.REFUSAL_FIELDS)
    candidate = summary["conditions"][str(relative / "v_l0_6_lv0.5")]
    assert candidate["judge_samples"] == candidate["refusal_samples"] == 3
    assert candidate["judge_overall_acc"] == pytest.approx(1 / 3)
    assert candidate["judge_answerable_acc"] == 1.0 and candidate["judge_abstention_acc"] == 0.0
    assert all(candidate[field] == 0.0 for field in summarize.REFUSAL_FIELDS)
    assert set(candidate["generation"]) == {"generated_tokens", "first_eos", "budget_repetition", "delta_eos"}
    assert set(candidate["layer_slices"]) == {"L0", "L1", "L2", "L4–L6", "L6", "L7", "L8+"}
    evaluated = [row["layers"] for row in records_dall["v_l0_6_lv0.5"]]
    assert candidate["layer_slices"]["L4–L6"]["q_norm"] == pytest.approx(
        sum(row[i]["q_norm"] for row in evaluated for i in (4, 5, 6)) / 9,
    )
    assert candidate["l7_over_l6_q_norm"] == pytest.approx(
        sum(row[7]["q_norm"] / row[6]["q_norm"] for row in evaluated) / 3,
    )
    assert candidate["layer_slices"]["L0"]["q_norm_ratio_vs_d0"] == 1.0
    d0_pair = next(row for row in summary["paired"] if Path(row["condition"]).parent.name == run_d0.name)
    assert d0_pair["baseline"] == str(run_d0.relative_to(output) / "baseline")
    assert d0_pair["judge_pairs"] == d0_pair["refusal_pairs"] == 0
    paired = next(row for row in summary["paired"] if row["condition"] == str(relative / resumed.name))
    assert paired["baseline"] == str(relative / "baseline")
    assert paired["pairs"] == paired["judge_pairs"] == paired["refusal_pairs"] == 3
    assert paired["judge_overall_acc"] == pytest.approx(-1 / 3)
    assert paired["judge_answerable_acc"] == 1.0 and paired["judge_abstention_acc"] == -1.0
    assert all(paired[field] == -1.0 for field in summarize.REFUSAL_FIELDS)
    report = (output / "report" / "report.md").read_text(encoding="utf-8")
    assert "v_l0_6_lv0.5" in report and "baseline" in report
    assert "unfinished-slot-token" in report
    assert all(term in report for term in ("应拒答题准确率", "可答题拒答率", "应拒答题拒答率"))
    assert all(term not in report for term in ("Token F1", "\u62a4\u680f", "\u69fd", "\u8bcd\u5143"))

    oracle_root = root.with_name("dynamic_oracle")
    oracle_args = [*common, "--source", "oracle", "--max-questions", "1"]
    with pytest.raises(FileNotFoundError, match="run --phase basis first"):
        run.main([*oracle_args, "--phase", "d0", "--groups", "baseline"])
    run.main([*oracle_args, "--phase", "basis", "--basis-max-questions", "1"])
    assert basis.load_basis(oracle_root / "basis" / "basis.pt")["source"] == "oracle"
    for phase, distractors in (("d0", 0), ("dall", "all")):
        run_tag = f"{phase}-80-20"
        directory = run.main([*oracle_args, "--phase", phase, "--run-tag", run_tag, "--groups", "baseline"])
        assert directory == oracle_root / run_tag
        done = read_json(directory / "done.json")
        assert (done["records"], done["conditions"], done["questions"]) == (1, 1, 1)
        assert read_json(directory / "baseline" / "condition.json")["distractors"] == distractors


@pytest.mark.parametrize("field, kind", [("autoeval_label", "judge"), ("refusal_label", "refusal")])
def test_summary_rejects_non_boolean_labels(tmp_path, field, kind):
    row = {"question_id": "q0", "autoeval_label": {"label": True}, "refusal_label": {"label": False}}
    row[field]["label"] = 1
    (tmp_path / "details.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"boolean {kind} labels"):
        summarize._judgments(tmp_path, {"q0"})


@pytest.mark.parametrize("phase, extra, message", [
    ("d0", ["--ratio", "0"], "--ratio requires SDCC"),
    ("d0", ["--lambda-v", "1.1"], "--lambda-v must contain distinct values"),
    ("d0", ["--lambda-k", "nan"], "--lambda-k must contain distinct values"),
    ("d0", ["--norm-target", "inf"], "--norm-target must be finite and positive"),
    ("d0", ["--groups", "unknown"], "--groups requires d0 or dall and valid intervention names"),
    ("d0", ["--groups", "baseline", "baseline"], "--groups must be distinct"),
    ("basis", ["--groups", "baseline"], "--groups requires d0 or dall and valid intervention names"),
    ("d0", ["--overwrite-basis"], "--overwrite-basis requires basis"),
    ("basis", ["--overwrite-basis", "--resume"], "cannot be combined with --resume"),
    ("all", [], "invalid choice: 'all'"),
])
def test_cli_rejects_invalid_options(phase, extra, message, capsys):
    with pytest.raises(SystemExit) as error:
        run.main([
            "--phase", phase, "--method", "sdcc", "--model-path", "tiny", "--checkpoint", "tiny",
            *extra,
        ])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_experiment_sources_avoid_forbidden_terms():
    source = Path(basis.__file__).parent
    for path in [Path(__file__), *source.rglob("*.py"), *source.rglob("*.md")]:
        contents = path.read_text(encoding="utf-8")
        for term in ("\u69fd", "\u8bcd\u5143"):
            assert term not in contents, path
