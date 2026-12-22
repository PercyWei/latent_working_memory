from argparse import Namespace
from contextlib import nullcontext
from importlib import resources
import json
from pathlib import Path

import jsonschema
import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from pyarrow.ipc import open_stream
from streamlit.testing.v1 import AppTest
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import DynamicCache
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry import (
    dashboard,
    probe,
    run,
    summarize,
)
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.probe import (
    SpaceAccumulator,
    analyze_single_step,
    assign_disjoint_session_spans,
    inverse_prefix_rope,
    prepare_session_aligned_text_control,
    rope_score_components,
)
from latent_working_memory.v3_3.exploration.soft_inputs import SoftHistory, assemble_input
from test_exp2_shallow_norm_decomp import make_decoder
from test_subset import write_question_pool


TOL = 1e-5
FP64_TOL = 1e-6
SOFT_REGIONS = ("evidence_soft", "distractor_soft")


def assert_close(actual, expected, atol=TOL):
    torch.testing.assert_close(
        torch.as_tensor(actual, dtype=torch.float64), torch.as_tensor(expected, dtype=torch.float64),
        atol=atol, rtol=0,
    )


class TinyTokenizer:
    def __init__(self, sessions):
        self.sessions = sessions

    def encode(self, text, add_special_tokens=False, truncation=False):
        assert not (add_special_tokens or truncation)
        return self.sessions[text]


class FixtureTokenizer:
    def encode(self, text, add_special_tokens=False, truncation=False):
        assert not (add_special_tokens or truncation)
        return [0, *(4 + ord(char) % 28 for char in text), 1]


@torch.inference_mode()
def test_disjoint_sessions_and_session_aligned_text_control():
    order = (10, 11, 12, 13, 14)
    core = {12}
    source_spans = {10: (0, 4), 11: (3, 7), 12: (6, 8), 13: (7, 11), 14: (10, 13)}
    history = SoftHistory(
        torch.arange(52, dtype=torch.bfloat16).reshape(13, 4), {12: source_spans[12]}, [],
        {"session_slot_spans": source_spans},
    )
    sink = torch.full((2, 4), -1, dtype=torch.bfloat16)
    suffix = torch.full((3, 4), -2, dtype=torch.bfloat16)
    embed = torch.nn.Embedding(20, 4, dtype=torch.float64)
    embed.weight.copy_(torch.arange(80).reshape(20, 4) + 100)
    full, _, regions = assemble_input(history, sink, suffix, embed)
    spans = assign_disjoint_session_spans(history, order, core, regions)
    expected = {10: [2, 3, 4, 5], 11: [6, 7], 12: [8, 9], 13: [10, 11, 12], 14: [13, 14]}
    for idx in order:
        span = spans[idx]
        assert span.positions.tolist() == expected[idx]
        assert span.region == ("evidence_soft" if idx in core else "distractor_soft")
    for region in SOFT_REGIONS:
        assert sum(len(span.positions) for span in spans.values() if span.region == region) == sum(
            end - start for start, end in regions[region]
        )

    texts = {idx: str(idx) for idx in order}
    tokenizer = TinyTokenizer({
        "10": [3, 5, 6, 7, 8, 9], "11": [3, 10, 4], "13": [12, 13], "14": [3, 4],
    })
    text_prefix, text_suffix, text_regions = prepare_session_aligned_text_control(
        history, texts, order, core, tokenizer, {3, 4}, embed, sink, suffix, spans,
    )
    assert text_regions == regions
    assert text_prefix.dtype == full.dtype and text_prefix.device == full.device
    assert torch.equal(text_suffix, suffix)
    for region in ("sink_or_system", "evidence_soft"):
        for start, end in regions[region]:
            assert torch.equal(text_prefix[start:end], full[start:end])
    for idx, expected_ids in {10: [5, 6, 7, 8], 11: [10, 10], 13: [12, 13, 12], 14: [3, 4]}.items():
        assert torch.equal(
            text_prefix[spans[idx].positions], embed(torch.tensor(expected_ids)).to(full.dtype),
        )


def test_icae_position_indices_reset_at_segment_and_session_boundaries():
    source_spans = {3: (0, 130), 4: (130, 134)}
    history = SoftHistory(torch.zeros(134, 4), {4: source_spans[4]}, [], {
        "session_slot_spans": source_spans, "session_encoder_tokens": {3: 420, 4: 8},
    })
    _, _, regions = assemble_input(history, torch.zeros(2, 4), torch.zeros(1, 4), None)
    spans = assign_disjoint_session_spans(history, (3, 4), {4}, regions)
    assert spans[3].pos_idx.tolist() == [*range(128), 0, 1]
    assert spans[4].pos_idx.tolist() == [0, 1, 2, 3]


def direct_spectrum(x, top):
    singular = torch.linalg.svdvals(x)
    fraction = singular.square() / singular.square().sum(dim=-1, keepdim=True)
    entropy = -torch.special.xlogy(fraction, fraction).sum(dim=-1)
    return entropy.exp(), [fraction[..., :k].sum(dim=-1) for k in top]


@pytest.mark.parametrize("shape,top", [((9,), (1, 4, 16)), ((2, 9), (1, 4, 8))])
def test_streaming_fp64_moments_spectra_and_orthogonal_energies(shape, top):
    generator = torch.Generator().manual_seed(730)
    sizes = [19, 13, 23]
    group = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    positions = [torch.arange(size) % 5 for size in sizes]
    position = torch.cat(positions)
    def rand(n):
        return torch.randn(n, *shape, generator=generator, dtype=torch.float64)

    x = 1.3 + rand(len(group)) + rand(len(sizes))[group] + rand(5)[position]
    acc, other = [SpaceAccumulator(2, shape, positions=True) for _ in range(2)]
    for k, (part, pos) in enumerate(zip(x.split(sizes), positions, strict=True)):
        target = other if k == 1 else acc
        target.update(1, part[:7])
        target.update(1, part[7:])
        target.update_session(1, part[:7], pos[:7], finish=False)
        target.update_session(1, part[7:], pos[7:])
    acc.merge_(other.to_cpu())

    centered = x - x.mean(dim=0)
    assert acc.gram.dtype == torch.float64
    assert_close(acc.gram[1], x.movedim(0, -2).mT @ x.movedim(0, -2), FP64_TOL)
    assert_close(acc.sum[1], x.sum(dim=0), FP64_TOL)
    assert_close(acc.sum_sq[1], x.square().sum(dim=(0, -1)), FP64_TOL)
    reference_cov = centered.movedim(0, -2).mT @ centered.movedim(0, -2) / len(x)
    assert_close(acc.covariance(1), reference_cov, FP64_TOL)

    summary = acc.summary(1, top)
    for name, values in (("raw", x), ("centered", centered)):
        rank, leading = direct_spectrum(values.movedim(0, -2), top)
        assert_close(summary[f"effective_rank_{name}"], rank.mean(), FP64_TOL)
        for k, fraction in zip(top, leading, strict=True):
            assert_close(summary[f"top{k}_var_{name}"], fraction.mean(), FP64_TOL)

    session_means = torch.stack([part.mean(0) for part in x.split(sizes)])
    within = x - session_means[group]
    dummies = F.one_hot(position, num_classes=5).double()
    session_centered_dummies = dummies - torch.cat([
        part.mean(dim=0).expand_as(part) for part in dummies.split(sizes)
    ])
    left, singular, _ = torch.linalg.svd(session_centered_dummies, full_matrices=False)
    basis = left[:, singular > 1e-8]
    position_effect = (basis @ (basis.T @ within.flatten(1))).reshape_as(x)
    residual = within - position_effect
    components = {
        "p_global": x.mean(dim=0).expand_as(x), "p_between": session_means[group] - x.mean(dim=0),
        "p_within": within, "p_pos": position_effect, "p_residual": residual,
    }
    energy = x.square().sum()
    for name, values in components.items():
        assert_close(summary[name], values.square().sum() / energy, FP64_TOL)
    first_two = summary["p_global"] + summary["p_between"]
    assert first_two + summary["p_within"] == pytest.approx(1, abs=FP64_TOL)
    assert first_two + summary["p_pos"] + summary["p_residual"] == pytest.approx(1, abs=FP64_TOL)

    mean_directions = F.normalize(session_means, dim=-1).movedim(0, -2)
    off_diagonal = ~torch.eye(len(sizes), dtype=torch.bool)
    assert_close(summary["cross_session_mean_cosine"],
                 (mean_directions @ mean_directions.mT)[..., off_diagonal].mean(), FP64_TOL)
    units = F.normalize(x, dim=-1).split(sizes)
    pairwise = []
    for part in units:
        row = part.movedim(0, -2)
        mask = ~torch.eye(len(part), dtype=torch.bool)
        pairwise.append((row @ row.mT)[..., mask].flatten())
    assert_close(summary["within_session_pairwise_cosine"], torch.cat(pairwise).mean(), FP64_TOL)
    for lag in (1, 4, 16):
        direct = torch.cat([(part[lag:] * part[:-lag]).sum(dim=-1).flatten() for part in units])
        assert_close(summary[f"adj_cosine_lag{lag}"], direct.mean(), FP64_TOL)


@pytest.mark.parametrize("shape", [(9,), (2, 9)], ids=["hidden", "kv"])
def test_cross_device_transfers_preserve_fp64_moments_and_pending_sessions(shape):
    reference = SpaceAccumulator(1, shape, positions=True)
    # 带编号的 CPU 设备触发跨设备逻辑，实际计算保持可在 CPU 上运行。
    destination = torch.device("cpu:1")
    streamed = SpaceAccumulator(1, shape, device=destination, positions=True)
    x = torch.randn(23, *shape, generator=torch.Generator().manual_seed(732))
    pos_idx = torch.arange(len(x)) % 11
    assert x.device != streamed.device
    reference.update(0, x)
    reference.update_session(0, x, pos_idx)

    class Transfers(TorchDispatchMode):
        def __init__(self):
            self.shapes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func == torch.ops.aten._to_copy.default and kwargs.get("device") == destination:
                self.shapes.append(tuple(args[0].shape))
            return func(*args, **kwargs)

    blocks = x.split((8, 10, 5))
    gram_shape = (*shape, shape[-1])
    for block in blocks:
        with Transfers() as copies:
            streamed.update(0, block)
        reduction_shapes = [shape, shape[:-1], shape[:-1]]
        gram_input_shape = gram_shape if len(block) > shape[-1] else tuple(block.shape)
        assert sorted(copies.shapes) == sorted([*reduction_shapes, gram_input_shape])

    for i, (block, pos) in enumerate(zip(blocks, pos_idx.split((8, 10, 5)), strict=True)):
        finish = i == len(blocks) - 1
        with Transfers() as copies:
            streamed.update_session(0, block, pos, finish=finish)
        if finish:
            assert copies.shapes and tuple(block.shape) not in copies.shapes
        else:
            assert not copies.shapes
            assert streamed.session_count == [0]
            assert streamed._sessions[0]["tail"].device == x.device

    assert not streamed._sessions
    assert streamed.count == reference.count == [len(x)]
    assert streamed.session_count == reference.session_count == [1]
    for name, value in vars(reference).items():
        if isinstance(value, torch.Tensor):
            assert_close(getattr(streamed, name), value, FP64_TOL)


@pytest.mark.parametrize("d", [8, 10])
def test_rope_bands_and_score_identities_use_rotate_half_pairs(d):
    generator = torch.Generator().manual_seed(731)

    def random(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    head_count, kv_count, length, scale = 4, 2, 7, d ** -0.5
    half = d // 2
    angles = random(1, length, half).repeat(1, 1, 2)
    cos, sin = angles.cos(), angles.sin()
    k_pre = random(kv_count, length, d)
    rotated, _ = apply_rotary_pos_emb(k_pre[None], k_pre[None], cos, sin)
    q_last = random(head_count, d)
    mu = random(kv_count, d)
    basis = torch.linalg.qr(random(kv_count, d, d)).Q[..., :8]
    scores = rope_score_components(q_last, rotated[0], k_pre, cos, sin, scale, mu, basis)

    def direct_score(k):
        k, _ = apply_rotary_pos_emb(k[None], k[None], cos, sin)
        return torch.einsum("hd,htd->ht", q_last, k[0].repeat_interleave(2, dim=0)) * scale

    delta = k_pre - mu[:, None]
    top4 = basis[..., :4]
    mean_keys = mu[:, None].expand_as(k_pre)
    expected_bias = direct_score(mean_keys)
    assert_close(scores["raw"], direct_score(k_pre), 1e-12)
    assert_close(scores["bias_only"], expected_bias, 1e-12)
    assert_close(scores["debias_mean"], direct_score(delta), 1e-12)
    assert_close(scores["debias_top4"], direct_score(delta - (delta @ top4) @ top4.mT), 1e-12)
    assert_close(scores["raw"], scores["bias_only"] + scores["debias_mean"], 1e-12)
    assert_close(scores["bias_only"], scores["bias_high_freq"] + scores["bias_low_freq"], 1e-12)

    paired = mu[..., :half].square() + mu[..., half:].square()
    bands = torch.tensor_split(torch.arange(half), 4)
    expected_energy = [paired[:, band].sum() / paired.sum() for band in bands]
    assert_close(scores["mu_k_rope_band_energy"], expected_energy, 1e-12)
    assert sum(scores["mu_k_rope_band_energy"]) == pytest.approx(1, abs=1e-12)
    high_pairs = torch.cat(bands[:2])
    high_only = torch.zeros_like(mean_keys)
    high = torch.cat((high_pairs, high_pairs + half))
    high_only[..., high] = mean_keys[..., high]
    assert_close(scores["bias_high_freq"], direct_score(high_only), 1e-12)


@pytest.mark.parametrize("kind,adapter,window", [
    ("mistral", "plain", 6), ("qwen3", "active", None), ("qwen3", "disabled", None),
])
@torch.inference_mode()
def test_chunked_inverse_rope_and_attention_masses_match_native(kind, adapter, window, monkeypatch):
    lm = make_decoder(kind, window=window)
    decoder = lm if adapter == "plain" else get_peft_model(lm, LoraConfig(
        r=3, lora_alpha=7, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
        task_type="CAUSAL_LM", init_lora_weights=False,
    )).eval()
    embeds = torch.randn(12, lm.config.hidden_size)
    source_spans = {0: (0, 2), 1: (2, 4), 2: (4, 5), 3: (5, 7)}
    history = SoftHistory(embeds[2:9], {k: source_spans[k] for k in (0, 2)}, [], {
        "session_slot_spans": source_spans,
    })
    prefix, suffix, regions = assemble_input(history, embeds[:2], embeds[9:], None)
    spans = assign_disjoint_session_spans(history, tuple(source_spans), {0, 2}, regions)
    positions = {
        region: torch.tensor([j for start, end in regions[region] for j in range(start, end)])
        for region in REGIONS
    }
    native_pre, recovered = [], []

    def capture_key(_module, _args, output):
        native_pre.append(output.view(1, len(embeds), 2, 8).transpose(1, 2))

    def capture_inverse(keys, rotary):
        result = inverse_prefix_rope(keys, rotary)
        recovered.append(result)
        return result

    monkeypatch.setattr(probe, "inverse_prefix_rope", capture_inverse)
    with decoder.disable_adapter() if adapter == "disabled" else nullcontext():
        handles = [
            (layer.self_attn.k_norm if kind == "qwen3" else layer.self_attn.k_proj)
            .register_forward_hook(capture_key)
            for layer in lm.model.layers
        ]
        try:
            native = lm(
                inputs_embeds=embeds[None], past_key_values=DynamicCache(), use_cache=True,
                output_attentions=True, output_hidden_states=True,
            )
        finally:
            for handle in handles:
                handle.remove()
        bases = {
            region: {space: [
                (torch.randn(2, 8), torch.linalg.qr(torch.randn(2, 8, 8)).Q)
                for _ in lm.model.layers
            ] for space in ("k_pre_rope", "v")}
            for region in SOFT_REGIONS
        }
        results = analyze_single_step(
            decoder, prefix, suffix, regions, spans, oos_basis=bases, chunk_size=3,
        )
        assert len(recovered) == len(native_pre) == len(results)
        for index, (layer, actual, expected, row) in enumerate(zip(
            lm.model.layers, recovered, native_pre, results, strict=True,
        )):
            assert not layer._forward_hooks and not layer.input_layernorm._forward_hooks
            assert_close(actual, expected[:, :, :len(prefix)])
            native_mass = native.attentions[index][0, :, -1].mean(dim=0)
            for region, pos in positions.items():
                assert_close(row["regions"][region]["mass_raw"], native_mass[pos].sum())
            if window is not None:
                assert row["regions"]["sink_or_system"]["lse_raw"] is None

            attn = layer.self_attn
            cos, sin = lm.model.rotary_emb(embeds[None], torch.arange(len(embeds))[None])
            q = attn.q_proj(layer.input_layernorm(native.hidden_states[index])).view(1, -1, 4, 8)
            if kind == "qwen3":
                q = attn.q_norm(q)
            q = apply_rotary_pos_emb(q.transpose(1, 2), q.transpose(1, 2), cos, sin)[0][0, :, -1]
            k_post, v = native.past_key_values[index]

            def exact_logits(keys):
                values = keys[0].repeat_interleave(2, dim=0)
                logits = torch.einsum("hd,htd->ht", q, values) * attn.scaling
                if window is not None:
                    logits[:, :-window] = -torch.inf
                return logits

            for variant in ("debias_mean", "debias_top4"):
                offline = k_post.clone()
                for region in SOFT_REGIONS:
                    pos = positions[region]
                    mu, basis = bases[region]["k_pre_rope"][index]
                    delta = expected[:, :, pos] - mu[:, None]
                    if variant == "debias_top4":
                        top4 = basis[..., :4]
                        delta = delta - (delta @ top4) @ top4.mT
                    offline[:, :, pos] = apply_rotary_pos_emb(delta, delta, cos[:, pos], sin[:, pos])[0]
                direct = exact_logits(offline).softmax(dim=-1).mean(dim=0)
                for region, pos in positions.items():
                    assert_close(row["regions"][region][f"mass_{variant}"], direct[pos].sum())

            for region in SOFT_REGIONS:
                pos = positions[region]
                soft = v[0, :, pos].float()
                stats = row["regions"][region]
                assert stats["identity_max_abs_error"] < TOL
                raw_norm = soft.norm(dim=-1).mean(dim=-1)
                assert_close(stats["kv_head_v_norm_raw"], raw_norm)
                assert_close(stats["kv_head_v_r_bias_raw"], soft.mean(dim=1).norm(dim=-1) / raw_norm)
                mu, basis = bases[region]["v"][index]
                axis = F.normalize(mu, dim=-1).unsqueeze(-1)
                span4 = torch.linalg.qr(torch.cat((axis, basis[..., :4]), dim=-1)).Q
                for label, axes in (("debias_mean", axis), ("debias_top4", span4)):
                    residual = soft - (soft @ axes) @ axes.mT
                    assert_close(stats[f"kv_head_v_norm_{label}"], residual.norm(dim=-1).mean(dim=-1))
                    assert_close(stats[f"kv_head_v_r_bias_{label}"], residual.mean(dim=1).norm(dim=-1) / raw_norm)
                variants = ("raw", "debias_mean", "debias_top4", "debias_top8")
                bias = [stats[f"v_r_bias_{label}"] for label in variants]
                assert all(before + TOL >= after for before, after in zip(bias, bias[1:]))


class TinyGeometryBackend:
    def __init__(self, method):
        self.method = method
        self.decoder = make_decoder("mistral" if method == "icae" else "qwen3", layers=9)
        self.tokenizer = FixtureTokenizer()
        self.special_ids = {0, 1}
        self.vocab_size = 29 if method == "icae" else None
        self.encoded = []
        self.unique_memories = {}

    def encode(self, texts, order, core, cache, ratio):
        self.encoded.append(tuple(texts.values()))
        ranges = {idx: (3 * i, 3 * (i + 1)) for i, idx in enumerate(order)}
        ids = torch.tensor([
            4 + (sum(map(ord, texts[idx])) + j * j) % 24 for idx in order for j in range(3)
        ])
        memories = self.decoder.get_input_embeddings()(ids).bfloat16()
        if 2 in ranges:
            start, end = ranges[2]
            self.unique_memories[texts[2].splitlines()[-1]] = memories[start:end].double()
        metadata = {"session_slot_spans": ranges, "memory_tokens": len(memories)}
        if self.method == "icae":
            metadata["session_encoder_tokens"] = {idx: len(texts[idx]) for idx in order}
        return SoftHistory(memories, {idx: ranges[idx] for idx in core}, [], metadata)

    def prepare(self, history, question, budget, control=False):
        assert not control
        embed = self.decoder.get_input_embeddings()
        return assemble_input(history, embed(torch.tensor([0, 1])), embed(torch.tensor([2, 3])), embed)

    def read_mode(self):
        return nullcontext()


def write_longmemeval_fixture(path):
    questions = [f"q{i}" for i in range(4)]
    kind = "single-session-user"
    checkpoint_by_method = {"icae": "tiny-icae", "sdcc": "tiny-sdcc"}
    entries = {
        qid: {"core": [0], "distractors": [1, 2], "question_type": kind} for qid in questions
    }
    evidence = [{"role": "user", "content": "In April."}]
    shared = [{"role": "assistant", "content": "Shared detail."}]
    outcomes = [
        {
            "question_id": qid, "question": f"When did {qid} happen?", "answer": "April",
            "question_date": "2026/05/20", "question_type": kind,
        }
        for qid in questions
    ]
    oracle_rows = [dict(row, haystack_sessions=[evidence], haystack_dates=["2026/04/01"]) for row in outcomes]
    full_rows = [dict(
        row, haystack_dates=["2026/04/01", f"2026/05/0{i + 1}", "2026/05/15"],
        haystack_sessions=[evidence, shared, [{"role": "user", "content": f"Unique detail {i}."}]],
    ) for i, row in enumerate(outcomes)]
    for name, rows in (("oracle", oracle_rows), ("s_cleaned", full_rows)):
        (path / f"longmemeval_{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    for checkpoint in checkpoint_by_method.values():
        write_question_pool(path, checkpoint, questions, entries)
    return questions, checkpoint_by_method


def strict_json(data):
    return json.loads(data, parse_constant=lambda number: pytest.fail(f"non-finite JSON value: {number}"))


@pytest.fixture(scope="module")
def exp3_artifacts(tmp_path_factory):
    base = tmp_path_factory.mktemp("exp3")
    questions, checkpoints = write_longmemeval_fixture(base)
    root = base / "artifacts"
    for method, checkpoint in checkpoints.items():
        backend = TinyGeometryBackend(method)
        fitted_distractor_means = []

        def capture_basis(moments):
            basis = probe.extract_oos_basis(moments)
            fitted_distractor_means.append(basis["distractor_soft"]["hidden"][0][0])
            return basis

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(run, "load_backend", lambda *_: backend)
            patch.setattr(run, "extract_oos_basis", capture_basis)
            directory = run.run(Namespace(
                method=method, model_path=Path(f"models/{method}-model"), checkpoint=Path(checkpoint),
                ratio=None, alignment=base / "longmemeval_alignment.json", pools_dir=base / "pools",
                benchmark_data=base, output_root=root,
                levels=["0", "all"], source="s", chunk_size=4, gram_device="cpu", max_questions=None,
            ))
        assert len(backend.encoded) == len(questions) * 2
        folds = strict_json((directory / "plan.json").read_text(encoding="utf-8"))["folds"]
        for fold, actual in zip(folds, fitted_distractor_means, strict=True):
            expected = torch.cat([backend.unique_memories[f"user: Unique detail {qid[1:]}."] for qid in fold])
            assert_close(actual, expected.mean(dim=0), FP64_TOL)
    unfinished = root / "longmemeval/independent/sdcc/unfinished/dynamic_s"
    unfinished.mkdir(parents=True)
    (unfinished / "plan.json").write_text("{}", encoding="utf-8")
    summary = summarize.summarize(root)
    return root, questions, summary


def test_two_fold_run_excludes_overlap_and_writes_complete_summary(exp3_artifacts):
    root, questions, summary = exp3_artifacts
    directories = [done.parent for done in root.rglob("done.json")]
    assert len(directories) == 2
    for directory in directories:
        plan = strict_json((directory / "plan.json").read_text(encoding="utf-8"))
        condition_names = {"s_d0_full", "s_dall_full", "s_dall_text"}
        assert plan["source"] == plan["args"]["source"] == "s"
        assert (plan["pool"], plan["pool_kind"]) == (plan["checkpoint"], "independent")
        assert plan["conditions"].keys() == condition_names
        folds = plan["folds"]
        assert len(folds) == 2 and not set(folds[0]) & set(folds[1])
        assert set(folds[0]) | set(folds[1]) == set(questions)
        assert len(plan["overlap_hashes"]) == 1
        for fold, counts in zip(folds, plan["oos_basis_counts"], strict=True):
            assert counts["distractor_soft"] == 3 * len(fold)
        geometry = strict_json((directory / "geometry.json").read_text(encoding="utf-8"))
        assert geometry["vocab_baseline"]["effective_rank_centered"] > 1
        assert len(geometry["vocab_baseline"]["mean_vector"]) == 24
        unique = geometry["icae_l0_unique_sessions"]
        if plan["method"] == "icae":
            assert unique["sessions"] == 9 and unique["tokens"] == 27
            assert unique["hidden"]["p_pos"] is not None
        else:
            assert unique is None
        assert geometry["conditions"].keys() == condition_names
        for name, spaces in geometry["conditions"].items():
            assert set(spaces) == {"hidden", "normed", "k_pre_rope", "v"}
            assert len(spaces["hidden"]) == 9
            for space in spaces.values():
                for layer in space:
                    evidence = layer["regions"]["evidence_soft"]
                    assert evidence["effective_rank_centered"] > 0
                    assert -1 <= evidence["fold_mean_cosine"] <= 1
                    if name == "s_d0_full":
                        assert layer["regions"]["distractor_soft"] is None
        hidden_l0 = geometry["conditions"]["s_dall_full"]["hidden"][0]["regions"]["evidence_soft"]
        assert hidden_l0["fold_mean_cosine"] == pytest.approx(1, abs=FP64_TOL)
        assert hidden_l0["d0_vs_dall_mean_cosine"] == pytest.approx(1, abs=FP64_TOL)
        assert hidden_l0["cos_to_l0"] == pytest.approx(1, abs=FP64_TOL)
        for condition_path in directory.glob("*/condition.json"):
            condition = strict_json(condition_path.read_text(encoding="utf-8"))
            assert condition == plan["conditions"][condition_path.parent.name]
            assert (condition["pool"], condition["pool_kind"]) == (plan["pool"], plan["pool_kind"])
            assert condition["source"] == "s"
            rows = [strict_json(line) for line in condition_path.with_name("records.jsonl").read_text(
                encoding="utf-8",
            ).splitlines()]
            assert sorted(row["question_id"] for row in rows) == questions
            assert {row["fold"] for row in rows} == {0, 1}
            for row in rows:
                assert row["question_id"] in folds[row["fold"]]
                assert len(row["layers"]) == 9
                assert row["layers"][0]["regions"]["evidence_soft"]["v_r_bias_debias_top4"] is not None
                if condition["distractors"] == 0:
                    assert row["layers"][0]["regions"]["distractor_soft"] is None
                else:
                    assert row["oos_excluded_sessions"] == [1]

    path = root / "report" / "summary.json"
    loaded = strict_json(path.read_text(encoding="utf-8"))
    assert loaded == summary
    assert len(loaded["conditions"]) == 6 and len(loaded["geometry"]) == 2
    assert loaded["incomplete_runs"] and len(loaded["paired"]) == 2
    for paired in loaded["paired"]:
        full, text = (loaded["conditions"][paired[key]]["questions"] for key in ("full", "text"))
        difference = [
            full[qid][layer]["ev_mass_raw"] - text[qid][layer]["ev_mass_raw"]
            for qid in questions for layer in (4, 5, 6)
        ]
        assert paired["slices"]["L4–L6"]["ev_mass_raw"] == pytest.approx(sum(difference) / len(difference))
    report = (root / "report" / "report.md").read_text(encoding="utf-8")
    assert all(label in report for label in ("tiny-sdcc", "tiny-icae", "L8+", "D=0", "D=all"))


def test_cli_d0_only_one_question_has_no_opposite_fold_basis(tmp_path, monkeypatch):
    write_longmemeval_fixture(tmp_path)
    backend = TinyGeometryBackend("sdcc")
    monkeypatch.setattr(run, "load_backend", lambda *_: backend)
    root = tmp_path / "artifacts"
    run.main([
        "--method", "sdcc", "--model-path", "models/sdcc-model", "--checkpoint", "tiny-sdcc",
        "--alignment", str(tmp_path / "longmemeval_alignment.json"),
        "--pools-dir", str(tmp_path / "pools"), "--benchmark-data", str(tmp_path),
        "--output-root", str(root), "--source", "oracle", "--levels", "0", "--max-questions", "1",
    ])
    assert sorted(len(texts) for texts in backend.encoded) == [1, 3]
    directory = next(root.rglob("done.json")).parent
    assert {p.parent.name for p in directory.glob("*/condition.json")} == {"oracle_d0_full"}
    row = strict_json((directory / "oracle_d0_full" / "records.jsonl").read_text(encoding="utf-8"))
    assert row["question_id"] == "q0"
    evidence = row["layers"][0]["regions"]["evidence_soft"]
    assert evidence["v_r_bias_raw"] is not None
    assert evidence["v_r_bias_debias_mean"] is None
    assert evidence["mass_debias_top4"] is None


@pytest.mark.parametrize("raw", [False, True], ids=["summary", "records"])
def test_dashboard_renders_all_views_without_forbidden_text(exp3_artifacts, raw):
    root, questions, summary = exp3_artifacts
    source = root if raw else root / "report" / "summary.json"
    app = AppTest.from_string(
        "from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.dashboard import main\n"
        f"main(['--input-root', {str(source)!r}])",
    ).run()
    assert not app.exception
    assert tuple(app.sidebar.radio[0].options) == tuple(dashboard.VIEWS)
    models = next(widget for widget in app.multiselect if widget.label == "模型与压缩设置")
    checkpoints = {"tiny-icae", "tiny-sdcc"}
    assert len(models.value) == len(models.options) == len(checkpoints)
    assert all(any(checkpoint in label for label in models.options) for checkpoint in checkpoints)
    forbidden = (chr(0x69FD), chr(0x8BCD) + chr(0x5143))
    resource = resources.files("altair.vegalite.v6.schema").joinpath("vega-lite-schema.json")
    schema = json.loads(resource.read_text(encoding="utf-8"))
    for view in dashboard.VIEWS:
        app.sidebar.radio[0].set_value(view).run()
        assert not app.exception
        charts = app.get("vega_lite_chart")
        assert charts
        specs = [json.loads(chart.proto.spec) for chart in charts]
        curves = {}
        bar_fields = set()
        for chart, spec in zip(charts, specs, strict=True):
            if "layer" not in spec:
                continue
            layers = spec["layer"]
            if layers[0].get("mark") == "bar":
                jsonschema.validate(spec, schema)
                bar, zero_cap, zero_label = layers
                encoding = bar["encoding"]
                bar_fields.add(encoding["x"]["field"])
                assert encoding["x"]["axis"]["bandPosition"] == -0.125
                assert encoding["x"]["axis"]["tickExtra"] is False
                assert encoding["x"]["axis"]["title"] is None
                assert encoding["y"]["title"] is None
                assert zero_cap["mark"]["yOffset"] == -3
                assert zero_label["mark"]["text"] == "0"
                continue
            plot, legend = layers
            line, point = plot["layer"][-2:]
            assert line["mark"]["type"] == "line" and point["mark"]["type"] == "point"
            encoding = line["encoding"]
            series = encoding["color"]["scale"]["domain"]
            assert len(series) == len(set(series))
            assert [row["序列"] for row in legend["data"]["values"]] == series
            data = open_stream(chart.proto.datasets[0].data.data).read_all()
            points = list(zip(data["序列"].to_pylist(), data["层"].to_pylist(), strict=True))
            assert len(points) == len(set(points))
            assert {name for name, _ in points} == set(series)
            curves[encoding["y"]["title"]] = encoding
        assert any(all(any(checkpoint in label for label in encoding["color"]["scale"]["domain"])
                       for checkpoint in checkpoints) for encoding in curves.values())

        if view == dashboard.VIEWS[0]:
            multi = curves["三阶能量分解"]
            multi_colors, multi_dashes = (multi[key]["scale"] for key in ("color", "strokeDash"))
            styles = set(zip(multi_colors["range"], map(tuple, multi_dashes["range"]), strict=True))
            assert len(styles) == len(multi_colors["domain"]) == 12
            encoding = curves["内容信噪比 SNR"]
            color, dash = (encoding[key]["scale"] for key in ("color", "strokeDash"))
            assert color["domain"] == dash["domain"] and len(color["domain"]) == 4
            for entry in summary["conditions"].values():
                c = entry["condition"]
                if c["distractors"] != "all":
                    continue
                index, = (i for i, label in enumerate(color["domain"])
                          if c["checkpoint"] in label and c["variant"] in label.split(" · "))
                assert color["range"][index] == dashboard.series_color(
                    c["method"], c["checkpoint"], c["compression"], c["variant"],
                )
                assert dash["range"][index] == dashboard.DASHES[c["variant"]]
        if view == dashboard.VIEWS[2]:
            assert bar_fields == {"频带"}
        if view == dashboard.VIEWS[-1]:
            assert bar_fields == {"KV 头"}
            assert sorted(app.dataframe[0].value["题目"]) == questions
            detail = next(box for box in app.selectbox if box.label == "逐头条件")
            assert all(any(checkpoint in label for label in detail.options) for checkpoint in checkpoints)
        rendered = "\n".join([
            *(str(node.value) for element in ("title", "header", "subheader", "markdown", "caption", "info")
              for node in app.get(element)),
            *(str((widget.label, widget.options)) for widget in (*app.selectbox, *app.multiselect)),
            *(table.value.to_string(index=False) for table in app.dataframe),
            *(json.dumps(spec, ensure_ascii=False) for spec in specs),
        ])
        assert not any(word in rendered for word in forbidden)

    models, levels, variants = app.sidebar.multiselect
    assert levels.label == "干扰会话数 D" and levels.options == ["D=all", "D=0"]
    models.set_value(models.value[:1])
    levels.set_value(["all"])
    variants.set_value(["text"])
    app.sidebar.radio[0].set_value(dashboard.VIEWS[0]).run()
    assert not app.exception
    encodings = [json.loads(chart.proto.spec)["layer"][0]["layer"][-2]["encoding"]
                 for chart in app.get("vega_lite_chart")]
    snr, = (item for item in encodings if item["y"]["title"] == "内容信噪比 SNR")
    assert snr["color"]["scale"]["domain"] == ["D=all · text"]

    app.sidebar.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.info and not app.get("vega_lite_chart")

    work = Path(probe.__file__).parent
    files = [*work.glob("*.py"), *work.glob("scripts/*.sh"), work / "README.md",
             Path(__file__), root / "report" / "report.md"]
    for path in files:
        assert not any(word in path.read_text(encoding="utf-8") for word in forbidden), path.name
