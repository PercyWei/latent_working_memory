"""在 CPU 上用原生 Qwen3 核对隔离预填、只读探针及断点统计。"""

from dataclasses import replace
import hashlib
import json
import math
import random

from peft import LoraConfig, get_peft_model
import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from benchmarks.io import write_json, write_jsonl
from latent_working_memory.v3_3.exploration import REGIONS
from latent_working_memory.v3_3.exploration.backends import SDCCBackend
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.decode import greedy_decode
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
)
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe.probe import _KeyEnergy
from latent_working_memory.v3_3.exploration.exp8_prefix_isolation import CONDITIONS, run, summarize
from latent_working_memory.v3_3.exploration.exp8_prefix_isolation.prefill import (
    build_block_diag_edge_counts, build_random_mask_chunk, prefill_condition,
)
from latent_working_memory.v3_3.exploration.exp8_prefix_isolation.probe import (
    VGeometryAccumulator, probe_and_decode,
)
from latent_working_memory.v3_3.exploration.probe import value_bias_ratio
from latent_working_memory.v3_3.exploration.runtime import save_state
from latent_working_memory.v3_3.exploration.soft_inputs import SoftHistory, assemble_input
from reproductions.lclm.evaluation.locomo_adapter import MEMORY_PLACEHOLDER
from reproductions.sdcc.evaluation.locomo_adapter import SDCCLoCoMo, sdcc_input_format
from reproductions.sdcc.evaluation.model import SDCCForEvaluation
from test_lclm_exploration import tiny_tokenizer
from test_subset import row, write_question_pool


EV, DI = "evidence_soft", "distractor_soft"
OFFSET = 3


@pytest.fixture
def sample():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(831)
        lm = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, attn_implementation="sdpa",
        )).eval()
        spans = {0: (0, 4), 1: (4, 7), 2: (7, 12), 3: (12, 16), 4: (16, 20)}
        core = {0, 2, 4}
        history = SoftHistory(torch.randn(20, 32), {k: spans[k] for k in core}, [],
                              {"session_slot_spans": spans})
        prefix, suffix, regions = assemble_input(
            history, torch.randn(OFFSET, 32), torch.randn(4, 32), lm.get_input_embeddings(),
        )
        sessions = assign_disjoint_session_spans(history, tuple(spans), core, regions)
        return lm, prefix, suffix, regions, sessions


def _rng(seed=42, qid="q1"):
    digest = hashlib.sha256(f"{seed}:{qid}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest, "little"))


def _explicit_mask(sessions, length, condition):
    """按查询行直接定义完整可见集合，独立于分段缓存和分块掩码实现。"""
    mask = torch.zeros(length, length, dtype=torch.bool)
    mask[:, :OFFSET] = True
    di = torch.cat([span.positions for span in sessions.values() if span.region == DI])
    for span in sessions.values():
        for t in span.positions:
            mask[t, span.positions] = True
            if condition == "di_to_ev_blocked" and span.region == DI:
                mask[t, di] = True
            if condition == "di_to_di_blocked" and span.region == EV:
                mask[t, :] = True
    mask.tril_()
    if condition == "random_edge_mask":
        rng = _rng()
        for t in range(OFFSET, length):
            k = int(mask[t, OFFSET:t].sum())
            if k < t - OFFSET:
                mask[t, OFFSET:t] = False
                mask[t, rng.sample(range(OFFSET, t), k)] = True
    return mask


@pytest.mark.parametrize("condition", CONDITIONS[1:])
@torch.inference_mode()
def test_prefill_matches_full_sdpa_mask(sample, condition):
    lm, prefix, _, regions, sessions = sample
    if condition == "di_to_di_blocked":
        # 同一证据会话被干扰段切开，后半段应可见夹在中间的干扰。
        pos = torch.cat((sessions[0].positions, sessions[2].positions))
        sessions[0] = replace(sessions[0], positions=pos)
        sessions[2] = replace(sessions[2], positions=pos[:0])
    mask = _explicit_mask(sessions, len(prefix), condition)
    expected = lm.model(
        inputs_embeds=prefix[None], attention_mask=mask[None, None],
        past_key_values=DynamicCache(), use_cache=True,
    ).past_key_values
    if condition == "random_edge_mask":
        lm.set_attn_implementation("eager")
    impl = lm.config._attn_implementation
    shapes = []

    def observe(_module, _args, kwargs):
        if "attention_mask" in kwargs:
            shapes.append(tuple(kwargs["attention_mask"].shape))

    with lm.model.register_forward_pre_hook(observe, with_kwargs=True):
        cache = prefill_condition(lm, prefix, regions, sessions, condition, chunk_size=4,
                                  sdpa_chunk_size=5, question_id="q1")
    assert lm.config._attn_implementation == impl
    if condition == "random_edge_mask":
        assert shapes == [(1, 1, 5, i) for i in (5, 10, 15, 20)] + [(1, 1, 3, 23)]
    assert isinstance(cache, DynamicCache) and cache.get_seq_length() == len(prefix)
    for actual, ref in zip(cache.layers, expected.layers, strict=True):
        assert (actual.keys - ref.keys).abs().max() < 1e-4
        assert (actual.values - ref.values).abs().max() < 1e-4


def test_random_edges_are_causal_equal_and_reproducible(sample):
    _, prefix, _, _, sessions = sample
    length = len(prefix)
    counts = build_block_diag_edge_counts(sessions, length, OFFSET)
    reference = _explicit_mask(sessions, length, "block_diag")
    assert torch.equal(counts, reference.tril(-1)[:, OFFSET:].sum(1))

    def draw(rng, chunk_size):
        mask = torch.zeros_like(reference)
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            chunk = build_random_mask_chunk(start, end, OFFSET, counts, rng)
            assert chunk.shape == (1, 1, end - start, end) and chunk.dtype == torch.bool
            mask[start:end, :end] = chunk[0, 0]
        return mask

    mask = draw(_rng(), 5)
    assert torch.equal(mask.sum(1), reference.sum(1))
    assert not mask.triu(1).any() and mask.diagonal().all()
    assert mask[OFFSET:, :OFFSET].all() and torch.equal(mask[:OFFSET], reference[:OFFSET])
    assert torch.equal(mask, draw(_rng(), 2))
    assert not torch.equal(mask, draw(_rng(43), 5))
    assert not torch.equal(mask, draw(_rng(qid="q2"), 5))


def test_random_mask_restores_backend_on_forward_error(sample):
    lm, prefix, _, regions, sessions = sample
    lm.set_attn_implementation("eager")
    # 故意传入宽度错误的嵌入，使真实前向在切换后失败。
    with pytest.raises(RuntimeError, match="size of tensor"):
        prefill_condition(lm, prefix[:, :-1], regions, sessions, "random_edge_mask")
    assert lm.config._attn_implementation == "eager"


@torch.inference_mode()
def test_probe_matches_native_generation_and_attention(sample):
    lm, prefix, suffix, regions, sessions = sample
    options = dict(eos_id=63, max_new_tokens=6, chunk_size=4)
    expected = greedy_decode(lm, prefix, suffix, **options)
    cache = prefill_condition(lm, prefix, regions, sessions, "baseline", chunk_size=4)
    sizes = []

    def observe(_module, _args, kwargs):
        sizes.append(kwargs["inputs_embeds"].size(1))

    acc = VGeometryAccumulator()
    with lm.model.register_forward_pre_hook(observe, with_kwargs=True):
        actual = probe_and_decode(lm, prefix, suffix, regions, prefill_cache=cache,
                                  v_accumulator=acc, **options)
    assert actual.token_ids == expected.token_ids and len(actual.token_ids) > 1
    assert actual.stop_reason == expected.stop_reason
    assert abs(actual.delta_eos - expected.delta_eos) < 1e-5
    assert sizes == [len(suffix)] + [1] * (len(actual.token_ids) - 1)
    first_eos = probe_and_decode(lm, prefix, suffix, regions, actual.token_ids[0], chunk_size=4)
    assert first_eos.stop_reason == "eos" and first_eos.token_ids == actual.token_ids[:1]

    lm.set_attn_implementation("eager")
    inputs = torch.cat((prefix, suffix))
    ref = lm.model(inputs_embeds=inputs[None], output_attentions=True, use_cache=True,
                   output_hidden_states=True)
    rotary = lm.model.rotary_emb(inputs, torch.arange(len(inputs))[None])
    indices = {k: torch.cat([torch.arange(a, b) for a, b in regions[k]]) for k in REGIONS}
    for i, layer in enumerate(actual.layers):
        values = ref.past_key_values.layers[i].values[0]
        attn = lm.model.layers[i].self_attn
        weights = ref.attentions[i][0, :, -1]
        hidden = lm.model.layers[i].input_layernorm(ref.hidden_states[i])
        query = attn.q_norm(attn.q_proj(hidden).view(1, len(inputs), 4, 8)).transpose(1, 2)
        query, _ = apply_rotary_pos_emb(query, query, *rotary)
        keys = ref.past_key_values.layers[i].keys[0].repeat_interleave(2, 0)
        logits = torch.einsum("hd,htd->ht", query[0, :, -1], keys) * attn.scaling
        for name, pos in indices.items():
            assert layer["mass"][name] == pytest.approx(weights[:, pos].sum(-1).mean().item(), abs=1e-6)
            eff = logits[:, pos].logsumexp(-1).mean().item() - math.log(len(pos))
            assert layer["eff_per_token_logit"][name] == pytest.approx(eff, abs=1e-6)
        for label, region in (("di", DI), ("ev", EV)):
            v = values[:, indices[region]]
            assert layer[f"{label}_v_r_bias_raw"] == pytest.approx(value_bias_ratio(v).item(), abs=1e-6)
            energy = _KeyEnergy()
            energy.update(v)
            assert acc.p_global(region, i) == pytest.approx(energy.p_global(), abs=1e-6)
        di = indices[DI]
        pre = torch.einsum("ht,htd->hd", weights[:, di], values[:, di].repeat_interleave(2, 0))
        assert layer["di_post_o_norm"] == pytest.approx(attn.o_proj(pre.flatten()).norm().item(), abs=1e-6)
        # 区域有效打分的差消去了每头共有的全局归一化项。
        eff = {name: weights[:, pos].sum(-1).log().mean().item() - math.log(len(pos))
               for name, pos in indices.items()}
        assert layer["ev_minus_di_eff"] == pytest.approx(eff[EV] - eff[DI], abs=1e-6)


def test_probe_without_distractors(sample):
    lm, prefix, suffix, regions, _ = sample
    regions = {**regions, EV: [(OFFSET, len(prefix))], DI: []}
    result = probe_and_decode(lm, prefix, suffix, regions, 63, max_new_tokens=1)
    for layer in result.layers:
        assert layer["di_v_r_bias_raw"] is None and layer["di_post_o_norm"] == 0.0
        assert layer["mass"][DI] is None and layer["eff_per_token_logit"][DI] is None
        assert layer["ev_minus_di_eff"] is None


def test_v_global_resume_and_merge():
    generator = torch.Generator().manual_seed(614)
    acc, other = VGeometryAccumulator(), VGeometryAccumulator()
    for i, region in enumerate((DI, EV)):
        ref = _KeyEnergy()
        for qid, length in enumerate((5, 3, 11)):
            values = torch.randn(2, length, 8, generator=generator) + qid
            ref.update(values)
            target = acc if qid < 2 else other
            target.question_ids.add(str(qid))
            target.update(i, region, values)
        restored = VGeometryAccumulator()
        restored.load_state_dict(acc.state_dict())
        restored.merge_state_(other.state_dict())
        restored.merge_state_(other.state_dict())
        assert restored.question_ids == {"0", "1", "2"}
        assert abs(restored.p_global(region, i) - ref.p_global()) < 1e-12
        assert restored.p_global(region, 3) is None


def test_summary_by_cohort_and_layer_band(tmp_path):
    key = "longmemeval/common-a120-g30/sdcc/tiny/ratio0.125_s/block_diag"
    path = tmp_path / key
    path.mkdir(parents=True)
    identity = {"pool": "common-a120-g30", "checkpoint": "tiny", "ratio": 0.125, "method": "sdcc"}
    write_json(path / "condition.json", {**identity, "condition": "block_diag", "source": "s"})
    cohorts = {"answerable": VGeometryAccumulator(), "guard": VGeometryAccumulator()}
    records = []
    for j, qid in enumerate(("a", "b", "c", "d", "g_abs")):
        cohort = "guard" if qid == "g_abs" else "answerable"
        acc = cohorts[cohort]
        acc.question_ids.add(qid)
        layers = []
        for i in range(30):
            acc.update(i, DI, torch.tensor([[[float(j + 1)], [0.0]]]))
            acc.update(i, EV, torch.ones(1, 2, 1))
            layers.append({
                "layer": i, "di_post_o_norm": i + 1 + j, "di_v_r_bias_raw": i / 100,
                "ev_v_r_bias_raw": 0.4, "ev_minus_di_eff": i,
                "mass": {EV: i / 100, DI: 0.6},
            })
        records.append({"question_id": qid, "cohort": cohort, "first_eos": j in (0, 4),
                        "budget_repetition": j == 1, "layers": layers})
    write_jsonl(path / "records.jsonl", records)
    save_state(path / "v_geometry.pt", {
        "question_ids": [r["question_id"] for r in records],
        "cohorts": {name: acc.state_dict() for name, acc in cohorts.items()},
    })
    write_json(path / "judge_summary.json", {
        "answerable": {"score": 0.25}, "metrics": {"abstention": {"score": 0.0}},
        "refusal": {"answerable": {"rate": 0.25}, "abstention": {"rate": 0.0}},
    })
    reference = tmp_path / "exp7p.json"
    write_json(reference, {"conditions": {"run/s_dall_text": {
        "condition": {**identity, "source": "s", "variant": "text", "distractors": "all"},
        "cohorts": {name: {"layers": [{"layer": i, "di_post_o_norm": i + 1} for i in range(30)]}
                    for name in cohorts},
    }}})
    result = summarize.summarize(tmp_path, reference)
    assert json.loads((tmp_path / "report/summary.json").read_text()) == result
    report = (tmp_path / "report/report.md").read_text()
    assert all(s in report for s in ("创建时间", "最后修订时间", "block_diag", "R1"))
    stats = result["conditions"][key]
    assert stats["behavior"] == {
        "ansAcc": 0.25, "ansRef": 0.25, "ansAbn": 0.5, "ansEOS": 0.25, "ansRep": 0.25,
        "guardAcc": 0.0, "guardRef": 0.0, "guardAbn": 1.0,
    }
    ans, guard = stats["cohorts"]["answerable"], stats["cohorts"]["guard"]
    assert ans["R1"] == 5.5 / 4 and guard["R1"] == 8 / 4
    assert ans["di_V_pG"] == dict.fromkeys(("L0–L6", "L7–L14", "L22–L29"), 100 / (8 * 30))
    assert guard["di_V_pG"]["L0–L6"] == 0.5 and ans["ev_V_pG"]["L7–L14"] == 1
    assert ans["di_v_r_bias"]["L7–L14"] == pytest.approx(0.105)
    assert ans["ev_v_r_bias"]["L7–L14"] == 0.4
    assert ans["ev_minus_di_eff"] == {"L0": 0, "L7–L14": 10.5, "L22–L29": 25.5}
    assert ans["ev_mass"]["L22–L29"] == pytest.approx(0.255)
    assert ans["di_mass"]["L22–L29"] == 0.6

    (path / "judge_summary.json").unlink()
    write_jsonl(path / "judgments.jsonl", (
        {"question_id": r["question_id"], "autoeval_label": {"label": i == 2},
         "refusal_label": {"label": i == 3}} for i, r in enumerate(records)
    ))
    no_ref = summarize.collect(tmp_path, tmp_path / "missing.json")["conditions"][key]
    assert no_ref["behavior"] == stats["behavior"]
    assert no_ref["cohorts"]["answerable"]["R1"] is None


@torch.random.fork_rng(devices=[])
def test_sdcc_shared_encoder_and_interrupted_resume(tmp_path, sample, monkeypatch):
    ids = ["a", "b", "g_abs"]
    kind = "single-session-user"
    core = ("core", "2023/04/03", "A detail.")
    noise = ("noise", "2023/04/01", "Another conversation.")
    for split, sessions in (("oracle", [core]), ("s_cleaned", [noise, core])):
        write_json(tmp_path / f"longmemeval_{split}.json", [
            row(qid, kind, sessions, [] if qid.endswith("_abs") else ["core"]) for qid in ids
        ])
    alignment, pools = write_question_pool(
        tmp_path, "common-a120-g30", ids[:2],
        {qid: {"core": [1], "distractors": [0], "question_type": kind} for qid in ids},
        ids[2:], pool_kind="common",
    )
    torch.manual_seed(231)
    tokenizer = tiny_tokenizer()
    marker = tokenizer.convert_tokens_to_ids(MEMORY_PLACEHOLDER)
    lm = sample[0]
    lm.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    decoder = get_peft_model(lm, LoraConfig(r=2, task_type="CAUSAL_LM"))
    with pytest.warns(UserWarning, match="is_causal to False"):
        bridge = SDCCForEvaluation(
            Qwen3Model(decoder.config), decoder, marker, comp_ratio_or_len=[0.125, 0.0625],
            mlp_converter_hidden_dim=16, feature_extract_method="mean_pooling",
        ).eval()
    adapter = SDCCLoCoMo(bridge, tokenizer, 0.0, sdcc_input_format(tokenizer, marker), "QA")
    monkeypatch.setattr(run, "load_backend", lambda *_: SDCCBackend(adapter))
    args = [
        "--model-path", "base", "--checkpoint", "tiny", "--ratios", "0.125", "0.0625",
        "--alignment", str(alignment), "--pools-dir", str(pools), "--benchmark-data", str(tmp_path),
        "--output-root", str(tmp_path), "--max-new-tokens", "2", "--max-questions", "1",
        "--conditions", "baseline", "block_diag",
    ]
    calls = []
    with bridge.encoder.register_forward_hook(lambda *_: calls.append(1)):
        first, second = run.main(args)
        assert len(calls) == 2
        root = tmp_path / "longmemeval/common-a120-g30/sdcc/tiny"
        assert first == root / "ratio0.125_s" and second == root / "ratio0.0625_s"
        path = second / "block_diag"
        assert json.loads((second / "done.json").read_text())["records"] == 4
        rows = (path / "records.jsonl").read_text()
        predictions = (path / "predictions.jsonl").read_text()
        assert [json.loads(line)["question_id"] for line in predictions.splitlines()] == ["a", "g_abs"]
        original = torch.load(path / "v_geometry.pt", weights_only=True)
        # 模拟落盘最后一道题时已追加记录，尚未原子替换统计文件。
        (second / "done.json").unlink()
        (path / "predictions.jsonl").unlink()
        save_state(path / "v_geometry.pt", {
            "question_ids": ["a"],
            "cohorts": {"answerable": original["cohorts"]["answerable"],
                        "guard": VGeometryAccumulator().state_dict()},
        })
        run.main([*args, "--resume"])
        run.main([*args, "--resume"])
        assert len(calls) == 3
    assert (path / "records.jsonl").read_text() == rows
    assert (path / "predictions.jsonl").read_text() == predictions
    resumed = torch.load(path / "v_geometry.pt", weights_only=True)
    assert resumed["question_ids"] == original["question_ids"] == ["a", "g_abs"]
    for name, ref in original["cohorts"].items():
        group = resumed["cohorts"][name]
        assert group["question_ids"] == ref["question_ids"]
        torch.testing.assert_close(group["moments"], ref["moments"], rtol=0, atol=0)
