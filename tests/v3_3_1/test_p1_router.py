"""P1 路由的数值性质、训练轨迹和旧产物兼容性。"""

from dataclasses import replace
import json
import math

import pytest
import torch
from torch.nn import functional as F

from latent_working_memory.v3_3_1 import (
    Chunk,
    ExpansionConfig,
    MemoryCoupledLatentLoopModel,
    StageBObjectiveConfig,
    StageCObjectiveConfig,
    TrainingEngine,
    load_config,
)
from latent_working_memory.v3_3_1.attention import suffix_forward
from latent_working_memory.v3_3_1.evaluation import qa, qa_replay
from latent_working_memory.v3_3_1.losses import routing_kl, routing_loss, routing_or_nll
from latent_working_memory.v3_3_1.modules import InnerAttentionRouter
from latent_working_memory.v3_3_1.training import online_gain
from test_memory_coupled_latent_loop import tiny_model, tiny_sample
import test_training_pipeline
from test_training_pipeline import local_model_config, read_rows, write_rows


local_model = test_training_pipeline.local_model
STAGE_B = "configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain"


def test_logsumexp_matches_log_attention_mass_up_to_head_normalizers():
    layers = (1, 3)
    router = InnerAttentionRouter(layers, 4, "last_token", aggregation="logsumexp")
    generator = torch.Generator().manual_seed(37)
    raw = torch.randn(2, 3, 4, 1, 12, generator=generator)
    scores = router(dict(zip(layers, raw, strict=True)), 4)
    # 初始 softplus(0) = log(2)，头数和层数不应改变输出尺度。
    expected = math.log(2) * raw.unflatten(-1, (4, 3)).logsumexp(-1).mean((0, 2))[:, 0]
    torch.testing.assert_close(scores, expected)
    with torch.no_grad():
        router.head_weight.copy_(torch.randn(2, 4, generator=generator))
    reference = router(dict(zip(layers, raw, strict=True)), 4).softmax(-1)
    for length in (1, 2048):
        other = torch.randn(2, 3, 4, 1, length, generator=generator)
        all_keys = torch.cat((raw, other), -1)
        shifted = raw - all_keys.logsumexp(-1, keepdim=True)
        actual = router(dict(zip(layers, shifted, strict=True)), 4)
        mass = all_keys.softmax(-1)[..., :12].unflatten(-1, (4, 3)).sum(-1)
        weights = F.softplus(router.head_weight)[:, None, :, None, None]
        torch.testing.assert_close(actual, (mass.log() * weights).mean((0, 2))[:, 0])
        assert (actual.softmax(-1) - reference).abs().max() < 1e-5


@pytest.mark.parametrize("gated", [False, True])
@torch.inference_mode()
def test_router_logits_preserve_suffix_attention(gated):
    model = tiny_model(expansion=ExpansionConfig(router_aggregation="logsumexp", router_layers=(0,))).eval()
    sample = tiny_sample()
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"])
    gates = {0: torch.tensor(-1.5)} if gated else None
    view = model._view(memory, {0}, gates)
    question = model._question(sample["question_ids"])
    prefix = model._latent_prefix(question, None)
    args = (
        model.decoder, view.units, prefix[None], model.router_layers,
        torch.tensor([len(prefix) - 1]), torch.tensor(view.columns), view.bias,
    )
    hidden, probabilities = suffix_forward(*args)
    routed, logits = suffix_forward(*args, router_logits=True)
    torch.testing.assert_close(routed, hidden, atol=0, rtol=0)
    assert logits[0].dtype == torch.float32
    n = len(view.remaining)
    scores = model.m8(logits, n)
    log_mass = probabilities[0].unflatten(-1, (n, -1)).sum(-1).log()
    expected = math.log(2) * log_mass.mean(1)[:, 0]
    torch.testing.assert_close(scores.softmax(-1), expected.softmax(-1), rtol=0, atol=1e-6)
    if not gated:
        _, _, full, _ = model._decision(memory, {0}, question, None)
        torch.testing.assert_close(full[view.remaining], scores[0])
        # 第 0 层的粗块和问题保持相对位置，只增加参与全局归一化的系统前缀。
        longer = model.prefill_memory(sample["chunks"], sample["system_ids"] * 32)
        _, _, shifted, _ = model._decision(longer, {0}, question, None)
        assert (full.softmax(0) - shifted.softmax(0)).abs().max() < 1e-5


@pytest.mark.parametrize("readout", ["last_token", "all_weighted"])
@torch.inference_mode()
def test_logsumexp_batch_matches_single_with_padding(readout):
    model = tiny_model(expansion=ExpansionConfig(
        router_aggregation="logsumexp", router_layers=(0, 1), latent_readout=readout,
    )).eval()
    samples = [tiny_sample(n) for n in (6, 3, 2)]
    memories = [model.prefill_memory(s["chunks"], s["system_ids"]) for s in samples]
    expanded = [set(), {1}, {0, 1}]
    questions = [model._question(ids) for ids in ((3,), (4, 5, 6), (7, 8))]
    prefixes = [model._latent_prefix(q, None) for q in questions]
    z, scores, halt, _ = model._decision_batch(memories, expanded, prefixes)
    for i, memory in enumerate(memories):
        _, single_z, single_scores, single_halt = model._decision(memory, expanded[i], questions[i], None)
        assert not scores[i].isnan().any()
        assert scores[i].isneginf().nonzero().flatten().tolist() == sorted(expanded[i])
        torch.testing.assert_close(scores[i], single_scores, rtol=0, atol=1e-5)
        torch.testing.assert_close(z[i], single_z[0], rtol=0, atol=1e-5)
        torch.testing.assert_close(halt[i], single_halt.sigmoid(), rtol=0, atol=1e-6)


def test_routing_or_nll_and_dispatch():
    scores = torch.tensor([0.3, -0.7, 2.0, 0.1], requires_grad=True)
    torch.testing.assert_close(routing_or_nll(scores, [1]), F.cross_entropy(scores, torch.tensor(1)))
    positives = [1, 3]
    loss = routing_or_nll(scores, positives)
    torch.testing.assert_close(loss, -scores.softmax(0)[positives].sum().log())
    loss.backward()
    assert (scores.grad[positives] < 0).all() and (scores.grad[[0, 2]] > 0).all()

    loo = [1.0, 0.0, 1.0, 3.0]
    assert torch.equal(routing_loss(scores, positives), routing_kl(scores, positives))
    assert torch.equal(routing_loss(scores, positives, "or_nll", loo, 0.4), loss)
    assert torch.equal(routing_loss(scores, positives, "kl", loo, 0.4), routing_kl(scores, positives, loo, 0.4))
    with pytest.raises(ValueError, match="positive"):
        routing_or_nll(scores, [])
    with pytest.raises(ValueError, match="unknown"):
        routing_loss(scores, positives, "unknown")


@torch.no_grad()
def test_oracle_greedy_and_relative_threshold_use_permitted_chunks():
    model = tiny_model(
        "stage_b", objective=StageBObjectiveConfig(router_teacher_order="oracle_greedy"),
        expansion=ExpansionConfig(
            min_ecr=1.5, max_total_expanded=2, router_rel_threshold=0.5, max_expand_ratio_per_round=None,
        ),
    )
    chunks = [Chunk(tuple(range(30))), *tiny_sample(3)["chunks"]]
    memory = model.prefill_memory(chunks)
    scores = torch.tensor([10.0, 0.6, 1.0, 0.1])
    # 最长块超出 ECR 预算，合法峰值为 2 号块，1 号块仍达到其一半概率。
    assert model._select(memory, set(), scores) == (1, 2)
    for order in ((0, 1, 2, 3), (3, 2, 1, 0)):
        assert model._teacher_step(memory, set(), order, scores) == (2,)
    assert model._teacher_step(memory, {2}, (0, 2, 3, 1), scores) == (1,)
    assert model._teacher_step(memory, {1, 2}, (3,), scores) == ()
    assert model._teacher_step(memory, set(), (0,)) == ()
    with pytest.raises(ValueError, match="scores"):
        model._teacher_step(memory, set(), (2,))
    tied = torch.zeros(4)
    for order in ((1, 3), (3, 1)):
        assert model._teacher_step(memory, set(), order, tied) == order[:1]


@pytest.mark.parametrize("threshold,cap,expected", [
    (0.5, 4, (0, 1, 3)), (1.0, 4, (1, 3)), (0.5, 1, (1,)),
])
@torch.no_grad()
def test_relative_peak_includes_exact_boundary(threshold, cap, expected):
    model = tiny_model(expansion=ExpansionConfig(
        router_rel_threshold=threshold, max_expand_per_round=cap, max_expand_ratio_per_round=None,
    ))
    memory = model.prefill_memory(tiny_sample()["chunks"])
    scores = torch.tensor([1.0, 2.0, 0.25, 2.0]).log()
    probs = scores.softmax(0)
    assert probs[0] == probs[1] * 0.5
    assert model._select(memory, set(), scores) == expected


@torch.no_grad()
def test_none_threshold_preserves_cumulative_selection():
    model = tiny_model(expansion=ExpansionConfig(
        router_rel_threshold=None, cum_prob_threshold=0.73, max_expand_ratio_per_round=None,
    ))
    memory = model.prefill_memory(tiny_sample(5)["chunks"])
    for scores in [torch.zeros(5), *torch.randn(12, 5)]:
        scores[2] = -torch.inf
        probs, order = scores.softmax(0).sort(descending=True, stable=True)
        chosen, mass = [], 0.0
        for j, prob in zip(order.tolist(), probs.tolist(), strict=True):
            chosen.append(j)
            mass += prob
            if mass >= 0.73 or len(chosen) == 3:
                break
        assert model._select(memory, {2}, scores) == tuple(sorted(chosen))


def test_structural_key_and_router_contract():
    linear = ExpansionConfig()
    logarithmic = replace(linear, router_aggregation="logsumexp")
    assert linear.structural_key() != logarithmic.structural_key()
    assert logarithmic.structural_key() == replace(logarithmic, router_rel_threshold=0.5).structural_key()
    with pytest.raises(ValueError, match="similarity"):
        replace(logarithmic, router_type="similarity")
    with pytest.raises(ValueError, match="aggregation"):
        InnerAttentionRouter((0,), 2, "last_token", aggregation="unknown")
    for value in (0.0, -0.1, 1.1, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="router_rel_threshold"):
            replace(linear, router_rel_threshold=value)


@pytest.mark.parametrize("stage", ["stage_b", "stage_c"])
def test_p1_teacher_training_step(stage, monkeypatch):
    config = load_config(f"{STAGE_B}_p1-router.json")
    expansion = config.model.expansion
    assert expansion.router_aggregation == "logsumexp" and expansion.router_rel_threshold == 0.5
    if stage == "stage_b":
        model = tiny_model(stage, expansion=expansion)
        model.config = replace(model.config, training=config.training)
        assert model.config.training.continuous_gain

        def unexpected_prefill(*args):
            pytest.fail("oracle_greedy must choose evidence dynamically")

        monkeypatch.setattr(online_gain, "_prefill_teacher_evidence", unexpected_prefill)
    else:
        objective = StageCObjectiveConfig(router_loss="or_nll", router_teacher_order="oracle_greedy")
        model = tiny_model(stage, expansion=expansion, objective=objective)
    objective = model.config.training.objective
    assert objective.router_loss == "or_nll" and objective.router_teacher_order == "oracle_greedy"
    sample = tiny_sample()
    with torch.no_grad():
        # 独立计算两轮真值概率，故意将首轮分数较高的证据放在候选末尾。
        memory = model.prefill_memory(sample["chunks"], sample["system_ids"])
        question = model._question(sample["question_ids"])
        prefix, z, first, _ = model._decision(memory, set(), question, None)
        low, high = sorted(sample["evidence"], key=lambda j: first[j].item())
        sample["evidence"] = (low, high)
        _, _, second, _ = model._decision(memory, {high}, prefix, z)
        expected = -(first.softmax(0)[[low, high]].sum().log() + second.log_softmax(0)[low]) / 2
    metrics = {}
    loss = model(sample, metrics)
    torch.testing.assert_close(metrics["route_loss"], expected)
    assert torch.isfinite(loss)
    loss.backward()
    groups = model.module_parameters()
    for i in range(5, 10):
        grads = [p.grad for p in groups[f"m{i}"]]
        assert grads and all(g is not None and g.isfinite().all() for g in grads), i
        assert any(g.count_nonzero() for g in grads), i


@pytest.fixture
def qa_data(tmp_path):
    return write_rows(tmp_path / "musique.jsonl", [{
        "id": "m1", "source": "musique-dev-ext", "question": "Which river?", "answer": "Nile",
        "paragraphs": [{"title": "Map", "text": "This river is the Nile. " * 6}],
        "supporting_indices": [0], "native_paragraph_count": 1,
    }])


def test_legacy_checkpoint_resume_qa_override_and_replay(tmp_path, local_model, qa_data):
    base, tokenizer, backbone = local_model
    stage = local_model_config("stage_b", base.model.encoding)
    expansion = replace(
        stage.expansion, router_layers=(0, 1), max_expand_ratio_per_round=None, cum_prob_threshold=0.01,
    )
    config = replace(
        load_config(f"{STAGE_B}.json"), model_name_or_path=base.model_name_or_path,
        compute=base.compute, model=replace(stage, expansion=expansion),
    )
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer)
    with torch.no_grad():
        model.m9.head.bias.fill_(-20)
    engine = TrainingEngine(model, "cpu")
    engine.completed_steps = 3
    path = engine.save_checkpoint(tmp_path / "stage-b" / "train", cursor_state={"step": 3})
    state = torch.load(path, weights_only=False)
    saved = state["config"]["model"]["expansion"]
    del saved["router_aggregation"], saved["router_rel_threshold"]
    objective = state["config"]["training"]["objective"]
    del objective["router_loss"], objective["router_teacher_order"]
    torch.save(state, path)
    resumed = TrainingEngine(MemoryCoupledLatentLoopModel(config, device="cpu"))
    assert resumed.load_checkpoint(path, resume=True) == 3
    assert resumed.cursor_state == {"step": 3}
    assert set(resumed.model.m8.state_dict()) == {"head_weight", "log_temperature", "bias"}

    args = [
        "--checkpoint", str(path), "--data", qa_data, "--device", "cpu",
        "--max-new-tokens", "1", "--no-llm-as-judge",
    ]
    original = qa.main(args)
    summary = json.loads((original / "summary.json").read_text())
    assert len(read_rows(original / "details.jsonl")[0]["adaptive_expand_expansions"][0]) == 1
    legacy = summary["config"]["expansion"]
    assert legacy["router_rel_threshold"] is None and legacy["router_layers"] == [0, 1]
    del legacy["router_aggregation"], legacy["router_rel_threshold"]
    assert qa_replay.checkpoint_config(summary) == config
    legacy["router_aggregation"] = "logsumexp"
    with pytest.raises(ValueError, match="differ"):
        qa_replay.checkpoint_config(summary)

    output = qa.main([*args, "--router-rel-threshold", "0.5", "--output-id", "relative"])
    summary = json.loads((output / "summary.json").read_text())
    details = read_rows(output / "details.jsonl")
    assert len(details[0]["adaptive_expand_expansions"][0]) == 3
    assert summary["config"]["expansion"]["router_rel_threshold"] == 0.5
    assert qa_replay.checkpoint_config(summary).model.expansion == replace(expansion, router_rel_threshold=0.5)
    with torch.inference_mode():
        replay, = qa_replay.replay_batches(summary, details, {0}, 1, torch.device("cpu"))
        assert replay[0].config.model.expansion.router_rel_threshold == 0.5


def test_qa_rejects_invalid_threshold_or_missing_controller(tmp_path, local_model, qa_data):
    config, tokenizer, backbone = local_model
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer)
    path = TrainingEngine(model, "cpu").save_checkpoint(tmp_path / "stage0" / "train")
    args = [
        "--checkpoint", str(path), "--data", qa_data, "--device", "cpu",
        "--no-llm-as-judge", "--router-rel-threshold",
    ]
    for value in ("0", "-0.1", "1.01", "nan", "inf"):
        with pytest.raises(SystemExit) as error:
            qa.main([*args, value])
        assert error.value.code == 2
    with pytest.raises(ValueError, match="latent controller"):
        qa.main([*args, "1.0"])
