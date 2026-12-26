"""原文块预填的因果可见范围、缓存复用、训练梯度与评估重放。"""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from latent_working_memory.v3_3_1 import (
    FINE_PREFILL_MODES,
    Chunk,
    ComputeConfig,
    ExpansionConfig,
    MemoryCoupledLatentLoopModel,
    TrainingEngine,
    WrappingConfig,
    config_to_dict,
    load_config,
)
from latent_working_memory.v3_3_1.attention import prepare_context_kv
from latent_working_memory.v3_3_1.evaluation import qa
from latent_working_memory.v3_3_1.evaluation.diagnostics import qa_replay
from test_memory_coupled_latent_loop import tiny_model, tiny_sample
import test_p1_router
import test_training_pipeline
from test_training_pipeline import local_model_config, read_rows


local_model = test_training_pipeline.local_model
qa_data = test_p1_router.qa_data


def _dense_reference(model, memory, blocks, mode, system_ids):
    """在原序列上直接给 Qwen3 一个稠密因果掩码，对照分段计算的每一层 KV。"""
    # 跨块允许的边以 (当前块, 在前的块) 表示。P1S–P3S 的粗块仍独立预填。
    links = {
        "P0": set(), "P1": {"FF"}, "P2": {"FC"}, "P3": {"FF", "FC"},
        "P4": {"FF", "FC", "CF", "CC"}, "P5": set(), "P6": {"FF"},
    }[mode.removesuffix("S")]
    if mode.endswith("S"):
        links.add("FS")
        if mode == "P4S":
            links.add("CS")
    system = model._embed(system_ids)
    if model.m4.wrap_memory:
        system = torch.cat((system, model.m4.mem_start))
    units = [system]
    position = len(system)
    positions = list(range(position))
    keep = positions.copy()
    ranges = [("S", slice(0, position), slice(0, position))]
    for i, coarse in enumerate(memory.coarse):
        if i in blocks:
            kind, drop, inputs = "F", model.m4.fine_drop_prefix, blocks[i]
        elif mode in ("P5", "P6"):
            continue
        else:
            kind, drop, inputs = "C", model.m4.coarse_drop_prefix, model.m4.coarse(coarse)
        start = len(positions)
        units.append(inputs)
        positions.extend(range(position - drop, position + len(inputs) - drop))
        keep.extend(range(start + drop, len(positions)))
        ranges.append((kind, slice(start, len(positions)), slice(start + drop, len(positions))))
        position += len(inputs) - drop

    size = len(positions)
    mask = torch.full((size, size), -torch.inf)
    for i, (kind, unit, content) in enumerate(ranges):
        mask[unit, unit] = 0
        for earlier, _, body in ranges[:i]:
            if kind + earlier in links:
                mask[content, body] = 0
    mask.masked_fill_(torch.ones_like(mask, dtype=torch.bool).triu(1), -torch.inf)
    kv = model.decoder(
        inputs_embeds=torch.cat(units)[None], position_ids=torch.tensor([positions]),
        attention_mask=mask[None, None], use_cache=True,
    ).past_key_values
    return tuple((k[:, :, keep], v[:, :, keep]) for k, v in kv)


def _set_modes(model, loop, answer):
    model.config = replace(model.config, model=replace(
        model.config.model, fine_prefill_loop=loop, fine_prefill_answer=answer,
    ))


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("system", [(), (1, 2)])
@torch.inference_mode()
def test_fine_prefill_dense_causal_mask(backend, wrapped, system):
    model = tiny_model(
        wrapping=WrappingConfig(wrap_memory=bool(system), wrap_fine=wrapped, num_sink_tokens=2),
        compute=ComputeConfig(dtype="float32", attention_implementation=backend, max_cached_expanded=2),
        num_hidden_layers=3,
    ).eval()
    sample = dict(tiny_sample(), system_ids=system, chunks=[Chunk((i,) * i) for i in range(2, 8)])
    coarse = model.encode_chunks(sample["chunks"])
    memory, = model.prefill_memory_batch([sample], [coarse], keep_coarse=True)
    for expanded in (set(), {3}, {0, 2, 3, 5}):
        fine = {j: model.m4.fine(model._embed(memory.token_ids[j])) for j in expanded}
        chain = model._view(memory, expanded, mode="s_chain")
        actual = prepare_context_kv(model.decoder, chain.units)
        torch.testing.assert_close(actual, _dense_reference(model, memory, fine, "P1S", system))
        assert memory.expanded_chain == tuple(sorted(expanded)[:2])

        separate = model._view(memory, expanded, mode="s_independent")
        assert len(memory.expanded_kv) == min(len(expanded), 2)
        if not expanded:
            torch.testing.assert_close(prepare_context_kv(model.decoder, separate.units), actual)
        # 每一块的预填都等价于仅包含系统前缀与该块的连续序列。
        for j, tokens in fine.items():
            unit = separate.units[len(memory.system_kv) + j]
            actual = prepare_context_kv(model.decoder, [*memory.system_kv, unit])
            single = replace(memory, coarse=coarse[j:j + 1])
            torch.testing.assert_close(actual, _dense_reference(model, single, {0: tokens}, "P1S", system))


@torch.inference_mode()
def test_chain_reuses_only_common_left_prefix():
    model = tiny_model().eval()
    _set_modes(model, "s_chain", "s_chain")
    sample = tiny_sample(7)
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"])
    model._prefill_expanded(memory, (3, 0, 3))
    first, third = memory.expanded_kv.values()
    model._view(memory, {0, 3, 5})
    assert memory.expanded_kv[0] is first and memory.expanded_kv[3] is third
    model._view(memory, {0, 3})
    assert tuple(memory.expanded_kv) == memory.expanded_chain == (0, 3)
    assert memory.expanded_kv[3] is third

    target = {0, 1, 3, 6}
    result = model._view(memory, target)
    assert memory.expanded_kv[0] is first and memory.expanded_kv[3] is not third
    expected = model._view(memory.without_expanded(), target)
    torch.testing.assert_close(result.units, expected.units)
    model.config = replace(model.config, compute=replace(model.config.compute, max_cached_expanded=2))
    for _ in range(2):
        torch.testing.assert_close(model._view(memory, target).units, expected.units)
        assert tuple(memory.expanded_kv) == memory.expanded_chain == (0, 1)
        assert memory.expanded_kv[0] is first
    model._view(memory, set())
    assert not memory.expanded_chain and not memory.expanded_kv


@pytest.mark.parametrize("mode", FINE_PREFILL_MODES)
def test_fine_cache_requires_matching_mode_and_grad(mode):
    model = tiny_model().eval()
    sample = tiny_sample()
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"])
    model._prefill_expanded(memory, [0], mode, detach_fine=True)
    detached = memory.expanded_kv[0]
    assert not memory.expanded_with_grad and not detached[-1][0].requires_grad
    model._prefill_expanded(memory, [0, 1], mode)
    assert memory.expanded_with_grad and memory.expanded_kv[0] is not detached
    assert all(unit[-1][0].requires_grad for unit in memory.expanded_kv.values())
    copied = model._training_memory(sample, None, memory)
    assert copied.expanded_chain == memory.expanded_chain
    assert copied.expanded_mode == mode and copied.expanded_with_grad
    assert copied.expanded_kv is not memory.expanded_kv
    copied.clear_expanded()
    assert copied == memory.without_expanded()
    other = "independent" if mode == "s_chain" else "s_chain"
    model._prefill_expanded(memory, [0], other)
    assert memory.expanded_mode == other and tuple(memory.expanded_kv) == (0,)
    torch.testing.assert_close(model._view(memory, {0}, mode=other).units,
                               model._view(copied, {0}, mode=other).units)


@pytest.mark.parametrize("mode", ["s_independent", "s_chain"])
@torch.inference_mode()
def test_shared_system_and_large_prefill_batches(mode):
    model = tiny_model().eval()
    samples = [tiny_sample(n) for n in (2, 3, 33)]
    coarse = model.encode_chunks_batch([s["chunks"] for s in samples])
    memories = model.prefill_memory_batch(samples, coarse)
    expanded = [set(range(len(s["chunks"]))) for s in samples]
    widths = []
    with model.decoder.rotary_emb.register_forward_pre_hook(
        lambda _, args: widths.append(args[1].size(1))
    ):
        views = model._prefill_views(memories, expanded, mode=mode)
    # 两批各复用一个系统提示。链式预填保留 33 块的完整样本。
    counts = [5, 33] if mode == "s_chain" else [32, 6]
    assert widths == [3 + 7 * n for n in counts]
    for memory, target, view in zip(memories, expanded, views, strict=True):
        reference = model._view(memory.without_expanded(), target, mode=mode)
        torch.testing.assert_close(view.units, reference.units)


def _check_generation(actual, expected):
    assert actual[0] == expected[0]
    torch.testing.assert_close(actual[1:], expected[1:], atol=1e-5, rtol=0)


@pytest.mark.parametrize("loop", FINE_PREFILL_MODES)
@torch.inference_mode()
def test_fine_batch_and_round_answers_match_single(loop):
    model = tiny_model(
        expansion=ExpansionConfig(max_rounds=4, max_expand_per_round=1, halt_threshold=1.0),
        compute=ComputeConfig(dtype="float32", attention_implementation="sdpa", max_cached_expanded=2),
    ).eval()
    _set_modes(model, loop, "s_chain")
    samples = [tiny_sample(6), dict(tiny_sample(3), question_ids=(2,)), dict(tiny_sample(1), system_ids=(3,))]
    coarse = model.encode_chunks_batch([s["chunks"] for s in samples])
    memories = model.prefill_memory_batch(samples, coarse)
    expanded = [{0, 2, 3, 5}, {1}, set()]
    questions = [model._question(s["question_ids"]) for s in samples]
    prefixes = [model._latent_prefix(q, None) for q in questions]
    states, scores, halt, diagnostic = model._decision_batch(memories, expanded, prefixes, answer_tokens=3)
    generated = model.generate_from_memories(memories, samples, 3, expanded)
    skipped = model.prefill_generate_batch(samples, coarse, 3, expanded)
    for i, (memory, blocks) in enumerate(zip(memories, expanded, strict=True)):
        single = memory.without_expanded()
        prefix, z, score, logit = model._decision(single, blocks, questions[i], None, mode=loop)
        torch.testing.assert_close(states[i], z[0], rtol=0, atol=1e-5)
        torch.testing.assert_close(scores[i], score, rtol=0, atol=1e-5)
        torch.testing.assert_close(halt[i], logit.sigmoid())
        view = model._view(single, blocks, mode="s_chain")
        _check_generation(diagnostic[i], model._generate_with_scores(view, prefix, 3))
        reference = model._generate_with_scores(view, questions[i], 3)
        _check_generation(generated[i], reference)
        _check_generation(skipped[i], reference)

    results = model.read_loop_batch(memories, samples, 3)
    rounds = model.read_loop_batch(memories, samples, 3, collect_rounds=True)
    for i, (memory, sample) in enumerate(zip(memories, samples, strict=True)):
        single = model.read_loop(memory.without_expanded(), sample["question_ids"], 3)
        assert results[i]["expansions"] == rounds[i]["expansions"] == single["expansions"]
        assert results[i]["token_ids"] == single["token_ids"]
        assert results[i]["ecr"] == single["ecr"]
        if loop != "s_chain" and len(sample["chunks"]) > 1:
            assert memory.expanded_mode == loop
        # 按相同轨迹逐轮独立作答，验证诊断解码不会使用决策视图或污染下一轮。
        prefix, z, blocks = questions[i], None, set()
        assert len(rounds[i]["answers"]) == len(single["expansions"]) + 1
        for r, (answer, ecr) in enumerate(rounds[i]["answers"]):
            prefix, z, _, _ = model._decision(memory.without_expanded(), blocks, prefix, z, mode=loop)
            view = model._view(memory.without_expanded(), blocks, mode="s_chain")
            _check_generation(answer, model._generate_with_scores(view, prefix, 3))
            assert ecr == model._ecr(memory, blocks)
            if r < len(single["expansions"]):
                blocks.update(single["expansions"][r])

    traces = [r["expansions"] for r in results]
    replay = model.replay_prefix_batch(memories, samples, traces, 3)
    for (answer, ecr), result in zip(replay, results, strict=True):
        _check_generation(answer, (result["token_ids"], result["logps"], result["margins"]))
        assert ecr == result["ecr"]


@pytest.mark.parametrize(("loop", "budget"), [("independent", None), ("s_chain", None), ("s_chain", 2), ("s_chain", 1)])
@torch.inference_mode()
def test_extend_stopped_batch_matches_full_trajectory(loop, budget):
    model = tiny_model(expansion=ExpansionConfig(
        max_rounds=4, max_expand_per_round=1, max_total_expanded=budget,
    )).eval()
    _set_modes(model, loop, "independent")
    samples = [tiny_sample(n) for n in (2, 6, 4)]
    batch = [(i, {}, sample) for i, sample in enumerate(samples)]
    memories = model.prefill_memory_batch(samples, model.encode_chunks_batch([s["chunks"] for s in samples]))
    full = model.read_loop_batch(memories, samples, max_new_tokens=1, collect_rounds=True)
    # 在首次选块后截断，停机点的概率必须沿用已保存值。
    details = [{
        "adaptive_expand_expansions": list(row["expansions"][:1]),
        "adaptive_expand_halt_probs": [row["halt_probs"][0], prob],
        "adaptive_expand_ecr": row["answers"][1][1],
    } for row, prob in zip(full, (0.9, 0.9, 1.0), strict=True)]
    rows = qa_replay.extend_stopped_batch(model, batch, memories, details)
    for i, (row, expected) in enumerate(zip(rows[:2], full[:2], strict=True)):
        assert row["index"] == i
        assert row["expansions"] == list(expected["expansions"])
        assert row["halt_probs"] == pytest.approx([expected["halt_probs"][0], 0.9, *expected["halt_probs"][2:]])
        assert row["extra_ecr"] == [ecr for _, ecr in expected["answers"][2:]]
        assert row["stop_reason"] == expected["stop_reason"]
    assert rows[2]["stop_reason"] == ("no_selection" if budget == 1 else "m9")
    assert not rows[2]["extra_ecr"]
    details[1]["adaptive_expand_ecr"] = 0.0
    with pytest.raises(ValueError, match="original ECR differs for question 1"):
        qa_replay.extend_stopped_batch(model, batch, memories, details)


@pytest.mark.parametrize("mode", ("s_independent", "s_chain"))
def test_stage_a_context_checkpoint_gradients(mode):
    # eval 保留梯度，同时关闭训练时的激活保留预算，让小样本也实际触发重算。
    model = tiny_model("stage_a").eval()
    _set_modes(model, None, mode)
    sample = dict(tiny_sample(), expanded=(0, 2))
    params = [model.m4.mem_start, model.m4.fine_start, model.m4.fine_end, *model.module_parameters()["m5"]]
    results = []
    for enabled in (False, True):
        model.config = replace(model.config, compute=replace(model.config.compute, gradient_checkpointing=enabled))
        widths = []
        with model.decoder.layers[0].self_attn.k_proj.register_forward_pre_hook(
            lambda _, args: widths.append(args[0].size(1))
        ):
            loss = model.forward_stage_a(sample)
            grads = torch.autograd.grad(loss, params)
        assert widths.count(14) == 1 + int(enabled)  # 两个各含 5 个词元、2 个边界的原文块
        assert all(g.norm() > 0 for g in grads[:3]) and any(g.norm() > 0 for g in grads[3:])
        results.append((loss.detach(), grads))
    torch.testing.assert_close(*results, rtol=0, atol=0)


def test_chain_checkpoint_backpropagates_through_kept_prefix():
    model = tiny_model("stage_a").eval()
    _set_modes(model, None, "s_chain")
    sample = tiny_sample()
    memory = model.prefill_memory(sample["chunks"], sample["system_ids"], skip_chunks=(0,))
    model._prefill_expanded(memory, [0])
    fixed = (*memory.system_kv[0][0], *memory.expanded_kv[0][0])
    model._prefill_expanded(memory, [0, 2])
    # 只用新增块的深层 V 构造损失，排除作答后缀直接读取 S 和已保留原文块的路径。
    for grad in torch.autograd.grad(memory.expanded_kv[2][-1][1].sum(), fixed):
        assert grad.isfinite().all() and grad.norm() > 0


def _check_reader_gradients(model, loss):
    assert torch.isfinite(loss)
    loss.backward()
    groups = model.module_parameters()
    for name in ("m5", "m6", "m7", "m8", "m9"):
        grads = [p.grad for p in groups[name]]
        assert all(g is not None and g.isfinite().all() for g in grads), name
        assert any(g.count_nonzero() for g in grads), name


@pytest.mark.parametrize("loop", ("independent", "s_independent", "s_chain"))
@pytest.mark.parametrize("limit", (None, 2))
def test_online_chain_teacher_trajectory(loop, limit):
    model = tiny_model("stage_b", expansion=ExpansionConfig(max_total_expanded=limit))
    training = load_config(
        "configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json"
    ).training
    model.config = replace(model.config, training=training)
    _set_modes(model, loop, "s_chain")
    sample = dict(tiny_sample(), evidence=(0, 1, 2))
    metrics, fine = {}, []

    def observe_fine(_, args, keys):
        # 本例中只有原文块的长度达到 7。记录真实预填顺序，提前预填教师证据会多出一次投影。
        if keys.size(1) >= 7:
            fine.append((keys.size(1), keys.requires_grad))

    with model.decoder.layers[0].self_attn.k_proj.register_forward_hook(observe_fine):
        loss = model(sample, metrics)
    count = limit or len(sample["evidence"])
    if loop == "s_chain":
        # 达到展开预算时仍有剩余证据，先尝试决策，发现无合法动作后再重建整条链。
        expected = [(7, False)] * 2
    else:
        expected = [(7, True), (7, False)] * (count - 1) + [(7, True)]
    assert fine == [*expected, (7 * count, True)]
    assert len(metrics["quality"]) == count + 1
    torch.testing.assert_close(metrics["quality"][-1], (-metrics["ans_loss"] / len(sample["answer_ids"])).exp())
    _check_reader_gradients(model, loss)


@pytest.mark.parametrize("stage", ("stage_b", "stage_c"))
def test_online_chain_gradients(stage):
    model = tiny_model(stage, expansion=ExpansionConfig(max_rounds=3, halt_threshold=1.0))
    _set_modes(model, "s_chain", "s_chain")
    sample = tiny_sample(5)
    loss = model(sample)
    _check_reader_gradients(model, loss)
    if stage == "stage_c":
        for param in (model.m4.mem_start, model.m4.fine_start, model.m4.fine_end):
            assert param.grad.isfinite().all() and param.grad.norm() > 0
        assert any(p.grad.norm() > 0 for p in model.m3.parameters())


def _fine_qa_args(tmp_path, local_model, qa_data, stage, training=None):
    base, tokenizer, backbone = local_model
    config = replace(
        base, stage=stage, model=local_model_config(stage, base.model.encoding), training=training,
    )
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer)
    if stage == "stage_b":
        with torch.no_grad():
            model.m9.head.bias.fill_(-20)
    path = TrainingEngine(model, "cpu").save_checkpoint(tmp_path / stage / "train")
    return [
        "--checkpoint", str(path), "--data", qa_data, "--device", "cpu",
        "--max-new-tokens", "2", "--no-llm-as-judge",
    ]


def test_qa_stage_b_checkpoint_9_fine_prefill(tmp_path, local_model, qa_data):
    training = load_config(f"{test_p1_router.STAGE_B}.json").training
    args = _fine_qa_args(tmp_path, local_model, qa_data, "stage_b", training)
    path = args[args.index("--checkpoint") + 1]
    state = torch.load(path, map_location="cpu", weights_only=False)
    # 按 #9 的 state.pt 保留 loo_temperature，省略路由和原文块预填的六个选项。
    model = state["config"]["model"]
    expansion = model["expansion"]
    objective = state["config"]["training"]["objective"]
    assert objective["halt_supervision"] == "continuous_gain"
    assert objective["loo_temperature"] == 1.0
    del model["fine_prefill_loop"], model["fine_prefill_answer"]
    del expansion["router_aggregation"], expansion["router_rel_threshold"]
    del objective["router_loss"], objective["router_teacher_order"]
    torch.save(state, path)

    output = qa.main([*args, "--fine-prefill-loop", "independent", "--fine-prefill-answer", "s_chain"])
    summary = json.loads((output / "summary.json").read_text())
    detail, = read_rows(output / "details.jsonl")
    assert summary["overall"]["samples"] == 1
    assert detail["adaptive_expand_expansions"]
    assert summary["config"]["halt_supervision"] == "continuous_gain"
    for name, value in (("fine_prefill_loop", "independent"), ("fine_prefill_answer", "s_chain")):
        assert summary["inputs"][name] == summary["config"][name] == value
    canonical = config_to_dict(qa_replay.checkpoint_config(summary))
    assert canonical["model"]["fine_prefill_loop"] == "independent"
    assert canonical["model"]["fine_prefill_answer"] == "s_chain"
    assert canonical["model"]["expansion"] == {
        **expansion, "router_aggregation": "linear_mass", "router_rel_threshold": None,
    }
    assert canonical["training"]["objective"] == {
        **objective, "router_loss": "kl", "router_teacher_order": "evidence",
    }


@pytest.mark.parametrize(("options", "output_id"), [
    ("", "musique-dev-ext"),
    ("--fine-prefill-loop s_chain --fine-prefill-answer s_chain", "musique-dev-ext_pf-s-chain"),
    ("--fine-prefill-loop independent --fine-prefill-answer s_chain", "musique-dev-ext_pf-indep_s-chain"),
    ("--fine-prefill-loop s_independent", "musique-dev-ext_pf-loop-s-indep"),
    ("--fine-prefill-answer s_chain", "musique-dev-ext_pf-ans-s-chain"),
    ("--router-rel-threshold 0.2", "musique-dev-ext_rel020"),
    ("--router-rel-threshold 0.05", "musique-dev-ext_rel005"),
    ("--router-rel-threshold 0.5", "musique-dev-ext_rel050"),
    ("--router-rel-threshold 1.0", "musique-dev-ext_rel100"),
    ("--router-rel-threshold 0.125", "musique-dev-ext_rel0p125"),
    (
        "--fine-prefill-loop independent --fine-prefill-answer s_chain --router-rel-threshold 0.2",
        "musique-dev-ext_rel020_pf-indep_s-chain",
    ),
    ("--router-rel-threshold 0.2 --halting-grid", "musique-dev-ext_rel020_halting_grid"),
    ("--fine-prefill-answer s_chain --compare-halting", "musique-dev-ext_pf-ans-s-chain_halting"),
    ("--output-id musique-dev-ext_rel020 --router-rel-threshold 0.2", "musique-dev-ext_rel020"),
    ("--output-id custom --fine-prefill-answer s_chain --router-rel-threshold 0.5", "custom"),
    ("--output-id custom --fine-prefill-answer s_chain --halting-grid", "custom_halting_grid"),
    ("--output-id custom --router-rel-threshold 0.2 --compare-halting", "custom_halting"),
])
def test_qa_condition_output_id(tmp_path, local_model, qa_data, options, output_id):
    data = tmp_path / "musique-dev-ext/dev.jsonl"
    data.parent.mkdir()
    Path(qa_data).rename(data)
    args = _fine_qa_args(tmp_path, local_model, str(data), "stage_b")
    output = qa.main([*args, *options.split()])
    summary = json.loads((output / "summary.json").read_text())
    assert output.name == summary["output_id"] == output_id
    assert summary["inputs"]["dataset_id"] == "musique-dev-ext"


@pytest.mark.parametrize("legacy_summary", [False, True])
def test_qa_fine_prefill_overrides_and_replay(tmp_path, local_model, qa_data, legacy_summary):
    args = _fine_qa_args(tmp_path, local_model, qa_data, "stage_b")
    output = qa.main([*args, "--fine-prefill-loop", "s_independent", "--fine-prefill-answer", "s_chain"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["inputs"]["dataset_id"] == "musique"
    if legacy_summary:
        del summary["inputs"]["dataset_id"]
    details = read_rows(output / "details.jsonl")
    config = qa_replay.checkpoint_config(summary)
    assert details[0]["adaptive_expand_expansions"]
    for name, mode in (("fine_prefill_loop", "s_independent"), ("fine_prefill_answer", "s_chain")):
        assert summary["inputs"][name] == summary["config"][name] == getattr(config.model, name) == mode
    with torch.inference_mode():
        (model, tokenizer, batch, memories), = qa_replay.replay_batches(summary, details, {0}, 1, torch.device("cpu"))
        assert model.config == config
        replay, = qa._evaluate_qa_batch(model, tokenizer, batch, 2, prepared=memories)
        assert json.loads(json.dumps(replay)) == details[0]

    for name in ("fine_prefill_loop", "fine_prefill_answer"):
        del summary["inputs"][name]
        with pytest.raises(ValueError, match="differ"):
            qa_replay.checkpoint_config(summary)
        del summary["config"][name]
    legacy = qa_replay.checkpoint_config(summary)
    assert legacy.model.fine_prefill_loop == legacy.model.fine_prefill_answer == "independent"


@pytest.mark.parametrize("stage", ["stage0", "stage_a"])
def test_qa_rejects_invalid_fine_prefill_loop(tmp_path, local_model, qa_data, stage):
    args = _fine_qa_args(tmp_path, local_model, qa_data, stage)
    with pytest.raises(ValueError, match="fine_prefill_loop"):
        qa.main([*args, "--fine-prefill-loop", "s_chain"])


@pytest.mark.parametrize("stage", ["stage0", "stage_a"])
def test_qa_summary_without_loop(tmp_path, local_model, qa_data, stage):
    args = _fine_qa_args(tmp_path, local_model, qa_data, stage)
    options = ["--fine-prefill-answer", "s_chain"] if stage == "stage_a" else []
    output = qa.main([*args, *options])
    summary = json.loads((output / "summary.json").read_text())
    expected = {"fine_prefill_answer": "s_chain"} if stage == "stage_a" else {}
    for section in ("inputs", "config"):
        assert {k: v for k, v in summary[section].items() if k.startswith("fine_prefill_")} == expected
    assert qa_replay.checkpoint_config(summary).model.fine_prefill_answer == expected.get("fine_prefill_answer")
