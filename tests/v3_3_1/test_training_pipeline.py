"""本地微型 Qwen3 跑通数据准备、阶段切换和断点恢复。"""

from collections import Counter
from dataclasses import replace
from hashlib import blake2b
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from tensordict import TensorDict
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import DynamicCache, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from benchmarks.qa_extension import BM25, paragraph_text
from latent_working_memory.v3_3_1 import (
    STAGES,
    AdapterLoraConfig,
    ComputeConfig,
    EncodingConfig,
    ExpansionConfig,
    ExperimentConfig,
    MemoryCoupledLatentLoopModel,
    ModelConfig,
    ModelLoraConfig,
    OptimizerConfig,
    SchedulerConfig,
    Stage0ObjectiveConfig,
    SwanLabConfig,
    TrainingConfig,
    TrainingDataConfig,
    TrainingEngine,
    TrainingLoopConfig,
    WrappingConfig,
    config_from_dict,
    config_to_dict,
    load_config,
    save_config,
)
from latent_working_memory.v3_3_1.chunking import Chunk
from latent_working_memory.v3_3_1.preparation.loo import attribute_sample, run_loo
from latent_working_memory.v3_3_1.preparation.stage0 import build_stage0
from latent_working_memory.v3_3_1.preparation.qa_pool import build_qa_pool
from latent_working_memory.v3_3_1.training.balancing import sample_work
from latent_working_memory.v3_3_1.training.data import MixedSampleCursor
from latent_working_memory.v3_3_1.training.pools import SamplePool
from latent_working_memory.v3_3_1.training.dev import validate
from latent_working_memory.v3_3_1.training.run import _c1_config, _dat_config
from latent_working_memory.v3_3_1.training.samples import chat_prompt, memory_prompt, ntp_span_indices
from latent_working_memory.v3_3_1.training.schedule import context_cap, stage_b_schedule, validation_caps
from latent_working_memory.v3_3_1.training.tracking import resolve_swanlab_group, resolve_swanlab_tags
from latent_working_memory.v3_3_1.training.train import train


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def gain_row(index, identifier, *, probability=0.8, gain=0.05):
    zero_ll = math.log(probability)
    return {
        "index": index, "id": str(identifier), "zero_expand_ll": zero_ll,
        "gold_expand_ll": zero_ll + gain, "expand_gain": gain,
    }


def local_model_config(stage, encoding, **wrapping):
    return ModelConfig.for_stage(
        stage,
        encoding=encoding,
        wrapping=WrappingConfig.for_stage(stage, **wrapping),
        lora=ModelLoraConfig(
            encoder=AdapterLoraConfig(rank=2),
            decoder=AdapterLoraConfig(rank=2, dropout=0.05) if stage != "stage0" else None,
        ),
    )


@pytest.fixture
def local_model(tmp_path):
    folder = tmp_path / "qwen"
    vocab = {
        token: i
        for i, token in enumerate(["<unk>", "<eos>", *sorted(pre_tokenizers.ByteLevel.alphabet())])
    }
    backend = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>"
    )
    tokenizer.save_pretrained(folder)
    torch.manual_seed(8)
    teacher = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=1, pad_token_id=1,
        attn_implementation="sdpa",
    )).eval()
    teacher.save_pretrained(folder)
    config = ExperimentConfig(
        model_name_or_path=str(folder),
        model=local_model_config("stage0", EncodingConfig(max_chunk_tokens=32, num_coarse_tokens=2)),
        compute=ComputeConfig(dtype="float32", attention_implementation="sdpa"),
    )
    return config, tokenizer, teacher


@pytest.mark.parametrize("strategy", ["random", "mixed"])
def test_dat_reuses_baseline_plans_and_pairs_checkpoints(tmp_path, strategy):
    base = Path("configs/v3_3_1")
    a = load_config(base / "stage_a/cr8_mean-pool_r64_bs64_s1500.json")
    b = load_config(base / "stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json")
    plan = tmp_path / "plan/config.json"
    plan.parent.mkdir()
    save_config(a, plan)
    with pytest.raises(ValueError, match="DAT Stage A"):
        _dat_config(None, tmp_path, 4)
    with pytest.raises(ValueError, match="global batch 64"):
        _dat_config(strategy, None, 4)
    with pytest.raises(ValueError, match="dat_strategy"):
        replace(a.training.objective, dat_strategy="adaptive")

    dat_a, tag_a = _dat_config(strategy, None, 2)
    save_config(dat_a, plan)
    with pytest.raises(ValueError, match="global batch 64"):
        _dat_config(None, tmp_path, 2)
    dat_b, tag_b = _dat_config(None, tmp_path, 4)
    assert tag_a == tag_b == strategy
    expected_a, expected_b = map(config_to_dict, (a, b))
    expected_a["compute"]["max_cached_expanded"] = 8
    expected_a["training"]["run"]["init_checkpoint"] = (
        "artifacts/v3-3-1/mean-pool_cr8-r64-bs64-s1250_stage0_20261207"
        "/train/checkpoints/global_step_1250/state.pt"
    )
    expected_a["training"]["objective"]["dat_strategy"] = strategy
    expected_b["compute"]["encode_batch_size"] = 80
    expected_b["training"]["run"]["init_checkpoint"] = str(
        tmp_path / "train/checkpoints/global_step_1500/state.pt"
    )
    expected_b["training"]["swanlab"]["tags"] = [f"dat:{strategy}"]
    for config, expected in ((dat_a, expected_a), (dat_b, expected_b)):
        assert config_to_dict(config) == expected
        assert config_from_dict(expected) == config
    assert resolve_swanlab_group(dat_a) == "inplace-loop_stage-a"
    assert resolve_swanlab_group(dat_b) == "inplace-loop_stage-b"
    assert resolve_swanlab_tags(dat_a) == ["pooling:mean-pool", f"dat:{strategy}", "fine-prefill:indep"]
    assert resolve_swanlab_tags(dat_b) == [
        "pooling:mean-pool", f"dat:{strategy}", "halt:cont-gain", "router:linear-kl", "fine-prefill:indep",
    ]


def test_c1_reuses_continuous_dense_hard_plan(tmp_path):
    original = load_config(
        "configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard_continuous-gain.json"
    )
    # 正式四卡运行和双卡模板的编码批宽、累积次数不同。
    training = original.training
    source = replace(
        original, compute=replace(original.compute, encode_batch_size=80),
        training=replace(
            training, loop=replace(training.loop, gradient_accumulation_steps=16),
            run=replace(training.run, run_id="dense", init_checkpoint="b/global_step_1600/state.pt"),
            swanlab=replace(training.swanlab, tags=("comp-grad:dense", "study:c1")),
        ),
    )
    (tmp_path / "plan").mkdir()
    (tmp_path / "train").mkdir()
    save_config(source, tmp_path / "plan/config.json")
    (tmp_path / "train/status.json").write_text('{"command":["--nproc-per-node=4"]}')
    with pytest.raises(ValueError, match="same number of GPUs"):
        _c1_config(tmp_path, 2)
    c1 = _c1_config(tmp_path, 4)
    expected = config_to_dict(source)
    expected["training"]["run"]["run_id"] = None
    expected["training"]["objective"]["attribution_control"] = "c1_frozen_comp"
    expected["training"]["swanlab"]["tags"] = ["study:c1"]
    assert config_to_dict(c1) == expected
    assert config_from_dict(expected) == c1
    assert resolve_swanlab_group(c1) == "inplace-loop_stage-c"
    assert resolve_swanlab_tags(c1) == [
        "halt:cont-gain", "router:linear-kl", "ans-view:hard", "fine-prefill:indep",
        "comp-grad:frozen", "study:c1",
    ]
    assert not c1.training.objective.use_grad_cache and not c1.training.objective.use_soft_gate


def test_continuous_c1_matches_reader_gradients_before_clipping(local_model):
    base, _, _ = local_model
    config = load_config(
        "configs/v3_3_1/stage_c/cr8_mean-pool_r64_bs64_s1000_dense-hard_continuous-gain.json"
    )
    config = replace(
        config, model_name_or_path=base.model_name_or_path, compute=base.compute,
        model=local_model_config("stage_c", base.model.encoding),
    )
    sample = dict(
        kind="qa_collab", chunks=[Chunk((i, i + 1, i + 2)) for i in range(6, 11)],
        system_ids=(1, 2), question_ids=(3, 4), answer_ids=(5, 1), evidence=(0, 1),
    )
    readers = {"m4", "m5", "m6", "m7", "m8", "m9"}
    results = []
    for control in ("dense_hard", "c1_frozen_comp"):
        objective = replace(config.training.objective, attribution_control=control)
        torch.manual_seed(config.seed)
        model = MemoryCoupledLatentLoopModel(
            replace(config, training=replace(config.training, objective=objective)), device="cpu",
        )
        engine = TrainingEngine(model)
        losses = [
            engine.backward_stage_c(sample | changes)
            for changes in ({"self_expand": False}, {"self_expand": True},
                            {"kind": "zero_expand_reg"}, {"kind": "general_instruct"})
        ]
        groups = model.module_parameters()
        rates = {g["name"]: g["lr"] for g in engine.optimizer.param_groups}
        if control == "c1_frozen_comp":
            assert rates.keys() == readers
            assert all(not p.requires_grad and p.grad is None
                       for name in ("m1", "m2", "m3") for p in groups[name])
        else:
            assert any(p.grad is not None for p in groups["m1"])
        gradients = {name: [p.grad for p in groups[name]] for name in readers}
        assert all(any(g is not None for g in grads) for grads in gradients.values())
        results.append((losses, gradients, {k: rates[k] for k in readers}, torch.get_rng_state()))
    torch.testing.assert_close(*results)


def test_training_pipeline(tmp_path, local_model, monkeypatch):
    config, tokenizer, _ = local_model
    lm = dict(paragraphs=["First short paragraph.", "Another paragraph.", "The last paragraph."],
              source="fineweb", title="")
    qa = dict(
        source="musique", question="Which river?", answer="Nile", native_paragraph_count=2,
        paragraphs=[
            {"title": "Map", "text": "A bridge."},
            {"title": "River", "text": "Nile."},
            # 留出一个完整块的间隔，使验证能够实际测量桥接跳。
            {"title": "Archive", "text": "A catalog of monuments and towns."},
        ],
    )
    paths = {}
    for split in ("train", "dev"):
        for pool, rows in {
            "lm": [lm],
            "qa": [
                {**qa, "supporting_indices": [0, 1], "hop_order": [1, 0]},
                {**qa, "supporting_indices": [0], "hop_order": [0]},
            ],
            "instruct": [{"question": "Say A.", "answer": "A"}],
        }.items():
            records = [
                {**row, "split": split, "id": f"{split}-{pool}-{i}"} for i, row in enumerate(rows)
            ]
            paths[("" if split == "train" else "dev_") + pool + "_path"] = write_rows(
                tmp_path / f"{split}-{pool}.jsonl", records
            )
    gain_paths = {
        ("" if split == "train" else "dev_") + "qa_gain_path": write_rows(
            tmp_path / f"{split}-gain.jsonl", [
                gain_row(0, f"{split}-qa-0", gain=0.2), gain_row(1, f"{split}-qa-1"),
            ],
        )
        for split in ("train", "dev")
    }
    loop = TrainingLoopConfig(
        total_steps=3, gradient_accumulation_steps=3, dev_every=2, save_every=1, save_total_limit=2,
    )
    scheduler = SchedulerConfig(warmup_steps=0)
    swanlab = SwanLabConfig(tracking=False)
    base = replace(
        config,
        training=TrainingConfig.for_stage(
            "stage0",
            data=TrainingDataConfig(lm_path=paths["lm_path"], dev_lm_path=paths["dev_lm_path"]),
            objective=Stage0ObjectiveConfig(proj_warmup_steps=1),
            loop=loop,
            optimizer=OptimizerConfig.for_stage(
                "stage0", warmup_module_lr=0.0006, wrapping_lr=0.0003,
                beta1=0.8, beta2=0.9, adam_epsilon=1e-7, weight_decay=0.02,
            ),
            scheduler=scheduler,
            swanlab=swanlab,
        ),
    )

    def plan(name, config):
        directory = tmp_path / name / "plan"
        directory.mkdir(parents=True)
        save_config(config, directory / "config.json")
        return directory

    s0 = plan("interrupted", base)
    dst = s0.parent / "train"
    save = TrainingEngine.save_checkpoint

    def interrupt(engine, output_dir, cursor_state):
        path = save(engine, output_dir, cursor_state)
        assert engine.completed_steps == 1
        assert not any(p.requires_grad for p in engine.model.module_parameters()["m1"])
        assert engine.scheduler.base_lrs == [0.0006, 0.0006]
        wrapping = engine.model.m4
        assert {name for name, p in wrapping.named_parameters() if p.requires_grad} == {
            "mem_start", "mem_end",
        }
        raise InterruptedError(path)

    with monkeypatch.context() as patch:
        patch.setattr(TrainingEngine, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            train(s0, "cpu")
    # A worker may have logged a subsequent step when interrupted between checkpoint commits.
    with (dst / "metrics.jsonl").open("ab") as stream:
        stream.write(b'{"step":2,"train/loss":99}\n{"step":')
    reference = train(plan("reference", base), "cpu")
    first_checkpoint = dst / "checkpoints/global_step_1/state.pt"
    resumed = train(s0, "cpu", resume=True, checkpoint=first_checkpoint)

    def read(p):
        return torch.load(p, map_location="cpu", weights_only=False)

    uninterrupted = read(reference["checkpoint"])
    weights = uninterrupted["model"]
    state = read(resumed["checkpoint"])
    assert all(torch.equal(value, state["model"][name]) for name, value in weights.items())
    assert state["cursor_state"] == uninterrupted["cursor_state"]
    assert not first_checkpoint.exists()
    assert {p.name for p in first_checkpoint.parents[1].iterdir()} == {
        "global_step_2", "global_step_3",
    }
    phase2 = read(dst / "checkpoints/global_step_2/state.pt")["optimizer"]
    groups = {group["name"]: group for group in phase2["param_groups"]}
    assert groups["m1"]["initial_lr"] == 0.0001
    assert groups["m4"]["initial_lr"] == 0.0003
    assert len(groups["m4"]["params"]) == 2
    assert groups["m4"]["betas"] == (0.8, 0.9)
    assert groups["m4"]["eps"] == 1e-7
    assert groups["m4"]["weight_decay"] == 0.02
    assert all(moment["step"].item() == 1 for moment in phase2["state"].values())
    metrics_rows = read_rows(dst / "metrics.jsonl")
    assert [r["train/stage0_phase"] for r in metrics_rows] == [1, 2, 2]
    for row in metrics_rows:
        split_keys = {"train/ntp_loss", "train/ae_loss"} & set(row)
        assert split_keys
        assert all(isinstance(row[k], float) and math.isfinite(row[k]) for k in split_keys)
    assert train(s0, "cpu", resume=True, checkpoint=resumed["checkpoint"]) == resumed

    checkpoints = {"stage0": resumed["checkpoint"]}
    for stage, previous in (("stage_a", "stage0"), ("stage_b", "stage_a"),
                            ("stage_b_explicit", "stage_a"), ("stage_c", "stage_b")):
        cfg = replace(
            base,
            stage=stage,
            model=local_model_config(stage, base.model.encoding, num_sink_tokens=4),
            training=TrainingConfig.for_stage(
                stage,
                data=TrainingDataConfig.for_stage(
                    stage, **(paths if stage == "stage_a" else paths | gain_paths),
                ),
                loop=replace(loop, total_steps=2, gradient_accumulation_steps=4),
                scheduler=scheduler,
                swanlab=swanlab,
            ),
        )
        directory = plan(stage, cfg)
        cursor = MixedSampleCursor(cfg, tokenizer)
        kinds = {s["kind"] for batch in cursor.next_step() for s in batch}
        assert kinds == {"qa_collab", "zero_expand_reg", "general_instruct"}
        result = train(directory, "cpu", init_checkpoint=checkpoints[previous])
        checkpoints[stage] = result["checkpoint"]
    metrics = read_rows(tmp_path / "stage_c/train/metrics.jsonl")
    assert [r["train/gate_temperature"] for r in metrics] == pytest.approx([1.0, 0.4])
    assert "dev/loss" not in metrics[0]
    expected = {
        "train/ans_loss", "train/route_loss", "train/halt_loss", "train/reg_loss",
        "write/coarse_effective_rank", "write/inter_chunk_cos", "route/recall_at_1",
        "route/recall_at_k", "route/hop1_recall_at_k", "route/bridge_recall_at_k",
        "halt/no_expand_r0_rate", "halt/need_expand_r0_rate", "halt/avg_rounds",
        "read/ecr", "read/zero_expand_coarse_acc",
        "read/uncompressed_instruct_acc", "dev/loss", "dev/em", "dev/f1",
    }
    assert expected <= metrics[-1].keys()


def test_validation_and_next_update_use_their_own_context_budgets():
    loop = TrainingLoopConfig(total_steps=2)
    config = ExperimentConfig(training=TrainingConfig.for_stage(
        "stage0", loop=loop, objective=Stage0ObjectiveConfig(proj_warmup_steps=1),
    ))
    assert validation_caps(config, 1) == (None, 4096)
    assert context_cap(config, 1) == 8192
    # 即使试训短于课程档数，Stage A 验证也使用最后一档。
    config = ExperimentConfig(stage="stage_a", training=TrainingConfig.for_stage("stage_a", loop=loop))
    assert context_cap(config, 1) == 16384
    assert validation_caps(config, 1) == (32768, 8192)


def test_stage0_cursor_tracks_supervised_tokens(tmp_path, local_model):
    config, tokenizer, _ = local_model
    lm_path = write_rows(tmp_path / "lm.jsonl", [
        {"id": "lm", "source": "fineweb", "split": "train", "paragraphs": ["A separate paragraph."] * 8},
    ])
    config = replace(config, training=TrainingConfig.for_stage(
        "stage0", data=TrainingDataConfig(lm_path=lm_path),
    ))
    cursor = MixedSampleCursor(config, tokenizer)
    counts = Counter()
    share = 1 - config.training.objective.ntp_token_share
    try:
        for _ in range(8):
            for batch in cursor.next_step():
                for sample in batch:
                    chunks = sample["chunks"]
                    if sample["kind"] == "ntp":
                        _, spans = ntp_span_indices(chunks, sample["spans"])
                        counts["ntp"] += sum(len(chunk.token_ids) for start, end in spans for chunk in chunks[start:end])
                    else:
                        assert sample["answer_ids"][-1] == tokenizer.eos_token_id
                        counts["ae"] += sum(len(chunk.token_ids) for chunk in chunks) + 1
                    assert counts["ae"] <= share * counts.total()
            assert cursor.tokens == counts
        assert counts.keys() == {"ntp", "ae"}
    finally:
        cursor.close()


@pytest.mark.parametrize("mask_type,encoder_tokens", [("chunk_independent", 21), ("chunk_contextualized", 24)])
def test_stage0_work_counts_spans_and_wrappers(mask_type, encoder_tokens):
    config = ExperimentConfig(
        model=ModelConfig.for_stage(
            "stage0",
            encoding=EncodingConfig(mask_type=mask_type, num_coarse_tokens=2, pooling_type="gist"),
            wrapping=WrappingConfig.for_stage("stage0", wrap_coarse=True),
        ),
        compute=ComputeConfig(gradient_checkpointing=False),
    )
    model = SimpleNamespace(
        config=config, stage0_phase=1, stage0_token_count=MemoryCoupledLatentLoopModel.stage0_token_count,
    )
    chunks = [Chunk((3,) * count) for count in (2, 5, 7, 4, 9)]
    ntp = {"kind": "ntp", "chunks": chunks, "spans": ((2, 1), (1, 1))}
    # The encoder reads three compressed chunks and, with context, also the first raw span.
    assert sample_work(model, ntp) == 2 * (encoder_tokens + 3 * 4 + 2 * 2 + 16)
    ae = {"kind": "ae", "chunks": chunks[:1], "system_ids": [1, 2], "question_ids": [3], "answer_ids": [4, 5]}
    assert sample_work(model, ae) == 2 * (4 + 4 + 2 + 2 + 1 + 2)
    model.config = ExperimentConfig(stage="stage_a")
    assert sample_work(model, ae) == 2 + 2 + 1 + 2


def test_stage0_split_loss_metrics():
    scale = torch.nn.Parameter(torch.tensor(1.0))
    chunks_a = [Chunk((1,) * 4), Chunk((2,) * 10)]
    chunks_b = [Chunk((1,) * 5), Chunk((2,) * 20)]
    ntp1 = {"kind": "ntp", "chunks": chunks_a, "spans": ((1, 1),), "target_loss": 2.0}
    ntp2 = {"kind": "ntp", "chunks": chunks_b, "spans": ((1, 1),), "target_loss": 1.4}
    ae1 = {"kind": "ae", "chunks": chunks_a[:1], "answer_ids": [1, 2, 3, 4, 5, 6], "target_loss": 0.5}

    class _MockModel:
        stage0_phase = 2
        stage0_token_count = staticmethod(MemoryCoupledLatentLoopModel.stage0_token_count)

        def __call__(self, sample, components=None):
            return scale * sample["target_loss"]

    engine = SimpleNamespace(
        config=ExperimentConfig(stage="stage0"),
        device=torch.device("cpu"),
        world_size=1,
        rank=0,
        completed_steps=0,
        model=_MockModel(),
    )
    mixed = TensorDict({}, batch_size=[])
    mixed.set_non_tensor("microbatches", [[ntp1], [ntp2], [ae1]])
    out = TrainingEngine.forward_backward_batch(engine, mixed)["metrics"]
    assert out["ntp_loss"] == pytest.approx((10 * 2.0 + 20 * 1.4) / 30)
    assert out["ae_loss"] == pytest.approx(0.5)
    assert out["loss"] == pytest.approx((10 * 2.0 + 20 * 1.4 + 6 * 0.5) / 36)
    assert engine._normalizer == 36
    assert scale.grad.item() == pytest.approx(10 * 2.0 + 20 * 1.4 + 6 * 0.5)

    single = TensorDict({}, batch_size=[])
    single.set_non_tensor("microbatches", [[ntp1]])
    only_ntp = TrainingEngine.forward_backward_batch(engine, single, forward_only=True)["metrics"]
    assert only_ntp["ntp_loss"] == pytest.approx(2.0)
    assert "ae_loss" not in only_ntp


def test_stage_a_zero_expand_uses_lm_and_contextual_instruct(tmp_path, local_model):
    base, tokenizer, _ = local_model
    instruct = {
        "split": "train", "question": "Which river?", "answer": "Nile",
        "context": "The route follows a bridge over the Nile.",
    }
    qa = {
        "split": "train", "question": "What is on the map?", "answer": "A bridge",
        "paragraphs": [{"title": "Map", "text": "A bridge."}], "supporting_indices": [0],
    }
    paths = {
        "lm_path": write_rows(tmp_path / "lm.jsonl", [
            {"split": "train", "paragraphs": ["A river flows past the village. " * 3]},
        ]),
        "qa_path": write_rows(tmp_path / "qa.jsonl", [qa]),
        "instruct_path": write_rows(tmp_path / "instruct.jsonl", [
            {"split": "train", "question": "Say A.", "answer": "A"}, instruct,
        ]),
    }
    loop = TrainingLoopConfig(total_steps=4, gradient_accumulation_steps=8)
    config = replace(
        base, stage="stage_a", model=local_model_config("stage_a", base.model.encoding),
        training=TrainingConfig.for_stage(
            "stage_a", data=TrainingDataConfig.for_stage("stage_a", **paths), loop=loop,
        ),
    )
    global_cursor, *workers = [MixedSampleCursor(config, tokenizer) for _ in range(3)]
    try:
        assert global_cursor.order["instruct_ctx"] == [1]
        assert global_cursor.order["need_expand"] == [0]
        assert "no_expand" not in global_cursor.order
        zero_samples = {}
        for _ in range(loop.total_steps):
            expected = global_cursor.next_step(world_size=2)
            for rank, worker in enumerate(workers):
                assert worker.next_step(world_size=2, rank=rank) == [
                    [sample if i % 2 == rank else None for i, sample in enumerate(batch)]
                    for batch in expected
                ]
                assert worker.state_dict() == global_cursor.state_dict()
            zero_samples.update(
                (tuple(sample["question_ids"]), sample)
                for batch in expected for sample in batch if sample["kind"] == "zero_expand_reg"
            )
    finally:
        for cursor in (global_cursor, *workers):
            cursor.close()

    assert zero_samples.keys() == {
        tuple(memory_prompt(tokenizer, "Continue the passage.")["question_ids"]),
        tuple(chat_prompt(tokenizer, instruct["question"])["question_ids"]),
    }
    model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer).eval()
    with torch.no_grad():
        for sample in zero_samples.values():
            assert torch.isfinite(model.forward_stage_a(sample))


@pytest.mark.parametrize("stage", ["stage_b", "stage_b_explicit", "stage_c"])
def test_stage_bc_zero_expand_uses_lm_contextual_instruct_and_qa(tmp_path, local_model, stage):
    base, tokenizer, _ = local_model
    contextual = {"question": "Which city?", "answer": "Cairo", "context": "Cairo is on the Nile."}
    qa = {
        "id": "qa", "split": "train", "question": "Which river?", "answer": "Nile",
        "paragraphs": [{"title": "Map", "text": "Nile."}], "supporting_indices": [0],
    }
    paths = {
        "lm_path": write_rows(tmp_path / "lm.jsonl", [
            {"split": "train", "paragraphs": ["A river flows past the village. " * 3]},
        ]),
        "qa_path": write_rows(tmp_path / "qa.jsonl", [qa]),
        "qa_gain_path": write_rows(tmp_path / "gain.jsonl", [gain_row(0, qa["id"])]),
        "instruct_path": write_rows(tmp_path / "instruct.jsonl", [
            {"split": "train", "question": "Say A.", "answer": "A"},
            {"split": "train", **contextual},
        ]),
    }
    config = replace(
        base, stage=stage, model=local_model_config(stage, base.model.encoding),
        training=TrainingConfig.for_stage(stage, data=TrainingDataConfig.for_stage(stage, **paths)),
    )
    cursor = MixedSampleCursor(config, tokenizer)
    try:
        assert cursor.order["instruct_ctx"] == [1]
        counts = Counter()
        for _ in range(100):
            sample = cursor._sample("zero_expand_reg", 1024)
            assert sample["evidence"] == []
            counts[tuple(sample["question_ids"])] += 1
        lm = tuple(memory_prompt(tokenizer, "Continue the passage.")["question_ids"])
        instruct = tuple(chat_prompt(tokenizer, contextual["question"])["question_ids"])
        (qa_prefix,) = counts.keys() - {lm, instruct}
        assert counts[lm] == pytest.approx(50, abs=15)
        assert counts[instruct] == pytest.approx(25, abs=12)
        assert counts[qa_prefix] == pytest.approx(25, abs=12)
    finally:
        cursor.close()

    data = replace(config.training.data, qa_gain_path=None, lm_path=None)
    cursor = MixedSampleCursor(replace(config, training=replace(config.training, data=data)), tokenizer)
    try:
        assert cursor.order["need_expand"] == [0]
        assert "no_expand" not in cursor.order
        assert tuple(cursor._sample("zero_expand_reg", 1024)["question_ids"]) == instruct
    finally:
        cursor.close()


def test_validate_contextual_dev_instruct(tmp_path, local_model, monkeypatch):
    base, tokenizer, _ = local_model
    row = {"split": "dev", "context": "The bridge crosses the Nile.",
           "question": "Which river?", "answer": "Nile"}
    dev = tmp_path / "dev"
    dev.mkdir()
    data = TrainingDataConfig.for_stage(
        "stage_a", dev_instruct_path=write_rows(dev / "instruct.jsonl", [row]),
    )
    config = replace(
        base, stage="stage_a", model=local_model_config("stage_a", base.model.encoding),
        training=TrainingConfig.for_stage("stage_a", data=data),
    )
    model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer)

    def generate(input_ids, **kwargs):
        assert tokenizer.decode(input_ids[0]) == (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            f"{row['context']}\n\n{row['question']}<|im_end|>\n<|im_start|>assistant\n"
        )
        answer = tokenizer.encode(row["answer"], add_special_tokens=False)
        return torch.cat((input_ids, input_ids.new_tensor([answer])), dim=1)

    monkeypatch.setattr(model.backbone, "generate", generate)
    metrics = validate(model, completed_steps=1)
    assert metrics["read/uncompressed_instruct_acc"] == 1.0
    assert math.isfinite(metrics["dev/loss"])


def _assert_training_data_paths(data, qa_dataset=None):
    root = "data/v3-3-1"
    assert data.lm_path == f"{root}/lm/train.jsonl"
    assert data.dev_lm_path == f"{root}/lm/dev.jsonl"
    if qa_dataset is not None:
        assert data.qa_path == f"{root}/{qa_dataset}/train.jsonl"
        assert data.dev_qa_path == f"{root}/{qa_dataset}/dev.jsonl"
        assert data.instruct_path == f"{root}/instruct/train.jsonl"
        assert data.dev_instruct_path == f"{root}/instruct/dev.jsonl"


def test_stage_templates_round_trip():
    paths = sorted(Path("configs/v3_3_1").glob("*.json"))
    assert {path.stem for path in paths} == set(STAGES)
    wrapping_lrs = {"stage0": 2e-4, "stage_a": 5e-5, "stage_c": 2e-5}
    for path in paths:
        config = load_config(path)
        payload = config_to_dict(config)
        assert json.loads(path.read_text()) == payload
        assert tuple(payload) == (
            "stage", "seed", "model_name_or_path", "model", "compute", "training",
        )
        assert config_from_dict(payload) == config
        assert config.stage == path.stem and config.model.encoding.num_coarse_tokens == 16
        assert config.model.encoding.min_chunk_tokens == 448
        assert config.model.wrapping == WrappingConfig.for_stage(config.stage)
        assert config.model.expansion == ExpansionConfig.for_stage(config.stage)
        assert config.model.lora == ModelLoraConfig.for_stage(config.stage)
        assert config.training.optimizer.wrapping_lr == wrapping_lrs.get(path.stem)
        assert config.compute.gradient_checkpointing == ("encoder" if path.stem == "stage0" else True)
        assert config.training.data.max_dev_samples == (200 if path.stem == "stage0" else None)
        _assert_training_data_paths(
            config.training.data, None if config.stage == "stage0" else "multihop-gold-qa",
        )
        data, objective = payload["training"]["data"], payload["training"]["objective"]
        if config.stage in {"stage_b", "stage_b_explicit", "stage_c"}:
            assert data["qa_gain_path"] is data["dev_qa_gain_path"] is None
            assert objective["no_expand_min_prob"] == 0.75
            assert objective["no_expand_max_gain"] == 0.1
            if config.stage != "stage_c":
                assert objective["no_expand_ratio_b2"] == 0.15
                assert objective["no_expand_max_upsample"] == 2.0
        else:
            for field in ("qa_gain_path", "dev_qa_gain_path"):
                assert field not in data
                with pytest.raises(ValueError, match=field):
                    config_from_dict(payload | {"training": payload["training"] | {
                        "data": data | {field: "gain.jsonl"},
                    }})


def test_stage0_variant_templates_round_trip():
    paths = sorted(Path("configs/v3_3_1/stage0").glob("*.json"))
    assert {path.stem for path in paths} == {
        "cr8_gist",
        "cr8_gist_r64_bs64_s1250",
        "cr8_gist_r64_s5000",
        "cr8_mean-pool",
        "cr8_mean-pool_r64_bs64_s1250",
        "cr8_mean-pool_r64_s5000",
    }
    for path in paths:
        config = load_config(path)
        payload = config_to_dict(config)
        assert payload == json.loads(path.read_text())
        assert config_from_dict(payload) == config
        assert config.stage == "stage0"
        assert config.model.encoding.min_chunk_tokens == 448
        assert config.compute.gradient_checkpointing == "encoder"
        assert config.training.data.max_dev_samples == 200
        _assert_training_data_paths(config.training.data)
        if path.stem.endswith("_bs64_s1250"):
            assert config.training.loop.gradient_accumulation_steps == 32
            assert config.training.loop.total_steps == 1250
            assert config.training.objective.proj_warmup_steps == 100
            assert config.training.loop.dev_every == 125
            assert config.training.loop.save_every == 250
            assert config.training.optimizer.warmup_module_lr == 0.0008
            assert config.training.optimizer.encoder_lora_lr == 0.0002
            assert config.training.optimizer.encoder_module_lr == 0.0004
            assert config.training.optimizer.wrapping_lr == 0.0004


def test_stage_a_variant_templates_round_trip():
    paths = sorted(Path("configs/v3_3_1/stage_a").glob("*.json"))
    assert {path.stem for path in paths} == {
        "cr8_gist_r64_bs64_s1500",
        "cr8_gist_r64_s4000",
        "cr8_mean-pool_r64_bs64_s1500",
        "cr8_mean-pool_r64_s4000",
    }
    for path in paths:
        config = load_config(path)
        payload = config_to_dict(config)
        assert payload == json.loads(path.read_text())
        assert config_from_dict(payload) == config
        assert config.stage == "stage_a"
        assert config.model.encoding.min_chunk_tokens == 448
        assert config.compute.gradient_checkpointing is True
        assert config.training.data.max_dev_samples == 150
        _assert_training_data_paths(config.training.data, "multihop-gold-qa")
        base_stem = path.stem.removesuffix("_bs64_s1500").removesuffix("_s4000")
        for suffix in ("s5000", "bs64_s1250"):
            stage0_path = Path("configs/v3_3_1/stage0") / f"{base_stem}_{suffix}.json"
            stage0_config = load_config(stage0_path)
            stage0_model = stage0_config.model
            assert stage0_model.encoding == config.model.encoding
            assert stage0_model.wrapping.wrap_coarse == config.model.wrapping.wrap_coarse
            assert stage0_model.wrapping.wrap_memory == config.model.wrapping.wrap_memory
            assert stage0_model.lora.encoder == config.model.lora.encoder
            assert stage0_model.lora.target_modules == config.model.lora.target_modules
        if path.stem.endswith("_bs64_s1500"):
            assert config.compute.encode_batch_size == 32
            assert config.training.loop.gradient_accumulation_steps == 32
            assert config.training.loop.total_steps == 1500
            assert config.training.loop.dev_every == 150
            assert config.training.loop.save_every == 300
            assert config.training.loop.save_total_limit == 5
            assert config.training.optimizer.wrapping_lr == 0.0002
            assert config.training.optimizer.decoder_lora_lr == 0.0001


@pytest.mark.parametrize("width,minimum", [(512, 448), (32, 28), (16, 14), (1, 1)])
def test_encoding_config_computes_min_chunk_tokens(width, minimum):
    expected = EncodingConfig(max_chunk_tokens=width)
    assert expected.min_chunk_tokens == minimum

    payload = config_to_dict(ExperimentConfig())
    payload["model"]["encoding"] = {"max_chunk_tokens": width}
    config = config_from_dict(payload)
    assert config.model.encoding == expected
    serialized = config_to_dict(config)["model"]["encoding"]["min_chunk_tokens"]
    assert type(serialized) is int and serialized == minimum


@pytest.mark.parametrize(
    "name,value",
    [
        ("max_chunk_tokens", 0), ("max_chunk_tokens", 513), ("max_chunk_tokens", True),
        ("min_chunk_tokens", 0), ("min_chunk_tokens", 513), ("min_chunk_tokens", True),
        ("min_chunk_tokens", 448.0),
    ],
)
def test_encoding_config_rejects_invalid_chunk_bounds(name, value):
    with pytest.raises(ValueError, match=name):
        EncodingConfig(**{name: value})

    payload = config_to_dict(ExperimentConfig())
    payload["model"]["encoding"][name] = value
    with pytest.raises(ValueError, match=name):
        config_from_dict(payload)


def test_encoding_config_requires_integer_min_chunk_tokens_when_present():
    payload = config_to_dict(ExperimentConfig())
    payload["model"]["encoding"] = {"max_chunk_tokens": 16, "min_chunk_tokens": 16}
    assert config_from_dict(payload).model.encoding.min_chunk_tokens == 16
    for minimum in (None, 17):
        payload["model"]["encoding"]["min_chunk_tokens"] = minimum
        with pytest.raises(ValueError, match="min_chunk_tokens"):
            config_from_dict(payload)


@pytest.mark.parametrize(
    "value,encoder,decoder",
    [(False, False, False), (True, True, True), ("encoder", True, False), ("decoder", False, True)],
)
def test_gradient_checkpointing_config_round_trip(value, encoder, decoder):
    compute = ComputeConfig(gradient_checkpointing=value)
    assert compute.checkpoint_encoder is encoder
    assert compute.checkpoint_decoder is decoder
    config = ExperimentConfig(compute=compute)
    payload = json.loads(json.dumps(config_to_dict(config)))
    assert type(payload["compute"]["gradient_checkpointing"]) is type(value)
    assert config_from_dict(payload) == config


@pytest.mark.parametrize("value", [0, 1, "both", None])
def test_gradient_checkpointing_config_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        ComputeConfig(gradient_checkpointing=value)


def test_dev_pool_stratifies_and_checks_full_document_ids(tmp_path):
    rows = [
        {"id": f"{source}:{i}:0", "source": source, "split": "dev"}
        for source, count in (("fineweb", 90), ("wikipedia", 10))
        for i in range(count)
    ]
    dev_path = write_rows(tmp_path / "dev.jsonl", rows)
    pool = SamplePool(dev_path, "lm", limit=20, dev=True)
    try:
        selected = [pool[i] for i in range(len(pool.offsets))]
        assert Counter(row["source"] for row in selected) == {"fineweb": 17, "wikipedia": 3}
        assert selected == [row for row in rows if row in selected]
        selected_lines = "".join(json.dumps(row) + "\n" for row in selected).encode()
        assert pool.identity == blake2b(selected_lines, digest_size=16).hexdigest()
        assert len(pool.ids) == 100
        assert rows[0] not in selected
    finally:
        pool.close()

    train_path = write_rows(
        tmp_path / "train.jsonl", [dict(rows[0], id="fineweb:0:1", split="train")],
    )
    config = ExperimentConfig(training=TrainingConfig.for_stage(
        "stage0", data=TrainingDataConfig(
            lm_path=train_path, dev_lm_path=dev_path, max_dev_samples=20,
        ),
    ))
    with pytest.raises(ValueError, match="must be disjoint"):
        MixedSampleCursor(config, None)


@pytest.mark.parametrize(
    "limit,selected",
    [(2, [3, 5]), (4, [1, 2, 3, 5]), (6, list(range(6))), (7, list(range(6)))],
)
def test_dev_pool_quota_ties_and_full_coverage(tmp_path, limit, selected):
    rows = [
        {"id": i, "split": "dev", "source": "wikipedia" if i < 2 else "fineweb"}
        for i in range(6)
    ]
    path = write_rows(tmp_path / "dev.jsonl", rows)
    gains = write_rows(tmp_path / "gain.jsonl", [
        gain_row(i, str(i), gain=0.2 if i < 4 else 0.05) for i in range(6)
    ])
    options = {"gain_path": gains, "no_expand_min_prob": 0.75, "no_expand_max_gain": 0.10}
    pool = SamplePool(path, "qa", limit=limit, dev=True, **options)
    try:
        assert [pool[i]["id"] for i in range(len(pool.offsets))] == selected
        expected = {i for i, original in enumerate(selected) if original >= 4}
        assert pool.no_expand_indices == expected
        assert pool.groups == {
            "no_expand": sorted(expected),
            "need_expand": [i for i in range(len(selected)) if i not in expected],
        }
        if limit >= len(rows):
            uncapped = SamplePool(path, "qa", limit=None, dev=True, **options)
            assert pool.offsets == uncapped.offsets
            assert pool.groups == uncapped.groups
            assert pool.identity == uncapped.identity
    finally:
        pool.close()


@pytest.mark.parametrize("issue", ["index", "id", "short", "long"])
def test_sidecar_errors_include_unselected_rows(tmp_path, issue):
    rows = [{"id": i, "split": "train"} for i in range(2)]
    path = write_rows(tmp_path / "qa.jsonl", rows)
    scores = [gain_row(i, i) for i in range(2)]
    if issue == "short":
        scores.pop()
    elif issue == "long":
        scores.append(gain_row(2, 2))
    else:
        scores[1][issue] = 9
    gains = write_rows(tmp_path / "gain.jsonl", scores)
    with pytest.raises(ValueError):
        SamplePool(
            path, "qa", limit=1, dev=False, gain_path=gains,
            no_expand_min_prob=0.75, no_expand_max_gain=0.1,
        )


def test_threshold_changes_and_sidecar_edits_invalidate_cursor(tmp_path):
    rows = [{"split": "train", "id": i} for i in range(4)]
    scores = [
        gain_row(0, 0, probability=0.75, gain=0.10),
        gain_row(1, 1, probability=0.80, gain=0.11),
        gain_row(2, 2, probability=0.70, gain=0.05),
        gain_row(3, 3, probability=0.70, gain=0.20),
    ]
    stage = "stage_c"
    config = ExperimentConfig(stage=stage, training=TrainingConfig.for_stage(
        stage, data=TrainingDataConfig.for_stage(
            stage, qa_path=write_rows(tmp_path / "qa.jsonl", rows),
            qa_gain_path=write_rows(tmp_path / "gain.jsonl", scores), max_train_samples=3,
        ),
    ))
    training = config.training
    config = replace(config, training=replace(
        training, objective=replace(training.objective, qa_ratio=1, zero_expand_ratio=0, instruct_ratio=0),
    ))
    training = config.training
    original = MixedSampleCursor(config, None)
    relaxed = replace(training.objective, no_expand_min_prob=0.7, no_expand_max_gain=0.12)
    regrouped = MixedSampleCursor(replace(config, training=replace(training, objective=relaxed)), None)
    scores[3] = gain_row(3, 3, probability=0.70, gain=0.25)
    write_rows(tmp_path / "gain.jsonl", scores)
    rescored = MixedSampleCursor(config, None)
    try:
        assert original.train_pools["qa"].groups == {"no_expand": [0], "need_expand": [1, 2]}
        assert regrouped.train_pools["qa"].groups == {"no_expand": [0, 1, 2], "need_expand": []}
        assert rescored.order == original.order
        state = original.state_dict()
        for cursor in (regrouped, rescored):
            with pytest.raises(ValueError, match="different training data"):
                cursor.load_state_dict(state)
    finally:
        for cursor in (original, regrouped, rescored):
            cursor.close()


@pytest.mark.parametrize("stage", ["stage_b", "stage_b_explicit"])
def test_b2_caps_no_expand_upsampling(tmp_path, local_model, stage, monkeypatch):
    base, tokenizer, _ = local_model
    rows = [
        {
            "split": "train", "id": i, "question": "Which river?", "answer": "Nile",
            "paragraphs": [{"title": "River", "text": "Nile."}], "supporting_indices": [0],
            "actions": ["<expand>1</expand>", "<answer>Nile</answer>"],
        }
        for i in range(20)
    ]
    training = TrainingConfig.for_stage(stage, data=TrainingDataConfig.for_stage(
        stage, qa_path=write_rows(tmp_path / "qa.jsonl", rows),
        qa_gain_path=write_rows(tmp_path / "gain.jsonl", [
            gain_row(i, i, gain=0.2 if i else 0.05) for i in range(20)
        ]),
    ))
    objective = replace(
        training.objective, qa_ratio=1, zero_expand_ratio=0, instruct_ratio=0, max_self_prob=0,
    )
    config = replace(
        base, stage=stage, model=local_model_config(stage, base.model.encoding),
        training=replace(training, objective=objective, loop=TrainingLoopConfig(total_steps=10)),
    )
    assert stage_b_schedule(config, 3) == (False, 0.0)
    assert stage_b_schedule(config, 4) == (True, 0.0)
    cursor = MixedSampleCursor(config, tokenizer)
    try:
        monkeypatch.setattr(cursor.rng, "random", lambda: 0.0)
        assert cursor._sample("qa_collab", 1024)["evidence"]  # B.1
        cursor.step = 4
        monkeypatch.setattr(cursor.rng, "random", lambda: 0.125)
        assert cursor._sample("qa_collab", 1024)["evidence"]  # Above the 2 × 0.05 cap.
        monkeypatch.setattr(cursor.rng, "random", lambda: 0.075)
        sample = cursor._sample("qa_collab", 1024)
        assert sample["evidence"] == []
        if stage == "stage_b_explicit":
            assert sample["actions"] == ["<answer>Nile</answer>"]
    finally:
        cursor.close()


@pytest.mark.parametrize(
    "name,value", [
        ("no_expand_min_prob", 0), ("no_expand_min_prob", 1.01),
        ("no_expand_max_gain", -0.01), ("b1_ratio", 1), ("max_self_prob", -0.01),
        ("no_expand_ratio_b2", 1.01), ("no_expand_max_upsample", 0),
    ],
)
def test_stage_bc_objective_rejects_invalid_sampling_parameters(name, value):
    stages = ["stage_b", "stage_b_explicit"]
    if name in {"no_expand_min_prob", "no_expand_max_gain"}:
        stages.append("stage_c")
    for stage in stages:
        objective = TrainingConfig.for_stage(stage).objective
        with pytest.raises(ValueError, match=name):
            replace(objective, **{name: value})


@pytest.mark.parametrize("invalid", [{"split": "test"}, {"source": []}])
def test_capped_dev_pool_validates_rows_beyond_limit(tmp_path, invalid):
    row = {"source": "fineweb", "split": "dev", "id": "fineweb:0:0"}
    path = write_rows(tmp_path / "dev.jsonl", [row, row | invalid])
    with pytest.raises(ValueError, match=next(iter(invalid))):
        SamplePool(path, "lm", limit=1, dev=True)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_latent_tokens": 0}, "num_latent_tokens"),
        ({"num_latent_tokens": 17}, "num_latent_tokens"),
        ({"latent_update": "replace"}, "latent_update"),
        ({"max_total_expanded": -1}, "max_total_expanded"),
        ({"max_total_expanded": True}, "max_total_expanded"),
        ({"max_expand_ratio_per_round": 0}, "max_expand_ratio_per_round"),
        ({"max_expand_ratio_per_round": -0.1}, "max_expand_ratio_per_round"),
        ({"max_expand_ratio_per_round": 1.1}, "max_expand_ratio_per_round"),
        ({"max_expand_ratio_per_round": True}, "max_expand_ratio_per_round"),
        ({"router_layers": []}, "router_layers must be None or a nonempty sequence"),
        ({"router_layers": [0, 0]}, "router_layers must have distinct indices"),
        ({"router_layers": [-1]}, "router layer index"),
        (
            {"router_type": "similarity", "router_layers": [0]},
            "similarity router requires router_layers=None",
        ),
    ],
)
def test_expansion_config_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ExpansionConfig(**kwargs)


def test_expansion_config_defaults():
    expansion = ExpansionConfig()
    assert expansion.max_rounds == 5
    assert expansion.max_expand_per_round == 3
    assert expansion.max_expand_ratio_per_round == 0.2
    assert expansion.max_total_expanded is None
    assert ComputeConfig().max_cached_expanded == 12


@pytest.mark.parametrize("ratio,total", [(None, None), (0.35, 7)])
def test_expansion_caps_config_json_round_trip(ratio, total):
    expansion = ExpansionConfig(max_expand_ratio_per_round=ratio, max_total_expanded=total)
    config = ExperimentConfig(stage="stage_b", model=ModelConfig.for_stage("stage_b", expansion=expansion))
    payload = json.loads(json.dumps(config_to_dict(config)))
    assert payload["model"]["expansion"]["max_expand_ratio_per_round"] == ratio
    assert payload["model"]["expansion"]["max_total_expanded"] == total
    assert config_from_dict(payload) == config


def test_expansion_router_layers_json():
    payload = config_to_dict(ExperimentConfig(stage="stage_b"))
    expansion = payload["model"]["expansion"]
    assert expansion["router_layers"] is None

    expansion["router_layers"] = [0, 2]
    config = config_from_dict(payload)
    assert config.model.expansion.router_layers == (0, 2)
    assert config_to_dict(config) == payload

    for layers in ((0, 2), 0):
        expansion["router_layers"] = layers
        with pytest.raises(ValueError, match="router_layers"):
            config_from_dict(payload)


@pytest.mark.parametrize(
    "stage,section,field,value",
    [
        ("stage0", "training", "dev", None),
        ("stage0", "run", "init_checkpoint", None),
        ("stage0", "data", "qa_path", None),
        ("stage0", "data", "dispersion_ratio", None),
        ("stage_a", "data", "max_context_tokens", None),
        ("stage_b", "data", "length_curriculum", None),
        ("stage_a", "objective", "b1_ratio", 0.4),
        ("stage_b_explicit", "objective", "route_weight", 1.0),
        ("stage_b_explicit", "optimizer", "latent_lr", None),
    ],
)
def test_config_rejects_stage_mismatched_fields(stage, section, field, value):
    payload = config_to_dict(ExperimentConfig(stage=stage))
    target = payload["training"] if section == "training" else payload["training"][section]
    target[field] = value
    with pytest.raises(ValueError, match=field):
        config_from_dict(payload)


def test_config_rejects_unknown_fields_and_mismatched_objective():
    payload = config_to_dict(ExperimentConfig())
    payload["model"]["encoding"]["pool_type"] = "mean_pool"
    with pytest.raises(ValueError, match="pool_type"):
        config_from_dict(payload)
    lora_payload = config_to_dict(ExperimentConfig())
    lora_payload["model"]["lora"]["compressor"] = lora_payload["model"]["lora"].pop("encoder")
    with pytest.raises(ValueError, match="compressor"):
        config_from_dict(lora_payload)
    with pytest.raises(ValueError, match="mask_type"):
        EncodingConfig(mask_type="contextualized")
    with pytest.raises(ValueError, match="objective"):
        ExperimentConfig(stage="stage_a", training=TrainingConfig.for_stage("stage0"))


def test_preparation(tmp_path, local_model):
    config, tokenizer, teacher = local_model
    wiki = [{"title": f"Town {i}", "text": f"Which river crosses town {i}?"} for i in range(60)]
    bm = BM25([*wiki, wiki[0], {"title": "Leak", "text": "Contains NEW-YORK."}])
    assert len(bm.passages) == len(wiki) + 1 and bm.rank("river")
    allowed = bm.negative_filter(["Town 0"], ["New York"])
    assert not allowed(0) and allowed(1) and not allowed(len(wiki))
    wikipedia = write_rows(tmp_path / "wiki.jsonl", wiki)
    fineweb = write_rows(tmp_path / "fw.jsonl", [{"text": "One paragraph.\n\nAnother one."}])
    lm_dir = tmp_path / "lm"
    build_stage0(fineweb, wikipedia, lm_dir, tokenizer, min_tokens=4, max_tokens=80)
    lm = read_rows(lm_dir / "all.jsonl")
    assert {r["source"] for r in lm} == {"fineweb", "wikipedia"}
    assert all(4 <= r["token_count"] <= 80 for r in lm)
    native = {
        "id": "m1",
        "question": "Which river?",
        "answer": "Nile",
        "paragraphs": [
            {"idx": i, "title": f"Map {i}", "paragraph_text": name, "is_supporting": True}
            for i, name in enumerate(("A route.", "Nile."))
        ],
        "question_decomposition": [
            {"paragraph_support_idx": 1, "answer": "Nile"},
            {"paragraph_support_idx": 0, "answer": "Map"},
        ],
    }
    source = write_rows(tmp_path / "musique.jsonl", [native])
    qa_dir = tmp_path / "multihop-gold-qa"
    stats = build_qa_pool(
        source, wikipedia, qa_dir, tokenizer, "musique",
        min_tokens=260, max_tokens=320, max_paragraph_tokens=320,
    )
    qa_path = qa_dir / "all.jsonl"
    (row,) = read_rows(qa_path)
    assert row["supporting_indices"] == [0, 1] and row["hop_order"] == [1, 0]
    assert set(stats["added_distractors"]) == {"relevant", "random"}
    loo_path = tmp_path / "loo.jsonl"
    for _ in range(2):
        run_loo(qa_path, loo_path, teacher, tokenizer, min_tokens=1, delta_ev=-1.0)
        (attributed,) = read_rows(loo_path)
        assert len(attributed["loo_scores"]) == len(row["paragraphs"])
        assert set(attributed["supporting_indices"]) <= {0, 1}
    model = MemoryCoupledLatentLoopModel(
        replace(config, compute=ComputeConfig()), tokenizer=tokenizer,
    )
    assert model.decoder.config._attn_implementation == "sdpa"


@pytest.mark.parametrize(
    ("top_m", "pair_top_k", "normalize", "expected_calls"),
    [
        (2, 6, True, [(), (1,), (3,)]),
        (5, 2, True, [(), (0,), (1,), (2,), (3,), (4,), (0, 4)]),
        (5, 0, False, [(), (0,), (1,), (2,), (3,), (4,)]),
    ],
)
def test_loo_screening_pairs_and_hop_order(
    local_model, monkeypatch, top_m, pair_top_k, normalize, expected_calls,
):
    _, tokenizer, teacher = local_model
    row = {
        "id": "controlled-loo",
        "question": "Which river passes Launch?",
        "answer": "AB",
        "paragraphs": [
            {"title": "Noise", "text": "A separate topic."},
            {"title": "Launch", "text": "The relevant city is Bridge."},
            {"title": "Related", "text": "A different city."},
            {"title": "Bridge", "text": "Its river is AB."},
            {"title": "Other", "text": "Another topic."},
        ],
        "native_paragraph_count": 5,
    }
    paragraph_strings = [paragraph_text(p) for p in row["paragraphs"]]
    parts = [tokenizer.encode(p, add_special_tokens=False) for p in paragraph_strings]
    prompt = chat_prompt(tokenizer, row["question"])
    system, question = prompt["system_ids"], prompt["question_ids"]
    answer = tokenizer.encode(row["answer"], add_special_tokens=False)
    prefix = system + [token for part in parts for token in part]
    qa = question + answer[:-1]
    calls = []

    def forward(input_ids, past_key_values=None, use_cache=False, output_attentions=False):
        suffix = input_ids[0].tolist()
        if past_key_values is None:
            assert suffix == prefix
            keys = input_ids[:, None, :, None]
            return SimpleNamespace(past_key_values=DynamicCache([(keys, keys)]))
        cached = past_key_values.layers[0].keys.flatten().tolist()
        assert suffix[-len(qa):] == qa
        if output_attentions:
            assert cached == prefix and teacher.config._attn_implementation == "eager"
            rows = torch.zeros(1, 2, len(qa), len(prefix) + len(qa))
            start = len(system)
            for part, q, a in zip(parts, [4, 5, 2, 1, 3], [4, 1, 2, 5, 3], strict=True):
                stop = start + len(part)
                rows[..., 0, start:stop] = q / len(prefix)
                rows[..., -1, start:stop] = a / len(prefix)
                start = stop
            return SimpleNamespace(attentions=(rows.flip(-2), rows))

        assert teacher.config._attn_implementation == "sdpa"
        context = tokenizer.decode((cached + suffix[:-len(qa)])[len(system):])
        removed = tuple(j for j, p in enumerate(paragraph_strings) if p not in context)
        offset = len(system) + sum(len(p) for p in parts[:min(removed, default=len(parts))])
        assert cached == prefix[:offset]
        calls.append(removed)
        drop = {(): 0, (1,): 1, (3,): 2, (0, 4): 3}.get(removed, 0)
        probabilities = torch.tensor([0.8, 0.6]) * math.exp(-drop)
        logits = torch.full((1, len(qa), len(tokenizer)), -torch.inf)
        logits[0, -len(answer):, 0] = (-probabilities).log1p()
        logits[0, torch.arange(-len(answer), 0), answer] = probabilities.log()
        return SimpleNamespace(last_hidden_state=logits)

    monkeypatch.setattr(teacher.model, "forward", forward)
    monkeypatch.setattr(teacher.lm_head, "forward", lambda hidden: hidden)

    result = attribute_sample(
        teacher, tokenizer, row, min_tokens=1, top_m=top_m, pair_top_k=pair_top_k,
        normalize_by_length=normalize,
    )
    assert calls == expected_calls
    scale = 1 if normalize else len(answer)
    assert result["loo_scores"] == pytest.approx([0.0, 1.0 * scale, 0.0, 2.0 * scale, 0.0])
    assert result["hop_order"][:2] == [1, 3]
    if (0, 4) in expected_calls:
        assert result["supporting_indices"] == [0, 1, 3, 4]
        assert result["loo_pairs"] == [{"indices": [0, 4], "score": pytest.approx(3.0)}]
    else:
        assert result["supporting_indices"] == [1, 3]
        assert result["loo_pairs"] == []
