"""本地微型 Qwen3 跑通数据准备、阶段切换和断点恢复。"""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.v3_3_1 import (
    ChunkingConfig,
    DataConfig,
    ExperimentConfig,
    MemoryCoupledLatentLoopModel,
    ModelConfig,
    TrainingConfig,
    TrainingEngine,
    load_config,
    save_config,
)
from latent_working_memory.v3_3_1.preparation.bm25 import BM25
from latent_working_memory.v3_3_1.preparation.bucketing import (
    bucket_sample, synthesize_actions, verify_actions,
)
from latent_working_memory.v3_3_1.preparation.loo import run_loo
from latent_working_memory.v3_3_1.preparation.stage0 import build_stage0
from latent_working_memory.v3_3_1.preparation.qa_pool import build_qa_pool
from latent_working_memory.v3_3_1.training.data import MixedSampleCursor
from latent_working_memory.v3_3_1.training.train import train


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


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
    model = ModelConfig(model_name_or_path=str(folder), backbone_dtype="float32",
                        num_coarse_tokens=2, m1_lora_rank=2, m5_lora_rank=2)
    return model, tokenizer, teacher


def test_training_pipeline(tmp_path, local_model, monkeypatch):
    model, tokenizer, _ = local_model
    lm = dict(paragraphs=["First short paragraph.", "Another paragraph.", "The last paragraph."],
              source="fineweb", title="")
    qa = dict(
        source="musique", question="Which river?", answer="Nile", native_paragraph_count=2,
        paragraphs=[{"title": "Map", "text": "A bridge."}, {"title": "River", "text": "Nile."}],
    )
    paths = {}
    for split in ("train", "dev"):
        for pool, rows in {
            "lm": [lm],
            "qa": [
                {**qa, "supporting_indices": [0, 1], "hop_order": [1, 0], "bucket": "hard"},
                {**qa, "supporting_indices": [0], "hop_order": [0], "bucket": "easy"},
            ],
            "anchor": [{"question": "Say A.", "answer": "A"}],
        }.items():
            records = [
                {**row, "split": split, "id": f"{split}-{pool}-{i}"} for i, row in enumerate(rows)
            ]
            paths[("" if split == "train" else "dev_") + pool + "_path"] = write_rows(
                tmp_path / f"{split}-{pool}.jsonl", records
            )
    base = ExperimentConfig(
        model=model, chunking=ChunkingConfig(max_chunk_tokens=32), data=DataConfig(**paths),
        training=TrainingConfig(total_steps=3, stage0_proj_warmup_steps=1,
                                gradient_accumulation_steps=3, warmup_steps=0, tracking="disabled",
                                dev_every=2, save_every=1, save_total_limit=2),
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
        raise InterruptedError(path)

    with monkeypatch.context() as patch:
        patch.setattr(TrainingEngine, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            train(s0, "cpu")
    # A worker may have logged a subsequent step when interrupted between checkpoint commits.
    with (dst / "metrics.jsonl").open("ab") as stream:
        stream.write(b'{"step":2,"train/loss":99}\n{"step":')
    reference = train(plan("reference", base), "cpu")
    boundary = dst / "checkpoints/global_step_1/state.pt"
    resumed = train(s0, "cpu", resume=True, checkpoint=boundary)

    def read(p):
        return torch.load(p, map_location="cpu", weights_only=False)

    uninterrupted = read(reference["checkpoint"])
    weights = uninterrupted["model"]
    state = read(resumed["checkpoint"])
    assert all(torch.equal(value, state["model"][name]) for name, value in weights.items())
    assert state["cursor_state"] == uninterrupted["cursor_state"]
    assert not boundary.exists()
    assert {p.name for p in boundary.parents[1].iterdir()} == {"global_step_2", "global_step_3"}
    phase2 = read(dst / "checkpoints/global_step_2/state.pt")["optimizer"]
    assert "m1" in {group["name"] for group in phase2["param_groups"]}
    assert all(moment["step"].item() == 1 for moment in phase2["state"].values())
    assert [r["train/stage0_phase"] for r in read_rows(dst / "metrics.jsonl")] == [1, 2, 2]
    assert train(s0, "cpu", resume=True, checkpoint=resumed["checkpoint"]) == resumed

    checkpoints = {"stage0": resumed["checkpoint"]}
    for stage, previous in (("stage_a", "stage0"), ("stage_b", "stage_a"),
                            ("stage_b_explicit", "stage_a"), ("stage_c", "stage_b")):
        cfg = replace(base, training=replace(base.training, stage=stage, total_steps=2,
                                             gradient_accumulation_steps=4))
        directory = plan(stage, cfg)
        cursor = MixedSampleCursor(cfg, tokenizer)
        kinds = {s["kind"] for batch in cursor.next_step() for s in batch}
        assert kinds == {"qa_collab", "zero_expand_reg", "native_anchor"}
        result = train(directory, "cpu", init_checkpoint=checkpoints[previous])
        checkpoints[stage] = result["checkpoint"]
    metrics = read_rows(tmp_path / "stage_c/train/metrics.jsonl")
    assert [r["train/gate_temperature"] for r in metrics] == pytest.approx([1.0, 0.4])
    assert "dev/loss" not in metrics[0]
    expected = {
        "train/ans_loss", "train/route_loss", "train/halt_loss", "train/reg_loss",
        "write/coarse_effective_rank", "write/inter_chunk_cos", "route/recall_at_1",
        "route/recall_at_k", "route/hop1_recall_at_k", "route/bridge_recall_at_k",
        "halt/easy_r0_rate", "halt/avg_rounds", "read/ecr", "read/zero_expand_coarse_acc",
        "read/uncompressed_anchor_acc", "dev/loss", "dev/em", "dev/f1",
    }
    assert expected <= metrics[-1].keys()
    for stage in checkpoints:
        config = load_config(Path("configs/v3-3-1") / f"{stage}.json")
        assert config.training.stage == stage and config.model.num_coarse_tokens == 16


def test_preparation(tmp_path, local_model):
    model_config, tokenizer, teacher = local_model
    wiki = [{"title": f"Town {i}", "text": f"Which river crosses town {i}?"} for i in range(60)]
    bm = BM25([*wiki, wiki[0], {"title": "Leak", "text": "Contains NEW-YORK."}])
    assert len(bm.passages) == len(wiki) + 1 and bm.rank("river")
    allowed = bm.negative_filter(["Town 0"], ["New York"], ["town 1"])
    assert not any(allowed(j) for j in (0, 1, len(wiki))) and allowed(2)
    wikipedia = write_rows(tmp_path / "wiki.jsonl", wiki)
    fineweb = write_rows(tmp_path / "fw.jsonl", [{"text": "One paragraph.\n\nAnother one."}])
    build_stage0(fineweb, wikipedia, tmp_path, tokenizer, min_tokens=4, max_tokens=80)
    lm = read_rows(tmp_path / "lm.jsonl")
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
    stats = build_qa_pool(
        source, wikipedia, tmp_path, tokenizer, "musique", min_tokens=260, max_tokens=320
    )
    qa_path = tmp_path / "qa.jsonl"
    (row,) = read_rows(qa_path)
    assert row["supporting_indices"] == [0, 1] and row["hop_order"] == [1, 0]
    assert set(stats["added_negatives"]) == {"hard", "random"}
    loo_path = tmp_path / "loo.jsonl"
    for _ in range(2):
        run_loo(qa_path, loo_path, teacher, tokenizer, min_tokens=1, delta_ev=-1.0)
        (attributed,) = read_rows(loo_path)
        assert len(attributed["loo_scores"]) == len(row["paragraphs"])
        assert set(attributed["supporting_indices"]) <= {0, 1}
    assert synthesize_actions(teacher, tokenizer, row, min_tokens=1, max_new_tokens=1) is None
    model = MemoryCoupledLatentLoopModel(ExperimentConfig(model=model_config), tokenizer=tokenizer)
    assert bucket_sample(model, tokenizer, row, max_new_tokens=2)["bucket"] == "hard"
    actions = (
        "<think>Trace it.</think><expand>2</expand>"
        "<think>Check.</think><expand>1</expand><answer>Nile</answer>"
    )
    assert len(verify_actions(actions, [0, 1], ["Nile"])) == 3
    assert verify_actions(actions.replace("Nile", "Thames"), [0, 1], ["Nile"]) is None
    assert verify_actions(actions.replace(">2<", ">1<"), [0, 1], ["Nile"]) is None
