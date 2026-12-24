"""在同一批 QASPER 样本上核对第三版 Stage B 正式评估与预填对照。"""

from dataclasses import replace
import json

import pytest
import torch

import test_training_pipeline
from test_training_pipeline import local_model_config, read_rows
from latent_working_memory.v3_3_1 import MemoryCoupledLatentLoopModel, TrainingEngine, load_config
from latent_working_memory.v3_3_1.attention import prepare_context_kv
from latent_working_memory.v3_3_1.chunking import Chunk
from latent_working_memory.v3_3_1.evaluation import block_prefill, judge, qa
from latent_working_memory.v3_3_1.evaluation.prefill_attention import _evidence_views, _mixed_views


local_model = test_training_pipeline.local_model


def test_block_prefill_preserves_stage_b_qa(tmp_path, local_model, monkeypatch):
    base, tokenizer, backbone = local_model
    tokenizer.chat_template = "{{ messages[0].content }} {{ messages[1].content }}"
    tokenizer.save_pretrained(base.model_name_or_path)
    config = replace(
        load_config("configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json"),
        model_name_or_path=base.model_name_or_path, compute=base.compute,
        model=local_model_config("stage_b", base.model.encoding),
    )
    engine = TrainingEngine(MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer), "cpu")
    engine.completed_steps = config.training.loop.total_steps
    checkpoint = engine.save_checkpoint(tmp_path / "stage-b" / "train")

    # 每段 30 个字符，加两次换行恰占一块。第二题缺少证据，第三题需要不相邻的两块。
    paragraphs = [c * 30 for c in "ABCD"]
    data = tmp_path / "qasper-test-v0.3.json"
    questions = [{
        "question_id": f"q{i}", "question": f"Answer {i}?",
        "answers": [{"answer": {"unanswerable": False, "extractive_spans": ["A"], "evidence": evidence}}],
    } for i, evidence in enumerate(([paragraphs[1]], [], paragraphs[1::2]))]
    data.write_text(json.dumps({"paper": {
        "full_text": [{"section_name": None, "paragraphs": paragraphs}], "qas": questions,
    }}))
    calls = []

    def grade(benchmark, item, prompt, provider=None):
        assert benchmark == "qasper"
        calls.append((item["question_id"], item["predicted_answer"]))
        return {"correct": item["question_id"] == "q0", "reason": "QASPER test"}

    monkeypatch.setattr(judge, "judge_answer", grade)
    source = qa.main([
        "--checkpoint", str(checkpoint), "--device", "cpu", "--benchmark", "qasper",
        "--data", str(data), "--batch-size", "3", "--max-new-tokens", "4", "--judge-concurrency", "1",
    ])
    original = read_rows(source / "details.jsonl")
    baseline = json.loads((source / "summary.json").read_text())

    output = tmp_path / "prefill"
    replay_args = ["--source", str(source), "--run-dir", str(output), "--device", "cpu"]
    # 在批次写出后、正式汇总前中断，续跑必须复用原预测。
    def interrupt(*args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(block_prefill, "publish_replay", interrupt)
        with pytest.raises(InterruptedError):
            block_prefill.main(replay_args)
    assert not (output / "summary.json").exists()
    with monkeypatch.context() as patch:
        patch.setattr(block_prefill, "_replay", interrupt)
        block_prefill.main([*replay_args, "--resume"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["task"] == "qa_block_prefill"
    for key in ("checkpoint", "benchmark", "inputs", "config"):
        assert summary[key] == baseline[key]
    rows = read_rows(output / "details.jsonl")
    assert [(r["source_index"], r["evidence_chunks"]) for r in rows] == [(0, [1]), (2, [1, 3])]
    assert summary["by_evidence_blocks"]["single"]["samples"] == summary["by_evidence_blocks"]["multiple"]["samples"] == 1
    assert summary["overall"]["scores"]["P0"]["f1"] == baseline["overall"]["gold_expand_f1"]
    for row in rows:
        ref = original[row["source_index"]]
        for metric in ("prediction", "f1", "answer_type", "confidence", "margin", "ecr"):
            assert row[f"P0_{metric}"] == ref[f"gold_expand_{metric}"]
        assert all(row[f"P{i}_ecr"] == row["P0_ecr"] for i in range(1, 5))
        assert row["P5_ecr"] == row["P6_ecr"] > row["P0_ecr"]
    for left, right in (("P0", "P1"), ("P5", "P6")):
        assert rows[0][f"{left}_prediction"] == rows[0][f"{right}_prediction"]
        assert rows[0][f"{left}_confidence"] == pytest.approx(rows[0][f"{right}_confidence"], abs=1e-6)

    seen = set(calls)
    calls.clear()
    args = ["--run-dir", str(output), "--concurrency", "1"]
    result = json.loads(judge.main(args).read_text())
    predictions = {(r["id"], r[f"P{i}_prediction"]) for r in rows for i in range(7)}
    assert sorted(calls) == sorted(predictions - seen)
    assert result["overall"]["scores"]["P0"]["judge_acc"] == 0.5
    assert result["overall"]["paired"]["P6-P5"]["gains"] == 0
    calls.clear()
    assert json.loads(judge.main([*args, "--resume"]).read_text()) == result
    assert not calls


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


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
@torch.inference_mode()
def test_prefill_matches_dense_causal_mask(local_model, backend):
    base, tokenizer, backbone = local_model
    config = replace(
        load_config("configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json"),
        model_name_or_path=base.model_name_or_path, compute=replace(base.compute, attention_implementation=backend),
        model=local_model_config("stage_b", base.model.encoding),
    )
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer).eval()
    model.decoder.set_attn_implementation(backend)
    samples = [
        {"system_ids": [6, 7], "chunks": [Chunk((x,) * x) for x in range(2, 7)]},
        {"system_ids": [8], "chunks": [Chunk((9, 10)), Chunk((11,))]},
    ]
    gold = [{1, 3}, {0}]
    coarse = model.encode_chunks_batch([s["chunks"] for s in samples])
    memories = model.prefill_memory_batch(samples, coarse, keep_coarse=True)
    fine = [
        {i: model.m4.fine(model._embed(memory.token_ids[i])) for i in sorted(indices)}
        for memory, indices in zip(memories, gold, strict=True)
    ]
    for mode in ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P1S", "P2S", "P3S", "P4S"):
        if mode == "P0":
            views = model._prefill_views(memories, gold)
        elif mode in ("P5", "P6"):
            views = _evidence_views(model, memories, fine, mode)
        else:
            views = _mixed_views(model, memories, fine, mode)
        for view, memory, blocks, sample in zip(views, memories, fine, samples, strict=True):
            kv = prepare_context_kv(model.decoder, view.units)
            expected = _dense_reference(model, memory, blocks, mode, sample["system_ids"])
            torch.testing.assert_close(kv, expected)
