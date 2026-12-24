"""用本地微型 Qwen3 对照正式 QA、P0 三种诊断和断点恢复后的 Judge 结果。"""

from argparse import Namespace
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

import test_training_pipeline
from test_block_prefill import _dense_reference
from test_training_pipeline import local_model_config, read_rows
from latent_working_memory.v3_3_1 import MemoryCoupledLatentLoopModel, TrainingEngine, load_config
from latent_working_memory.v3_3_1.evaluation import judge, p0_diagnostics, qa
from latent_working_memory.v3_3_1.evaluation.qa_documents import document_batches
from latent_working_memory.v3_3_1.evaluation.qa_sources import ScoredRun


local_model = test_training_pipeline.local_model


@pytest.fixture
def scored_qa(tmp_path, local_model, monkeypatch):
    base, tokenizer, backbone = local_model
    tokenizer.chat_template = "{{ messages[0].content }} {{ messages[1].content }}"
    tokenizer.save_pretrained(base.model_name_or_path)
    stage = local_model_config("stage_b", base.model.encoding)
    config = replace(
        load_config("configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json"),
        model_name_or_path=base.model_name_or_path, compute=base.compute,
        model=replace(stage, expansion=replace(stage.expansion, min_ecr=0.05)),
    )
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer)
    with torch.no_grad():
        # 由实际 ECR 和轮数预算限制选块，保留可观测的跨轮 latent 更新。
        model.m9.head.bias.fill_(-20)
        model.m7.mlp[-1].weight.normal_(std=0.1)
        model.m8.log_temperature.fill_(-0.5)
        model.m8.bias.fill_(0.25)
    engine = TrainingEngine(model, "cpu")
    engine.completed_steps = config.training.loop.total_steps
    checkpoint = engine.save_checkpoint(tmp_path / "stage-b" / "train")

    # 首篇因 ECR 下限无法展开。其余各段独占一块，末篇超过四轮的总预算。
    papers = {}
    for i, (paragraphs, counts) in enumerate((
        (["Z"], [0]), (["A" * 30], [1]), ([c * 30 for c in "BCD"], [2]),
        ([c * 30 for c in "EFGH"], [1]), ([c * 30 for c in "ABCDEFGHIJKLM"], [13, 0]),
    )):
        papers[str(i)] = {
            "full_text": [{"section_name": None, "paragraphs": paragraphs}],
            "qas": [{
                "question_id": f"q{i}-{n}", "question": f"Answer {i}-{n}?",
                "answers": [{"answer": {
                    "unanswerable": False, "extractive_spans": ["A"], "evidence": paragraphs[:n],
                }}],
            } for n in counts],
        }
    data = tmp_path / "qasper-test-v0.3.json"
    data.write_text(json.dumps(papers))
    calls = []

    def grade(benchmark, item, prompt, provider=None):
        assert benchmark == "qasper"
        calls.append((item["question_id"], item["predicted_answer"]))
        return {"correct": item["question_id"].startswith("q1-"), "reason": "QASPER test"}

    monkeypatch.setattr(judge, "judge_answer", grade)
    source = qa.main([
        "--checkpoint", str(checkpoint), "--device", "cpu", "--benchmark", "qasper",
        "--data", str(data), "--batch-size", "3", "--max-new-tokens", "3", "--judge-concurrency", "1",
    ])
    return ScoredRun.load(source, "qasper"), model.eval(), calls


def _run(scored_qa, mode, tmp_path, monkeypatch, required):
    source, _, calls = scored_qa
    output = tmp_path / mode
    args = ["--mode", mode, "--source", str(source.directory), "--run-dir", str(output),
            "--device", "cpu", "--reuse-judge-from", str(source.directory)]
    if mode == "router_cap":
        args.extend(["--batch-size", "2"])
    replace_file = Path.replace

    def interrupt(path, target):
        if target == output / "summary.json":
            raise InterruptedError
        return replace_file(path, target)

    # 模拟原子提交汇总时中断，核对实际推理的原题号和续跑时剩余的题号。
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            p0_diagnostics.main(args)
    plan = json.loads((output / "plan.json").read_text())
    assert plan["mode"] == mode and plan["batch_size"] == (2 if mode == "router_cap" else 3)
    assert plan["pending"] == required
    batches = list((output / "batches").glob("*.jsonl"))
    assert sorted(r["index"] for path in batches for r in read_rows(path)) == required
    pending = []
    if mode == "router_cap":
        missing = next(path for path in batches if all(r["index"] != 0 for r in read_rows(path)))
        pending = sorted(r["index"] for r in read_rows(missing))
        missing.unlink()
    assert p0_diagnostics.main([*args, "--resume"]) == output
    assert json.loads((output / "plan.json").read_text())["pending"] == pending
    summary = json.loads((output / "summary.json").read_text())
    assert summary["task"] == f"qa_{mode}" and summary["inputs"] == source.summary["inputs"]
    rows = read_rows(output / "details.jsonl")
    views = summary["views"]
    anchor = views[0]
    baseline = "gold_expand" if mode == "sink_prefill" else "adaptive_expand"
    for row in rows:
        i = row["source_index"]
        for key in ("prediction", "f1", "answer_type", "confidence", "margin", "ecr"):
            assert row[f"{anchor}_{key}"] == source.details[i][f"{baseline}_{key}"]
        assert row["cached_judgments"][anchor] == {
            "correct": source.judgments[i][f"{baseline}_judge_correct"],
            "reason": source.judgments[i][f"{baseline}_judge_reason"], "source": str(source.directory),
        }
    seen = set(calls)
    calls.clear()
    judge_args = ["--run-dir", str(output), "--reuse-judge-from", str(source.directory), "--concurrency", "1"]
    judged = json.loads(judge.main(judge_args).read_text())
    predictions = {(r["id"], r[f"{v}_prediction"]) for r in rows for v in views}
    assert sorted(calls) == sorted(predictions - seen)
    assert judged["judge_requests"] == len(calls)
    for view in views:
        scores = judged["overall"]["scores"][view]
        assert scores["judge_acc"] == 1 / len(rows)
        assert scores["by_answer_type"] == summary["overall"]["scores"][view]["by_answer_type"]
    for pair in judged["overall"]["paired"].values():
        assert pair["gains"] == pair["losses"] == 0
    calls.clear()
    assert json.loads(judge.main([*judge_args, "--resume"]).read_text()) == judged
    assert not calls
    assert ScoredRun.load(output, "qasper").details == rows
    return rows, summary


def test_sink_prefill(scored_qa, tmp_path, monkeypatch):
    rows, summary = _run(scored_qa, "sink_prefill", tmp_path, monkeypatch, [1, 2, 3, 4])
    assert summary["views"] == ["P0", "P1S", "P2S", "P3S", "P4S"]
    assert [r["source_index"] for r in rows] == [1, 2, 3, 4]
    assert [r["covered"] for r in rows] == [True, True, True, False]
    assert summary["by_coverage"]["covered"]["samples"] == 3
    assert summary["by_evidence_blocks"]["multiple"]["samples"] == 2
    assert set(summary["overall"]["paired"]) == {
        "P1S-P0", "P2S-P0", "P3S-P0", "P4S-P0", "P3S-P1S", "P4S-P1S", "P4S-P3S",
    }
    for row in rows:
        assert all(row[f"{view}_ecr"] == row["P0_ecr"] for view in summary["views"])


def _document_batch(source, model, index):
    args = Namespace(benchmark="qasper", **source.summary["inputs"])
    return next(document_batches(
        args, Path(args.data), model, model.tokenizer, 0, 1, {index}, keep_coarse=True,
    ))


def test_auto_p1(scored_qa, tmp_path, monkeypatch):
    rows, summary = _run(scored_qa, "auto_p1", tmp_path, monkeypatch, [2, 3, 4, 5])
    assert summary["views"] == ["A0", "A1"]
    assert [r["expanded_count"] for r in rows] == [0, 1, 3, 4, 12, 12]
    assert [r["covered"] for r in rows] == [None, True, True, True, False, None]
    assert [r["extra_count"] for r in rows] == [None, 0, 1, 3, 0, None]
    assert [r["extra_bucket"] for r in rows] == ["unannotated", "0", "1-2", "3+", "uncovered", "unannotated"]
    assert set(summary["by_coverage"]) == {"covered", "uncovered", "unannotated"}
    assert set(summary["by_extra_bucket"]) == {"0", "1-2", "3+", "uncovered", "unannotated"}
    assert all(r["A0_ecr"] == r["A1_ecr"] for r in rows)
    for row in rows[:2]:
        for key in ("prediction", "f1", "answer_type", "confidence", "margin"):
            assert row[f"A1_{key}"] == row[f"A0_{key}"]
        assert row["cached_judgments"]["A1"] == row["cached_judgments"]["A0"]

    # 无标注题仍按自主轨迹展开。直接观察解码器收到的终轮前缀和完整 KV。
    source, model, _ = scored_qa
    with torch.inference_mode():
        batch, memories = _document_batch(source, model, 5)
        sample = batch[0][2]
        trace = source.details[5]["adaptive_expand_expansions"]
        prefixes, expanded = model._replay_prefixes(memories, [sample], [trace])
        memory = memories[0]
        blocks = {j: model.m4.fine(model._embed(memory.token_ids[j])) for j in sorted(expanded[0])}
        expected = _dense_reference(model, memory, blocks, "P1", sample["system_ids"])
        observed = []

        def check_context(module, args, kwargs):
            if not observed:
                torch.testing.assert_close(kwargs["inputs_embeds"], prefixes[0][None])
                torch.testing.assert_close(tuple(kwargs["past_key_values"]), expected)
                assert not memory.expanded_kv
                observed.append(True)

        with model.decoder.register_forward_pre_hook(check_context, with_kwargs=True):
            result, = p0_diagnostics._prefill_batch("auto_p1", model, model.tokenizer, batch, memories, source.details, 3)
        assert observed and result["A1_prediction"] == rows[5]["A1_prediction"]
        assert result["A1_confidence"] == pytest.approx(rows[5]["A1_confidence"], abs=1e-6)


def test_router_cap(scored_qa, tmp_path, monkeypatch):
    rows, summary = _run(scored_qa, "router_cap", tmp_path, monkeypatch, list(range(6)))
    assert summary["views"] == ["cap3", "cap2", "cap1"]
    assert summary["router_params"] == pytest.approx({"m8_temperature": 0.60653066, "m8_bias": 0.25})
    stats = summary["router_r0"]
    assert stats["samples"] == 4 and stats["all_samples"] == 6
    assert stats["hop1_recall_at_1"] is stats["hop1_recall_at_3"] is None
    assert set(stats["relative_threshold_sim"]) == {"0.2", "0.3", "0.5", "0.7"}
    assert set(summary["overall"]["paired"]) == {"cap2-cap3", "cap1-cap3", "cap1-cap2"}
    source, model, _ = scored_qa
    for row, base in zip(rows, source.details, strict=True):
        assert len(row["r0_scores"]) == row["num_chunks"]
        assert sum(row["r0_scores"]) == pytest.approx(1)
        assert row["r0_halt_prob"] == pytest.approx(base["adaptive_expand_halt_probs"][0])
        for key in ("expansions", "evidence_recall", "evidence_precision", "all_evidence_recall",
                    "halt_probs", "stop_reason"):
            assert row[f"cap3_{key}"] == base[f"adaptive_expand_{key}"]
    for cap in (1, 2, 3):
        traces = [r[f"cap{cap}_expansions"] for r in rows]
        assert max(len(step) for trace in traces for step in trace) == cap
        scores = summary["overall"]["scores"][f"cap{cap}"]
        assert scores["avg_rounds"] == sum(map(len, traces)) / len(rows)
        assert scores["avg_expanded_chunks"] == sum(len(s) for t in traces for s in t) / len(rows)
        assert scores["ecr"] == sum(r[f"cap{cap}_ecr"] for r in rows) / len(rows)
        assert scores["all_evidence_recall"] == 0.75

    with torch.inference_mode():
        config = model.config
        batch, memories = _document_batch(source, model, 4)
        args = (model, model.tokenizer, batch, memories, source.details, 3)
        p0_diagnostics._router_batch(*args)
        assert model.config is config

        def interrupt_cap1(module, inputs):
            if model.config.model.expansion.max_expand_per_round == 1:
                raise InterruptedError

        with model.m9.register_forward_pre_hook(interrupt_cap1), pytest.raises(InterruptedError):
            p0_diagnostics._router_batch(*args)
        assert model.config is config


def test_router_r0_offline_metrics():
    stats = p0_diagnostics._router_r0([
        {"r0_scores": [0.15, 0.5, 0.25, 0.04, 0.03, 0.03], "evidence_chunks": [0, 2],
         "evidence_hops": [[2], [0]]},
        {"r0_scores": [1.0], "evidence_chunks": []},
    ])
    assert stats["top1_prob"] == 0.75 and stats["top2_prob"] == 0.125 and stats["top3_prob"] == 0.075
    assert stats["k_cum08_mean"] == 2 and stats["cap3_hit_rate"] == 1
    assert 0 < stats["entropy"] < stats["norm_entropy"] < 1
    assert [stats[f"recall_at_{k}"] for k in (1, 2, 3)] == [0, 0.5, 1]
    assert stats["hit_at_1"] == stats["hop1_recall_at_1"] == 0
    assert stats["hit_at_3"] == stats["hop1_recall_at_3"] == 1
    assert stats["mrr"] == 0.5
    sim = stats["relative_threshold_sim"]
    assert sim["0.5"] == {"avg_selected": 1.5, "gold_recall": 0.5, "precision": 0.5, "any_gold_hit": 1}
    assert sim["0.7"] == {"avg_selected": 1, "gold_recall": 0, "precision": 0, "any_gold_hit": 0}
