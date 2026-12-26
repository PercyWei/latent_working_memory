"""在同一篇 QASPER 文档上核对常规 QA、Stage A 的 DAT 对照与 Judge 配对。"""

from dataclasses import replace
import json

import pytest
import torch

import test_training_pipeline
from test_training_pipeline import local_model_config, read_rows
from latent_working_memory.v3_3_1 import MemoryCoupledLatentLoopModel, TrainingEngine, load_config
from latent_working_memory.v3_3_1.evaluation import judge, qa
from latent_working_memory.v3_3_1.evaluation.diagnostics import dat


local_model = test_training_pipeline.local_model


def _checkpoints(tmp_path, local_model):
    base, tokenizer, _ = local_model
    tokenizer.chat_template = "{{ messages[0].content }} {{ messages[1].content }}"
    tokenizer.save_pretrained(base.model_name_or_path)
    a = load_config("configs/v3_3_1/stage_a/cr8_mean-pool_r64_bs64_s1500.json")
    b = load_config("configs/v3_3_1/stage_b/cr8_mean-pool_r64_bs64_s1600_continuous-gain.json")
    paths = {}
    for name in ("baseline", "random", "mixed", "stage_b"):
        config = b if name == "stage_b" else replace(a, training=replace(
            a.training, objective=replace(a.training.objective, dat_strategy=name),
        ))
        compute = replace(base.compute, max_cached_expanded=8) if name in ("random", "mixed") else base.compute
        config = replace(
            config, model_name_or_path=base.model_name_or_path, compute=compute,
            model=local_model_config(config.stage, base.model.encoding),
        )
        model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device="cpu")
        engine = TrainingEngine(model, "cpu")
        if name == "stage_b":
            engine.load_checkpoint(paths["baseline"])
            with torch.no_grad():
                model.m9.head.bias.fill_(-20)  # 让未训练的控制器实际走完多轮展开。
        engine.completed_steps = config.training.loop.total_steps
        paths[name] = engine.save_checkpoint(tmp_path / name / "train")
    return paths


def test_dat_preserves_qa_and_pairs_eligible_questions(tmp_path, local_model, monkeypatch):
    paths = _checkpoints(tmp_path, local_model)
    # 每段一块，末块少两个换行。第二题无标注，第三题只剩两块展开预算。
    paragraphs = [c * 30 for c in "ABCDEFGHIJKLM"] + ["target " + "N" * 23]
    data = tmp_path / "qasper-test-v0.3.json"
    questions = [{
        "question_id": f"q{i}", "question": f"Which target {i}?",
        "answers": [{"answer": {"unanswerable": False, "extractive_spans": ["A"], "evidence": evidence}}],
    } for i, evidence in enumerate(([paragraphs[1]], [], paragraphs[:10]))]
    data.write_text(json.dumps({"paper": {
        "full_text": [{"section_name": None, "paragraphs": paragraphs}], "qas": questions,
    }}))
    calls = []

    def grade(benchmark, item, prompt, provider=None):
        assert benchmark == "qasper"
        calls.append((item["question_id"], item["predicted_answer"]))
        return {"correct": item["question_id"] == "q0", "reason": "QASPER test"}

    monkeypatch.setattr(judge, "judge_answer", grade)
    common = ["--benchmark", "qasper", "--data", str(data), "--device", "cpu",
              "--batch-size", "3", "--max-new-tokens", "4", "--judge-concurrency", "1"]
    source = qa.main([*common, "--checkpoint", str(paths.pop("stage_b"))])
    original = read_rows(source / "details.jsonl")
    output = tmp_path / "dat"
    args = ["--source", str(source), "--run-dir", str(output), "--device", "cpu"]
    for strategy, path in paths.items():
        args.extend([f"--{strategy}", str(path)])
    with pytest.raises(ValueError, match="final mixed Stage A"):
        dat.main([*args[:-1], str(paths["random"])])
    mixed = torch.load(paths["mixed"], map_location="cpu", weights_only=False)
    mixed["config"]["model"]["fine_prefill_answer"] = "s_chain"
    torch.save(mixed, tmp_path / "state.pt")
    with pytest.raises(ValueError, match="fine_prefill_answer"):
        dat.main([*args[:-1], str(tmp_path / "state.pt")])

    def interrupt(*args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(dat, "publish_replay", interrupt)
        with pytest.raises(InterruptedError):
            dat.main([*args, "--fixed-interference"])
    with pytest.raises(ValueError, match="plan changed"):
        dat.main([*args, "--resume"])
    with monkeypatch.context() as patch:
        patch.setattr(dat, "_replay", interrupt)
        dat.main([*args, "--fixed-interference", "--resume"])
    rows = read_rows(output / "details.jsonl")
    summary = json.loads((output / "summary.json").read_text())
    assert summary["task"] == "qa_dat"
    assert summary["compute"]["max_cached_expanded"] == 12
    assert summary["inputs"] == json.loads((source / "summary.json").read_text())["inputs"]
    for row, ref, tiers in zip(rows, original, [(2, 4, 8), (), (2,)], strict=True):
        sets = row["expanded"]
        assert sets["zero_expand"] == []
        assert sets["replay"] == sorted(j for step in ref["adaptive_expand_expansions"] for j in step)
        assert sets["replay"] and row["baseline_replay_ecr"] == ref["adaptive_expand_ecr"]
        assert row["expanded_tokens"] == {k: 32 * len(v) - 2 * (13 in v) for k, v in sets.items()}
        if not tiers:
            assert set(sets) == {"zero_expand", "replay"}
            continue
        assert sets["gold_expand"] == ref["evidence_chunks"]
        assert set(sets) - {"zero_expand", "gold_expand", "replay"} == {
            f"{kind}_{n}" for kind in ("random", "bm25") for n in tiers
        }
        for n in tiers:
            assert 13 in sets[f"bm25_{n}"]
            for kind in ("random", "bm25"):
                selected = sets[f"{kind}_{n}"]
                assert selected == sorted(set(selected))
                assert set(ref["evidence_chunks"]) <= set(selected)
                assert len(selected) == len(ref["evidence_chunks"]) + n

    for strategy, path in paths.items():
        run = qa.main([*common, "--checkpoint", str(path), "--no-llm-as-judge"])
        for row, ref, b in zip(rows, read_rows(run / "details.jsonl"), original, strict=True):
            for view in {"zero_expand", "gold_expand"} & row["expanded"].keys():
                for metric in ("prediction", "f1", "answer_type", "confidence", "margin", "ecr"):
                    key = f"{view}_{metric}"
                    assert row[f"{strategy}_{key}"] == ref[key]
                    if strategy == "baseline":
                        assert ref[key] == b[key]

    seen = set(calls)
    calls.clear()
    args = ["--run-dir", str(output), "--reuse-judge-from", str(source), "--concurrency", "1"]
    result = json.loads(judge.main(args).read_text())
    predictions = {(r["id"], r[f"{s}_{c}_prediction"]) for r in rows for s in paths for c in r["expanded"]}
    assert sorted(calls) == sorted(predictions - seen)
    stats = result["overall"]["conditions"]
    assert stats["replay"]["samples"] == 3 and stats["replay"]["n_clusters"] == 1
    assert stats["gold_expand"]["vs_zero_expand"]["samples"] == stats["replay"]["vs_gold_expand"]["samples"] == 2
    assert stats["gold_expand"]["scores"]["baseline"]["judge_acc"] == 0.5
    assert stats["random_2"]["samples"] == 2 and result["common_fixed"]["samples"] == 1
    assert stats["bm25_8"]["paired"]["mixed-random"]["judge_delta"] == 0
    calls.clear()
    assert json.loads(judge.main([*args, "--resume"]).read_text()) == result
    assert not calls
