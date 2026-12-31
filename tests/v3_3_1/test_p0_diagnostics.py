"""在临时目录用本地小模型和合成问答验证 P0，不访问网络或实验产物。"""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_system_prompt
from benchmarks.io import write_json, write_jsonl
from benchmarks.qa_extension import read_qa_rows
from benchmarks.vendor.longbench import QA_SUBSETS
from latent_working_memory.v3_3_1 import (
    ComputeConfig, EncodingConfig, ExperimentConfig, MemoryCoupledLatentLoopModel, ModelConfig, config_to_dict,
)
from latent_working_memory.v3_3_1.evaluation._common import load_eval_model
from latent_working_memory.v3_3_1.exploration.loop_and_reader_probe._common import (
    TASK_VIEWS, load_source, question_row, stratified_summary,
)
from latent_working_memory.v3_3_1.exploration.p0_diagnostics import (
    audit_and_retrieval as audit, budget_k_scan as scan, diagnostic_summary, judge,
    reader_no_coarse as reader, summarize,
)


def read(path):
    return json.loads(path.read_text())


def test_halting_correlations_buckets_and_cap():
    sizes = [5, 6, 7, 8, 9, 10]
    expanded = [1, 2, 1, 3, 4, 3]
    evidence = [2, 1, 2, 3, 2, 4]
    rows = [
        {"num_chunks": n, "adaptive_expand_expansions": [[j] for j in range(k)],
         "adaptive_expand_stop_reason": "m9", "evidence_sets": [list(range(n)), list(range(m))]}
        for n, k, m in zip(sizes, expanded, evidence, strict=True)
    ]
    result = audit.halting_audit(rows)
    assert result["num_rounds"]["mean"] == pytest.approx(np.mean(expanded))
    assert result["cap_hit_rate"]["1"] == 1 / 6
    assert result["by_min_evidence_chunks"][">=4"]["expanded_ratio"] == 0.3
    assert sum(group["samples"] for group in result["by_num_chunks"].values()) == len(rows)
    correlations = result["correlations"]
    assert correlations["num_chunks"]["pearson"] == pytest.approx(np.corrcoef(expanded, sizes)[0, 1])
    # 用三变量相关系数的闭式公式独立核对带截距的残差法。
    r, x, y = np.corrcoef([expanded, evidence, sizes])[np.triu_indices(3, 1)]
    partial = (r - x*y) / np.sqrt((1 - x*x) * (1 - y*y))
    assert correlations["min_evidence_chunks"]["partial_pearson"] == pytest.approx(partial)
    ranks = [1.5, 3, 1.5, 4.5, 6, 4.5]
    assert correlations["num_chunks"]["spearman"] == pytest.approx(np.corrcoef(ranks, sizes)[0, 1])
    constant = audit.halting_audit([dict(row, adaptive_expand_expansions=[]) for row in rows])
    assert constant["correlations"]["num_chunks"] == {"pearson": None, "spearman": None}
    assert constant["correlations"]["min_evidence_chunks"]["partial_pearson"] is None


def test_paired_mcnemar_and_cluster_resampling():
    groups = [[1, 1, 1], [1, 0], [1], [-1], [0, 0]]
    rows = [dict(document_id=i, a_judge_correct=v == 1, b_judge_correct=v == -1)
            for i, group in enumerate(groups) for v in group]
    result = audit.paired_test(rows, "a", "b", "qasper_test", 137, 42)
    assert result == audit.paired_test(rows, "a", "b", "qasper_test", 137, 42)
    assert (result["gains"], result["losses"], result["clusters"]) == (5, 1, 5)
    assert result["pvalue"] == pytest.approx(14 / 64)
    assert result["delta"] == pytest.approx(4 / 9)
    draws = np.random.default_rng(42).multinomial(5, [0.2] * 5, size=137)
    means = []
    for weights in draws:
        values = [v for group, w in zip(groups, weights, strict=True) for v in group * w]
        means.append(sum(values) / len(values))
    assert result["ci95"] == pytest.approx(np.percentile(means, [2.5, 97.5]))
    assert audit.paired_test(rows, "a", "b", "musique_dev")["clusters"] == 9
    assert audit.paired_test(rows, "a", "a", "locomo")["pvalue"] == 1


def test_error_types_abstentions_and_divergence():
    rows = []
    for i, kind in enumerate(("none", "boolean", "extractive", "abstractive", "yes_no")):
        row = {"id": str(i), "group": "unanswerable" if i == 0 else "answerable",
               "references": [{"type": kind, "answer": "Unanswerable" if i == 0 else "x"}]}
        for view in TASK_VIEWS["probe_reader_replay"]:
            better = view == "run23_nolatent" and i == 0
            row[f"{view}_prediction"] = "NOT PrOvIdEd here" if better else "x"
            row[f"{view}_f1"] = 0.75 if better else 0.25
            row[f"{view}_judge_correct"] = not better
        rows.append(row)
    rows.append(dict(rows[-1], group="mixed", references=rows[0]["references"] + rows[1]["references"]))
    result = audit.error_taxonomy(rows, "qasper_test")
    assert set(result["by_group"]) == {"unanswerable", "yes_no", "mixed", "extractive", "abstractive"}
    assert result["by_group"]["yes_no"]["samples"] == 2
    assert result["by_group"]["unanswerable"]["run23_nolatent_judge_acc"] == 0
    assert result["by_group"]["mixed"]["run23_adaptive_orig_f1"] == 0.25
    stats = result["readers"]["run23_nolatent"]
    assert stats["abstention"]["answerable"] == 0 and stats["abstention"]["unanswerable"] == 1
    assert stats["words"]["mean"] == pytest.approx(8 / 6)
    assert stats["chars"]["median"] == 1
    for other in ("run22_replay", "base_qwen3_raw"):
        assert result["divergence"][other]["count"] == 1
        assert result["divergence"][other]["examples"][0]["id"] == "0"
    locomo = [dict(rows[0], group="adversarial", references=["x"]),
              dict(rows[1], group="temporal", references=["x"])]
    result = audit.error_taxonomy(locomo, "locomo")
    assert set(result["by_group"]) == {"adversarial", "temporal"}
    assert result["readers"]["run23_nolatent"]["abstention"]["unanswerable"] == 1
    lb = audit.error_taxonomy([dict(locomo[0], dataset="multifieldqa_en")] * 12, "longbench_qa")
    divergence = lb["LB/multifieldqa_en"]["divergence"]["run22_replay"]
    assert divergence["count"] == 12 and len(divergence["examples"]) == 10


def test_longbench_macro_and_significance():
    rows = []
    for subset in QA_SUBSETS:
        right = subset == "musique"
        for i in range(2 if right else 1):
            row = dict(source="longbench_qa", group=subset, dataset=subset, document_id=subset,
                       num_chunks=2, k_expanded=1 + i, exact_set_match=bool(i))
            for view in (*TASK_VIEWS["probe_r0_topk"], *TASK_VIEWS["probe_reader_replay"]):
                row[f"{view}_judge_correct"] = right
                row[f"{view}_f1"] = float(right)
            rows.append(row)
    significance = audit.significance(rows, rows, "longbench_qa", bootstrap_samples=50)
    assert set(significance["by_group"]) == set(QA_SUBSETS)
    for subset in significance["by_group"].values():
        assert subset["adaptive_nolatent-r0_topk"]["changed_set"]["samples"] == 1
        assert list(subset["run22_replay-run23_nolatent"]) == ["all"]
    summary = diagnostic_summary(rows, ["run22_replay"], "longbench_qa")
    assert summary["overall"]["run22_replay_f1"] == 2 / 7
    assert summary["macro"]["run22_replay_f1"] == 1 / 6
    assert summary["by_group"]["musique"]["strata"]["all_expanded"]["samples"] == 1


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    model_path = root / "qwen"
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "Word": 2, "Cairo": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>",
        chat_template="{{ messages[0].content }} {{ messages[1].content }} Assistant",
    )
    tokenizer.save_pretrained(model_path)
    torch.manual_seed(9)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=1, pad_token_id=1,
    )).save_pretrained(model_path)
    checkpoints = {}
    for stage in ("stage_a", "stage_b"):
        config = ExperimentConfig(
            stage=stage, model_name_or_path=str(model_path),
            model=ModelConfig.for_stage(stage, encoding=EncodingConfig(max_chunk_tokens=5, num_coarse_tokens=2),
                                        fine_prefill_answer="s_chain"),
            compute=ComputeConfig(dtype="float32", attention_implementation="sdpa"),
        )
        model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device="cpu")
        with torch.no_grad():
            for layer in model._lora_layers:
                for adapter in ("encoder", "decoder"):
                    layer.lora_B[adapter].weight.normal_(std=0.01)
        path = root / stage / "train/checkpoints/global_step_3/state.pt"
        path.parent.mkdir(parents=True)
        torch.save({"step": 3, "model": model.trainable_state_dict(), "config": config_to_dict(config)}, path)
        checkpoints[stage] = str(path)

    data = root / "musique_ans_v1.0_dev.jsonl"
    questions, details = [], []
    for i, trace in enumerate(([[0], [1]], [])):
        question = dict(id=f"2hop__{i}", question="Cairo?", answer="Cairo", source="musique")
        questions.append({
            **question, "paragraphs": [
                {"idx": j, "title": title, "paragraph_text": "Word Word", "is_supporting": j in (1, 3)}
                for j, title in enumerate(("Red", "Cairo", "Tan", "Teal"))
            ],
            "question_decomposition": [{"paragraph_support_idx": j, "answer": "x"} for j in (1, 3)],
        })
        details.append({
            **question, "index": i, "references": ["Cairo"], "num_chunks": 4,
            "evidence_sets": [[1, 3]], "evidence_chunks": [1, 3],
            "adaptive_expand_expansions": trace, "adaptive_expand_stop_reason": "m9",
        })
    write_jsonl(data, questions)
    source = root / "stage_b/eval/global_step_3/musique_dev"
    source.mkdir(parents=True)
    write_jsonl(source / "details.jsonl", details)
    write_json(source / "summary.json", {
        "task": "qa", "benchmark": "musique", "overall": {"samples": 2},
        "inputs": dict(data=str(data), dataset_id="musique_dev", max_samples=None, max_tokens=128,
                       max_new_tokens=2, batch_size=2),
        "checkpoint": {"stage": "stage_b", "path": checkpoints["stage_b"], "step": 3},
        "config": {**asdict(config.model), "seed": config.seed, "model_name_or_path": str(model_path)},
    })
    return source, checkpoints


@pytest.mark.parametrize("stage", ["stage_a", "stage_b"])
@torch.inference_mode()
def test_native_only_merges_decoder(tiny, stage):
    _, checkpoints = tiny
    model, _, _, _ = load_eval_model(checkpoints[stage], torch.device("cpu"), (stage,))
    tokens = torch.tensor([[2, 3, 1], [3, 0, 2]])
    model._activate("decoder")
    decoder = model.backbone(input_ids=tokens).logits
    model._activate("encoder")
    encoder = model.backbone(input_ids=tokens).logits
    with model.without_adapters():
        base = model.backbone(input_ids=tokens).logits
    merged = reader.merge_decoder(model)
    assert isinstance(merged, Qwen3ForCausalLM)
    actual = merged(input_ids=tokens).logits
    torch.testing.assert_close(actual, decoder, rtol=1e-5, atol=1e-6)
    for other in (encoder, base):
        assert (actual - other).abs().max() > 1e-4


def save_probe(directory, source, task, scores, graded=True, **extra):
    """写入与原探针相同的预测、摘要和 Judge 协议，用视图名区分每种预测。"""
    summary, details, digest = load_source(source)
    directory.mkdir(parents=True)
    rows, judgments = [], []
    for detail in details:
        row = question_row(detail)
        if task == "probe_r0_topk":
            row.update(r0_scores=[0.2, 0.5, 0.5, 0.8], exact_set_match=row["is_zero_expanded"],
                       adaptive_all_evidence_recall=0)
        label = {k: row[k] for k in ("index", "id", "source")}
        for view, (f1, correct) in scores.items():
            row[f"{view}_prediction"] = view
            row[f"{view}_f1"] = f1
            row[f"{view}_ecr"] = 1
            label[f"{view}_judge_correct"] = row["index"] < correct
            label[f"{view}_judge_reason"] = "judged"
        rows.append(row)
        judgments.append(label)
    views = list(scores)
    aggregate, key = (stratified_summary, task) if task in TASK_VIEWS else (diagnostic_summary, views)
    protocol = {"task": task, "views": views, "benchmark": "musique"}
    write_jsonl(directory / "details.jsonl", rows)
    write_json(directory / "summary.json", {
        **protocol, "source": str(source), "source_sha256": digest, "inputs": summary["inputs"],
        **aggregate(rows, key, "musique"), **extra,
    })
    if graded:
        joined = [r | j for r, j in zip(rows, judgments, strict=True)]
        write_jsonl(directory / "judge_details.jsonl", judgments)
        write_json(directory / "judge_summary.json", {
            **protocol, "model": JUDGE_MODEL, "system_prompt": judge_system_prompt("musique"), **JUDGE_OPTIONS,
            "details_sha256": hashlib.sha256((directory / "details.jsonl").read_bytes()).hexdigest(),
            **aggregate(joined, key, "musique", judge=True),
        })
    return directory


@pytest.fixture
def probes(tiny, tmp_path):
    source, _ = tiny
    root = tmp_path / "probes"
    one = save_probe(root / "exp1_r0_topk/musique_dev", source, "probe_r0_topk", {
        "adaptive_orig": (0.5, 1), "adaptive_nolatent": (0.75, 2), "r0_topk": (0.5, 1),
    })
    save_probe(root / "exp2_reader_replay/musique_dev", source, "probe_reader_replay", {
        "run23_adaptive_orig": (0.5, 1), "run23_nolatent": (0.75, 2),
        "run22_replay": (0.5, 1), "base_qwen3_raw": (0.25, 0),
    }, exp1_sha256=load_source(one)[2])
    return root


def test_audit_cli_real_chunking_and_rankings(tiny, probes, tmp_path):
    source, _ = tiny
    output = tmp_path / "audit"
    args = ["--source-root", str(source.parent), "--probe-root", str(probes), "--out-dir", str(output),
            "--datasets", "musique_dev", "--bootstrap-samples", "100", "--device", "cpu"]
    model_path = read(source / "summary.json")["config"]["model_name_or_path"]
    path = audit.main([*args, "--dense-model-path", model_path])
    assert path == output / "p0_1_report.json"
    data = read(path)["datasets"]["musique_dev"]
    ranks = list(read_qa_rows(output / "rankings/musique_dev.jsonl"))
    for i, row in enumerate(ranks):
        assert set(row) == {"index", "id", "num_chunks", "rankings"}
        assert (row["index"], row["id"], row["num_chunks"]) == (i, f"2hop__{i}", 4)
        assert row["rankings"]["r0"] == [3, 1, 2, 0]
        assert row["rankings"]["bm25"] == [1, 0, 2, 3]
        assert row["rankings"]["rrf_r0_bm25"] == [1, 3, 0, 2]
        for selector in ("dense", "rrf_r0_dense"):
            assert sorted(row["rankings"][selector]) == list(range(4))
    assert audit.rrf([2, 1, 0], [1, 2, 0]) == [2, 1, 0]
    curve = data["retrieval_curve"]
    assert curve["r0"]["2"]["all_evidence_recall"] == 1
    assert curve["r0"]["matched"]["evidence_recall"] == 0.5
    assert curve["r0"]["matched"]["evidence_precision"] == 1
    assert curve["loop"]["matched"]["evidence_recall"] == 0.25
    assert curve["bm25"]["2"]["evidence_recall"] == 0.5
    assert curve["bm25"]["R@3"] == 0.5 and curve["bm25"]["H@3"] == 1
    assert curve["bm25"]["MRR"] == 1 and curve["r0"]["16"]["evidence_precision"] == 0.5
    assert data["significance"]["adaptive_nolatent-r0_topk"]["changed_set"]["samples"] == 1
    assert data["significance"]["run22_replay-run23_nolatent"]["证据未全覆盖"]["samples"] == 2
    with pytest.raises(ValueError, match="overlaps"):
        audit.main([*args, "--out-dir", str(probes)])
    path = probes / "exp2_reader_replay/musique_dev/details.jsonl"
    path.write_text(" " + path.read_text())
    with pytest.raises(ValueError, match="details_sha256"):
        audit.main(args)


def observe_model(monkeypatch):
    """只记录调用，编码、KV 预填和解码均执行真实模型实现。"""
    calls = {}

    def trace(name, method):
        calls[name] = []

        def record(model, *args, **kwargs):
            calls[name].append(kwargs.get("expanded_sets"))
            return method(model, *args, **kwargs)
        return record

    cls = MemoryCoupledLatentLoopModel
    for name in ("encode_chunks", "encode_chunks_batch", "prefill_memory_batch", "generate_from_memories"):
        monkeypatch.setattr(cls, name, trace(name, getattr(cls, name)))
    return calls


def interrupt_write(monkeypatch, target):
    replace = Path.replace

    def fail(self, dest):
        if dest == target:
            raise OSError("interrupted batch")
        return replace(self, dest)

    monkeypatch.setattr(Path, "replace", fail)


def test_reader_zero_selection_no_encoder_and_resume(tmp_path, tiny, monkeypatch):
    source, checkpoints = tiny
    run = tmp_path / "reader"
    args = ["--source", str(source), "--stage-a-checkpoint", checkpoints["stage_a"],
            "--run-dir", str(run), "--device", "cpu", "--batch-size", "2", "--raw-batch-size", "1"]
    calls = observe_model(monkeypatch)
    with monkeypatch.context() as patch:
        interrupt_write(patch, run / "batches_r22_native_raw/batches/1.jsonl")
        with pytest.raises(OSError, match="interrupted"):
            reader.main(args)
    for stage in ("r22", "r23"):
        assert (run / f"batches_{stage}_drop_coarse/batches/0.jsonl").is_file()
    assert reader.main([*args, "--resume"]) == run
    assert reader.main([*args, "--resume"]) == run
    assert not calls["encode_chunks"] and not calls["encode_chunks_batch"]
    assert calls["generate_from_memories"] == [[{0, 1}, set()]] * 2
    result, rows, _ = load_source(run)
    assert result["task"] == "probe_reader_no_coarse" and len(result["views"]) == 4
    assert not rows[0]["is_zero_expanded"] and rows[1]["is_zero_expanded"]
    assert result["strata"]["non_all_expanded"]["samples"] == 2
    for prefix in ("run22", "run23"):
        for i, row in enumerate(rows):
            raw = f"{prefix}_native_raw"
            assert row[f"{raw}_empty_selection"] == bool(i)
            assert row[f"{raw}_selected_context_tokens"] == (0 if i else 10)
            assert row[f"{raw}_max_new_tokens"] == 2
            assert 0 < row[f"{raw}_generated_tokens"] <= 2
            assert row[f"{raw}_stop_reason"] in ("eos", "max_new_tokens")
            assert f"{prefix}_drop_coarse_em" in row and f"{raw}_f1" in row
        nonempty, empty = [r[f"{prefix}_drop_coarse_ecr"] for r in rows]
        assert 20 / nonempty - 20 / empty == pytest.approx(14)


@pytest.mark.parametrize("bad", ["r0:0", "dense:-2", "r0:1,r0:1", "bm25", "r0:1,"])
def test_invalid_specs(bad):
    with pytest.raises(ValueError):
        scan.parse_specs(bad)


def test_budget_scan_validation_and_resume(tiny, tmp_path, monkeypatch):
    source, checkpoints = tiny
    rankings, run = tmp_path / "rankings.jsonl", tmp_path / "scan"
    _, details, _ = load_source(source)
    ranks = [
        {**{k: r[k] for k in ("index", "id", "num_chunks")},
         "rankings": {"r0": [1, 3, 0, 2], "bm25": [3, 1, 2, 0] if i else [0, 2, 1, 3]}}
        for i, r in enumerate(details)
    ]
    specs = "r0:2,bm25:2,r0:4,bm25:12"
    parsed = scan.parse_specs(specs)
    for change in ({"index": 3}, {"id": "other"}, {"num_chunks": 3}, {"rankings": {"r0": [0, 1, 2, 3]}},
                   {"rankings": {"r0": [0, 0, 2, 3], "bm25": [0, 1, 2, 3]}}):
        with pytest.raises(ValueError):
            scan.validate_rankings([ranks[0] | change, ranks[1]], parsed, details)
    with pytest.raises(ValueError, match="length"):
        scan.validate_rankings(ranks[:1], parsed, details)
    write_jsonl(rankings, ranks)
    args = ["--source", str(source), "--rankings", str(rankings), "--run-dir", str(run),
            "--specs", specs, "--device", "cpu", "--batch-size", "1"]
    calls = observe_model(monkeypatch)
    with monkeypatch.context() as patch:
        interrupt_write(patch, run / "plan.json")
        with pytest.raises(OSError, match="interrupted"):
            scan.main(args)
    assert not (run / "plan.json").exists() and not calls["encode_chunks_batch"]
    with monkeypatch.context() as patch:
        interrupt_write(patch, run / "batches/1.jsonl")
        with pytest.raises(OSError, match="interrupted"):
            scan.main([*args, "--resume"])
    assert (run / "batches/0.jsonl").is_file() and not (run / "summary.json").exists()
    with pytest.raises(ValueError, match="plan changed"):
        scan.main([*args, "--specs", "bm25:2", "--resume"])
    assert scan.main([*args, "--resume"]) == run
    report, rows, _ = load_source(run)
    assert report["task"] == "probe_budget_k_scan"
    plan = read(run / "plan.json")
    assert plan["pending"] == [1]
    assert report["specs"] == plan["specs"] == specs.split(",")
    assert report["views"] == plan["views"] == ["r0_k2", "bm25_k2", "r0_k4", "bm25_k12"]
    assert len(calls["encode_chunks_batch"]) == len(calls["prefill_memory_batch"]) == 3
    # 第一题有三个不同集合，第二题有两个，后者因落盘中断重放一次。
    assert sum(map(len, calls["generate_from_memories"])) == 3 + 2 + 2
    for row in rows:
        assert row["bm25_k12_chunks"] == [0, 1, 2, 3]
        assert row["r0_k2_all_evidence_recall"] == 1
        for metric in ("f1", "em", "prediction", "confidence", "margin", "ecr", "evidence_precision"):
            assert row[f"bm25_k12_{metric}"] == row[f"r0_k4_{metric}"]
    assert rows[0]["bm25_k2_evidence_recall"] == 0
    assert report["overall"]["bm25_k2_evidence_recall"] == 0.5
    # 同一批内第二题只有部分条件与第一题的去重路径不同。
    other = tmp_path / "stage_a"
    scan.main([*args, "--reader", "stage_a", "--stage-a-checkpoint", checkpoints["stage_a"],
               "--run-dir", str(other), "--batch-size", "2"])
    assert len(calls["encode_chunks_batch"]) == len(calls["prefill_memory_batch"]) == 4
    assert list(map(len, calls["generate_from_memories"][-3:])) == [2, 1, 2]


def test_dynamic_judge_cross_task_reuse_resume_and_protection(tiny, probes, tmp_path, monkeypatch):
    source, _ = tiny
    one = probes / "exp1_r0_topk/musique_dev"
    two = probes / "exp2_reader_replay/musique_dev"
    run = save_probe(tmp_path / "readers", source, "probe_reader_no_coarse", {
        "run22_drop_coarse": (0.5, 1), "run23_drop_coarse": (0.5, 1), "run22_native_raw": (0.5, 1),
        "run23_native_raw": (0.5, 1),
    }, graded=False)
    rows = list(read_qa_rows(run / "details.jsonl"))
    for row in rows:
        row.update(run22_drop_coarse_prediction="run22_replay", run23_drop_coarse_prediction="r0_topk",
                   run22_native_raw_prediction="new", run23_native_raw_prediction="new")
    write_jsonl(run / "details.jsonl", rows)
    requests = []

    def grade(benchmark, item, prompt, provider):
        expected = "new" if len(requests) < 3 else "run22_replay"
        assert item["predicted_answer"] == expected and provider == "local"
        requests.append(item["question_id"])
        if len(requests) == 2:
            raise ConnectionError("interrupted Judge")
        return {"correct": True, "reason": "ok"}

    monkeypatch.setattr(judge, "resolve_credentials", lambda provider: None)
    monkeypatch.setattr(judge, "judge_answer", grade)
    with pytest.raises(ConnectionError, match="interrupted Judge"):
        judge.score_run(run, [one, two], concurrency=1, judge_provider="local")
    assert (run / "judge_pending.jsonl").exists()
    result = judge.score_run(run, [one, two], concurrency=1, judge_provider="local")
    assert result["views"] == read(run / "summary.json")["views"]
    assert requests == ["2hop__0", "2hop__1", "2hop__1"]
    assert result["judge_cache"] == dict(unique_pairs=6, cache_hits=5, api_calls=1, conflicts=0)
    assert not (run / "judge_pending.jsonl").exists()
    assert result["overall"]["run22_drop_coarse_judge_acc"] == 0.5
    assert result["overall"]["run22_native_raw_judge_acc"] == 1

    other = save_probe(tmp_path / "scan", source, "probe_budget_k_scan", {
        "rrf_r0_dense_k12": (0.5, 1), "r0_k2": (0.25, 0),
    }, graded=False)
    write_jsonl(other / "details.jsonl", [
        dict(question_row(row), rrf_r0_dense_k12_prediction="new", r0_k2_prediction="r0_topk")
        for row in load_source(source)[1]
    ])
    summary_path = judge.main(["--run-dir", str(other), "--reuse-judge-from", str(run)])
    assert read(summary_path)["judge_cache"] == dict(unique_pairs=4, cache_hits=4, api_calls=0, conflicts=0)
    assert judge.score_run(other)["overall"]["rrf_r0_dense_k12_judge_acc"] == 1
    assert judge.score_run(run, [other], force=True, judge_provider="local", concurrency=1)["judge_requests"] == 2
    assert requests[3:] == ["2hop__0", "2hop__1"]
    path = other / "details.jsonl"
    path.write_text(" " + path.read_text())
    with pytest.raises(ValueError, match="details_sha256"):
        judge.score_run(other)
    with pytest.raises(ValueError, match="read-only"):
        judge.score_run(tmp_path / "#23" / "run", force=True)
    with pytest.raises(ValueError, match="overlaps"):
        judge.score_run(run, [run], force=True)


def test_report_telescopes_both_readers_and_matches_loop(tiny, probes, tmp_path, capsys):
    source, _ = tiny
    root = tmp_path / "p0"
    audit_dir = root / "p0_1_audit_retrieval"
    audit_dir.mkdir(parents=True)
    write_json(audit_dir / "p0_1_report.json", {"datasets": {"musique_dev": {"samples": 2}}})
    save_probe(root / "p0_2_reader_no_coarse/musique_dev", source, "probe_reader_no_coarse", {
        "run22_drop_coarse": (0.625, 2), "run23_drop_coarse": (0.25, 0),
        "run22_native_raw": (0.375, 1), "run23_native_raw": (0.125, 1),
    })
    scan_dir = root / "p0_3_budget_k_scan/stage_b/musique_dev"
    save_probe(scan_dir, source, "probe_budget_k_scan", {"bm25_k4": (0.375, 2)},
               graded=False, reader="stage_b", specs=["bm25:4"])
    path = summarize.main(["--p0-root", str(root), "--probe-root", str(probes)])
    assert path == root / "report.json"
    report = read(path)
    assert report["p0_1_audit_retrieval"] == read(audit_dir / "p0_1_report.json")
    decomp = report["p0_2_reader_no_coarse"]["musique_dev"]["decomposition"]
    assert decomp["run22"]["f1"] == {
        "coarse_effect": -0.125, "wrap_and_budget_effect": 0.25, "lora_drift_vs_base": 0.125, "total": 0.25,
    }
    assert decomp["run23"]["judge_acc"] == {
        "coarse_effect": 1, "wrap_and_budget_effect": -0.5, "lora_drift_vs_base": 0.5, "total": 1,
    }
    for prefix in ("run22", "run23"):
        for metric in ("f1", "judge_acc"):
            terms = decomp[prefix][metric]
            assert (terms["coarse_effect"] + terms["wrap_and_budget_effect"]
                    + terms["lora_drift_vs_base"]) == terms["total"]
    points = report["p0_3_budget_k_scan"]["stage_b"]["musique_dev"]["points"]
    assert points["bm25_k4"]["f1"] == 0.375 and points["bm25_k4"]["judge_acc"] is None
    assert points["adaptive_orig"]["judge_acc"] == 0.5 and points["r0_topk"]["f1"] == 0.5
    output = capsys.readouterr().out
    assert "#23 Loop" in output and "R0 matched-K" in output
