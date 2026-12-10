"""用本地微型 Qwen3 验证独立评估入口与产物归属。"""

from dataclasses import replace
from html import escape
import json
import os
from pathlib import Path

import pytest
import torch

from latent_working_memory.v3_3_1 import MemoryCoupledLatentLoopModel, TrainingConfig, TrainingEngine
from latent_working_memory.v3_3_1 import model as model_module
from latent_working_memory.v3_3_1.chunking import Chunk
from latent_working_memory.v3_3_1.evaluation import _common, lm, qa
from latent_working_memory.v3_3_1.evaluation._common import (
    OutputTarget,
    prepare_output_dir,
    resolve_checkpoint,
    resolve_output_target,
)
from latent_working_memory.v3_3_1.evaluation._lm import (
    _evaluate_lm_item,
    _ntp_losses,
    causal_generate,
    causal_generate_batch,
)
from latent_working_memory.v3_3_1.losses import chunked_cross_entropy
import test_training_pipeline
from test_training_pipeline import read_rows, write_rows


local_model = test_training_pipeline.local_model


@pytest.fixture
def stage0_checkpoint(tmp_path, local_model):
    config, tokenizer, backbone = local_model
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer)
    engine = TrainingEngine(model, "cpu")
    engine.completed_steps = 3
    return engine.save_checkpoint(tmp_path / "stage0-run" / "train")


@pytest.fixture
def stage_a_checkpoint(tmp_path, local_model):
    config, tokenizer, backbone = local_model
    config = replace(config, stage="stage_a", training=TrainingConfig.for_stage("stage_a"))
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer)
    engine = TrainingEngine(model, "cpu")
    engine.completed_steps = 3
    return engine.save_checkpoint(tmp_path / "stage-a-run" / "train")


@pytest.fixture
def lm_data(tmp_path):
    path = tmp_path / "data/v3-3-1/lm/test.jsonl"
    path.parent.mkdir(parents=True)
    write_rows(path, [{
        "id": "text-1", "source": "fineweb", "split": "test",
        "paragraphs": ["A red fox.", "A blue sky."],
    }])
    return path


def test_resolve_checkpoint(tmp_path):
    run = tmp_path / "run"
    older = run / "checkpoints/global_step_9/state.pt"
    latest = run / "train/checkpoints/global_step_10/state.pt"
    for checkpoint in (older, latest):
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()

    assert resolve_checkpoint(run) == latest
    assert resolve_checkpoint(older.parent) == older
    assert resolve_checkpoint(latest) == latest
    latest.unlink()
    assert resolve_checkpoint(run) == older
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path / "missing")


@pytest.mark.parametrize("training_subdir", ["train", ""])
def test_resolve_output_target_follows_training_run(tmp_path, training_subdir):
    run = tmp_path / "stage0-run"
    step = "global_step_3"
    checkpoint = run / training_subdir / "checkpoints" / step / "state.pt"

    assert resolve_output_target(checkpoint, "result") == OutputTarget(
        run / "eval" / step / "result", run, run, step,
    )
    redirected_run = tmp_path / "other" / run.name
    assert resolve_output_target(checkpoint, "result", redirected_run.parent) == OutputTarget(
        redirected_run / "eval" / step / "result", run, redirected_run, step,
    )


def test_resolve_output_target_for_loose_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "loose/state.pt"
    for output_root in (None, tmp_path / "other"):
        eval_root = (output_root or tmp_path / "artifacts/v3-3-1") / "eval"
        assert resolve_output_target(checkpoint, "result", output_root) == OutputTarget(
            eval_root / "loose/result", None, eval_root, "loose",
        )


@pytest.mark.parametrize(
    "output_id", ["", " ", " result", "result ", ".", "..", "a/b", "a\\b", "a\0b"],
)
def test_resolve_output_target_rejects_invalid_ids(tmp_path, output_id):
    with pytest.raises(ValueError):
        resolve_output_target(tmp_path / "state.pt", output_id)


def test_prepare_output_dir_protects_inputs(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text("source", encoding="utf-8")
    for unsafe_output in (tmp_path, data):
        with pytest.raises(ValueError):
            prepare_output_dir(unsafe_output, [data], overwrite=True)

    not_a_directory = tmp_path / "file"
    not_a_directory.touch()
    with pytest.raises(ValueError):
        prepare_output_dir(not_a_directory, [data], overwrite=True)

    output = tmp_path / "output"
    output.mkdir()
    (output / "details.jsonl").symlink_to(data)
    with pytest.raises(ValueError, match="separate output file"):
        prepare_output_dir(output, [data], overwrite=True)
    assert data.read_text(encoding="utf-8") == "source"


@pytest.mark.parametrize(("data", "output_id"), [
    ("musique-dev-ext/dev.jsonl", "musique-dev-ext"),
    ("multihop-gold-qa/dev.jsonl", "multihop-gold-qa"),
    ("variant/qa-sa/train.jsonl", "qa-sa"),
    ("musique/TEST.jsonl", "musique"),
    ("musique/QA.jsonl", "musique"),
    ("musique/custom.jsonl", "custom"),
])
def test_default_qa_output_id(tmp_path, data, output_id):
    assert qa.default_qa_output_id(tmp_path / data) == output_id


def assert_products(output, task, heading):
    assert {path.name for path in output.iterdir()} == {
        "summary.json", "details.jsonl", "qualitative.md",
    }
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert {"checkpoint", "config", "inputs", "overall", "by_source"} <= summary.keys()
    assert summary["task"] == task
    assert summary["output_id"] == output.name
    assert (output / "qualitative.md").read_text(encoding="utf-8").startswith(heading)
    return summary


def assert_overwrite(main, argv, output, monkeypatch):
    (output / "stale.txt").write_text("old output", encoding="utf-8")
    original = {path.name: path.read_bytes() for path in output.iterdir()}

    def reject_model_load(*args, **kwargs):
        pytest.fail("model loaded before output check")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", reject_model_load)
        with pytest.raises(FileExistsError, match="evaluation output already exists"):
            main(argv)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == original

    assert main([*argv, "--overwrite"]) == output
    assert {path.name for path in output.iterdir()} == original.keys() - {"stale.txt"}


def test_lm_main(tmp_path, stage0_checkpoint, lm_data, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "stage0-run"
    argv = ["--checkpoint", str(run), "--device", "cpu", "--num-ae-gen", "1"]
    output = run / "eval/global_step_3/lm_test"
    assert lm.main(argv) == output
    summary = assert_products(output, "lm", "# LM 生成样例\n\n## AE 重构\n\n")
    assert summary["checkpoint"] == {"path": str(stage0_checkpoint), "step": 3, "stage": "stage0"}
    assert summary["inputs"]["data"] == str(lm_data.resolve())
    assert summary["inputs"]["split"] == "test"
    assert summary["overall"]["samples"] == summary["overall"]["ae_gen_samples"] == 1
    assert summary["by_source"] == {"fineweb": summary["overall"]}
    row, = read_rows(output / "details.jsonl")
    assert row["id"] == "text-1"
    assert row["ntp_tokens"] > 0 and row["ae_tokens"] > 0
    assert {"ae_reference", "ae_prediction"} <= row.keys()

    assert_overwrite(lm.main, argv, output, monkeypatch)
    redirected_root = tmp_path / "other"
    redirected = redirected_root / "stage0-run/eval/global_step_3/custom-lm"
    redirected_argv = [*argv, "--output-id", "custom-lm", "--output-root", str(redirected_root)]
    assert lm.main(redirected_argv) == redirected
    assert_products(redirected, "lm", "# LM 生成样例")


def test_qa_main(tmp_path, stage0_checkpoint, lm_data, monkeypatch):
    step_dir = tmp_path / "stage0-run/eval/global_step_3"
    common = ["--checkpoint", str(stage0_checkpoint), "--device", "cpu"]
    lm_output = lm.main([*common, "--data", str(lm_data), "--num-ae-gen", "0"])
    assert lm_output == step_dir / "lm_test"
    lm_summary = (lm_output / "summary.json").read_bytes()

    data = tmp_path / "multihop-gold-qa/dev.jsonl"
    ext = tmp_path / "musique-dev-ext/dev.jsonl"
    row = {
        "question": "Which river?", "answer": "Nile", "answer_aliases": ["the Nile"], "split": "dev",
        "supporting_indices": [0, 1], "native_paragraph_count": 2,
        "paragraphs": [{"title": "Map", "text": "A bridge."}, {"title": "River", "text": "Nile."}],
    }
    musique = {**row, "id": "m1", "source": "musique"}
    hotpotqa = {**row, "id": "h1", "source": "hotpotqa", "supporting_indices": [0]}
    for path, rows in ((data, [musique, hotpotqa]), (ext, [dict(musique, source="musique-dev-ext")])):
        path.parent.mkdir()
        write_rows(path, rows)

    common += ["--max-new-tokens", "2"]
    argv = [*common, "--data", str(data)]
    output = step_dir / "multihop-gold-qa"
    assert qa.main(argv) == output
    summary = assert_products(output, "qa", "# QA 生成样例\n\n")
    assert summary["inputs"]["read_mode"] == "causal"
    assert summary["overall"]["samples"] == 2
    assert list(summary["by_source"]) == ["hotpotqa", "musique"]
    details = read_rows(output / "details.jsonl")
    assert [detail["id"] for detail in details] == ["m1", "h1"]
    metrics = ("zero_expand_em", "zero_expand_f1", "zero_expand_confidence", "zero_expand_margin")
    for detail in details:
        assert detail.keys() == {
            "index", "id", "source", "question", "references", "zero_expand_prediction", "zero_expand_easy", *metrics,
        }
        group = summary["by_source"][detail["source"]]
        assert group == {
            "samples": 1,
            **{metric: detail[metric] for metric in metrics},
            "zero_expand_easy_rate": float(detail["zero_expand_easy"]),
        }
    assert summary["overall"] == pytest.approx({
        "samples": 2,
        **{
            metric: sum(group[metric] for group in summary["by_source"].values()) / 2
            for metric in (*metrics, "zero_expand_easy_rate")
        },
    })
    qualitative = (output / "qualitative.md").read_text(encoding="utf-8")
    assert qualitative.count("\n生成\n\n<pre>") == 2
    for detail in details:
        assert f"\n生成\n\n<pre>{escape(detail['zero_expand_prediction'])}</pre>" in qualitative

    ext_output = step_dir / "musique-dev-ext"
    assert qa.main([*common, "--data", str(ext)]) == ext_output
    ext_summary = assert_products(ext_output, "qa", "# QA 生成样例")
    assert ext_summary["by_source"] == {"musique-dev-ext": ext_summary["overall"]}
    assert_overwrite(qa.main, argv, output, monkeypatch)
    redirected_root = tmp_path / "other"
    redirected = redirected_root / "stage0-run/eval/global_step_3/custom-qa"
    redirected_argv = [*argv, "--output-id", "custom-qa", "--output-root", str(redirected_root)]
    assert qa.main(redirected_argv) == redirected
    assert_products(redirected, "qa", "# QA 生成样例")
    assert {path.name for path in step_dir.iterdir()} == {
        "lm_test", "multihop-gold-qa", "musique-dev-ext",
    }
    assert (lm_output / "summary.json").read_bytes() == lm_summary


def test_qa_main_stage_a_zero_and_gold_expand(tmp_path, stage_a_checkpoint, lm_data, monkeypatch):
    data = tmp_path / "qa.jsonl"
    rows = [
        {
            "id": f"qa-{i}", "source": "musique" if i % 2 else "hotpotqa",
            "question": "Which " + "river " * (i + 1) + "?", "answer": "Nile",
            "answer_aliases": ["the Nile"], "supporting_indices": [] if i == 1 else [0],
            "native_paragraph_count": i + 1,
            "paragraphs": [
                {"title": f"Map {j}", "text": "The longest river here is the Nile. " * 2}
                for j in range(i + 1)
            ],
        }
        for i in range(5)
    ]
    write_rows(data, rows)
    common = ["--checkpoint", str(stage_a_checkpoint), "--device", "cpu"]
    argv = [*common, "--data", str(data), "--max-new-tokens", "5"]
    single = qa.main([*argv, "--batch-size", "1", "--output-id", "qa-single"])
    calls = []
    generate = MemoryCoupledLatentLoopModel.prefill_generate_batch

    def record_generate(model, samples, coarse_list, max_new_tokens=32, expanded_sets=None):
        calls.append((len(samples), expanded_sets is not None))
        if expanded_sets is not None:
            assert list(expanded_sets) == [set(sample["evidence"]) for sample in samples]
            assert all(expanded_sets)
        return generate(model, samples, coarse_list, max_new_tokens, expanded_sets)

    monkeypatch.setattr(MemoryCoupledLatentLoopModel, "prefill_generate_batch", record_generate)
    batched = qa.main([*argv, "--batch-size", "4", "--output-id", "qa-batched"])
    assert calls == [(4, False), (3, True), (1, False), (1, True)]

    ref, actual = [assert_products(output, "qa", "# QA 生成样例\n\n") for output in (single, batched)]
    assert [summary["inputs"]["batch_size"] for summary in (ref, actual)] == [1, 4]
    for summary in (ref, actual):
        assert summary["inputs"]["read_mode"] == "block_prefill"
        assert summary["checkpoint"]["stage"] == "stage_a"
        assert "ntp_token_share" not in summary["config"]
    assert actual["by_source"].keys() == ref["by_source"].keys() == {"hotpotqa", "musique"}
    metrics = {
        "samples", "zero_expand_em", "zero_expand_f1", "zero_expand_confidence", "zero_expand_margin",
        "zero_expand_easy_rate", "zero_expand_ecr", "gold_expand_em", "gold_expand_f1", "gold_expand_ecr",
    }
    for group, expected_group in zip(
        [actual["overall"], *actual["by_source"].values()],
        [ref["overall"], *ref["by_source"].values()],
        strict=True,
    ):
        assert group.keys() == metrics
        assert group == pytest.approx(expected_group, rel=1e-5, abs=1e-5)

    details = read_rows(batched / "details.jsonl")
    assert [row["id"] for row in details] == [row["id"] for row in rows]
    for row, expected_row in zip(details, read_rows(single / "details.jsonl"), strict=True):
        assert row.keys() == {
            "index", "id", "source", "question", "references", "num_chunks", "evidence_chunks",
            "zero_expand_prediction", "zero_expand_f1", "zero_expand_em", "zero_expand_confidence",
            "zero_expand_margin", "zero_expand_easy", "zero_expand_ecr",
            "gold_expand_prediction", "gold_expand_em", "gold_expand_f1", "gold_expand_ecr",
        }
        assert row == pytest.approx(expected_row, rel=1e-5, abs=1e-5)
        assert row["num_chunks"] > 0
        assert row["evidence_chunks"] == sorted(set(row["evidence_chunks"]))
        if row["id"] == "qa-1":
            assert row["evidence_chunks"] == []
            for key in ("prediction", "em", "f1", "ecr"):
                assert row[f"gold_expand_{key}"] == row[f"zero_expand_{key}"]
        else:
            assert row["evidence_chunks"]
            assert 0 < row["gold_expand_ecr"] < row["zero_expand_ecr"]
    qualitative = (batched / "qualitative.md").read_text(encoding="utf-8")
    assert qualitative == (single / "qualitative.md").read_text(encoding="utf-8")
    for label, key in (("零展开生成", "zero_expand_prediction"), ("真值展开生成", "gold_expand_prediction")):
        assert qualitative.count(f"{label}\n\n<pre>") == len(rows)
        for row in details:
            assert f"{label}\n\n<pre>{escape(row[key])}</pre>" in qualitative

    with pytest.raises(ValueError, match="evaluation requires a stage0 checkpoint, got stage_a"):
        lm.main([*common, "--data", str(lm_data)])


def test_qa_main_native_musique_jsonl(tmp_path, stage_a_checkpoint, monkeypatch):
    native_rows = [
        {
            "id": f"2hop__{i}",
            "question": f"Where is landmark {i}?",
            "answer": "Cairo",
            "answer_aliases": ["Cairo city"],
            "answerable": True,
            "paragraphs": [
                {"idx": 10, "title": "Distractor", "paragraph_text": "Unrelated note.", "is_supporting": False},
                {"idx": 20, "title": "Fact A", "paragraph_text": "Landmark is by the Nile.", "is_supporting": True},
                {"idx": 30, "title": "Fact B", "paragraph_text": "The Nile passes through Cairo.", "is_supporting": True},
            ],
            "question_decomposition": [
                {"id": 1, "question": "River?", "answer": "Nile", "paragraph_support_idx": 20},
                {"id": 2, "question": "City?", "answer": "Cairo", "paragraph_support_idx": 30},
            ],
        }
        for i in range(2)
    ]
    prepared_rows = [
        {
            "id": row["id"],
            "source": "musique",
            "question": row["question"],
            "answer": row["answer"],
            "answer_aliases": row["answer_aliases"],
            "paragraphs": [{"title": p["title"], "text": p["paragraph_text"]} for p in row["paragraphs"]],
            "native_paragraph_count": len(row["paragraphs"]),
            "supporting_indices": [1, 2],
            "hop_order": [1, 2],
        }
        for row in native_rows
    ]
    native_data = tmp_path / "musique_ans_v1.0_dev.jsonl"
    prepared_data = tmp_path / "multihop-gold-qa/dev.jsonl"
    prepared_data.parent.mkdir(parents=True, exist_ok=True)
    write_rows(native_data, native_rows)
    write_rows(prepared_data, prepared_rows)

    common = ["--checkpoint", str(stage_a_checkpoint), "--device", "cpu", "--max-new-tokens", "5"]
    native_out = qa.main([*common, "--data", str(native_data)])
    prepared_out = qa.main([*common, "--data", str(prepared_data), "--output-id", "prepared-ref"])

    assert native_out == tmp_path / "stage-a-run/eval/global_step_3/musique_ans_v1.0_dev"
    native_summary = assert_products(native_out, "qa", "# QA 生成样例\n\n")
    prepared_summary = assert_products(prepared_out, "qa", "# QA 生成样例\n\n")
    assert native_summary["by_source"].keys() == {"musique"}
    assert native_summary["overall"] == pytest.approx(prepared_summary["overall"], rel=1e-5, abs=1e-5)
    assert read_rows(native_out / "details.jsonl") == pytest.approx(
        read_rows(prepared_out / "details.jsonl"), rel=1e-5, abs=1e-5,
    )

    def reject_model_load(*args, **kwargs):
        pytest.fail("model loaded before input validation")

    unanswerable = tmp_path / "unanswerable.jsonl"
    write_rows(unanswerable, [{**native_rows[0], "answerable": False}])
    unsupported = tmp_path / "unsupported.jsonl"
    write_rows(unsupported, [{"id": "bad-1", "paragraphs": [{"title": "A", "text": "B"}]}])
    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", reject_model_load)
        with pytest.raises(ValueError, match="unanswerable MuSiQue question"):
            qa.main([*common, "--data", str(unanswerable), "--output-id", "bad-unanswerable"])
        with pytest.raises(ValueError, match="unsupported QA row format"):
            qa.main([*common, "--data", str(unsupported), "--output-id", "bad-format"])


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize("wrap_memory", [True, False])
@pytest.mark.parametrize("stage", ["stage0", "stage_a"])
@torch.inference_mode()
def test_batch_encoding_and_generation_match_single_rows(local_model, attention, wrap_memory, stage, monkeypatch):
    config, tokenizer, backbone = local_model
    config = replace(
        config,
        stage=stage,
        training=TrainingConfig.for_stage(stage),
        compute=replace(config.compute, attention_implementation=attention),
        model=replace(config.model, wrapping=replace(config.model.wrapping, wrap_memory=wrap_memory)),
    )
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer).eval()
    assert model.decoder.config._attn_implementation == attention
    chunk_groups = [
        [Chunk((3, 4)), Chunk((5, 6, 7)), Chunk((8,))],
        [Chunk((16,))],
        [Chunk((22, 23, 24, 25)), Chunk((26, 27))],
        [Chunk((28, 29, 30)), Chunk((31,)), Chunk((32, 33))],
    ]
    samples = [
        {"chunks": chunks, "system_ids": system, "question_ids": question}
        for chunks, system, question in zip(
            chunk_groups,
            [(34, 35), (), (34, 35), (36, 37, 38, 39)],
            [(40,), (41, 42, 43), (44, 45), (46, 47, 48, 49)],
            strict=True,
        )
    ]
    single_coarse = [model.encode_chunks(chunks) for chunks in chunk_groups]
    batched_coarse = model.encode_chunks_batch(chunk_groups)
    for single, batched in zip(single_coarse, batched_coarse, strict=True):
        torch.testing.assert_close(single, batched, rtol=1e-5, atol=1e-5)
    if stage == "stage0":
        assert causal_generate_batch(model, samples, batched_coarse, 5) == [
            causal_generate(model, sample, coarse, 5)
            for sample, coarse in zip(samples, single_coarse, strict=True)
        ]
        batch_results = model.causal_generate_batch(samples, batched_coarse, 5)
        single_results = []
        for sample, coarse in zip(samples, single_coarse, strict=True):
            prompt, _ = model._stage0_inputs(dict(sample, kind="ae", answer_ids=[]), coarse)
            with model.backbone.disable_adapter():
                reference = model._generate_with_scores(model_module._View([], [], [], None), prompt, 5)
            assert model.causal_generate_batch([sample], [coarse], 5) == [reference]
            single_results.append(reference)
    else:
        calls = []
        prefill_units = model_module.prefill_units

        def count_prefills(decoder, units, *args, **kwargs):
            calls.append(len(units))
            return prefill_units(decoder, units, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(model_module, "prefill_units", count_prefills)
            batch_results = model.prefill_generate_batch(samples, batched_coarse, 5)
        assert calls == [sum(map(len, chunk_groups))] + [1] * (2 + wrap_memory)
        single_results = [
            model.prefill_generate_batch([sample], [coarse], 5)[0]
            for sample, coarse in zip(samples, single_coarse, strict=True)
        ]
    for result, reference in zip(batch_results, single_results, strict=True):
        tokens, logps, margins = result
        ref_tokens, ref_logps, ref_margins = reference
        assert tokens == ref_tokens
        assert logps == pytest.approx(ref_logps, rel=1e-5, abs=1e-5)
        assert margins == pytest.approx(ref_margins, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("wrap_fine", [True, False])
@torch.inference_mode()
def test_prefill_generate_batch_with_expanded_sets_matches_single_rows(local_model, wrap_fine):
    config, tokenizer, backbone = local_model
    config = replace(
        config, stage="stage_a", training=TrainingConfig.for_stage("stage_a"),
        model=replace(config.model, wrapping=replace(config.model.wrapping, wrap_fine=wrap_fine)),
    )
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer).eval()
    samples = [
        {"chunks": [Chunk((3, 4)), Chunk((5, 6, 7)), Chunk((8,))],
         "system_ids": (9, 10), "question_ids": (11, 12)},
        {"chunks": [Chunk((13,)), Chunk((14, 15, 16, 17))], "question_ids": (18,)},
    ]
    coarse = model.encode_chunks_batch([sample["chunks"] for sample in samples])
    expanded_sets = [{0, 2}, {0, 1}]
    batched = model.prefill_generate_batch(samples, coarse, 5, expanded_sets=expanded_sets)
    for sample, slots, expanded, result in zip(samples, coarse, expanded_sets, batched, strict=True):
        memory = model.prefill_memory(sample["chunks"], sample.get("system_ids", ()), slots)
        reference = model._generate_with_scores(
            model._view(memory, expanded), model._question(sample["question_ids"]), 5,
        )
        assert model.prefill_generate_batch([sample], [slots], 5, expanded_sets=[expanded]) == [reference]
        tokens, logps, margins = result
        ref_tokens, ref_logps, ref_margins = reference
        assert tokens == ref_tokens
        assert logps == pytest.approx(ref_logps, rel=1e-5, abs=1e-5)
        assert margins == pytest.approx(ref_margins, rel=1e-5, abs=1e-5)

    for invalid in ([{0}], [{-1}, set()], [set(), {2}]):
        with pytest.raises(ValueError):
            model.prefill_generate_batch(samples, coarse, 5, expanded_sets=invalid)


@pytest.mark.parametrize("stage", ["stage0", "stage_a"])
def test_batch_with_empty_context_stops_each_row_at_eos(local_model, monkeypatch, stage):
    config, tokenizer, backbone = local_model
    config = replace(
        config, stage=stage, training=TrainingConfig.for_stage(stage),
        model=replace(config.model, wrapping=replace(config.model.wrapping, wrap_memory=False)),
    )
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer).eval()
    eos = tokenizer.eos_token_id
    model.backbone.get_base_model().generation_config.eos_token_id = None
    choices = iter([[eos, 7], [8, eos]])

    def scripted_logits(hidden):
        logits = hidden.new_zeros((len(hidden), len(tokenizer)))
        logits[torch.arange(len(hidden)), next(choices)] = 10
        return logits

    monkeypatch.setattr(model.lm_head, "forward", scripted_logits)
    samples = [{"chunks": [], "question_ids": ids} for ids in [(3,), (4, 5, 6)]]
    coarse = model.decoder.embed_tokens.weight.new_empty((0, 2, 16))
    decode = model.causal_generate_batch if stage == "stage0" else model.prefill_generate_batch
    assert decode([], []) == []
    assert decode(samples, [coarse, coarse], 0) == [([], [], []), ([], [], [])]
    results = decode(samples, [coarse, coarse], 5)
    assert [tokens for tokens, _, _ in results] == [[eos], [7, eos]]
    assert [len(logps) for _, logps, _ in results] == [1, 2]
    assert [len(margins) for _, _, margins in results] == [1, 2]
    if stage == "stage0":
        choices = iter([[eos, 7], [8, eos]])
        assert decode(samples, [coarse, coarse], 5, score=False) == [([eos], [], []), ([7, eos], [], [])]
        choices = iter([[eos, 7], [8, eos]])
        assert causal_generate_batch(model, samples, [coarse, coarse], 5) == [[], [7]]


@torch.inference_mode()
def test_ntp_no_context_matches_unpadded_losses(local_model):
    config, tokenizer, backbone = local_model
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer).eval()
    chunks = [Chunk(ids) for ids in [(3, 4), (5,), (6, 7), (8, 9, 10, 11), (12,), (13, 14, 15)]]
    sample = {"kind": "ntp", "chunks": chunks, "spans": ((1, 2), (1, 2))}
    count = model.stage0_token_count(sample)
    coarse = model.encode_chunks(chunks)
    sep = tokenizer.encode("\n\n", add_special_tokens=False)
    with model.backbone.disable_adapter():
        _, _, batched_loss = _ntp_losses(model, sample, coarse, tokenizer, count)
        total = 0.0
        for tokens in [(5, 6, 7), (12, 13, 14, 15)]:
            ids = model._ids([*sep, *tokens[:-1]])[None]
            hidden = model.decoder(input_ids=ids, use_cache=False).last_hidden_state
            total += float(chunked_cross_entropy(
                hidden[0, -len(tokens):], model._ids(tokens), model.lm_head,
                reduction="sum",
            ))
    assert batched_loss == pytest.approx(total / count, rel=1e-5, abs=1e-5)


@torch.inference_mode()
def test_lm_ae_reference_uses_raw_tokens(local_model):
    config, tokenizer, backbone = local_model
    model = MemoryCoupledLatentLoopModel(config, backbone=backbone, tokenizer=tokenizer).eval()
    chunks = [Chunk((3, 4)), Chunk((5, 6, 7))]
    coarse = model.encode_chunks(chunks)
    with model.backbone.disable_adapter():
        result, _, reference = _evaluate_lm_item(
            model, {"id": "lm", "source": "test"}, tokenizer, config, 0, chunks, coarse,
        )
    assert reference in ([3, 4], [5, 6, 7], [3, 4, 5, 6, 7])
    assert result["ae_tokens"] == len(reference) + 1


def test_lm_main_batch_metrics_and_generation_match_single_rows(tmp_path, stage0_checkpoint):
    data = tmp_path / "lm.jsonl"
    rows = [
        {
            "id": f"lm-{i}", "source": "fineweb" if i % 2 else "wikipedia", "split": "test",
            "title": f"Passage {i}" if i % 2 else None,
            "paragraphs": [f"A short paragraph with {i + 3} words."] * n,
        }
        for i, n in enumerate([3, 1, 4, 2, 5])
    ]
    write_rows(data, rows)
    argv = ["--checkpoint", str(stage0_checkpoint), "--data", str(data), "--device", "cpu", "--num-ae-gen", "4"]
    single = lm.main([*argv, "--batch-size", "1", "--output-id", "lm-single"])
    batched = lm.main([*argv, "--batch-size", "4", "--output-id", "lm-batched"])

    summaries = [
        json.loads((output / "summary.json").read_text(encoding="utf-8"))
        for output in (single, batched)
    ]
    ref, actual = summaries
    assert [summary["inputs"]["batch_size"] for summary in summaries] == [1, 4]
    assert actual["overall"]["ae_gen_samples"] == 4
    assert actual["overall"] == pytest.approx(ref["overall"], rel=1e-5, abs=1e-5)
    assert actual["by_source"].keys() == ref["by_source"].keys()
    for source in ref["by_source"]:
        assert actual["by_source"][source] == pytest.approx(ref["by_source"][source], rel=1e-5, abs=1e-5)
    details = read_rows(batched / "details.jsonl")
    assert [row["id"] for row in details] == [row["id"] for row in rows]
    for row, expected in zip(details, read_rows(single / "details.jsonl"), strict=True):
        assert row == pytest.approx(expected, rel=1e-5, abs=1e-5)
    assert (batched / "qualitative.md").read_bytes() == (single / "qualitative.md").read_bytes()


def test_qa_main_batch_scores_and_order_match_single_rows(tmp_path, stage0_checkpoint, monkeypatch):
    data = tmp_path / "qa.jsonl"
    rows = [
        {
            "id": f"qa-{i}", "source": "musique" if i % 2 else "hotpotqa",
            "question": "Which " + "river " * (i + 1) + "?", "answer": "Nile", "answer_aliases": ["the Nile"],
            "supporting_indices": [0] if i % 2 else [0, 1], "native_paragraph_count": n,
            "paragraphs": [{"title": f"Map {j}", "text": "The longest river here is the Nile."} for j in range(n)],
        }
        for i, n in enumerate([7, 2, 6, 3, 4])
    ]
    write_rows(data, rows)
    argv = ["--checkpoint", str(stage0_checkpoint), "--data", str(data), "--device", "cpu", "--max-new-tokens", "5"]
    single = qa.main([*argv, "--batch-size", "1", "--output-id", "qa-single"])
    executed = []
    evaluate_batch = qa._evaluate_qa_batch

    def record_batch(model, tokenizer, batch, max_new_tokens):
        executed.append([i for i, _, _ in batch])
        return evaluate_batch(model, tokenizer, batch, max_new_tokens)

    monkeypatch.setattr(qa, "_evaluate_qa_batch", record_batch)
    batched = qa.main([*argv, "--batch-size", "4", "--output-id", "qa-batched"])
    assert list(map(len, executed)) == [4, 1] and executed[-1] == [0]
    expected = read_rows(single / "details.jsonl")
    actual = read_rows(batched / "details.jsonl")
    assert [row["index"] for row in actual] == list(range(len(rows)))
    assert [row["id"] for row in actual] == [row["id"] for row in rows]
    for ref, row in zip(expected, actual, strict=True):
        assert row == pytest.approx(ref, rel=1e-5, abs=1e-5)
    assert (batched / "qualitative.md").read_bytes() == (single / "qualitative.md").read_bytes()

    ref, actual = [
        json.loads((output / "summary.json").read_text(encoding="utf-8"))
        for output in (single, batched)
    ]
    assert ref["inputs"]["batch_size"] == 1 and actual["inputs"]["batch_size"] == 4
    assert actual["by_source"].keys() == ref["by_source"].keys()
    groups = [actual["overall"], *actual["by_source"].values()]
    expected_groups = [ref["overall"], *ref["by_source"].values()]
    for group, expected_group in zip(groups, expected_groups, strict=True):
        assert group == pytest.approx(expected_group, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("main", [lm.main, qa.main])
@pytest.mark.parametrize("batch_size", [0, -1])
def test_eval_rejects_nonpositive_batch_size(main, batch_size, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--checkpoint", "state.pt", "--data", "samples.jsonl", "--batch-size", str(batch_size)])
    assert exc.value.code == 2
    assert "--batch-size must be positive" in capsys.readouterr().err


def test_eval_shell_entry_points():
    implementation = Path(lm.__file__).resolve().parents[1]
    for name in ("eval_lm.sh", "eval_qa.sh"):
        script = implementation / "scripts" / name
        assert script.is_file() and os.access(script, os.X_OK)
    assert not (implementation / "scripts/eval_stage0.sh").exists()
    assert not (implementation / "evaluation/stage0.py").exists()


def test_gather_ordered_rows_empties_cuda_cache_before_gather(monkeypatch):
    calls = []
    monkeypatch.setattr(_common.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_common.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(_common.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(_common.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_common.torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))

    def fake_gather(local_rows, gathered, dst=0):
        calls.append("gather_object")
        assert dst == 0
        gathered[:] = [local_rows, [{"index": 1, "id": "b"}]]

    monkeypatch.setattr(_common.dist, "gather_object", fake_gather)
    rows = _common.gather_ordered_rows([{"index": 2, "id": "c"}, {"index": 0, "id": "a"}])
    assert calls == ["empty_cache", "gather_object"]
    assert [row["id"] for row in rows] == ["a", "b", "c"]
