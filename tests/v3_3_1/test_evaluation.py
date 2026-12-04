"""用本地微型 Qwen3 验证独立评估入口与产物归属。"""

import json
import os
from pathlib import Path

import pytest
import torch

from latent_working_memory.v3_3_1 import MemoryCoupledLatentLoopModel, TrainingEngine
from latent_working_memory.v3_3_1.evaluation import lm, qa
from latent_working_memory.v3_3_1.evaluation._common import (
    OutputTarget,
    prepare_output_dir,
    resolve_checkpoint,
    resolve_output_target,
)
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
def lm_data(tmp_path):
    path = tmp_path / "test" / "lm.jsonl"
    path.parent.mkdir()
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
    ("musique-dev-ext/qa.jsonl", "musique-dev-ext"),
    ("multihop-gold-heldout/qa.jsonl", "multihop-gold-heldout"),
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
    run = tmp_path / "stage0-run"
    argv = ["--checkpoint", str(run), "--data", str(lm_data), "--device", "cpu", "--num-ae-gen", "1"]
    output = run / "eval/global_step_3/lm_test"
    assert lm.main(argv) == output
    summary = assert_products(output, "lm", "# LM 生成样例\n\n## AE 重构\n\n")
    assert summary["checkpoint"] == {"path": str(stage0_checkpoint), "step": 3, "stage": "stage0"}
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

    data = tmp_path / "multihop-gold-heldout/qa.jsonl"
    ext = tmp_path / "musique-dev-ext/qa.jsonl"
    row = {
        "question": "Which river?", "answer": "Nile", "answer_aliases": ["the Nile"],
        "supporting_indices": [0, 1], "native_paragraph_count": 2,
        "paragraphs": [{"title": "Map", "text": "A bridge."}, {"title": "River", "text": "Nile."}],
    }
    musique = {**row, "id": "m1", "source": "musique"}
    hotpotqa = {**row, "id": "h1", "source": "hotpotqa", "supporting_indices": [0]}
    for path, rows in ((data, [musique, hotpotqa]), (ext, [musique])):
        path.parent.mkdir()
        write_rows(path, rows)

    common += ["--max-new-tokens", "2"]
    argv = [*common, "--data", str(data)]
    output = step_dir / "multihop-gold-heldout"
    assert qa.main(argv) == output
    summary = assert_products(output, "qa", "# QA 生成样例\n\n")
    assert summary["overall"]["samples"] == 2
    assert list(summary["by_source"]) == ["hotpotqa", "musique"]
    details = read_rows(output / "details.jsonl")
    assert [detail["id"] for detail in details] == ["m1", "h1"]
    for detail in details:
        group = summary["by_source"][detail["source"]]
        assert group["samples"] == 1
        assert group["causal"] == {metric: detail["causal"][metric] for metric in ("em", "f1")}
        assert group["prefill"] == {
            **{metric: detail["prefill"][metric] for metric in ("em", "f1", "confidence", "margin")},
            "easy_rate": float(detail["prefill"]["easy"]),
        }
    for condition in ("causal", "prefill"):
        assert summary["overall"][condition] == pytest.approx({
            metric: sum(group[condition][metric] for group in summary["by_source"].values()) / 2
            for metric in summary["overall"][condition]
        })

    ext_output = step_dir / "musique-dev-ext"
    assert qa.main([*common, "--data", str(ext)]) == ext_output
    ext_summary = assert_products(ext_output, "qa", "# QA 生成样例")
    assert ext_summary["by_source"] == {"musique": ext_summary["overall"]}
    assert_overwrite(qa.main, argv, output, monkeypatch)
    redirected_root = tmp_path / "other"
    redirected = redirected_root / "stage0-run/eval/global_step_3/custom-qa"
    redirected_argv = [*argv, "--output-id", "custom-qa", "--output-root", str(redirected_root)]
    assert qa.main(redirected_argv) == redirected
    assert_products(redirected, "qa", "# QA 生成样例")
    assert {path.name for path in step_dir.iterdir()} == {
        "lm_test", "multihop-gold-heldout", "musique-dev-ext",
    }
    assert (lm_output / "summary.json").read_bytes() == lm_summary


def test_eval_shell_entry_points():
    implementation = Path(lm.__file__).resolve().parents[1]
    for name in ("eval_lm.sh", "eval_qa.sh"):
        script = implementation / "scripts" / name
        assert script.is_file() and os.access(script, os.X_OK)
    assert not (implementation / "scripts/eval_stage0.sh").exists()
    assert not (implementation / "evaluation/stage0.py").exists()
