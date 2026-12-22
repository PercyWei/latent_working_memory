"""用本地微型 Qwen3 验证 LatentPress 分窗、物理区间与四组统一诊断。"""

import json
from math import ceil

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.v3_3.exploration import DiagnosticParser, diagnostic_settings
from latent_working_memory.v3_3.exploration.backends import LatentPressBackend, load_backend
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism import (
    dashboard as dashboard1, step1, step2, step3, summarize_results,
)
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp import (
    dashboard as dashboard2, run as exp2, summarize as summarize2,
)
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry import (
    dashboard as dashboard3, run as exp3, summarize as summarize3,
)
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans,
)
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe import (
    dashboard as dashboard7, run as exp7, summarize as summarize7,
)
from latent_working_memory.v3_3.exploration.exp7_unified_xray_probe.probe import (
    distractor_phase_indices,
)
from reproductions.latentpress.modeling import LatentPressCompressor
from test_exp3_soft_token_geometry import strict_json, write_longmemeval_fixture
from test_lclm_exploration import invoke, tiny_tokenizer
from test_subset import write_question_pool


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("latentpress")
    model, checkpoint = root / "tiny-qwen3", root / "latentpress.test"
    tokenizer = tiny_tokenizer()
    tokenizer.save_pretrained(model)
    config = Qwen3Config(
        hidden_size=16, intermediate_size=24, num_hidden_layers=2, head_dim=8,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=len(tokenizer),
        attn_implementation="eager", max_position_embeddings=2048,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        decoder = Qwen3ForCausalLM(config).eval()
        decoder.save_pretrained(model)
        LatentPressCompressor(decoder, factor=4).save_checkpoint(checkpoint, {})
    return model, checkpoint


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("args,flag", [
    (["--method", "latentpress"], "--model-path"),
    (["--method", "latentpress", "--model-path", "tiny", "--enc-window", "-1"], "--enc-window"),
    (["--method", "lclm", "--enc-window", "0"], "--enc-window"),
    (["--method", "sdcc", "--model-path", "tiny", "--enc-window", "512"], "--enc-window"),
    (["--method", "latentpress", "--model-path", "tiny", "--ratio", "0.25"], "--ratio"),
])
def test_method_flags(args, flag, capsys):
    with pytest.raises(SystemExit) as exc:
        DiagnosticParser("test").parse_args(["--checkpoint", "ckpt", *args])
    assert exc.value.code == 2 and flag in capsys.readouterr().err


def test_settings_preserve_whole_history_and_distinguish_windows(tiny_checkpoint, tmp_path):
    model, checkpoint = tiny_checkpoint
    parser = DiagnosticParser("test")
    base = ["--method", "latentpress", "--model-path", str(model), "--checkpoint", str(checkpoint)]
    for window, compression in [(None, "cr4"), (512, "cr4"), (16, "cr4_w16"), (0, "cr4_w0")]:
        args = parser.parse_args(base if window is None else [*base, "--enc-window", str(window)])
        assert args.enc_window == window
        assert diagnostic_settings(args) == {
            "method": "latentpress", "model": model.name, "checkpoint": checkpoint.name,
            "pool": checkpoint.name,
            "enc_window": 512 if window is None else window, "compression": compression, "ratio": None,
        }
    with pytest.raises(ValueError, match="enc-window"):
        diagnostic_settings(parser.parse_args([*base, "--enc-window", "6"]))
    for factor in (0, True, 4.5):
        (tmp_path / "config.json").write_text(json.dumps({"factor": factor}))
        with pytest.raises(ValueError, match="factor"):
            diagnostic_settings(parser.parse_args([*base[:-1], str(tmp_path)]))


@pytest.mark.parametrize("window", [0, 16])
@torch.inference_mode()
def test_full_and_text_align_across_shared_slots_and_windows(tiny_checkpoint, window):
    backend = load_backend("latentpress", *tiny_checkpoint, enc_window=window)
    assert isinstance(backend, LatentPressBackend) and backend.vocab_size is None
    tokenizer, adapter = backend.tokenizer, backend.adapter
    sessions = {2: "<eos>" + "a" * 16, 0: "b" * 19, 1: "c" * 17}
    order = [2, 0, 1]
    history = backend.encode(sessions, order, {0}, {})
    ids = tokenizer.encode("\n\n".join(sessions[i] for i in order), add_special_tokens=False)
    assert len(ids) == 55 and len(history.slots) == ceil(len(ids) / 4)
    reference = torch.cat([
        adapter.compressor.encode(part)[0] for part in torch.tensor([ids]).split(window or len(ids), 1)
    ])
    torch.testing.assert_close(history.slots, reference)
    assert history.metadata == {
        "mode": "simple", "encoder_tokens": 55, "memory_tokens": 14,
        "compression_ratio": 4, "encoder_window_size": window,
        "session_token_spans": {2: (0, 17), 0: (18, 37), 1: (38, 55)},
        "session_slot_spans": {2: (0, 5), 0: (4, 10), 1: (9, 14)},
    }
    assert history.evidence_spans == {0: (4, 10)}
    assert history.distractor_ids == tokenizer.encode("a" * 16 + "c" * 17, add_special_tokens=False)
    question = "\n\nWhen?"
    prefix, suffix, regions = backend.prepare(history, question, 2)
    control, tail, areas = backend.prepare(history, question, 2, control=True)
    embed = backend.decoder.get_input_embeddings()
    parts = adapter.prompt.parts()
    sink = embed(torch.tensor(tokenizer.encode(parts.prefix, add_special_tokens=False)))
    expected_suffix = embed(torch.tensor(tokenizer.encode(question + parts.suffix, add_special_tokens=False)))
    torch.testing.assert_close(prefix, torch.cat((sink, history.slots)))
    torch.testing.assert_close(suffix, expected_suffix)
    torch.testing.assert_close(tail, suffix)
    start = len(sink)
    assert areas == regions == {
        "sink_or_system": [(0, start)], "evidence_soft": [(start + 4, start + 10)],
        "distractor_soft": [(start, start + 4), (start + 10, start + 14)],
        "question_suffix": [(len(prefix), len(prefix) + len(suffix))],
    }
    expected_control = prefix.clone()
    positions = [start + i for i in (0, 1, 2, 3, 10, 11, 12, 13)]
    expected_control[positions] = embed(torch.tensor(history.distractor_ids[:8]))
    torch.testing.assert_close(control, expected_control)
    spans = assign_disjoint_session_spans(history, order, {0}, regions)
    kind, period, phases = distractor_phase_indices(history, spans, regions)
    if window:
        assert (kind, period) == ("latentpress_window", 4)
        assert phases.tolist() == [-1] * start + [0, 1, 2, 3] + [-1] * 6 + [2, 3, 0, 1]
    else:
        assert (kind, period, phases) == (None, None, None)
    with pytest.raises(ValueError, match="factor"):
        backend.encode(sessions, order, {0}, {}, ratio=0.25)


@pytest.mark.parametrize("module,summary,dashboard", [
    (step1, summarize_results, dashboard1), (step2, summarize_results, dashboard1),
    (step3, summarize_results, dashboard1), (exp2, summarize2, dashboard2),
    (exp3, summarize3, dashboard3), (exp7, summarize7, dashboard7),
])
def test_longmemeval_cli_and_summary(tmp_path, monkeypatch, tiny_checkpoint, module, summary, dashboard):
    model, checkpoint = tiny_checkpoint
    questions, _ = write_longmemeval_fixture(tmp_path)
    entries = strict_json((tmp_path / "longmemeval_alignment.json").read_text())["questions"]
    selected = questions[:2]
    alignment, pools = write_question_pool(tmp_path, checkpoint.name, selected, entries)
    root = tmp_path / "output"
    args = [
        "--method", "latentpress", "--model-path", str(model), "--checkpoint", str(checkpoint),
        "--enc-window", "16", "--alignment", str(alignment), "--pools-dir", str(pools),
        "--benchmark-data", str(tmp_path), "--levels", "0", "all", "--output-root", str(root),
    ]
    if summary is summarize_results:
        args.extend(["--max-new-tokens", "2", "--start-layer", "0"])
    if module is step3:
        args.extend(["--gamma", "0", "1"])
    invoke(monkeypatch, module, args)
    invoke(monkeypatch, summary, ["--input-root", str(root)])

    [plan_path] = root.rglob("plan.json")
    plan = strict_json(plan_path.read_text())
    assert plan["dtype"] == "bfloat16" and plan["prefix_attention"] == "eager" and not plan["autocast"]
    assert plan["compression"] == "cr4_w16" and plan["enc_window"] == 16
    assert plan["method"] == "latentpress" and plan["checkpoint"] == checkpoint.name
    assert plan_path.parent.name.startswith("cr4_w16_") and plan["question_ids"] == selected
    report = strict_json((root / "report/summary.json").read_text())
    assert "cr4_w16" in (root / "report/report.md").read_text()
    runs = report["runs" if dashboard is dashboard1 else "conditions"]
    assert {run["condition"]["variant"] for run in runs.values()} == (
        {"full"} if module in (step1, step3) else {"full", "text"}
    )
    for name, run in runs.items():
        assert run["condition"]["enc_window"] == 16
        records = [strict_json(s) for s in (root / name / "records.jsonl").read_text().splitlines()]
        assert sorted(row["question_id"] for row in records) == selected
        for row in records:
            meta = row["context"]
            assert meta["mode"] == "simple" and meta["encoder_window_size"] == 16
            assert meta["memory_tokens"] == ceil(meta["encoder_tokens"] / 4)
    data = dashboard.load_dashboard_data(root)
    if dashboard is dashboard1:
        assert {entry["id"] for entry in data} == runs.keys()
    else:
        assert data["conditions"].keys() == runs.keys()
    if module is exp7:
        [geometry] = report["geometry"].values()
        assert len(report["paired"]) == 2
        for name in ("s_dall_full", "s_dall_text"):
            phase = geometry["conditions"][name]["all"]["distractor_phase_lift"]
            assert phase["phase_kind"] == "latentpress_window" and phase["phase_period"] == 4
            assert len(phase["layers"]) == 2
            for layer in phase["layers"].values():
                assert sum(layer["phase_exposure"]) == pytest.approx(len(selected))
                assert sum(layer["phase_mass"]) == pytest.approx(len(selected))
                assert all(v > 0 for v in layer["phase_lift"])
