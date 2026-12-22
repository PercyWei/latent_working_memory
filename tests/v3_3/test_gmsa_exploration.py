"""离线贯通 GMSA 整篇和分窗编码、跨会话共槽及六组诊断。"""

from itertools import pairwise
from math import ceil

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.v3_3.exploration import DiagnosticParser, diagnostic_settings
from latent_working_memory.v3_3.exploration.backends import GMSABackend, load_backend
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism import (
    dashboard as dashboard1, step1, step2, step3, summarize_results,
)
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval import (
    dashboard as dashboard1p, run as exp1p, summarize as summarize1p,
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
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe import (
    dashboard as dashboard7p, run as exp7p, summarize as summarize7p,
)
from reproductions.gmsa.modeling import GMSAModel
from test_exp2_shallow_norm_decomp import _hls
from test_exp3_soft_token_geometry import strict_json, write_longmemeval_fixture
from test_lclm_exploration import invoke, tiny_tokenizer
from test_subset import write_question_pool


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("gmsa")
    model, checkpoint = root / "tiny-qwen3", root / "gmsa.test"
    tokenizer = tiny_tokenizer()
    tokenizer.save_pretrained(model)
    config = Qwen3Config(
        hidden_size=16, intermediate_size=24, num_hidden_layers=2, head_dim=8,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=len(tokenizer),
        attn_implementation="eager", max_position_embeddings=2048,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        Qwen3ForCausalLM(config).save_pretrained(model)
        gmsa = GMSAModel(
            model, torch.device("cpu"), encoder_layers=1, fusion_layers=1, lora_r=2,
            lora_alpha=8.0, lora_dropout=0.05, lora_target_modules=["q_proj", "v_proj"],
            vocab_size=len(tokenizer) + 1,
        )
        gmsa.save_checkpoint(checkpoint, stage="finetune", merge_sizes=[4])
    return model, checkpoint


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("method,flag,value", [
    ("latentpress", "--merge-size", "4"), ("sdcc", "--gmsa-lora-alpha", "8"),
    ("gmsa", "--ratio", "0.25"), ("gmsa", "--enc-window", "-1"),
    ("gmsa", "--merge-size", "0"), ("gmsa", "--merge-size", "2.5"),
    ("gmsa", "--gmsa-lora-alpha", "0"), ("gmsa", "--gmsa-lora-alpha", "nan"),
    ("gmsa", "--gmsa-lora-alpha", "inf"),
])
def test_method_flags(method, flag, value, capsys):
    with pytest.raises(SystemExit) as exc:
        DiagnosticParser("test").parse_args([
            "--method", method, "--model-path", "tiny", "--checkpoint", "ckpt", flag, value,
        ])
    assert exc.value.code == 2 and flag in capsys.readouterr().err


def test_gmsa_settings():
    parser = DiagnosticParser("test")
    base = ["--method", "gmsa", "--model-path", "tiny", "--checkpoint", "models/run.v1.bin"]
    defaults = {
        "method": "gmsa", "model": "tiny", "checkpoint": "run.v1", "pool": "run.v1", "ratio": None,
        "merge_size": 16, "enc_window": 0, "compression": "cr16",
    }
    assert diagnostic_settings(parser.parse_args(base)) == defaults
    args = parser.parse_args([*base, "--merge-size", "4", "--enc-window", "16",
                              "--gmsa-lora-alpha", "8"])
    assert diagnostic_settings(args) == {
        **defaults, "merge_size": 4, "enc_window": 16, "compression": "cr4_w16", "lora_alpha": 8.0,
    }
    with pytest.raises(ValueError, match="enc-window"):
        diagnostic_settings(parser.parse_args([*base, "--enc-window", "15"]))


def test_backend_defaults_and_alpha_override(tiny_checkpoint):
    backend = load_backend("gmsa", *tiny_checkpoint)
    assert (backend.adapter.merge_size, backend.adapter.enc_window) == (16, 0)
    assert backend.adapter.model.encoder.peft_config["default"].lora_alpha == 8
    with pytest.raises(ValueError, match="lora_alpha"):
        load_backend("gmsa", *tiny_checkpoint, lora_alpha=32)


@pytest.mark.parametrize("window", [0, 16])
@torch.inference_mode()
def test_shared_slots_and_global_alignment(tiny_checkpoint, window):
    backend = load_backend("gmsa", *tiny_checkpoint, enc_window=window, merge_size=4, lora_alpha=8)
    assert isinstance(backend, GMSABackend)
    tokenizer, adapter = backend.tokenizer, backend.adapter
    assert backend.vocab_size == len(tokenizer) == backend.decoder.config.vocab_size - 1
    sessions = {2: "<eos>" + "a" * 16, 0: "b" * 19, 1: "c" * 17}
    order = [2, 0, 1]
    history = backend.encode(sessions, order, {0}, {})
    ids = tokenizer.encode("\n\n".join(sessions[i] for i in order), add_special_tokens=False)
    # 编码器在每窗重置位置，融合层一次性处理整篇的 14 个均值向量。
    encoder = adapter.model.encoder.get_base_model().model
    encoded = torch.cat([
        encoder(input_ids=part, use_cache=False).last_hidden_state
        for part in torch.tensor([ids]).split(window or len(ids), 1)
    ], dim=1)
    pooled = torch.stack([part.mean(1) for part in encoded.split(4, 1)], dim=1)
    expected = adapter.model.alignment(inputs_embeds=pooled, use_cache=False).last_hidden_state
    torch.testing.assert_close(history.slots, expected[0])
    assert history.metadata == {
        "mode": "gmsa", "encoder_tokens": 55, "memory_tokens": 14,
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
    torch.testing.assert_close(prefix, torch.cat((sink, expected[0])))
    suffix_ids = tokenizer.encode(question + parts.suffix, add_special_tokens=False)
    torch.testing.assert_close(suffix, embed(torch.tensor(suffix_ids)))
    torch.testing.assert_close(tail, suffix)
    start = len(sink)
    assert areas == regions == {
        "sink_or_system": [(0, start)], "evidence_soft": [(start + 4, start + 10)],
        "distractor_soft": [(start, start + 4), (start + 10, start + 14)],
        "question_suffix": [(len(prefix), len(prefix) + len(suffix))],
    }
    replaced = prefix.clone()
    positions = [start + i for i in (0, 1, 2, 3, 10, 11, 12, 13)]
    replaced[positions] = embed(torch.tensor(history.distractor_ids[:8]))
    torch.testing.assert_close(control, replaced)
    spans = assign_disjoint_session_spans(history, order, {0}, regions)
    kind, period, phases = distractor_phase_indices(history, spans, regions)
    if window:
        assert (kind, period) == ("gmsa_window", 4)
        assert phases.tolist() == [-1] * start + [0, 1, 2, 3] + [-1] * 6 + [2, 3, 0, 1]
    else:
        assert (kind, period, phases) == (None, None, None)
    with pytest.raises(ValueError, match="merge size"):
        backend.encode(sessions, order, {0}, {}, ratio=0.25)


@pytest.mark.parametrize("window", [0, 16])
@pytest.mark.parametrize("module,summary,dashboard", [
    (step1, summarize_results, dashboard1), (step2, summarize_results, dashboard1),
    (step3, summarize_results, dashboard1), (exp1p, summarize1p, dashboard1p),
    (exp2, summarize2, dashboard2), (exp3, summarize3, dashboard3),
    (exp7, summarize7, dashboard7), (exp7p, summarize7p, dashboard7p),
])
def test_longmemeval_cli(tmp_path, monkeypatch, tiny_checkpoint, window, module, summary, dashboard):
    model, checkpoint = tiny_checkpoint
    questions, _ = write_longmemeval_fixture(tmp_path)
    entries = strict_json((tmp_path / "longmemeval_alignment.json").read_text())["questions"]
    selected = questions[:2]
    alignment, pools = write_question_pool(tmp_path, checkpoint.name, selected, entries)
    root = tmp_path / "output"
    args = [
        "--method", "gmsa", "--model-path", str(model), "--checkpoint", str(checkpoint),
        "--merge-size", "4", "--enc-window", str(window), "--gmsa-lora-alpha", "8",
        "--alignment", str(alignment), "--pools-dir", str(pools),
        "--benchmark-data", str(tmp_path), "--output-root", str(root),
    ]
    if module is not exp7p:
        args.extend(["--levels", "0", "all"])
    if dashboard in (dashboard1, dashboard1p):
        args.extend(["--max-new-tokens", "2"])
    if dashboard is dashboard1:
        args.extend(["--start-layer", "0"])
    if module is step3:
        args.extend(["--gamma", "0", "1"])
    invoke(monkeypatch, module, args)
    invoke(monkeypatch, summary, ["--input-root", str(root)])

    [plan_path] = root.rglob("plan.json")
    plan = strict_json(plan_path.read_text())
    compression = "cr4_w16" if window else "cr4"
    assert plan["dtype"] == "bfloat16" and plan["prefix_attention"] == "eager" and not plan["autocast"]
    assert plan["method"] == "gmsa" and plan["checkpoint"] == checkpoint.name
    assert plan["compression"] == compression and plan_path.parent.name.startswith(compression + "_")
    assert plan["enc_window"] == window and plan["merge_size"] == 4 and plan["lora_alpha"] == 8
    assert plan["question_ids"] == selected
    report = strict_json((root / "report/summary.json").read_text())
    assert compression in (root / "report/report.md").read_text()
    runs = report["runs" if dashboard is dashboard1 else "conditions"]
    assert {run["condition"]["variant"] for run in runs.values()} == (
        {"full"} if module in (step1, step3) else {"full", "text"}
    )
    for name, run in runs.items():
        assert run["condition"]["enc_window"] == window
        rows = [strict_json(s) for s in (root / name / "records.jsonl").read_text().splitlines()]
        assert sorted(row["question_id"] for row in rows) == selected
        for row in rows:
            meta = row["context"]
            assert meta["mode"] == "gmsa" and meta["encoder_window_size"] == window
            assert meta["memory_tokens"] == ceil(meta["encoder_tokens"] / 4)
        if module is exp1p:
            predictions = (root / name / "predictions.jsonl").read_text().splitlines()
            assert list(map(strict_json, predictions)) == [
                {"question_id": r["question_id"], "hypothesis": r["hypothesis"]} for r in rows
            ]
    if dashboard is dashboard1:
        assert {entry["id"] for entry in dashboard.load_dashboard_data(root)} == runs.keys()
    elif dashboard is dashboard1p:
        assert dashboard._method_label("gmsa") == "GMSA"
    else:
        assert dashboard.load_dashboard_data(root)["conditions"].keys() == runs.keys()
    if module in (exp3, exp7, exp7p):
        [geometry] = report["geometry"].values()
        assert geometry["vocab_baseline"]["tokens"] == len(tiny_tokenizer())
    expected_phase = ("gmsa_window", 4) if window else (None, None)
    if module is exp7:
        for name in ("s_dall_full", "s_dall_text"):
            phase = geometry["conditions"][name]["all"]["distractor_phase_lift"]
            assert (phase["phase_kind"], phase["phase_period"]) == expected_phase
            assert len(phase["layers"]) == (2 if window else 0)
            for layer in phase["layers"].values():
                assert sum(layer["phase_exposure"]) == pytest.approx(len(selected))
                assert sum(layer["phase_mass"]) == pytest.approx(len(selected))
    if module is exp7p:
        full = geometry["conditions"]["s_dall_full"]["all"]
        assert (full["phase_kind"], full["phase_period"]) == expected_phase
        assert len(full["phase_attn_share"]) == (2 if window else 0)
        for shares in full["phase_attn_share"].values():
            assert len(shares) == 4 and sum(shares) == pytest.approx(1)


def test_gmsa_color_ramp():
    base = dict(method="gmsa", checkpoint="tiny", source="s", distractors="all", variant="full")
    colors = [dashboard7p._series_color({**base, "compression": f"cr{factor}"})
              for factor in (4, 8, 16, 32)]
    hues, lightness, _ = zip(*map(_hls, colors), strict=True)
    assert all(hue == pytest.approx(0.72, abs=0.005) for hue in hues)
    assert all(a < b for a, b in pairwise(lightness))
