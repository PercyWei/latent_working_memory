"""离线贯通 COCOM 的分窗编码、整窗证据归属与六组诊断。"""

from itertools import pairwise
from math import ceil

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.v3_3.exploration import DiagnosticParser, diagnostic_settings
from latent_working_memory.v3_3.exploration.backends import COCOMBackend, load_backend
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
from reproductions.cocom.modeling import COCOMModel
from test_exp2_shallow_norm_decomp import _hls
from test_exp3_soft_token_geometry import strict_json, write_longmemeval_fixture
from test_lclm_exploration import invoke, tiny_tokenizer
from test_subset import write_question_pool


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "sep"])
def tiny_checkpoint(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("cocom")
    model, checkpoint = root / "tiny-qwen3", root / "cocom.test"
    tokenizer = tiny_tokenizer()
    tokenizer.save_pretrained(model)
    config = Qwen3Config(
        hidden_size=16, intermediate_size=24, num_hidden_layers=2, head_dim=8,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=len(tokenizer),
        attn_implementation="eager", max_position_embeddings=2048, tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        Qwen3ForCausalLM(config).save_pretrained(model)
        cocom = COCOMModel(model, torch.device("cpu"), compr_rate=4, lora_r=2, sep=request.param)
        with torch.no_grad():
            for name, parameter in cocom.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.02)
        cocom.save_checkpoint(checkpoint)
    return model, checkpoint, request.param


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("flag,value", [
    ("--merge-size", "4"), ("--ratio", "0.25"), ("--gmsa-lora-alpha", "8"), ("--enc-window", "-1"),
])
def test_method_flags(flag, value, capsys):
    with pytest.raises(SystemExit) as exc:
        DiagnosticParser("test").parse_args([
            "--method", "cocom", "--model-path", "tiny", "--checkpoint", "ckpt", flag, value,
        ])
    assert exc.value.code == 2 and flag in capsys.readouterr().err


def test_cocom_settings(tmp_path):
    parser = DiagnosticParser("test")
    checkpoint = tmp_path / "run.v1"
    checkpoint.mkdir()
    config = checkpoint / "config.json"
    config.write_text('{"compr_rate": 8}')
    base = ["--method", "cocom", "--model-path", "tiny", "--checkpoint", str(checkpoint)]
    defaults = {
        "method": "cocom", "model": "tiny", "checkpoint": "run.v1", "pool": "run.v1", "ratio": None,
        "compr_rate": 8, "enc_window": 128, "compression": "cr8",
    }
    assert diagnostic_settings(parser.parse_args(base)) == defaults
    assert diagnostic_settings(parser.parse_args([*base, "--enc-window", "16"])) == {
        **defaults, "enc_window": 16, "compression": "cr8_w16",
    }
    for window in ("0", "15"):
        with pytest.raises(ValueError, match="enc-window"):
            diagnostic_settings(parser.parse_args([*base, "--enc-window", window]))
    for rate in ("0", "true", "2.5"):
        config.write_text('{"compr_rate": ' + rate + '}')
        with pytest.raises(ValueError, match="compr_rate"):
            diagnostic_settings(parser.parse_args(base))


@torch.inference_mode()
def test_shared_chunks_and_distractor_phases(tiny_checkpoint):
    model, checkpoint, sep = tiny_checkpoint
    assert load_backend("cocom", model, checkpoint).adapter.enc_window == 128
    backend = load_backend("cocom", model, checkpoint, enc_window=16)
    assert isinstance(backend, COCOMBackend)
    tokenizer, adapter = backend.tokenizer, backend.adapter
    assert backend.vocab_size == len(tiny_tokenizer()) < len(tokenizer)
    sessions = {2: "<MEM>" + "a" * 16, 0: "b" * 19, 1: "c" * 17}
    order = [2, 0, 1]
    history = backend.encode(sessions, order, {0}, {})
    ids = tokenizer.encode("\n\n".join(sessions[i] for i in order), add_special_tokens=False)

    # 独立按窗前向，核对跨会话整窗共槽、短尾和窗间分隔位置。
    embed = backend.decoder.get_input_embeddings()
    enc, mem, separator = tokenizer.convert_tokens_to_ids(["<ENC>", "<MEM>", "<SEP>"])
    blocks = []
    for start in range(0, len(ids), 16):
        if sep and start:
            blocks.append(embed(torch.tensor([separator])))
        chunk = ids[start:start + 16]
        count = ceil(len(chunk) / 4)
        inputs = torch.tensor([[enc, *chunk, tokenizer.eos_token_id, *([mem] * count)]])
        hidden = backend.decoder.model(input_ids=inputs, use_cache=False).last_hidden_state
        blocks.append(hidden[0, -count:])
    torch.testing.assert_close(history.slots, torch.cat(blocks))
    spans = ({2: (0, 9), 0: (5, 14), 1: (10, 17)} if sep
             else {2: (0, 8), 0: (4, 12), 1: (8, 14)})
    assert history.metadata == {
        "mode": "cocom", "encoder_tokens": 55, "memory_tokens": 17 if sep else 14, "sep": sep,
        "compression_ratio": 4, "encoder_window_size": 16,
        "session_token_spans": {2: (0, 17), 0: (18, 37), 1: (38, 55)},
        "session_slot_spans": spans,
    }
    assert history.evidence_spans == {0: spans[0]}
    assert history.distractor_ids == tokenizer.encode("a" * 16 + "c" * 17, add_special_tokens=False)
    question = "\n\nWhen?"
    with backend.read_mode():
        assert not backend.decoder.model.layers[0].self_attn.q_proj.disable_adapters
        prefix, suffix, regions = backend.prepare(history, question, 2)
    control, tail, areas = backend.prepare(history, question, 2, control=True)
    parts = adapter.prompt.parts()
    sink = embed(torch.tensor(tokenizer.encode(parts.prefix, add_special_tokens=False)))
    torch.testing.assert_close(prefix, torch.cat((sink, history.slots)))
    suffix_ids = tokenizer.encode(question + parts.suffix, add_special_tokens=False)
    torch.testing.assert_close(suffix, embed(torch.tensor(suffix_ids)))
    torch.testing.assert_close(tail, suffix)
    start = len(sink)
    left, right = (start + p for p in spans[0])
    assert areas == regions == {
        "sink_or_system": [(0, start)], "evidence_soft": [(left, right)],
        "distractor_soft": [(start, left), (right, len(prefix))],
        "question_suffix": [(len(prefix), len(prefix) + len(suffix))],
    }
    replaced = prefix.clone()
    positions = [*range(start, left), *range(right, len(prefix))]
    replaced[positions] = embed(torch.tensor(history.distractor_ids[:len(positions)]))
    torch.testing.assert_close(control, replaced)
    owners = assign_disjoint_session_spans(history, order, {0}, regions)
    kind, period, phases = distractor_phase_indices(history, owners, regions)
    assert (kind, period) == ("cocom_window", 5 if sep else 4)
    expected = ([0, 1, 2, 3, 4] + [-1] * 9 + [4, 0, 1] if sep
                else [0, 1, 2, 3] + [-1] * 8 + [0, 1])
    assert phases.tolist() == [-1] * start + expected
    with pytest.raises(ValueError, match="ratio"):
        backend.encode(sessions, order, {0}, {}, ratio=0.25)


@pytest.mark.parametrize("module,summary,dashboard", [
    (step1, summarize_results, dashboard1), (step2, summarize_results, dashboard1),
    (step3, summarize_results, dashboard1), (exp1p, summarize1p, dashboard1p),
    (exp2, summarize2, dashboard2), (exp3, summarize3, dashboard3),
    (exp7, summarize7, dashboard7), (exp7p, summarize7p, dashboard7p),
])
def test_longmemeval_cli(tmp_path, monkeypatch, tiny_checkpoint, module, summary, dashboard):
    model, checkpoint, sep = tiny_checkpoint
    questions, _ = write_longmemeval_fixture(tmp_path)
    entries = strict_json((tmp_path / "longmemeval_alignment.json").read_text())["questions"]
    selected = questions[:2]
    alignment, pools = write_question_pool(tmp_path, checkpoint.name, selected, entries)
    root = tmp_path / "output"
    args = [
        "--method", "cocom", "--model-path", str(model), "--checkpoint", str(checkpoint),
        "--enc-window", "16",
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
    compression = "cr4_w16"
    assert plan["dtype"] == "bfloat16" and plan["prefix_attention"] == "eager" and not plan["autocast"]
    assert plan["method"] == "cocom" and plan["checkpoint"] == checkpoint.name
    assert plan["compression"] == compression and plan_path.parent.name.startswith(compression + "_")
    assert plan["enc_window"] == 16 and plan["compr_rate"] == 4
    assert plan["question_ids"] == selected
    report = strict_json((root / "report/summary.json").read_text())
    assert compression in (root / "report/report.md").read_text()
    runs = report["runs" if dashboard is dashboard1 else "conditions"]
    assert {run["condition"]["variant"] for run in runs.values()} == (
        {"full"} if module in (step1, step3) else {"full", "text"}
    )
    for name, run in runs.items():
        assert run["condition"]["enc_window"] == 16 and run["condition"]["compr_rate"] == 4
        rows = [strict_json(s) for s in (root / name / "records.jsonl").read_text().splitlines()]
        assert sorted(row["question_id"] for row in rows) == selected
        for row in rows:
            meta = row["context"]
            assert meta["mode"] == "cocom" and meta["encoder_window_size"] == 16
            assert meta["sep"] is sep
            n = meta["encoder_tokens"]
            assert meta["memory_tokens"] == ceil(n / 4) + (ceil(n / 16) - 1 if sep else 0)
        if module is exp1p:
            predictions = (root / name / "predictions.jsonl").read_text().splitlines()
            assert list(map(strict_json, predictions)) == [
                {"question_id": r["question_id"], "hypothesis": r["hypothesis"]} for r in rows
            ]
    if dashboard is dashboard1:
        assert {entry["id"] for entry in dashboard.load_dashboard_data(root)} == runs.keys()
    elif dashboard is dashboard1p:
        assert dashboard._method_label("cocom") == "COCOM"
    else:
        assert dashboard.load_dashboard_data(root)["conditions"].keys() == runs.keys()
    if module in (exp3, exp7, exp7p):
        [geometry] = report["geometry"].values()
        assert geometry["vocab_baseline"]["tokens"] == len(tiny_tokenizer())
    expected_phase = ("cocom_window", 5 if sep else 4)
    if module is exp7:
        for name in ("s_dall_full", "s_dall_text"):
            phase = geometry["conditions"][name]["all"]["distractor_phase_lift"]
            assert (phase["phase_kind"], phase["phase_period"]) == expected_phase
            assert len(phase["layers"]) == 2
            for layer in phase["layers"].values():
                assert sum(layer["phase_exposure"]) == pytest.approx(len(selected))
                assert sum(layer["phase_mass"]) == pytest.approx(len(selected))
    if module is exp7p:
        full = geometry["conditions"]["s_dall_full"]["all"]
        assert (full["phase_kind"], full["phase_period"]) == expected_phase
        assert len(full["phase_attn_share"]) == 2
        for shares in full["phase_attn_share"].values():
            assert len(shares) == expected_phase[1] and sum(shares) == pytest.approx(1)


def test_cocom_color_ramp():
    base = dict(method="cocom", checkpoint="tiny", source="s", distractors="all", variant="full")
    colors = [dashboard7p._series_color({**base, "compression": f"cr{factor}"})
              for factor in (4, 8, 16, 128)]
    hues, lightness, _ = zip(*map(_hls, colors), strict=True)
    assert all(hue == pytest.approx(0.28, abs=0.005) for hue in hues)
    assert all(a < b for a, b in pairwise(lightness))
