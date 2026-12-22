"""CPU 上用微型 Qwen3 和上游 LCLM 验证输入、物理区间与三组诊断。"""

import json
from math import ceil
from string import printable
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, processors
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from latent_working_memory.v3_3.exploration import REGIONS, checkpoint_name
from latent_working_memory.v3_3.exploration.backends import LCLMBackend
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism import (
    step1, step2, step3, summarize_results,
)
from latent_working_memory.v3_3.exploration.exp2_shallow_norm_decomp import (
    run as exp2, summarize as summarize2,
)
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry import (
    run as exp3, summarize as summarize3,
)
from latent_working_memory.v3_3.exploration.exp3_soft_token_geometry.probe import (
    assign_disjoint_session_spans, prepare_session_aligned_text_control,
)
from latent_working_memory.v3_3.exploration.probe import _region_map
from reproductions.lclm.evaluation import model
from reproductions.lclm.evaluation.locomo_adapter import (
    LCLMLoCoMo, LCLMFullContextLoCoMo, MEMORY_END, MEMORY_PLACEHOLDER, MEMORY_START, lclm_input_format,
)
from reproductions.lclm.source.lclm.latent_context import LCLM, LCLMProcessor
from test_exp3_soft_token_geometry import strict_json, write_longmemeval_fixture
from test_subset import write_question_pool


def tiny_tokenizer(writer=False):
    # 两端的普通字符 ID 不同。双换行合并为单个 token，Ω 是截断词表外的普通字符。
    chars = printable[::-1] if writer else printable
    vocab = {value: i for i, value in enumerate(["<pad>", "<eos>", *chars, "\n\n"])}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("\n", "\n")], unk_token="<pad>"))
    backend.post_processor = processors.TemplateProcessing(
        single="$A <eos>", special_tokens=[("<eos>", 1)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>",
        additional_special_tokens=[MEMORY_START, MEMORY_END, MEMORY_PLACEHOLDER],
        chat_template=(
            "{% for m in messages %}{{ m.role + '|' + m.content + '|' }}{% endfor %}"
            "{% if add_generation_prompt %}assistant|{% endif %}"
        ),
    )
    tokenizer.add_tokens(["Ω"])
    return tokenizer


@torch.random.fork_rng(devices=[])
def tiny_adapter(mode, ratio=8):
    torch.random.default_generator.manual_seed(42)
    tokenizer = tiny_tokenizer()
    settings = lclm_input_format(tokenizer, mode)
    config = Qwen3Config(
        hidden_size=16, intermediate_size=24, num_hidden_layers=1, head_dim=8,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=len(tokenizer),
        attn_implementation="eager", max_position_embeddings=2048,
    )
    decoder = Qwen3ForCausalLM(config).eval()
    if mode == "full_context":
        return LCLMFullContextLoCoMo(decoder, tokenizer, settings, system_prompt="QA")
    writer = tiny_tokenizer(writer=True)
    processor = LCLMProcessor(tokenizer, writer, compression_ratio=ratio)
    lclm = LCLM(
        decoder, tokenizer, Qwen3Model(config), writer, processor, compression_ratio=ratio,
        train_decoder=False, train_encoder=False, encoder_window_size=1024,
    ).eval()
    return LCLMLoCoMo(lclm, tokenizer, writer, settings, system_prompt="QA")


@pytest.mark.parametrize("ratio", [4, 8, 16])
@torch.inference_mode()
def test_cross_window_and_shared_boundary_slots_match_native_inputs(ratio):
    adapter = tiny_adapter("compressed", ratio)
    backend = LCLMBackend(adapter)
    sessions = {0: "b" * 1023, 1: "c" * 23, 2: "<eos>Ω" + "a" * 15}
    order = [2, 0, 1]
    body = "\n\n".join(sessions[i] for i in order)
    question = "\n\nWhen?"
    native = adapter.model.processor
    rendered = adapter.prompt.render(MEMORY_START + body + MEMORY_END + question)
    expanded, [ids], [size], _ = native.extract_and_replace_memory_regions(rendered)
    assert len(ids) == 1065 and size == ceil(1065 / ratio)
    windows = []

    def capture(_module, _args, kwargs, output):
        mask = kwargs["attention_mask"].bool()
        windows.append((kwargs["input_ids"][mask], mask.sum(1), output.last_hidden_state[mask]))

    with adapter.model.encoder.embed_model.register_forward_hook(capture, with_kwargs=True):
        history = backend.encode(sessions, order, {0}, {})
    [(encoded, lengths, hidden)] = windows
    assert encoded.tolist() == ids and lengths.tolist() == [1024, 41]
    pooled = torch.stack([group.mean(dim=0) for group in hidden.split(ratio)])
    torch.testing.assert_close(history.slots, adapter.model.adapter(pooled))

    bodies = {2: (0, 17), 0: (18, 1041), 1: (1042, 1065)}
    spans = {k: (a // ratio, ceil(b / ratio)) for k, (a, b) in bodies.items()}
    assert history.metadata == {
        "mode": "compressed", "encoder_tokens": 1065, "memory_tokens": size,
        "compression_ratio": ratio, "encoder_window_size": 1024,
        "session_token_spans": bodies, "session_slot_spans": spans,
    }
    assert spans[2][1] == spans[0][0] + 1 and spans[0][1] == spans[1][0] + 1
    assert history.evidence_spans == {0: spans[0]}
    reader = backend.tokenizer
    assert history.distractor_ids == reader.encode("a" * 15 + "c" * 23, add_special_tokens=False)
    assert backend.vocab_size == native.memory_start_id
    assert backend.eos_id == reader.eos_token_id
    assert backend.special_ids == set(reader.all_special_ids)

    prefix, suffix, regions = backend.prepare(history, question, 2)
    embed = backend.decoder.get_input_embeddings()
    frame = torch.tensor(reader.encode(expanded, add_special_tokens=False))
    expected = embed(frame)
    expected[frame == native.memory_token_id] = history.slots
    torch.testing.assert_close(torch.cat((prefix, suffix)), expected)
    offset = len(prefix) - size
    assert frame[offset - 1] == native.memory_start_id
    assert frame[len(prefix)] == native.memory_end_id
    a, b = spans[0]
    assert regions == {
        "sink_or_system": [(0, offset)], "evidence_soft": [(offset + a, offset + b)],
        "distractor_soft": [(offset, offset + a), (offset + b, len(prefix))],
        "question_suffix": [(len(prefix), len(expected))],
    }
    labels = _region_map(regions, len(prefix), len(suffix))
    controlled, tail, areas = backend.prepare(history, question, 2, control=True)
    assert areas == regions
    torch.testing.assert_close(tail, suffix)
    replaced = labels[:len(prefix)] == REGIONS.index("distractor_soft")
    torch.testing.assert_close(controlled[~replaced], prefix[~replaced])
    replacement_ids = history.distractor_ids[:int(replaced.sum())]
    torch.testing.assert_close(controlled[replaced], embed(torch.tensor(replacement_ids)))
    owners = assign_disjoint_session_spans(history, order, {0}, regions)
    aligned, _, _ = prepare_session_aligned_text_control(
        history, sessions, order, {0}, reader, backend.special_ids, embed,
        prefix[:offset], suffix, owners, vocab_size=backend.vocab_size,
    )
    for session, char in [(2, "a"), (1, "c")]:
        positions = owners[session].positions
        tokens = reader.encode(char * len(positions), add_special_tokens=False)
        torch.testing.assert_close(aligned[positions], embed(torch.tensor(tokens)))
    with pytest.raises(ValueError):
        backend.encode(sessions, order, {0}, {}, ratio=0.25)
    backend.decoder.config.max_position_embeddings = len(expected) + 1
    with pytest.raises(ValueError, match="window"):
        backend.prepare(history, question, 2)


def test_backend_rejects_wrong_number_of_projected_slots(monkeypatch):
    adapter = tiny_adapter("compressed", 4)
    monkeypatch.setattr(adapter, "encode_history_ids", lambda ids: torch.zeros(1, 16))
    with pytest.raises(ValueError, match="slot"):
        LCLMBackend(adapter).encode({0: "abcde"}, [0], {0}, {})


@torch.inference_mode()
def test_full_context_matches_template_and_assigns_separators_once():
    adapter = tiny_adapter("full_context")
    backend = LCLMBackend(adapter)
    sessions = {2: "AB", 0: "CDE", 1: "XY"}
    order = [2, 0, 1]
    question = "\n\nWhy?"
    body = "AB\n\nCDE\n\nXY"
    history = backend.encode(sessions, order, {2, 0}, {})
    spans = {2: (0, 2), 0: (3, 6), 1: (7, 9)}
    assert history.evidence_spans == {2: (0, 2), 0: (3, 6)}
    assert history.metadata == {
        "mode": "full_context", "encoder_tokens": 9, "memory_tokens": 9, "compression_ratio": 1,
        "session_token_spans": spans, "session_slot_spans": spans,
    }
    assert history.distractor_ids == backend.tokenizer.encode("XY", add_special_tokens=False)
    embed = backend.decoder.get_input_embeddings()
    expected = embed(torch.tensor(adapter.prompt.encode(body + question)))
    backend.decoder.config.max_position_embeddings = len(expected) + 1
    prefix, suffix, regions = backend.prepare(history, question, 1, control=True)
    torch.testing.assert_close(torch.cat((prefix, suffix)), expected)
    labels = _region_map(regions, len(prefix), len(suffix))
    assert set(labels.tolist()) == set(range(len(REGIONS)))
    owners = assign_disjoint_session_spans(history, order, {2, 0}, regions)
    positions = torch.cat([owners[i].positions for i in order])
    assert positions.tolist() == list(range(len(prefix) - 9, len(prefix)))
    baseline = backend.encode(sessions, order[:2], {2, 0}, {})
    assert backend.prepare(baseline, question, 1)[2]["distractor_soft"] == []
    with pytest.raises(ValueError):
        backend.prepare(history, question, 2)
    backend.decoder.config.max_position_embeddings = 9
    with pytest.raises(ValueError):
        backend.encode(sessions, order, {2, 0}, {})


@pytest.fixture(params=["compressed", "full_context"])
def lclm_cli(request, tmp_path, monkeypatch):
    mode = request.param
    checkpoint = tmp_path / "lclm.v1"
    (checkpoint / "encoder").mkdir(parents=True)
    (checkpoint / "adapter").mkdir()
    (checkpoint / "adapter/adapter.safetensors").touch()
    (checkpoint / "model_config.json").write_text(json.dumps({
        "compression_ratio": 8, "encoder_window_size": 1024, "pooling": "mean",
        "encoder_mask_type": "causal", "boundary_overlap": 0, "adapter_type": "mlp",
    }))
    adapter = tiny_adapter(mode)
    adapter.decoder_tokenizer.save_pretrained(checkpoint / "decoder")

    def load_adapter(settings):
        assert settings["mode"] == mode
        assert settings["compression_ratio"] == adapter.compression_ratio
        return adapter

    monkeypatch.setattr(model, "load_adapter", load_adapter)
    assert checkpoint_name("lclm", checkpoint) == "lclm.v1"
    root = tmp_path / "output"
    args = [
        "--method", "lclm", "--checkpoint", str(checkpoint),
        "--benchmark-data", str(tmp_path), "--output-root", str(root),
    ]
    if mode == "full_context":
        args.extend(["--lclm-mode", mode])
    return args, root, mode


def invoke(monkeypatch, module, args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


@pytest.mark.parametrize("module,summary", [
    (step1, summarize_results), (step2, summarize_results), (step3, summarize_results),
    (exp2, summarize2), (exp3, summarize3),
])
def test_longmemeval_cli_pool_and_summary(tmp_path, monkeypatch, lclm_cli, module, summary, capsys):
    args, root, mode = lclm_cli
    questions, _ = write_longmemeval_fixture(tmp_path)
    entries = strict_json((tmp_path / "longmemeval_alignment.json").read_text())["questions"]
    selected = questions[1:3]
    write_question_pool(tmp_path, "lclm.v1", questions[:1], entries)
    alignment, pools_dir = write_question_pool(tmp_path, "paired", selected, entries)
    args += [
        "--alignment", str(alignment), "--pools-dir", str(pools_dir),
        "--pool", "paired", "--levels", "0", "all",
    ]
    exp1 = summary is summarize_results
    if exp1:
        args.extend(["--max-new-tokens", "2", "--start-layer", "0"])
    if module is step3:
        args.extend(["--gamma", "0", "1"])
    invoke(monkeypatch, module, args)
    if not exp1:
        log = capsys.readouterr().out
        assert str(alignment) in log and str(pools_dir / "paired.json") in log
    invoke(monkeypatch, summary, ["--input-root", str(root)])

    [plan_path] = root.rglob("plan.json")
    run = plan_path.parent
    plan = strict_json(plan_path.read_text())
    compression = "cr8" if mode == "compressed" else "full_context"
    assert plan["model"] == "Qwen3-4B-Instruct-2507"
    assert plan["method"] == "lclm" and plan["checkpoint"] == run.parent.name == "lclm.v1"
    assert plan["compression"] == compression and run.name.startswith(compression + "_")
    assert run.parts[-5:-2] == ("longmemeval", "independent", "lclm")
    assert run.name.endswith("__pool-paired")
    assert plan["pool_kind"] == "independent"
    assert plan["pool"] == "paired" and plan["question_ids"] == selected
    assert plan["args"]["model_path"] is None and plan["args"]["lclm_mode"] == mode
    report = strict_json((root / "report/summary.json").read_text())
    assert not report["incomplete_conditions"]
    assert compression in (root / "report/report.md").read_text()
    rows = {}
    for path in run.glob("*/condition.json"):
        condition = strict_json(path.read_text())
        assert condition["pool_kind"] == "independent"
        assert condition["compression"] == compression and condition["pool"] == "paired"
        lines = path.with_name("records.jsonl").read_text().splitlines()
        records = [strict_json(line) for line in lines]
        assert sorted(row["question_id"] for row in records) == selected
        assert all(row["context"]["mode"] == mode for row in records)
        rows[path.parent.name] = records
    if exp1:
        assert len(report["runs"]) == len(rows)
        assert "length" in {pair["contrast"] for pair in report["paired"]}
        for base, full in zip(rows["s_d0_full_g0"], rows["s_dall_full_g0"], strict=True):
            assert full["m0"] == base["context"]["memory_tokens"] < full["context"]["memory_tokens"]
        assert ("s_dall_text_g0" in rows) == (module is step2 and mode == "compressed")
        if module is step3:
            assert "calibration" in {pair["contrast"] for pair in report["paired"]}
        return

    names = {"s_d0_full", "s_dall_full"}
    if mode == "compressed":
        names.add("s_dall_text")
    assert rows.keys() == plan["conditions"].keys() == names
    done = strict_json((run / "done.json").read_text())
    assert len(report["conditions"]) == done["conditions"] == len(names)
    assert len(report["paired"]) == int(mode == "compressed")
    if module is exp3:
        geometry = strict_json((run / "geometry.json").read_text())
        assert geometry["conditions"].keys() == names and len(report["geometry"]) == 1
        assert geometry["vocab_baseline"]["tokens"] == len(printable) + 3
        hidden = geometry["conditions"]["s_dall_full"]["hidden"][0]["regions"]["evidence_soft"]
        assert (hidden["mean_cosine_vs_text"] is None) == (mode == "full_context")
        assert hidden["fold_mean_cosine"] is not None
        assert {row["fold"] for row in rows["s_dall_full"]} == {0, 1}


def test_locomo_default_m0(tmp_path, monkeypatch, lclm_cli):
    args, root, _ = lclm_cli
    (tmp_path / "locomo10.json").write_text(json.dumps([{
        "sample_id": "sample",
        "conversation": {
            "speaker_a": "A", "speaker_b": "B", "session_1_date_time": "April 1",
            "session_1": [{"speaker": "A", "text": "Hi"}],
        },
        "qa": [{"category": 2, "question": "When?", "answer": "April"}],
    }]))
    args += ["--benchmark", "locomo", "--gamma", "0", "--max-new-tokens", "2"]
    invoke(monkeypatch, step3, args)
    [path] = root.rglob("records.jsonl")
    assert strict_json(path.read_text())["m0"] == 256
    [run] = summarize_results.summarize(root)["runs"].values()
    assert run["cohorts"]["locomo"]["samples"] == 1


@pytest.mark.parametrize("module", [step1, exp2, exp3])
@pytest.mark.parametrize("args,flag", [
    (["--method", "sdcc"], "--model-path"),
    (["--method", "icae"], "--model-path"),
    (["--method", "sdcc", "--model-path", "tiny", "--lclm-mode", "full_context"], "--lclm-mode"),
    (["--method", "lclm", "--ratio", "0.25"], "--ratio"),
])
def test_method_specific_flags(module, args, flag, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, module, ["--checkpoint", "ckpt", *args])
    assert exc.value.code == 2 and flag in capsys.readouterr().err
