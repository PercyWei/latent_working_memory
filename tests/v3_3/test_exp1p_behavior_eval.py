"""用 CPU 小模型贯通原生解码、LongMemEval 子集评分、汇总与看板。"""

import ast
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from peft import LoraConfig, get_peft_model
from pyarrow.ipc import open_stream
import pytest
from streamlit.testing.v1 import AppTest
import torch
from transformers import Qwen3Model

from benchmarks.io import write_json, write_jsonl
from benchmarks.longmemeval import judge
from latent_working_memory.v3_3.exploration import (
    DiagnosticParser, diagnostic_settings, probe, score_subset,
)
from latent_working_memory.v3_3.exploration.backends import (
    FullContextBackend, ICAEBackend, LCLMBackend, SDCCBackend, backend_kwargs, load_backend,
)
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval import dashboard, run, summarize
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.benchmarks import get_benchmark
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.decode import (
    greedy_decode, greedy_decode_batch,
)
from latent_working_memory.v3_3.exploration.exp7p_unified_xray_probe import dashboard as dashboard7p
from reproductions.lclm.evaluation.locomo_adapter import MEMORY_PLACEHOLDER
from reproductions.sdcc.evaluation.locomo_adapter import SDCCLoCoMo, sdcc_input_format
from reproductions.sdcc.evaluation.model import SDCCForEvaluation
from test_lclm_exploration import tiny_adapter, tiny_tokenizer
from test_probe import REGION_SPANS, tiny_model
from test_subset import row, write_question_pool


@pytest.mark.parametrize("kind,window", [("qwen3", None), ("mistral", 5)])
@torch.random.fork_rng(devices=[])
def test_native_decode_matches_probe(kind, window):
    lm = tiny_model(kind, window=window)
    x = torch.randn(12, 32)
    prefix, suffix = x[:9], x[9:]

    def compare(eos, reason):
        expected = probe.decode(lm, prefix, suffix, REGION_SPANS, eos, 5, vocab_size=36,
                                gamma=0.0, collect_metrics=False)
        actual = greedy_decode(lm, prefix, suffix, eos, 5, vocab_size=36, chunk_size=4)
        assert actual.token_ids == expected.token_ids
        assert actual.stop_reason == expected.stop_reason == reason
        assert actual.delta_eos == expected.delta_eos
        return actual.token_ids

    tokens = compare(1, "max_new_tokens")
    assert len(tokens) == 5
    assert compare(tokens[0], "eos") == tokens[:1]


@pytest.mark.parametrize("kind,window,equal", [
    ("qwen3", None, False), ("mistral", 5, False), ("mistral", 5, True),
])
@torch.random.fork_rng(devices=[])
def test_batch_decode_matches_greedy_through_eos_and_truncation(kind, window, equal):
    lm = tiny_model(kind, window=window)
    torch.manual_seed(11 if equal else 17)
    sizes = [(9, 3), (8, 4), (1, 11)] if equal else [(5, 2), (9, 5), (1, 3), (2, 1)]
    items = [(torch.randn(p, 32), torch.randn(s, 32)) for p, s in sizes]
    options = dict(eos_id=34, max_new_tokens=6, vocab_size=36, chunk_size=9)
    expected = [greedy_decode(lm, p, s, **options) for p, s in items]
    assert any(len(r.token_ids) == 1 for r in expected)
    assert any(1 < len(r.token_ids) < 6 and r.stop_reason == "eos" for r in expected)
    assert any(r.stop_reason == "max_new_tokens" for r in expected)

    masks = []

    def capture(_module, _args, kwargs):
        if kwargs.get("attention_mask") is not None:
            masks.append(tuple(kwargs["attention_mask"].shape))

    with lm.model.register_forward_pre_hook(capture, with_kwargs=True):
        actual = greedy_decode_batch(lm, items, **options)
    for result, ref in zip(actual, expected, strict=True):
        assert result.token_ids == ref.token_ids
        assert result.stop_reason == ref.stop_reason
        assert result.delta_eos == pytest.approx(ref.delta_eos, abs=1e-5)
    if kind == "qwen3":
        # 第三步仅剩长度 4 的样本，最长行完结后裁掉十列空 KV。
        assert masks == [(3, 15), (3, 16), (1, 7), (1, 8), (1, 9)]
    elif equal:
        assert masks[0][0] == 2 and masks[-1][0] == 1
    else:
        assert all(batch == 1 for batch, _ in masks)


@torch.inference_mode()
@torch.random.fork_rng(devices=[])
def test_icae_batches_variable_pieces_and_reuses_sessions():
    lm = tiny_model("qwen3")
    tokenizer = tiny_tokenizer()
    size = len(tokenizer)
    lm.resize_token_embeddings(size + 2, mean_resizing=False)
    model = SimpleNamespace(
        tokenizer=tokenizer, vocab_size=size, mem_size=2,
        append_sequence=torch.tensor([[size, size + 1]]),
        compute_num_segments=lambda n: (n + 3) // 4,
        tokens_to_embeddings=lm.get_input_embeddings(),
    )
    backend = ICAEBackend(SimpleNamespace(
        model=model, decoder=lm, eos_id=1, token_tensor=lambda ids: torch.tensor([ids]),
    ))
    sessions = {7: "ABCDEFG", 1: "XY", 4: "0123456789"}
    order = [4, 7, 1]
    expected = {key: backend._encode_session(sessions[key]) for key in order}
    cache, batches = {}, []

    def capture(_module, _args, kwargs):
        mask = kwargs["attention_mask"]
        positions = torch.arange(mask.size(1)).expand_as(mask)
        assert torch.equal(kwargs["position_ids"], positions)
        assert torch.equal(mask, positions < mask.sum(1, keepdim=True))
        batches.append(sorted(mask.sum(1).tolist()))

    with lm.model.register_forward_pre_hook(capture, with_kwargs=True):
        history = backend.encode(sessions, order, {7}, cache)
        reused = backend.encode(sessions, [7], {7}, cache)
    assert batches == [[4, 4, 5, 6, 6, 6]]
    torch.testing.assert_close(history.slots, torch.cat([expected[k][0] for k in order]))
    torch.testing.assert_close(reused.slots, expected[7][0])
    for key in order:
        assert cache[key][1:] == expected[key][1:]


def _conditions(options):
    args = run.parse_args(["--levels", "0", "2", "all", *options.split()])
    return get_benchmark(args.benchmark).conditions(args, diagnostic_settings(args))


SDCC = "--method sdcc --model-path base --checkpoint tiny"


def test_variant_levels_and_defaults():
    fixed = SDCC + " --ratio 0.25"
    assert list(_conditions(fixed + " --text-levels all --slice-levels 2")) == [
        "s_d0_full", "s_d2_full", "s_d2_slice", "s_dall_full", "s_dall_text",
    ]
    assert list(_conditions(fixed + " --with-slice")) == [
        "s_d0_full", "s_d2_full", "s_d2_text", "s_d2_slice",
        "s_dall_full", "s_dall_text", "s_dall_slice",
    ]
    assert list(_conditions(fixed + " --no-text")) == ["s_d0_full", "s_d2_full", "s_dall_full"]


@pytest.mark.parametrize("method,options", [
    (SDCC, "--no-text --text-levels 2"),
    (SDCC, "--text-levels all all"),
    (SDCC, "--text-levels 4"),
    (SDCC, "--ratio 0.25 --with-slice --slice-levels 2"),
    (SDCC, "--ratio 0.25 --slice-levels 2 2"),
    (SDCC, "--ratio 0.25 --slice-levels 4"),
    (SDCC, "--slice-levels all"),
    ("--method icae --model-path base --checkpoint tiny", "--slice-levels all"),
    ("--method full_context --model-path base --pool tiny", "--text-levels 2"),
    ("--method lclm --checkpoint tiny --lclm-mode full_context", "--text-levels all"),
])
def test_reject_invalid_variant_levels(method, options):
    with pytest.raises(ValueError, match="--(text|slice)-levels"):
        _conditions(f"{method} {options}")


@pytest.mark.parametrize("options", [
    SDCC + " --slice-levels 0", SDCC + " --text-levels 0",
    SDCC + " --ratio 0.5 --ratios 0.25", "--method lclm --checkpoint tiny --ratios 0.25",
    SDCC + " --ratios 0 1", SDCC + " --ratios 1.01", SDCC + " --ratios 0.5 0.50",
    SDCC + " --max-batch-size 0", SDCC + " --max-batch-tokens -1",
])
def test_invalid_batch_arguments(options):
    with pytest.raises(SystemExit):
        run.parse_args(options.split())


IDS = ["z", "a", "a_abs"]
CONDITIONS = ("s_d0_full", "s_dall_full", "s_dall_text")


def _generation_args(tmp_path, monkeypatch, noise_count):
    kinds = {q: "single-session-assistant" if q == "z" else "single-session-user" for q in IDS}
    core = ("evidence", "2023/04/03", "A detail.")
    noise = [(f"other{i}", f"2023/04/{i + 1:02d}", "Ω Unrelated detail.") for i in range(noise_count)]
    for source, sessions in (("oracle", [core]), ("s_cleaned", [*noise, core])):
        rows = [dict(row(q, kinds[q], sessions, [] if q.endswith("_abs") else ["evidence"]),
                     question=f"Which detail for {q}?") for q in IDS]
        write_json(tmp_path / f"longmemeval_{source}.json", rows)
    indices = {"core": [noise_count], "distractors": list(range(noise_count))}
    alignment, pools = write_question_pool(
        tmp_path, "tiny", IDS[:2],
        {q: {**indices, "question_type": kinds[q]} for q in IDS}, IDS[2:],
    )
    checkpoint = tmp_path / "tiny"
    checkpoint.mkdir()
    write_json(checkpoint / "model_config.json", {"compression_ratio": 8})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(run, "load_backend", lambda *args: LCLMBackend(tiny_adapter("compressed")))
    return [
        "--method", "lclm", "--checkpoint", str(checkpoint), "--benchmark-data", str(tmp_path),
        "--alignment", str(alignment), "--pools-dir", str(pools), "--output-root", str(tmp_path / "exp1p"),
        "--max-new-tokens", "4", "--chunk-size", "7",
    ]


@pytest.fixture
def generated(tmp_path, monkeypatch):
    root = tmp_path / "exp1p"
    directory = run.main(_generation_args(tmp_path, monkeypatch, 1))
    assert directory == root / "longmemeval/independent/lclm/tiny/cr8_s"
    return root, directory


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _assert_same_outputs(directory, reference, names):
    plan = json.loads((directory / "plan.json").read_text())
    assert plan["question_ids"] == IDS and list(plan["conditions"]) == names
    done = json.loads((directory / "done.json").read_text())
    assert done["questions"] == len(IDS) and done["conditions"] == len(names)
    assert done["records"] == len(names) * len(IDS)
    for name in names:
        path = directory / name
        assert json.loads((path / "condition.json").read_text()) == plan["conditions"][name]
        for file in ("records.jsonl", "predictions.jsonl"):
            rows = _rows(path / file)
            assert [r["question_id"] for r in rows] == IDS
            assert rows == _rows(reference / name / file)
    return plan


def test_batch_budget_and_output_order(tmp_path, monkeypatch):
    args = _generation_args(tmp_path, monkeypatch, 3)
    args += ["--levels", "0", "2", "all", "--chunk-size", "256"]
    # 两种长度排序方向都会打乱题池顺序。
    for source in ("oracle", "s_cleaned"):
        path = tmp_path / f"longmemeval_{source}.json"
        rows = json.loads(path.read_text())
        for item, extra in zip(rows, (24, 1200, 0), strict=True):
            item["haystack_sessions"][-1][0]["content"] += "x" * extra
        write_json(path, rows)
    adapter = tiny_adapter("compressed")
    adapter.model.bfloat16()
    monkeypatch.setattr(run, "load_backend", lambda *args: LCLMBackend(adapter))
    single = run.main([*args, "--max-batch-size", "1", "--output-root", str(tmp_path / "one")])
    lengths = [r["reader_tokens"] for r in _rows(single / "s_d0_full/records.jsonl")]
    limit = 2 * sorted(lengths)[1]
    assert limit < max(lengths)
    sizes = []

    def capture(_module, _args, kwargs):
        sizes.append(len(kwargs["inputs_embeds"]))

    with adapter.decoder.model.register_forward_pre_hook(capture, with_kwargs=True):
        batched = run.main([*args, "--max-batch-size", "4", "--max-batch-tokens", str(limit)])
    assert max(sizes) == 2
    names = ["s_d0_full", "s_d2_full", "s_d2_text", "s_dall_full", "s_dall_text"]
    _assert_same_outputs(batched, single, names)
    root = tmp_path / "exp1p"
    assert len(summarize.summarize(root)["conditions"]) == len(names)
    app = _dashboard(root)
    assert not app.exception and app.main.dataframe


@pytest.mark.parametrize("pool,kind", [("tiny", "independent"), ("common-test", "common")])
@torch.random.fork_rng(devices=[])
def test_sdcc_ratios_share_encoding_and_match_single_runs(tmp_path, monkeypatch, pool, kind):
    args = _generation_args(tmp_path, monkeypatch, 3)
    if kind == "common":
        questions = json.loads((tmp_path / "longmemeval_alignment.json").read_text())["questions"]
        write_question_pool(tmp_path, pool, IDS[:2], questions, IDS[2:], pool_kind=kind)
        args += ["--pool", pool]
    args[args.index("lclm")] = "sdcc"
    args += [
        "--model-path", "base", "--chunk-size", "256", "--levels", "0", "2", "all",
        "--text-levels", "all", "--slice-levels", "all",
    ]
    ratios = [0.25, 0.125]
    torch.manual_seed(31)
    reader = tiny_adapter("full_context")
    tokenizer = reader.decoder_tokenizer
    marker = tokenizer.convert_tokens_to_ids(MEMORY_PLACEHOLDER)
    decoder = get_peft_model(reader.decoder, LoraConfig(r=2, task_type="CAUSAL_LM"))
    with pytest.warns(UserWarning, match="is_causal to False"):
        bridge = SDCCForEvaluation(
            Qwen3Model(decoder.config), decoder, marker, comp_ratio_or_len=ratios,
            mlp_converter_hidden_dim=16, feature_extract_method="mean_pooling",
        ).eval().bfloat16()
    adapter = SDCCLoCoMo(bridge, tokenizer, 0.0, sdcc_input_format(tokenizer, marker), "QA")
    loads, calls, batches = [], [], []
    orig_generate = run._generate

    def load_backend(method, *args):
        loads.append(method)
        return SDCCBackend(adapter)

    def capture(_module, _args, kwargs):
        calls.append(kwargs["input_ids"].size(1))

    def record_generate(backend, benchmark, batch, budget, chunk_size):
        tags = []
        for _, _, record in batch:
            variant = "slice" if "slice_fidelity" in record else (
                "text" if record["context"]["soft_tokens"] != record["context"]["history_tokens"]
                else "full"
            )
            tags.append((record["context"]["retention"], variant, record["reader_tokens"],
                         record["region_tokens"]["distractor_soft"]))
        batches.append(tags)
        return orig_generate(backend, benchmark, batch, budget, chunk_size)

    monkeypatch.setattr(run, "load_backend", load_backend)
    monkeypatch.setattr(run, "_generate", record_generate)
    with bridge.encoder.register_forward_pre_hook(capture, with_kwargs=True):
        directories = run.main([*args, "--ratios", "0.25", "0.125"])
    assert loads == ["sdcc"]
    assert list(Counter(calls).values()) == [len(IDS)] * 3
    for tags in batches:
        keys = {(retention, variant) for retention, variant, _, _ in tags}
        assert len(keys) == 1
        (_, variant), = keys
        if variant == "slice":
            assert all(distractor == 0 for _, _, _, distractor in tags)
    assert len({(t[0], t[1]) for tags in batches for t in tags}) == 2 * 3
    root = tmp_path / "exp1p"
    bucket = pool if kind == "common" else "independent"
    parent = root / f"longmemeval/{bucket}/sdcc/tiny"
    assert directories == [parent / f"ratio{r:g}_s" for r in ratios]
    names = ["s_d0_full", "s_d2_full", "s_dall_full", "s_dall_text", "s_dall_slice"]
    for directory, ratio in zip(directories, ratios, strict=True):
        single = run.main([*args, "--ratio", str(ratio), "--output-root", str(tmp_path / "one")])
        plan = _assert_same_outputs(directory, single, names)
        for metadata in [plan, *plan["conditions"].values()]:
            assert (metadata["pool"], metadata["pool_kind"]) == (pool, kind)
        assert plan["ratio"] == plan["args"]["ratio"] == ratio
        assert plan["compression"] == f"ratio{ratio:g}" and plan["args"].get("ratios") is None
        plan["args"]["output_root"] = str(tmp_path / "one")
        assert plan == json.loads((single / "plan.json").read_text())
    assert len(summarize.summarize(root)["conditions"]) == len(names) * len(ratios)

    # 省略 D=0 时仍需预先编码基准，但只输出请求的档位。
    calls.clear()
    with bridge.encoder.register_forward_pre_hook(capture, with_kwargs=True):
        subset = run.main([
            *args, "--levels", "all", "--ratio", "0.25", "--output-root", str(tmp_path / "all"),
        ])
    assert list(Counter(calls).values()) == [len(IDS)] * 2
    _assert_same_outputs(subset, directories[0], names[2:])

    # 首个目标尚未创建、第二个已存在时，也必须在建目录或加载模型前失败。
    loads.clear()
    with pytest.raises(FileExistsError):
        run.main([*args, "--ratios", "0.5", "0.125"])
    assert not loads and not (parent / "ratio0.5_s").exists()


def test_generation_judging_and_paired_summary(generated, tmp_path, monkeypatch):
    root, directory = generated
    plan = json.loads((directory / "plan.json").read_text())
    assert (plan["pool"], plan["pool_kind"]) == ("tiny", "independent")
    assert plan["question_ids"] == IDS and tuple(plan["conditions"]) == CONDITIONS
    assert not plan["autocast"] and plan["prefix_attention"] == "eager"
    assert json.loads((directory / "done.json").read_text())["records"] == 9
    raw = summarize.summarize(root)
    for name in CONDITIONS:
        path = directory / name
        c = json.loads((path / "condition.json").read_text())
        assert (c["pool"], c["pool_kind"]) == ("tiny", "independent")
        assert (c["benchmark"], c["source"], c["position"]) == ("longmemeval", "s", "chronological")
        assert c["max_new_tokens"] == 4 and name == f"s_d{c['distractors']}_{c['variant']}"
        records = _rows(path / "records.jsonl")
        assert [r["question_id"] for r in records] == IDS
        assert _rows(path / "predictions.jsonl") == [
            {"question_id": r["question_id"], "hypothesis": r["hypothesis"]} for r in records
        ]
        stats = raw["conditions"][str(path.relative_to(root))]["cohorts"]
        assert {k: v["samples"] for k, v in stats.items()} == {"all": 3, "answerable": 2, "guard": 1}
        assert stats["all"]["judge_accuracy"] is stats["all"]["semantic_refusal_rate"] is None
        assert stats["all"]["template_in_semantic_refusal_rate"] is None
        assert stats["all"]["non_template_refusal_rate"] is None
        abnormal = sum(r["first_eos"] or r["budget_repetition"] for r in records)
        assert stats["all"]["abnormal_rate"] == abnormal / 3
        for r in records:
            assert sum(r["region_tokens"].values()) == r["reader_tokens"]
            assert r["session_order"] == ([1] if c["distractors"] == 0 else [0, 1])
            context = r["context"]
            expected = (r["region_tokens"]["evidence_soft"] if c["variant"] == "text"
                        else context["history_tokens"])
            assert context["soft_tokens"] == expected
            assert not r["actual_exceeds_window"] and not r["budget_exceeds_window"]
            assert "layers" not in r and "hidden_state" not in r
    text_delta = next(p for p in raw["paired"] if p["contrast"] == "full_minus_text")
    for stats in text_delta["cohorts"].values():
        assert stats["reader_tokens"] == 0 and stats["soft_tokens"] > 0
        assert stats["judge_accuracy"] is None

    # 只替换网络请求，实际走官方提示词、拒答规则及 score_subset 的文件读写。
    def completion(model, messages, **kwargs):
        assert model == judge.JUDGE_MODEL
        yes = any(f"Which detail for {q}?" in messages[0]["content"] for q in correct)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "yes" if yes else "no"}}]}

    monkeypatch.setattr(judge, "chat_completion", completion)
    monkeypatch.setattr(score_subset, "chat_completion", completion)
    for name, correct in zip(CONDITIONS, (IDS, ["z"], ["z", "a_abs"]), strict=True):
        path = directory / name
        score_subset.score_subset(path / "predictions.jsonl", tmp_path, concurrency=1)
        assert json.loads((path / "scoring_config.json").read_text())["split"] == "longmemeval_s_cleaned"

    result = summarize.summarize(root)
    assert json.loads((root / "report/summary.json").read_text()) == result
    assert "同题差值" in (root / "report/report.md").read_text()
    full = result["conditions"][str((directory / "s_dall_full").relative_to(root))]["cohorts"]
    assert [full[k]["judge_accuracy"] for k in ("all", "answerable", "guard")] == [1 / 3, 0.5, 0]
    assert full["all"]["semantic_refusal_rate"] == 0
    pairs = {p["contrast"]: p["cohorts"] for p in result["paired"]}
    assert pairs["dall_minus_d0"]["all"]["judge_accuracy"] == -2 / 3
    assert pairs["dall_minus_d0"]["answerable"]["judge_accuracy"] == -0.5
    assert pairs["full_minus_text"]["guard"]["semantic_refusal_rate"] == -1
    assert pairs["full_minus_text"]["guard"]["non_template_refusal_rate"] == -1
    assert pairs["full_minus_text"]["all"]["judge_accuracy"] == -1 / 3

    details = directory / "s_dall_text/details.jsonl"
    partial = _rows(details)[1:]
    del partial[0]["refusal_label"]
    write_jsonl(details, partial)
    pair = next(p for p in summarize.collect(root)["paired"] if p["contrast"] == "full_minus_text")
    assert pair["cohorts"]["all"]["judge_accuracy"] == -0.5
    assert pair["cohorts"]["all"]["semantic_refusal_rate"] == -1
    first = partial[0]
    for invalid in ({"hypothesis": first["hypothesis"] + " changed"},
                    {"autoeval_label": {"model": "wrong", "label": True}},
                    {"autoeval_label": {"model": judge.JUDGE_MODEL, "label": 1}}):
        write_jsonl(details, [{**first, **invalid}])
        with pytest.raises(ValueError, match="mismatched"):
            summarize.collect(root)


def test_refusal_split(generated):
    _, directory = generated
    record = _rows(directory / "s_d0_full/records.jsonl")[0]
    for semantic in (True, False):
        for template in (True, False):
            point = summarize._point({**record, "judge_correct": False, "semantic_refusal": semantic,
                                      "template_refusal": template})
            tmpl = point["template_in_semantic_refusal_rate"]
            non_tmpl = point["non_template_refusal_rate"]
            assert tmpl + non_tmpl == point["semantic_refusal_rate"] == semantic
            assert tmpl == (semantic and template)


@pytest.mark.parametrize("levels,series,expected", [
    (4, 2, 4), (3, 3, 2), (5, 1, 2), (1, 5, 2), (4, 5, 2), (7, 3, 1), (9, 1, 1), (1, 11, 1),
])
def test_charts_per_row(levels, series, expected):
    entries = {(d, r): {"run": r, "option": (d, "full")} for d in range(levels) for r in range(series)}
    assert dashboard._charts_per_row(entries) == expected


def test_dashboard_has_no_magic_expressions():
    tree = ast.parse(Path(dashboard.__file__).read_text())
    docs = {n.body[0] for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and ast.get_docstring(n) is not None}
    assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Expr) and n not in docs
                and not isinstance(n.value, (ast.Call, ast.Yield, ast.YieldFrom))]


def _dashboard(root):
    return AppTest.from_string(
        f"from {dashboard.__name__} import main\nmain(['--input-root', {str(root)!r}])"
    ).run()


def test_full_context_pool_selection(tmp_path, monkeypatch):
    args = _generation_args(tmp_path, monkeypatch, 1)
    args = ["--method", "full_context", "--model-path", "reader", "--levels", "0",
            *args[args.index("--benchmark-data"):]]
    reader = tiny_adapter("full_context")
    backend = FullContextBackend(reader.decoder, reader.decoder_tokenizer)
    monkeypatch.setattr(run, "load_backend", lambda *args: backend)
    questions = json.loads((tmp_path / "longmemeval_alignment.json").read_text())["questions"]
    root = tmp_path / "exp1p"
    expected = {}
    for pool, kind, ids in [
        ("common-z", "common", ["z"]), ("common-a", "common", ["a"]),
        ("tiny", "independent", IDS[:2]), ("other", "independent", ["z"]),
    ]:
        write_question_pool(tmp_path, pool, ids, questions, IDS[2:], pool_kind=kind)
        directory = run.main([*args, "--pool", pool, "--max-guards", "0" if pool == "common-a" else "1"])
        bucket = pool if kind == "common" else "independent"
        suffix = "" if kind == "common" else f"__pool-{pool}"
        assert directory == root / f"longmemeval/{bucket}/full_context/reader/full_context_s{suffix}"
        plan = json.loads((directory / "plan.json").read_text())
        assert plan["question_ids"] == (ids if pool == "common-a" else [*ids, "a_abs"])
        condition = json.loads((directory / "s_d0_full/condition.json").read_text())
        assert condition == plan["conditions"]["s_d0_full"]
        for metadata in (plan, condition):
            assert (metadata["pool"], metadata["pool_kind"]) == (pool, kind)
        expected[str((directory / "s_d0_full").relative_to(root))] = condition
        if len(expected) == 1:
            app = _dashboard(root)
            assert not app.exception and all(r.label != "题池" for r in app.sidebar.radio)
            assert any("共同题池 · common-z" in c.value for c in app.sidebar.caption)

    result = summarize.summarize(root)
    assert {k: item["condition"] for k, item in result["conditions"].items()} == expected
    app = _dashboard(root)
    assert not app.exception
    assert [r.label for r in app.sidebar.radio] == ["题池", "题群"]
    selector = app.sidebar.radio[0]
    assert selector.label == "题池" and selector.value == "common-a"
    assert selector.options == ["共同题池 · common-a", "共同题池 · common-z", "独立题池", "全部题池"]
    assert app.sidebar.radio[1].options == ["可答题", "全部"]
    assert list(app.main.dataframe[0].value["题数"]) == [1]
    for bucket, pools in [("independent", {"tiny", "other"}), ("all", {"tiny", "other", "common-z", "common-a"})]:
        app.sidebar.radio[0].set_value(bucket).run()
        assert not app.exception
        labels = {f"reader full_context · s · {pool}" for pool in pools}
        assert set(app.main.dataframe[0].value["运行"]) == labels
        assert any(f"可答题 · {len(pools)} 个运行 · 每运行 1–2 题" in c.value for c in app.sidebar.caption)
        spec = json.loads(app.main.get("vega_lite_chart")[0].proto.spec)
        cells = spec["layer"][1]["data"]["values"]
        assert {cell["设置"] for cell in cells} == {f"Full-context · {pool}" for pool in pools}


@pytest.mark.parametrize("method,compressions", [
    ("full_context", ("full_context",)),
    ("lclm", ("cr4", "cr8", "cr16")),
    ("icae", ("cr4", "cr16")),
    ("sdcc", ("dynamic", "ratio0.25", "ratio0.125", "ratio0.0625")),
    ("latentpress", ("cr4", "cr8", "cr16")),
    ("gmsa", ("cr4_w16", "cr8", "cr16", "cr32")),
    ("cocom", ("cr4", "cr8_w16", "cr16", "cr128")),
    ("pisco", ("cr4", "cr8_w15", "cr16")),
])
@pytest.mark.parametrize("variant", ["full", "text"])
def test_dashboard_series_color_matches_exp7p(method, compressions, variant):
    for comp in compressions:
        for source in ("s", "oracle"):
            c = dict(method=method, compression=comp, checkpoint=method, source=source,
                     position="chronological", variant=variant, distractors="all")
            expected = dashboard7p._series_color(c)
            for d in (0, 2, 8, "all"):
                assert dashboard._series_color({**c, "distractors": d}) == expected


def test_dashboard_legend_titles_and_groups():
    runs = [
        ("full_context", "full_context"), ("lclm", "cr4"), ("lclm", "cr8"),
        ("sdcc", "ratio0.25"), ("sdcc", "ratio0.125"), ("latentpress", "cr4"),
    ]
    titles = ["Full-context", "LCLM 4×", "LCLM 8×", "SDCC 4×", "SDCC 8×", "LatentPress 4×"]
    variants = ("full", "text")
    variant_labels = ("di=orig", "di=text")
    # 先遍历变体，使同一运行的序列交错出现。
    entries = {
        (run, variant): {
            "run": run, "option": (0, variant), "stats": {"samples": 1},
            "condition": {
                "method": method, "compression": comp, "model": "reader", "checkpoint": method,
                "source": "s", "position": "chronological", "pool": "tiny", "variant": variant,
            },
        }
        for variant in variants for run, (method, comp) in enumerate(runs)
    }
    rows, x, colors, dashes, series_field, groups, headers, labels = dashboard._chart_data(entries)
    assert series_field == "序列" and headers == titles
    assert groups == [[f"{title} · {v}" for v in variant_labels] for title in titles]
    assert labels == {f"{title} · {v}": v for title in titles for v in variant_labels}
    assert [row["序列"] for row, _ in rows] == [f"{title} · {v}" for v in variant_labels for title in titles]
    assert list(colors) == list(dashes) == [label for group in groups for label in group]
    spec = dashboard.interactive_bar_chart_spec(
        x=x, y={"field": "值", "type": "quantitative"}, colors=colors, series_field=series_field,
        legend_groups=groups, legend_group_titles=headers, legend_display_labels=labels,
    )
    assert [cell["序列"] for cell in spec["layer"][1]["data"]["values"]] == list(colors)

    full = {run: entries[run, "full"] for run in range(len(runs))}
    assert dashboard._run_label(full[0]["condition"]) == "reader full_context · s"
    assert dashboard._run_label(full[2]["condition"]) == "LCLM cr8 (8×) · s"
    assert dashboard._run_label(full[3]["condition"]) == "SDCC ratio0.25 (4×) · s"
    rows, _, colors, dashes, series_field, groups, headers, labels = dashboard._chart_data(full)
    assert series_field == "设置"
    assert headers is None and labels is None
    assert [row["设置"] for row, _ in rows] == list(colors) == list(dashes) == titles
    assert groups == [["Full-context"], ["LCLM 4×", "LCLM 8×"], ["SDCC 4×", "SDCC 8×"], ["LatentPress 4×"]]
    interleaved = {run: full[run] for run in (0, 1, 3, 2, 4, 5)}
    _, _, colors, dashes, _, reordered, _, _ = dashboard._chart_data(interleaved)
    assert reordered == groups
    assert list(colors) == list(dashes) == titles

    conditions = [
        {**full[1]["condition"], "compression": "cr8_w512"},
        {**full[1]["condition"], "compression": "cr8_w0", "position": "front"},
        {**full[0]["condition"], "source": "oracle"},
        {**full[0]["condition"], "model": "other"},
    ]
    assert dashboard._legend_run_titles(
        {"run": run, "condition": c} for run, c in enumerate(conditions)
    ) == {
        0: "LCLM cr8_w512 · s", 1: "LCLM cr8_w0 · s · front",
        2: "reader full_context · oracle", 3: "other full_context · s",
    }


def test_dashboard_views(generated):
    root, directory = generated
    app = _dashboard(root)

    def sections(*expected):
        assert not app.exception
        cards = [e for e in app.main.children.values()
                 if e.type == "flex_container" and e.proto.flex_container.border]
        assert [card.subheader[0].value for card in cards] == list(expected)
        links = [f"[{title}](#section-{i})" for i, title in enumerate(expected, 1)]
        assert any(c.value.split() == links for c in app.sidebar.caption)

    assert [app.sidebar.button(key=f"view-option:{i}").label.strip("*") for i in range(2)] == [
        "总览与指标对比", "逐题回答对照",
    ]
    assert [r.label for r in app.sidebar.radio] == ["题群"]
    assert app.sidebar.radio[0].options == ["可答题", "不可答题", "全部"]
    assert app.sidebar.radio[0].value == "answerable"
    assert any("独立题池" in c.value for c in app.sidebar.caption)
    assert any("可答题 · 1 个运行 · 每运行 2 题" in c.value for c in app.sidebar.caption)
    assert any("干扰表示" in c.value for c in app.sidebar.caption)
    app.sidebar.button(key="sidebar-glossary-toggle").click().run()
    assert not any("干扰表示" in c.value for c in app.sidebar.caption)
    app.sidebar.button(key="sidebar-glossary-toggle").click().run()
    assert any("干扰表示" in c.value and "di=orig" in c.value and "di=text" in c.value
               for c in app.sidebar.caption)
    sections("任务表现与拒答", "异常与退化行为", "长度统计", "条件汇总", "同题配对差值")
    assert len(app.main.dataframe) == 2 and not app.main.radio and not app.main.warning
    assert list(app.main.dataframe[0].value["条件"]) == ["D=0 · di=orig", "D=all · di=orig", "D=all · di=text"]
    charts = app.main.get("vega_lite_chart")
    titles = [m.value.strip("*") for m in app.main.markdown]
    assert len(charts) == len(titles) == 9
    assert titles[:3] == ["Token F1", "拒答率（可答题）", "拒答率（不可答题）"]
    for table in app.main.dataframe:
        assert list(table.value.columns[5:13]) == [titles[0], "模板拒答率", *titles[3:]]
        assert "实际超窗率" not in table.value.columns
    for i, chart in enumerate(charts):
        spec = json.loads(chart.proto.spec)
        assert spec["description"] and spec["config"]["view"]["stroke"] is None
        plot, legend = spec["layer"]
        expected_height = 250 if i >= 7 else 240
        assert spec["height"] == expected_height
        assert {"type": "bar"} in [layer["mark"] for layer in plot["layer"]]
        assert plot["layer"][-2]["mark"]["yOffset"] < 0
        assert plot["layer"][-1]["mark"]["text"] == "0"
        cells = legend["data"]["values"]
        assert [c["序列"] for c in cells] == ["LCLM 8× · di=orig", "LCLM 8× · di=text"]
        assert [c["_legend_tiers"][-1]["lines"] for c in cells] == [["di=orig"], ["di=text"]]
        header = legend["layer"][-4]
        assert header["mark"]["fontWeight"] == "bold"
        [group] = header["data"]["values"]
        tier = group["_legend_tiers"][-1]
        assert tier["lines"] == ["LCLM 8×"]
        assert tier["y0"] == cells[0]["_legend_tiers"][-1]["y0"] == cells[1]["_legend_tiers"][-1]["y0"]
        assert cells[0]["_legend_tiers"][-1]["x1"] <= 1
        if i in (1, 2):
            enc = plot["layer"][0]["encoding"]
            assert (enc["y"]["field"], enc["y2"]["field"]) == ("y1", "y0")
            assert enc["fillOpacity"]["condition"]["value"] == 0.32
            assert enc["stroke"] == enc["color"] and enc["strokeWidth"]["condition"]["value"] == 1.2
        if "delta_eos" in spec["description"]:
            assert plot["layer"][0]["encoding"]["y"]["datum"] == 0
    app.sidebar.radio[0].set_value("guard").run()
    assert [m.value.strip("*") for m in app.main.markdown] == titles
    app.sidebar.button(key="view-option:1").click().run()
    sections("题目与参考答案", "回答对照")
    assert app.main.selectbox[-1].options == ["a_abs · [单会话·用户] · Which detail for a_abs?"]
    assert app.main.selectbox[1].options == ["全部", "首步 EOS", "复读", "模板拒答", "判错", "判对"]
    assert [c.value for c in app.main.code] == [
        _rows(directory / name / "predictions.jsonl")[-1]["hypothesis"] or "〈空回答〉"
        for name in CONDITIONS
    ]
    app.sidebar.radio[0].set_value("answerable").run()
    assert [q.split(" · ")[0] for q in app.main.selectbox[-1].options] == IDS[:2]
    app.sidebar.radio[0].set_value("all").run()
    assert [q.split(" · ")[0] for q in app.main.selectbox[-1].options] == IDS
    app.main.selectbox[0].set_value("single-session-user").run()
    assert len(app.main.selectbox[-1].options) == 2
    app.main.text_input[0].set_value(" FOR A? ").run()
    assert app.main.selectbox[-1].value == "a" and len(app.main.code) == 3
    app.main.text_input[0].set_value("z").run()
    assert not app.exception and app.main.info and not app.main.code


def test_dashboard_single_series_refusals(tmp_path, monkeypatch):
    path = run.main([*_generation_args(tmp_path, monkeypatch, 1), "--levels", "0"]) / "s_d0_full"
    records, predictions = _rows(path / "records.jsonl"), _rows(path / "predictions.jsonl")
    for i in (0, 2):
        records[i].update(template_refusal=True, hypothesis="No information available")
        predictions[i]["hypothesis"] = records[i]["hypothesis"]
    records[0]["actual_exceeds_window"] = True
    write_jsonl(path / "records.jsonl", records)
    write_jsonl(path / "predictions.jsonl", predictions)
    write_jsonl(path / "details.jsonl", [
        {**r, "autoeval_label": {"model": judge.JUDGE_MODEL, "label": False},
         "refusal_label": {"label": True}} for r in predictions[:2]
    ])
    app = _dashboard(tmp_path / "exp1p")
    assert not app.exception and len(app.main.warning) == 1
    assert list(app.main.dataframe[0].value.columns[7:10]) == ["拒答率", "模板拒答率", "非模板拒答率"]
    assert "实际超窗率" in app.main.dataframe[0].value.columns
    for chart, cohort, spans in zip(app.main.get("vega_lite_chart")[2:4], ("可答题", "不可答题"),
                                    ([(0, 0.5), (0.5, 1)], [(0, 1)]), strict=True):
        spec = json.loads(chart.proto.spec)
        assert f"拒答率（{cohort}）" in spec["description"] and spec["config"]["view"]["stroke"] is None
        enc = spec["layer"][0]["encoding"]
        assert (enc["y"]["field"], enc["y2"]["field"]) == ("y1", "y0")
        assert enc["xOffset"]["field"] == enc["tooltip"][0]["field"] == "设置"
        assert enc["color"]["field"] == "拒答构成"
        assert enc["color"]["scale"]["range"] == ["#2b6cb0", "#ed8936"]
        rows = open_stream(chart.proto.datasets[0].data.data).read_all().to_pylist()
        assert [(r["y0"], r["y1"]) for r in rows] == spans
        assert [r["拒答构成"] for r in rows] == ["模板拒答", "非模板拒答"][:len(spans)]


def test_dashboard_invert_runs(tmp_path, monkeypatch):
    args = _generation_args(tmp_path, monkeypatch, 1)
    for source in ("s", "oracle"):
        run.main([*args, "--source", source, "--levels", "0"])
    app = _dashboard(tmp_path / "exp1p")
    app.sidebar.button(key="exp1p-run-toggle:lclm").click().run()
    oracle, standard = [box for box in app.sidebar.checkbox if box.key.startswith("run:")]
    assert [oracle.label, standard.label] == ["cr8 (8×) · oracle", "cr8 (8×) · s"]
    oracle.uncheck().run()
    assert list(app.main.dataframe[0].value["运行"]) == ["LCLM cr8 (8×) · s"]
    app.sidebar.button(key="exp1p-run-invert").click().run()
    assert not app.exception
    assert [box.value for box in app.sidebar.checkbox if box.key.startswith("run:")] == [True, False]
    assert list(app.main.dataframe[0].value["运行"]) == ["LCLM cr8 (8×) · oracle"]


def test_dashboard_lines_and_disagreement(tmp_path, monkeypatch):
    args = _generation_args(tmp_path, monkeypatch, 2)
    for source in ("s", "oracle"):
        path = run.main([*args, "--source", source, "--levels", "0", "2", "all", "--no-text"])
        condition = path / f"{source}_d2_full"
        write_jsonl(condition / "details.jsonl", [
            {**r, "autoeval_label": {"model": judge.JUDGE_MODEL, "label": source == "s" or i == 0},
             "refusal_label": {"label": source == "oracle"}}
            for i, r in enumerate(_rows(condition / "predictions.jsonl")[:2])
        ])
    app = _dashboard(tmp_path / "exp1p")
    assert not app.exception and app.main.radio[0].value == "分组柱状图"
    app.main.radio[0].set_value("折线图").run()
    charts = app.main.get("vega_lite_chart")
    assert len(charts) == 10
    for i, chart in enumerate(charts):
        spec = json.loads(chart.proto.spec)
        assert spec["description"] and spec["config"]["view"]["stroke"] is None
        plot, legend = spec["layer"]
        if i in (2, 3):
            assert plot["layer"][0]["mark"]["type"] == "bar"
            assert plot["layer"][0]["encoding"]["y2"]["field"] == "y0"
        else:
            assert plot["layer"][-2]["mark"]["type"] == "line"
            assert plot["layer"][-1]["mark"]["type"] == "point"
        assert [c["设置"] for c in legend["data"]["values"]] == ["LCLM 8× · oracle", "LCLM 8× · s"]
    app.sidebar.button(key="view-option:1").click().run()
    app.main.selectbox[1].set_value("判错").run()
    assert app.main.selectbox[-1].options == ["a · [单会话·用户] · Which detail for a?"]
    app.main.selectbox[1].set_value("存在分歧").run()
    assert not app.exception and app.main.selectbox[-1].value == "a" and len(app.main.code) == 6
    labels = " ".join(m.value for m in app.main.markdown)
    assert ":green[正确]" in labels and ":red[错误]" in labels and "语义拒答" in labels


def test_dashboard_run_order(monkeypatch):
    seen_runs = []
    monkeypatch.setattr(dashboard, "sidebar_grouped_selector", lambda items, **kwargs: seen_runs.extend(items) or list(items))
    monkeypatch.setattr(dashboard, "sidebar_checkbox_card", lambda label, options, *args, **kwargs: list(options))
    specs = [
        ("longmemeval/common-test/sdcc/s1/dynamic_s", "sdcc", "dynamic"),
        ("longmemeval/common-test/icae/i1/cr4_s", "icae", "cr4"),
        ("longmemeval/common-test/lclm/m16/cr16_s", "lclm", "cr16"),
        ("longmemeval/common-test/lclm/m4/cr4_s", "lclm", "cr4"),
        ("longmemeval/common-test/full_context/q3/full_context_s", "full_context", "full_context"),
    ]
    data = {
        "conditions": {
            f"{run_dir}/s_d0_full": {
                "condition": {
                    "method": method, "model": "Qwen3-4B-Instruct-2507",
                    "checkpoint": Path(run_dir).parent.name, "compression": comp,
                    "pool": "common-test", "pool_kind": "common",
                    "source": "s", "position": "chronological",
                    "distractors": 0, "variant": "full",
                },
                "cohorts": {"all": {"samples": 1}},
            }
            for run_dir, method, comp in specs
        }
    }
    entries = dashboard._select_entries(data, "all")
    expected = [
        ("full_context", "full_context"), ("lclm", "cr4"), ("lclm", "cr16"), ("icae", "cr4"), ("sdcc", "dynamic"),
    ]
    assert seen_runs == [
        "longmemeval/common-test/full_context/q3/full_context_s",
        "longmemeval/common-test/lclm/m4/cr4_s",
        "longmemeval/common-test/lclm/m16/cr16_s",
        "longmemeval/common-test/icae/i1/cr4_s",
        "longmemeval/common-test/sdcc/s1/dynamic_s",
    ]
    assert [(e["condition"]["method"], e["condition"]["compression"]) for e in entries.values()] == expected


def test_icae_compression_rate_cli_and_backend_wiring(monkeypatch):
    parser = DiagnosticParser("test")
    base = ["--method", "icae", "--model-path", "base", "--checkpoint", "ckpt.safetensors"]
    default_settings = diagnostic_settings(parser.parse_args(base))
    assert default_settings["compression"] == "cr4"
    assert "icae_compression_rate" not in default_settings
    assert backend_kwargs(default_settings) == {}

    cr16_settings = diagnostic_settings(parser.parse_args([*base, "--icae-compression-rate", "16"]))
    assert cr16_settings["compression"] == "cr16"
    assert cr16_settings["icae_compression_rate"] == 16
    assert backend_kwargs(cr16_settings) == {"icae_compression_rate": 16}

    for bad in (
        [*base, "--icae-compression-rate", "0"],
        [*base, "--icae-compression-rate", "-4"],
        ["--method", "sdcc", "--model-path", "base", "--checkpoint", "ckpt", "--icae-compression-rate", "16"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)

    calls = []

    class FakeModelModule:
        @staticmethod
        def load_adapter(model_path, checkpoint, stage, rate, mem_size):
            calls.append((model_path, checkpoint, stage, rate, mem_size))
            return SimpleNamespace(
                model=SimpleNamespace(tokenizer=tiny_tokenizer(), vocab_size=33),
                decoder=tiny_model("qwen3"),
                eos_id=2,
            )

    monkeypatch.setattr(
        "latent_working_memory.v3_3.exploration.backends.import_module",
        lambda name: FakeModelModule if name == "reproductions.icae.evaluation.model" else None,
    )
    load_backend("icae", "base", "ckpt.safetensors", icae_compression_rate=16)
    load_backend("icae", "base", "ckpt.safetensors")
    assert calls == [
        (Path("base"), Path("ckpt.safetensors"), "finetuned", 16, 128),
        (Path("base"), Path("ckpt.safetensors"), "finetuned", 4, 128),
    ]
