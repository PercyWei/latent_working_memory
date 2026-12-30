"""离线验证独立探针的轨迹、阅读器、配对评分和断点恢复。"""

from dataclasses import asdict, replace
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from benchmarks.answer_judge import JUDGE_MODEL, JUDGE_OPTIONS, judge_system_prompt
from benchmarks.io import write_json, write_jsonl
from benchmarks.longbench_qa.data import SYSTEM_PROMPT as LONG_SYSTEM
from benchmarks.musique.data import SYSTEM_PROMPT as MUSIQUE_SYSTEM
from benchmarks.qa_extension.pool import DISPERSION_RATIO
from benchmarks.qasper.data import SYSTEM_PROMPT as QASPER_SYSTEM
from benchmarks.vendor.longbench import SUBSET_MAX_NEW_TOKENS
from latent_working_memory.baselines import rag, reader
from latent_working_memory.prompts import QA_SYSTEM_PROMPT, qa_input_format
from latent_working_memory.v3_3_1 import (
    ComputeConfig, EncodingConfig, ExperimentConfig, MemoryCoupledLatentLoopModel, ModelConfig,
    config_to_dict,
)
from latent_working_memory.v3_3_1.chunking import Chunk, chunk_text
from latent_working_memory.v3_3_1.evaluation import qa
from latent_working_memory.v3_3_1.evaluation.qa_documents import document_sample_batches
from latent_working_memory.v3_3_1.evaluation.qa_metrics import qa_ecr
from latent_working_memory.v3_3_1.exploration.loop_and_reader_probe import (
    _common, judge, r0_topk, reader_replay, summarize,
)
from latent_working_memory.v3_3_1.memory import ContextMemory
from latent_working_memory.v3_3_1.training.samples import pack_qa


TOPK = "probe_r0_topk"
READERS = "probe_reader_replay"


def read(path):
    return json.loads(path.read_text())


class TokenizerStub:
    chat_template = "probe"
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return f"<sys>{messages[0]['content']}<user>{messages[1]['content']}<answer>"

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        # 模拟 BPE 在正文末尾与问题开头合并。
        return list(map(ord, text.replace("!\n", "§")))

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(map(chr, tokens))

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self.encode(t) for t in texts]}


@pytest.mark.parametrize(("budget", "expected"), [(32, 128), (50, 50), (64, 64), (128, 128)])
def test_base_budget(budget, expected):
    assert _common.base_budget_for(budget) == expected


def test_evidence_metrics():
    assert _common.evidence_metrics({1}, []) is None
    assert _common.evidence_metrics(set(), [[2]]) == {
        "evidence_recall": 0, "evidence_precision": None, "all_evidence_recall": 0,
    }
    assert _common.evidence_metrics({0, 1, 2}, [[0, 1, 3], [2]]) == {
        "evidence_recall": 1, "evidence_precision": 1 / 3, "all_evidence_recall": 1,
    }


class RouterReader:
    """在生成边界提供固定并列分数，记录每次实际收到的 KV 对象。"""

    config = ExperimentConfig(stage="stage_b")

    def __init__(self):
        self.calls = []

    def _question(self, ids):
        return ids

    def _latent_prefix(self, question, previous):
        assert previous is None
        return [*question, -1]

    def _decision_batch(self, memories, expanded, prefixes):
        assert expanded == [set() for _ in memories]
        assert prefixes == [[i, -1] for i in range(len(memories))]
        for memory in memories:
            memory.expanded_mode = "s_chain"
            memory.expanded_kv[0] = "decision"
        return None, [torch.tensor([0.5, 0.5, 0.8])] * len(memories), torch.full((len(memories),), 0.25), None

    def generate_from_memories(self, memories, inputs, budget, expanded_sets):
        assert budget == 32
        assert all(set(s) == {"chunks", "system_ids", "question_ids"} for s in inputs)
        self.calls.append((memories, expanded_sets))
        for m in memories:
            assert not m.expanded_kv and m.expanded_mode is None
            m.expanded_kv[1] = "decoded"
        return [([ord("x") + len(self.calls), 0], [-0.2, -1], [0.7, 0])] * len(inputs)

    def _stop_token_ids(self):
        return {0}


@pytest.mark.parametrize("changed", [False, True])
def test_r0_topk_ties_zero_all_dedup_and_fresh_kv(changed):
    model = RouterReader()
    batch, memories, details = [], [], []
    traces = [[], [[2], [0, 1]], [[2, 0]]]
    if changed:
        traces.append([[1], [2]])
    for i, trace in enumerate(traces):
        sample = {
            "chunks": [Chunk((j, j)) for j in range(3)], "system_ids": [4], "question_ids": [i],
            "max_new_tokens": 32, "evidence_sets": [[0, 2]],
        }
        row = {"source": "musique", "id": str(i), "references": ["y"], "question": "Where?"}
        selected = {j for step in trace for j in step}
        details.append({
            **row, "index": i, "num_chunks": 3, "adaptive_expand_expansions": trace,
            "adaptive_expand_ecr": qa_ecr(sample, selected, model.config),
            "adaptive_expand_prediction": "orig", "adaptive_expand_f1": 0.4, "adaptive_expand_em": 0,
            "evidence_sets": [[0, 2]], "evidence_chunks": [0, 2],
        })
        batch.append((i, row, sample))
        memories.append(ContextMemory((), [], [], None))
    rows = r0_topk.probe_batch(model, TokenizerStub(), batch, memories, details)
    assert len(model.calls) == 1 + changed
    first, expanded = model.calls[0]
    assert all(a is not b for a, b in zip(first, memories, strict=True))
    assert expanded[:3] == [set(), {0, 1, 2}, {0, 2}]
    assert rows[0]["is_zero_expanded"] and rows[0]["r0_topk_chunks"] == []
    assert rows[0]["overlap_ratio"] is None and rows[0]["jaccard"] == 1
    assert rows[1]["is_all_expanded"] and rows[1]["k_expanded"] == 3
    assert rows[2]["r0_topk_chunks"] == [0, 2]
    for row in rows[:3]:
        assert row["exact_set_match"] and row["adaptive_orig_prediction"] == "orig"
        assert row["adaptive_orig_ecr"] == row["adaptive_nolatent_ecr"]
        for metric in ("prediction", "em", "f1", "confidence", "margin"):
            assert row[f"r0_topk_{metric}"] == row[f"adaptive_nolatent_{metric}"]
    if changed:
        second, expanded = model.calls[1]
        assert len(second) == 1 and expanded == [{0, 2}]
        assert second[0] is not first[3] and second[0] is not memories[3]
        row = rows[3]
        assert row["adaptive_chunks"] == [1, 2] and row["r0_topk_chunks"] == [0, 2]
        assert row["r0_scores"] == pytest.approx([0.5, 0.5, 0.8]) and row["r0_halt_prob"] == 0.25
        assert (row["overlap_count"], row["overlap_ratio"], row["jaccard"]) == (1, 0.5, 1 / 3)
        assert row["adaptive_evidence_recall"] == 0.5 and row["r0_topk_all_evidence_recall"] == 1
        assert row["adaptive_nolatent_prediction"] == "y" and row["r0_topk_prediction"] == "z"
        stats = _common.stratified_summary(rows, TOPK, "musique")["strata"]
        assert stats["non_all_expanded"]["overlap_ratio"] == 0.75
        assert stats["non_all_expanded"]["jaccard"] == pytest.approx(7 / 9)
        assert stats["changed_set"]["adaptive_nolatent_f1"] == 1
        assert stats["changed_set"]["r0_topk_f1"] == 0
    details[0]["adaptive_expand_ecr"] += 1
    with pytest.raises(ValueError, match="ECR"):
        r0_topk.probe_batch(model, TokenizerStub(), batch, memories, details)


@pytest.mark.parametrize(("benchmark", "system"), [
    ("musique", MUSIQUE_SYSTEM), ("qasper", QASPER_SYSTEM),
    ("locomo", QA_SYSTEM_PROMPT), ("longbench_qa", LONG_SYSTEM),
])
def test_raw_prompt_matches_rag_including_boundary_merge_and_empty(monkeypatch, benchmark, system):
    tokenizer = TokenizerStub()
    generation = SimpleNamespace(eos_token_id=0)
    model = SimpleNamespace(generation_config=generation)
    monkeypatch.setattr(rag, "load_model", lambda *args: (tokenizer, model, generation))
    adapter = rag.RAGAdapter({
        "retrieval": {"budget_ratio": None, "top_k": 2}, "model_window": 4096,
        "prefill_chunk_size": 4096, "model": {"mixed_precision": False}, "seed": 42,
        "input_format": qa_input_format(tokenizer), "system_prompt": system,
        "context_prefix": "Context:\n" if benchmark == "musique" else "",
    }, None, torch.device("cpu"))
    row = {"history": "ABxyC!", "suffix": "\n\nQuestion: Why?", "question": "Why?"}
    chunks = [Chunk(tuple(map(ord, pair)), i * 2, i * 2 + 2) for i, pair in enumerate(("AB", "xy", "C!"))]
    sample = {"chunks": chunks, "max_new_tokens": 32}
    doc = rag.IndexedDocument(row["history"], chunks, None, 6, 0)
    expected_prefix, expected_suffix, stats = adapter._select(doc, row["suffix"], [2, 0])
    prefix, suffix, result = reader_replay.raw_prompt(tokenizer, benchmark, row, sample, [0, 2])
    assert prefix == expected_prefix and suffix == expected_suffix
    rendered = tokenizer.decode(prefix + suffix)
    if benchmark == "musique":
        assert "No information available." not in rendered
    elif benchmark == "locomo":
        assert "No information available." in rendered
    assert result["prompt_tokens"] == stats["prompt_tokens"]
    assert result["selected_context_tokens"] == stats["selected_context_tokens"] == 6
    assert (ord("§") in suffix) == (benchmark != "musique")
    assert result["max_new_tokens"] == 128 and result["ecr"] == 1
    prefix, suffix, empty = reader_replay.raw_prompt(tokenizer, benchmark, row, sample, [])
    assert tokenizer.decode(prefix + suffix) == adapter.prefix + row["suffix"] + adapter.suffix
    assert empty["empty_selection"] is True and empty["selected_context_tokens"] == 0
    assert empty["ecr"] is None


@pytest.mark.parametrize("eos", [0, [1, 0]])
def test_raw_reader_native_eos_and_empty_context(eos):
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=256, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, attn_implementation="sdpa",
    )).eval()
    with torch.no_grad():
        model.lm_head.weight.zero_()
    row = {"history": "AB", "suffix": "\n\nQuestion: Why?", "source": "longbench_qa"}
    sample = {"chunks": [Chunk((65, 66), 0, 2)], "max_new_tokens": 32}
    detail = {"references": ["ABC"], "num_chunks": 1, "adaptive_expand_expansions": []}
    result, = reader_replay._raw_batch(
        model, TokenizerStub(), [(0, row, sample)], [detail], "longbench_qa", eos, torch.device("cpu"),
    )
    assert result["base_qwen3_raw_generated_tokens"] == 1
    assert result["base_qwen3_raw_stop_reason"] == "eos"
    assert result["base_qwen3_raw_prediction"] == ""
    assert result["base_qwen3_raw_empty_selection"] is True
    assert result["base_qwen3_raw_selected_context_tokens"] == 0
    assert result["base_qwen3_raw_ecr"] is None
    assert "base_qwen3_raw_confidence" not in result and "base_qwen3_raw_margin" not in result


def extension_row():
    return {
        "id": "2hop__1", "source": "musique-dev-ext", "question": "Which city?", "answer": "Cairo",
        "paragraphs": [{"title": f"Title {i}", "text": "Word " * (i + 1)} for i in range(6)],
        "supporting_indices": [0, 2], "hop_order": [2, 0],
    }


def test_extension_reconstruction_and_span_check():
    config = ExperimentConfig(stage="stage_b", model=ModelConfig(encoding=EncodingConfig(max_chunk_tokens=20)))
    tokenizer, row, index = TokenizerStub(), extension_row(), 19
    sample = pack_qa(row, tokenizer, config, 150, seed=config.seed + index, dispersion_ratio=DISPERSION_RATIO)
    text = _common.raw_history(index, row, sample, tokenizer, config, 150)
    assert text == tokenizer.decode([t for chunk in sample["chunks"] for t in chunk.token_ids])
    assert chunk_text(text, tokenizer, 20) == sample["chunks"]
    sample["chunks"][0] = replace(sample["chunks"][0], char_start=1)
    with pytest.raises(ValueError, match="spans"):
        _common.raw_history(index, row, sample, tokenizer, config, 150)
    sample["chunks"].pop()
    with pytest.raises(ValueError, match="spans"):
        _common.raw_history(index, row, sample, tokenizer, config, 150)
    official = {"source": "musique", "supporting_indices": [0], "official_context": ("original", {})}
    assert _common.raw_history(0, official, {}, tokenizer, config, 150) == "original"


def test_longbench_real_document_batches_and_subset_budgets(tmp_path, monkeypatch):
    tokenizer = TokenizerStub()
    monkeypatch.setattr(_common.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    config = ExperimentConfig(stage="stage_b")
    checkpoint = tmp_path / "state.pt"
    torch.save({"config": config_to_dict(config), "step": 1}, checkpoint)
    for subset in SUBSET_MAX_NEW_TOKENS:
        write_jsonl(tmp_path / f"{subset}.jsonl", [{
            "_id": "1", "input": "Where?", "context": f"History {subset}", "length": 20, "answers": ["x"],
        }])
    budgets = dict(SUBSET_MAX_NEW_TOKENS)
    inputs = dict(data=str(tmp_path), max_samples=None, max_tokens=800, max_new_tokens=budgets, batch_size=8)
    summary = {
        "benchmark": "longbench_qa", "inputs": inputs,
        "config": {**asdict(config.model), "seed": config.seed, "model_name_or_path": config.model_name_or_path},
        "checkpoint": {"stage": "stage_b", "path": str(checkpoint), "step": 1},
    }
    args = SimpleNamespace(**inputs, benchmark="longbench_qa")
    args.max_new_tokens = None
    details = [
        dict(row, num_chunks=1, evidence_sets=[], evidence_chunks=[])
        for group in document_sample_batches(args, tmp_path, config, tokenizer, 0, 1)
        for _, row, _ in group
    ]

    def batches():
        return _common.iter_probe_batches(summary, details, set(range(6)), 8, torch.device("cpu"),
                                          load_v331_model=False)

    observed = {}
    for model, _, group, memories in batches():
        assert model is memories is None
        assert len({s["max_new_tokens"] for _, _, s in group}) == 1
        for _, row, sample in group:
            assert row["history"] == f"History {row['dataset']}"
            assert sample["max_new_tokens"] == budgets[row["dataset"]]
            observed[row["dataset"]] = _common.base_budget_for(sample["max_new_tokens"])
    assert observed == {"musique": 128, "hotpotqa": 128, "2wikimqa": 128, "qasper": 128,
                        "narrativeqa": 128, "multifieldqa_en": 64}
    budgets["musique"] = 128
    with pytest.raises(ValueError, match="max_new_tokens"):
        list(batches())


def question(index, expanded=1, exact=False):
    return {
        "index": index, "id": str(index), "source": "musique", "question": f"Q{index}?",
        "references": ["yes"], "num_chunks": 2, "k_expanded": expanded, "exact_set_match": exact,
        "overlap_ratio": float(exact), "jaccard": float(exact),
    }


def test_longbench_macro_and_paired_strata(tmp_path, capsys):
    rows = []
    for subset in SUBSET_MAX_NEW_TOKENS:
        right = subset == "musique"
        for j in range(3 if right else 1):
            row = question(len(rows), expanded=2 if j else 1, exact=bool(j))
            row.update(group=subset, dataset=subset, source="longbench_qa")
            for view in _common.TASK_VIEWS[TOPK]:
                score = right if view != "r0_topk" else not right
                row[f"{view}_judge_correct"] = score
                row[f"{view}_f1"] = float(score)
                row[f"{view}_ecr"] = 2
            rows.append(row)
    scores = _common.stratified_summary(rows, TOPK, "longbench_qa")
    assert scores["overall"]["adaptive_nolatent_f1"] == 3 / 8
    assert scores["macro"]["adaptive_nolatent_f1"] == 1 / 6
    assert scores["macro"]["strata"]["non_all_expanded"]["ratio"] == pytest.approx((5 + 1 / 3) / 6)
    assert scores["by_group"]["musique"]["strata"]["non_all_expanded"]["ratio"] == 1 / 3
    assert scores["by_group"]["qasper"]["strata"]["non_all_expanded"]["ratio"] == 1
    result = _common.stratified_summary(rows, TOPK, "longbench_qa", judge=True)
    pair = "adaptive_nolatent-r0_topk"
    assert result["macro"]["adaptive_nolatent_judge_acc"] == 1 / 6
    assert result["paired"][pair] == {"gains": 3, "losses": 5, "delta": -0.25}
    assert result["strata"]["changed_set"]["paired"][pair] == {"gains": 1, "losses": 5, "delta": -4 / 6}
    assert result["strata"]["exact_set_match"]["paired"][pair]["delta"] is None
    directory = tmp_path / "exp1_r0_topk/longbench_qa"
    write_run(directory, {**scores, "task": TOPK, "benchmark": "longbench_qa",
                          "inputs": {"max_new_tokens": SUBSET_MAX_NEW_TOKENS}}, rows)
    digest = hashlib.sha256((directory / "details.jsonl").read_bytes()).hexdigest()
    write_json(directory / "judge_summary.json", {**result, "task": TOPK, "details_sha256": digest})
    report = read(summarize.main(["--probe-root", str(tmp_path)]))["exp1_r0_topk"]["longbench_qa"]
    assert report["macro"]["strata"]["all"]["adaptive_nolatent_judge_acc"] == 1 / 6
    assert len(report["by_group"]) == 6
    output = capsys.readouterr().out
    assert "LB / macro" in output and all(f"LB / {s}" in output for s in SUBSET_MAX_NEW_TOKENS)


def write_run(directory, summary, rows):
    directory.mkdir(parents=True)
    write_json(directory / "summary.json", {"overall": {"samples": len(rows)}, "benchmark": "musique", **summary})
    write_jsonl(directory / "details.jsonl", rows)


def cache(directory, predictions, baseline=False, **changes):
    protocol = {
        "benchmark": "musique", "model": JUDGE_MODEL, "system_prompt": judge_system_prompt("musique"),
        **JUDGE_OPTIONS, **changes,
    }
    if baseline:
        summary = {"method": "vanilla", "settings": {"input_variant": "official"}, "data": {"fingerprint": "f"}}
        protocol["data_fingerprint"] = "f"
        rows = [{"question_id": str(i), "question": f"Q{i}?", "references": ["yes"], "predicted_answer": text}
                for i, text in enumerate(predictions)]
        labels = [{"question_id": str(i), "correct": True, "reason": "baseline"} for i in range(len(rows))]
    else:
        summary = {"task": "qa"}
        protocol.update(task="qa", views=["adaptive_expand"])
        rows = [dict(question(i), adaptive_expand_prediction=text) for i, text in enumerate(predictions)]
        labels = [{"index": i, "id": str(i), "source": "musique",
                   "adaptive_expand_judge_correct": False, "adaptive_expand_judge_reason": "source"}
                  for i in range(len(rows))]
    write_run(directory, summary, rows)
    protocol["details_sha256"] = hashlib.sha256((directory / "details.jsonl").read_bytes()).hexdigest()
    write_json(directory / "judge_summary.json", protocol)
    write_jsonl(directory / "judge_details.jsonl", labels)
    return directory


def test_judge_reuse_dedup_resume_and_stratification(tmp_path, monkeypatch, caplog):
    source = cache(tmp_path / "source", ["old"] * 4)
    vanilla = cache(tmp_path / "vanilla", ["yes"] * 4, baseline=True)
    incompatible = cache(tmp_path / "incompatible", ["new"] * 4, baseline=True, temperature=1)
    wrong_prompt = cache(tmp_path / "wrong", ["new"] * 4, baseline=True, system_prompt="other")
    rows = [question(0, 2, True), question(1, 1, True), question(2), question(3)]
    for row, (left, right) in zip(rows, [("new", "new"), ("new", "new"), ("yes", "old"), ("old", "yes")]):
        row.update(adaptive_orig_prediction="old", adaptive_nolatent_prediction=left, r0_topk_prediction=right)
    run = tmp_path / "exp1"
    write_run(run, {"task": TOPK, "source": str(source)}, rows)
    calls = []

    def grade(benchmark, item, system_prompt, provider):
        assert benchmark == "musique" and system_prompt == judge_system_prompt("musique")
        assert provider == "local" and item["predicted_answer"] == "new"
        calls.append(item["question_id"])
        if len(calls) == 2:
            raise ConnectionError("interrupted")
        return {"correct": False, "reason": "newly judged"}

    monkeypatch.setattr(judge, "resolve_credentials", lambda provider: None)
    monkeypatch.setattr(judge, "judge_answer", grade)
    reuse = [vanilla, incompatible, wrong_prompt, tmp_path / "absent"]
    with pytest.raises(ConnectionError):
        judge.score_run(run, reuse, 1, "local")
    assert (run / "judge_pending.jsonl").is_file() and not (run / "judge_summary.json").exists()
    result = judge.score_run(run, reuse, 1, "local")
    assert result == read(run / "judge_summary.json")
    assert calls == ["0", "1", "1"] and not (run / "judge_pending.jsonl").exists()
    assert "incompatible" in caplog.text and "wrong" in caplog.text and "absent" in caplog.text
    assert result["judge_cache"] == {"cache_hits": 7, "api_calls": 1, "unique_pairs": 8, "conflicts": 0}
    assert result["overall"]["adaptive_nolatent_judge_acc"] == 0.25
    strata = result["strata"]
    for name, count, total in (("all", 4, 4), ("non_all_expanded", 3, 4), ("all_expanded", 1, 4),
                               ("exact_set_match", 1, 3), ("changed_set", 2, 3)):
        assert [strata[name][key] for key in ("count", "total", "ratio")] == [count, total, count / total]
    assert result["paired"]["adaptive_nolatent-r0_topk"] == {"gains": 1, "losses": 1, "delta": 0}
    assert strata["changed_set"]["r0_topk_judge_acc"] == 0.5
    labels = [json.loads(line) for line in (run / "judge_details.jsonl").read_text().splitlines()]
    assert labels[2]["adaptive_nolatent_judge_reason"] == "baseline"
    assert labels[2]["r0_topk_judge_reason"] == "source"
    assert judge.score_run(run) == result
    readers = tmp_path / "exp2"
    for row in rows:
        row.update(run23_adaptive_orig_prediction="old", run23_nolatent_prediction="yes",
                   run22_replay_prediction="new" if row["index"] < 2 else "old", base_qwen3_raw_prediction="yes")
    write_run(readers, {"task": READERS, "source": str(source), "exp1_dir": str(run)}, rows)
    second = judge.score_run(readers, reuse_from=[vanilla])
    assert second["judge_cache"]["api_calls"] == 0
    first_label = json.loads((readers / "judge_details.jsonl").read_text().splitlines()[0])
    assert first_label["run22_replay_reused_from"] == str(run)
    assert {k: v["delta"] for k, v in second["paired"].items()} == {
        "run23_nolatent-run22_replay": 1, "run23_nolatent-base_qwen3_raw": 0,
        "run22_replay-base_qwen3_raw": -1, "run23_adaptive_orig-run23_nolatent": -1,
    }
    _common.load_source(source)
    path = source / "details.jsonl"
    path.write_text(path.read_text().replace('"old"', '"changed"'))
    with pytest.raises(ValueError, match="details_sha256"):
        _common.load_source(source)


def test_longbench_judge_item(tmp_path, monkeypatch):
    row = dict(question(0), dataset="qasper", group="qasper", source="longbench_qa")
    row.update({f"{view}_prediction": "city" for view in _common.TASK_VIEWS[READERS]})
    run = tmp_path / "longbench"
    write_run(run, {"task": READERS, "source": str(tmp_path / "none"), "benchmark": "longbench_qa"}, [row])

    def grade(benchmark, item, prompt, provider):
        assert item["dataset"] == "qasper" and benchmark == "longbench_qa"
        return {"correct": True, "reason": "ok"}

    monkeypatch.setattr(judge, "resolve_credentials", lambda provider: None)
    monkeypatch.setattr(judge, "judge_answer", grade)
    result = judge.score_run(run)
    assert result["judge_cache"]["api_calls"] == 1
    assert result["macro"]["base_qwen3_raw_judge_acc"] == 1


def test_cpu_end_to_end_resume_and_report(tmp_path, monkeypatch, capsys):
    """用本地小模型执行正式评估和两项探针，只在基座加载处替换 CUDA 后端。"""
    model_path = tmp_path / "qwen"
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "Word": 2, "Cairo": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>",
        chat_template="{{ messages[0].content }} {{ messages[1].content }} Assistant",
    )
    tokenizer.save_pretrained(model_path)
    torch.manual_seed(5)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=1, pad_token_id=1,
        attn_implementation="sdpa",
    )).save_pretrained(model_path)
    checkpoints = {}
    for stage in ("stage_a", "stage_b"):
        config = ExperimentConfig(
            stage=stage, model_name_or_path=str(model_path),
            model=ModelConfig.for_stage(stage, encoding=EncodingConfig(max_chunk_tokens=12, num_coarse_tokens=2)),
            compute=ComputeConfig(dtype="float32", attention_implementation="sdpa"),
        )
        model = MemoryCoupledLatentLoopModel(config, tokenizer=tokenizer, device=torch.device("cpu"))
        if stage == "stage_b":
            with torch.no_grad():
                model.m9.head.bias.fill_(-20)
        path = tmp_path / stage / "train/checkpoints/global_step_3/state.pt"
        path.parent.mkdir(parents=True)
        torch.save({"step": 3, "model": model.trainable_state_dict(), "config": config_to_dict(config)}, path)
        checkpoints[stage] = str(path)
    data = tmp_path / "musique-dev-ext/dev.jsonl"
    data.parent.mkdir()
    write_jsonl(data, [extension_row(), dict(extension_row(), id="2hop__2")])
    source = qa.main([
        "--checkpoint", checkpoints["stage_b"], "--device", "cpu", "--data", str(data),
        "--max-new-tokens", "2", "--no-llm-as-judge", "--fine-prefill-loop", "s_chain",
        "--fine-prefill-answer", "s_chain", "--router-rel-threshold", "0.2",
    ])
    original = {p: p.read_bytes() for p in source.iterdir()}
    root = tmp_path / "probe"
    one = root / "exp1_r0_topk/musique-dev-ext"
    two = root / "exp2_reader_replay/musique-dev-ext"
    shared = ["--source", str(source), "--device", "cpu", "--batch-size", "2"]
    first = [*shared, "--run-dir", str(one)]
    assert r0_topk.main(first) == one
    summary, details, _ = _common.load_source(one)
    assert summary["task"] == TOPK and len(details) == 2
    assert not (one / "batches").exists()
    assert r0_topk.main([*first, "--resume"]) == one
    assert list((one / ".locks").rglob("*.lock")) and not (root / ".locks").exists()
    original_summary, originals, digest = _common.load_source(source)
    invalid = torch.load(checkpoints["stage_a"], weights_only=False, map_location="cpu")
    invalid["config"]["seed"] += 1
    torch.save(invalid, tmp_path / "invalid.pt")
    with pytest.raises(ValueError, match="reader settings"):
        next(_common.iter_probe_batches(original_summary, originals, {0}, 1, torch.device("cpu"),
                                        checkpoint_override=tmp_path / "invalid.pt"))
    with pytest.raises(ValueError, match="different #23"):
        reader_replay.validate_exp1(original_summary, originals, "different", summary, details)
    for change in ({"id": "other"}, {"num_chunks": 0}, {"adaptive_chunks": [-1]}):
        with pytest.raises(ValueError, match="selection"):
            reader_replay.validate_exp1(original_summary, originals, digest, summary, [details[0] | change, details[1]])

    calls = []

    def load_base(config, seed, device):
        assert seed == 42 and config["backbone_dtype"] == "bfloat16"
        assert config["attention_implementation"] == "flash_attention_2" and config["mixed_precision"] is False
        calls.append(config)
        if len(calls) == 1:
            raise RuntimeError("simulated interruption before base pass")
        return reader.load_model(dict(config, backbone_dtype="float32", attention_implementation="sdpa"), seed, device)

    monkeypatch.setattr(reader_replay, "load_model", load_base)
    second = [*shared, "--exp1-dir", str(one), "--stage-a-checkpoint", checkpoints["stage_a"],
              "--base-model-path", str(model_path), "--run-dir", str(two), "--base-batch-size", "1"]
    with pytest.raises(RuntimeError, match="simulated interruption"):
        reader_replay.main(second)
    assert list((two / "batches_stage_a").rglob("*.jsonl"))
    assert not (two / "summary.json").exists()
    assert reader_replay.main([*second, "--resume"]) == two
    result, answers, _ = _common.load_source(two)
    assert result["task"] == READERS and result["overall"]["samples"] == 2
    assert not list(two.glob("batches*"))
    for row, ref in zip(answers, details, strict=True):
        assert row["run23_nolatent_prediction"] == ref["adaptive_nolatent_prediction"]
        assert row["run23_adaptive_orig_prediction"] == ref["adaptive_orig_prediction"]
        assert row["run22_replay_ecr"] == ref["adaptive_orig_ecr"]
        assert row["base_qwen3_raw_max_new_tokens"] == 2
        assert 0 < row["base_qwen3_raw_generated_tokens"] <= 2
        assert row["base_qwen3_raw_stop_reason"] in ("eos", "max_new_tokens")
        assert row["base_qwen3_raw_prompt_tokens"] > row["base_qwen3_raw_selected_context_tokens"] > 0
    assert original == {p: p.read_bytes() for p in source.iterdir()}
    report = read(summarize.main(["--probe-root", str(root)]))
    assert report["exp1_r0_topk"]["musique-dev-ext"]["strata"] == summary["strata"]
    assert report["exp2_reader_replay"]["musique-dev-ext"]["strata"] == result["strata"]
    output = capsys.readouterr().out
    assert "changed_set" in output and "base_qwen3_raw" in output


def test_isolated_outputs(tmp_path):
    for name in ("#22", "#23", "artifacts/baselines", "artifacts/v3-3-1/compare", "artifacts/v3-3-1/plan"):
        with pytest.raises(ValueError, match="read-only"):
            _common.protect_output(tmp_path / name / "bad")
    with pytest.raises(ValueError, match="overlaps"):
        _common.protect_output(tmp_path / "run/out", [tmp_path / "run/eval/global_step_3/source"])
    root = tmp_path / "probe"
    root.mkdir()
    (root / "logs").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symbolic"):
        _common.protect_output(root)


@pytest.mark.parametrize("module", [r0_topk, reader_replay, judge, summarize])
def test_cli_help(module, capsys):
    with pytest.raises(SystemExit) as error:
        module.main(["--help"])
    assert error.value.code == 0 and "usage:" in capsys.readouterr().out


def test_run_probe_distributed_fail_fast(tmp_path, monkeypatch, capsys):
    """多卡模式下抛出异常时应立即打印堆栈并调用 os._exit(1)，避免进入 destroy_process_group 死锁。"""
    source = tmp_path / "source"
    config = ExperimentConfig(stage="stage_b")
    ckpt = tmp_path / "state.pt"
    torch.save({"config": config_to_dict(config), "step": 1}, ckpt)
    rows = [{"index": 0, "id": "q0", "source": "musique", "question": "Q?", "references": ["a"],
             "num_chunks": 1, "evidence_chunks": [0], "evidence_sets": [[0]],
             "adaptive_expand_expansions": [[0]], "adaptive_expand_ecr": 1.0}]
    write_run(source, {
        "task": "qa", "checkpoint": {"stage": "stage_b", "path": str(ckpt), "step": 1},
        "inputs": {"data": str(tmp_path / "data.jsonl"), "dataset_id": "musique_dev", "max_new_tokens": 32},
        "config": {**asdict(config.model), "seed": config.seed, "model_name_or_path": config.model_name_or_path},
    }, rows)
    exits = []

    def fake_run_on_devices(device, module_name, argv, evaluate):
        evaluate(torch.device("cpu"))

    def failing_pass(*args, **kwargs):
        raise RuntimeError("boom oom")

    def fake_exit(code):
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(_common, "run_on_devices", fake_run_on_devices)
    monkeypatch.setattr(_common.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_common.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(_common.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(_common.os, "_exit", fake_exit)
    args = SimpleNamespace(
        source=source, run_dir=tmp_path / "out", batch_size=1, base_batch_size=1,
        device="cpu", resume=False,
    )
    with pytest.raises(SystemExit) as exc:
        _common.run_probe(args, TOPK, "test_mod", [], {"batches": failing_pass})
    assert exc.value.code == 1 and exits == [1]
    assert "RuntimeError: boom oom" in capsys.readouterr().err
