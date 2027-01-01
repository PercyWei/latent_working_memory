"""用本地微型 Qwen3 检查检索基线的 CLI、索引、预算、原生解码与看板。"""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import runpy
from statistics import fmean
import subprocess
import sys
from types import SimpleNamespace

from peft import LoraConfig, get_peft_model
import pytest
from streamlit.testing.v1 import AppTest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from benchmarks import checkpoint_dashboard
from benchmarks.babilong import data as babilong
from benchmarks.babilong.evaluate import summarize_scores as babilong_scores
from benchmarks.comparison_runs import run_identity
from benchmarks.dashboard_data import file_signature
from benchmarks.data import locomo_question_prompt
from benchmarks.documents import QuestionInput, add_method_metrics, evaluate_documents, skipped_answer
from benchmarks.io import write_json, write_jsonl
from benchmarks.locomo.records import file_identity
from benchmarks.longbench_pro import data as pro
from benchmarks.longbench_pro.embedding import last_token_pool
from benchmarks.longbench_pro.score import summarize_scores as pro_scores
from benchmarks.longbench_qa.data import SUBSET_QUESTION_FORMATS
from benchmarks.longmemeval import data as longmemeval
from benchmarks.musique import data as musique
from benchmarks.qa_extension.bm25 import BM25Text
from benchmarks.qasper import data as qasper
from benchmarks.vendor.longbench_pro import PRIMARY_TASKS
from latent_working_memory.baselines import rag, reader
from latent_working_memory.baselines.bm25_rag import adapter as bm25
from latent_working_memory.baselines.bm25_rag.retriever import BM25Retriever
from latent_working_memory.baselines.dense_rag import adapter as dense
from latent_working_memory.baselines.dense_rag.retriever import (
    DEFAULT_QUERY_INSTRUCTION, DenseRetriever,
)
from latent_working_memory.prompts import QAInputBuilder
from latent_working_memory.v3_3_1.chunking import chunk_text


BASE = Path(__file__).resolve().parents[1] / "src/latent_working_memory/baselines"
CPU = torch.device("cpu")
METHODS = ("bm25_rag", "dense_rag")
TASKS = ("locomo", "longmemeval", "qasper", "musique", "longbench_qa", "babilong", "longbench_pro")
TEMPLATE = (
    "{% for m in messages %}{{ '[' + m.role + ']' + m.content + eos_token }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '[assistant]' }}{% endif %}"
)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("rag")
    vocab = ["<unk>", "<pad>", "<eos>", "\n", "\n\n", *(chr(i) for i in range(32, 127))]
    raw = Tokenizer(models.BPE({s: i for i, s in enumerate(vocab)}, [("\n", "\n")],
                               unk_token="<unk>"))
    raw.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>",
                                       eos_token="<eos>", chat_template=TEMPLATE)
    tokenizer.save_pretrained(root / "embedding")
    tokenizer.pad_token = "<pad>"
    tokenizer.save_pretrained(root / "reader")
    config = Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4, max_position_embeddings=1024,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        model = Qwen3ForCausalLM(config).eval()
        model.generation_config.eos_token_id = [7, 6]
        model.save_pretrained(root / "reader")
        config.max_position_embeddings = 128
        Qwen3Model(config).save_pretrained(root / "embedding")
    return root


@pytest.fixture(scope="module")
def lora(tiny):
    base = Qwen3ForCausalLM.from_pretrained(tiny / "reader")
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, task_type="CAUSAL_LM",
                                            target_modules=["q_proj"]))
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    with torch.no_grad():
        q.lora_A["default"].weight.fill_(0.5)
        q.lora_B["default"].weight.fill_(0.125)
    model.save_pretrained(tiny / "lora")
    return tiny / "lora"


def reader_args(root):
    return ["--model-path", str(root / "reader"), "--dtype", "fp32",
            "--attention-implementation", "sdpa"]


def rag_settings(root, *options, method="bm25_rag", context_prefix=""):
    parser = argparse.ArgumentParser()
    args = [*reader_args(root), *options]
    if method == "dense_rag":
        args += ["--embedding-model-path", str(root / "embedding")]
        _, settings = dense.parse_dense_evaluation(parser, args, context_prefix)
    else:
        _, settings = rag.parse_rag_evaluation(parser, args, "bm25", context_prefix)
    return {**settings, "system_prompt": None}


def test_reader_native_and_merged_lora(tiny, lora, monkeypatch):
    monkeypatch.chdir(tiny)
    argv = reader_args(tiny)
    _, plain = reader.parse_chat_evaluation(argparse.ArgumentParser(), argv)
    assert "lora_path" not in plain["model"] and "lora_files" not in plain
    assert reader.reader_checkpoint_name(plain) == "reader"
    args, adapted = reader.parse_chat_evaluation(
        argparse.ArgumentParser(), [*argv, "--lora-path", "./lora"],
    )
    assert args.lora_path == lora and adapted["model"]["lora_path"] == str(lora)
    assert adapted["lora_files"] == file_identity(lora)
    assert reader.reader_checkpoint_name(adapted) == "reader+lora"
    tokenizer, base, generation = reader.load_model(plain["model"], 4, CPU)
    _, merged, _ = reader.load_model(adapted["model"], 4, CPU)
    assert generation.eos_token_id == tokenizer.eos_token_id and not generation.do_sample
    for model in (base, merged):
        assert type(model) is Qwen3ForCausalLM and not model.training and model.device == CPU
        assert not any("lora_" in name for name, _ in model.named_parameters())
    delta = (merged.model.layers[0].self_attn.q_proj.weight
             - base.model.layers[0].self_attn.q_proj.weight)
    torch.testing.assert_close(delta, torch.full_like(delta, 0.125))
    assert reader.resolve_eos_token_ids(merged, tokenizer) == [2, 6, 7]
    merged.generation_config.eos_token_id = [7, 2, 7, None]
    assert reader.resolve_eos_token_ids(merged, SimpleNamespace(eos_token_id=(9, 7))) == [2, 7, 9]
    with pytest.raises(SystemExit):
        reader.parse_chat_evaluation(argparse.ArgumentParser(), [*argv, "--lora-path", "missing"])


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    data = tmp_path_factory.mktemp("qa")
    write_json(data / "locomo10.json", [{
        "sample_id": "s", "conversation": {
            "speaker_a": "A", "speaker_b": "B", "session_1_date_time": "2026",
            "session_1": [{"speaker": "A", "text": "Oslo"}],
        }, "qa": [{"category": 1, "question": "Where?", "answer": "Oslo"}],
    }])
    write_json(data / "longmemeval_s_cleaned.json", [{
        "question_id": "a", "question_type": "single-session-user", "answer": "Oslo",
        "question_date": "2026", "question": "Where?", "haystack_dates": ["2025"],
        "haystack_sessions": [[{"role": "user", "content": "Oslo"}]],
    }])
    write_json(data / qasper.SPLIT_FILES["test"], {"paper": {
        "full_text": [{"section_name": "Title", "paragraphs": ["Oslo"]}],
        "qas": [{"question_id": "1", "question": "Where?", "answers": [
            {"answer": {"unanswerable": False, "extractive_spans": ["Oslo"]}},
        ]}],
    }})
    question = {"id": "2hop_a", "question": "Where?", "answer": "Oslo", "answer_aliases": []}
    write_jsonl(data / musique.SPLIT_FILES["dev"], [{
        **question, "answerable": True, "question_decomposition": [{}, {}],
        "paragraphs": [{"title": "City", "paragraph_text": "Oslo"}],
    }])
    write_jsonl(data / musique.EXTENDED_FILE, [{
        **question, "source": "musique-dev-ext", "split": "dev", "context": "Title: City\nOslo",
    }])
    write_jsonl(data / "qasper.jsonl", [{
        "_id": "id", "input": "Where?", "context": "Oslo", "answers": ["Oslo"], "length": 4,
    }])
    (data / "qa1").mkdir()
    write_json(data / "qa1/0k.json", [{"input": "A went to the office.", "question": "Where?",
                                       "target": "office"}])
    write_json(data / pro.DATASET_FILE, [{
        "id": "a", "context": "Oslo", "language": "English", "token_length": "8k",
        "primary_task": PRIMARY_TASKS[2], "secondary_task": "T3.2 Single-Hop Fact QA",
        "contextual_requirement": "Partial", "difficulty": "Easy", "answer": ["Oslo"],
        "question_nonthinking": "City?", "question_thinking": "Which city?",
    }])
    return data


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("task", (*TASKS, "musique_ext"))
def test_worker_plans(tiny, lora, corpus, task, method, tmp_path, monkeypatch):
    """在启动外部 GPU 子进程处截断，读取真实调度器写出的计划。"""
    benchmark = task.removesuffix("_ext")
    module = f"latent_working_memory.baselines.{method}.eval_{benchmark}"
    script = BASE / method / f"scripts/eval_{benchmark}.sh"
    assert os.access(script, os.X_OK) and module in script.read_text()
    argv = [module, *reader_args(tiny), "--lora-path", str(lora), "--output-root", str(tmp_path),
            "--benchmark-data", str(corpus)]
    argv += {
        "longbench_qa": ["--subsets", "qasper"], "babilong": ["--tasks", "qa1", "--lengths", "0k"],
        "musique_ext": ["--input-variant", "ext"],
    }.get(task, [])
    if method == "dense_rag":
        argv += ["--embedding-model-path", str(tiny / "embedding")]
        if task == "longbench_pro":
            argv += ["--scoring-embedding-model-path", str(tmp_path), "--scoring-embedding-batch-size", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    popen = subprocess.Popen

    def launch(command, **kwargs):
        if "-m" in command:
            assert command[command.index("-m") + 1] == f"benchmarks.{benchmark}.worker"
            raise RuntimeError("launching GPU worker")
        return popen(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(RuntimeError, match="launching GPU worker"):
        runpy.run_module(module, run_name="__main__")
    task_id = {"longmemeval": "longmemeval_s_cleaned", "qasper": "qasper_test",
               "musique": "musique_dev", "musique_ext": "musique-dev-ext"}.get(task, task)
    directory = tmp_path / f"eval/reader+lora/k8_{task_id}"
    plan = json.loads((directory / "evaluation_config.json").read_text())
    assert plan["method"] == method.replace("_", "-")
    assert plan["adapter"] == {"module": f"latent_working_memory.baselines.{method}.adapter",
                               "factory": "load_adapter"}
    assert callable(import_module(plan["adapter"]["module"]).load_adapter)
    settings = plan["settings"]
    assert settings["prefill_chunk_size"] == 4096
    assert settings["context_prefix"] == ("Context:\n" if benchmark == "musique" else "")
    if benchmark == "musique":
        assert settings["input_variant"] == ("ext" if task == "musique_ext" else "official")
    if task == "longbench_pro":
        assert settings["system_prompt"] is None
    expected = dict(type=method.removesuffix("_rag"), budget_tag="k8", top_k=8, budget_ratio=None,
                    max_chunks=None, max_chunk_tokens=512, min_chunk_tokens=None)
    if method == "dense_rag":
        expected.update(embedding_model_path=str(tiny / "embedding"),
                        embedding_files=file_identity(tiny / "embedding"), embedding_batch_size=32,
                        embedding_max_length=1024, query_instruction=DEFAULT_QUERY_INSTRUCTION)
    assert settings["retrieval"] == expected


@pytest.mark.parametrize("options", [
    "--top-k 0", "--top-k 8 --budget-ratio 0.2", "--max-chunks 1", "--max-chunk-tokens 513",
    "--max-chunk-tokens 0", "--min-chunk-tokens 2 --max-chunk-tokens 1", "--min-chunk-tokens 0",
    "--budget-ratio 0", "--budget-ratio 1.1", "--budget-ratio nan", "--budget-ratio 1 --max-chunks 0",
    "--prefill-chunk-size 0", "--embedding-max-length 0", "--embedding-batch-size -2",
    "--embedding-model-path missing",
])
def test_invalid_cli(tiny, options):
    with pytest.raises(SystemExit):
        dense.parse_dense_evaluation(argparse.ArgumentParser(), [*reader_args(tiny), *options.split()])


def test_retrieval_queries():
    question = "Which city?"
    sample = SimpleNamespace(metadata={"question": question})
    assert rag.extract_retrieval_query(locomo_question_prompt(question, 2), sample) == question
    for suffix in (
        longmemeval.QUESTION_FORMAT.format(question=question, question_date="2026"),
        qasper.QUESTION_FORMAT.format(question=question),
        musique.QUESTION_FORMAT.format(question=question),
        *(fmt.format(question=question) for fmt in SUBSET_QUESTION_FORMATS.values()),
        babilong.question_suffix("qa1", question),
        pro.format_question_suffix(SimpleNamespace(question_nonthinking=question)),
        "Question: instructions\nQuestion: Which city?  ",
    ):
        assert rag.extract_retrieval_query(suffix) == question
        assert rag.extract_retrieval_query(suffix, SimpleNamespace(metadata={"question": " "})) == question


def test_bm25_full_ranking_and_chunk_boundaries(tiny):
    texts = ["alpha", "beta", "beta", "gamma", "beta beta", "delta"]
    retriever = BM25Retriever()
    index = retriever.index(texts)
    hits = BM25Text(texts, k1=1.5, b=0.75).rank("beta")
    assert hits == [4, 1, 2]
    assert retriever.rank_batch([index, index], ["beta", "missing"]) == [
        (hits + [0, 3, 5], 3), (list(range(6)), 0),
    ]
    settings = rag_settings(tiny, "--max-chunk-tokens", "16")
    adapter = bm25.load_adapter(settings, CPU)
    history = "Date: 2026-12-24\nTitle: Oslo\nA: Hello.\nB: Hi."
    doc, = adapter.prepare_contexts([(history, [QuestionInput("a", history + "?", 1)])])
    chunks = chunk_text(history, adapter.tokenizer, 16, 14)
    assert doc.state.chunks == chunks
    assert doc.statistics["total_chunks"] == len(chunks)
    assert doc.statistics["context_tokens"] == len(adapter.tokenizer.encode(history))
    assert rag.assemble_context(history, chunks, list(range(len(chunks)))) == history
    # 词级分词器的 offsets 不含词间空格，连续块必须从原文恢复这些空白。
    raw = Tokenizer(models.WordLevel({"red": 0, "blue": 1, "green": 2}))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    words = "red   blue  green"
    chunks = chunk_text(words, PreTrainedTokenizerFast(tokenizer_object=raw), 1)
    assert rag.assemble_context(words, chunks, [0, 1]) == "red   blue"
    assert rag.assemble_context(words, chunks, [0, 2]) == "red\n\ngreen"


def answers(adapter, history, suffixes, batch_size=2, budget=3):
    questions = [QuestionInput(str(i), history + suffix, budget) for i, suffix in enumerate(suffixes)]
    rows = {}

    def commit(sample, answer, statistics):
        rows[sample.id] = {**answer, "context": statistics}

    evaluate_documents([(history, questions)], adapter, batch_size, commit)
    return [rows[q.id] for q in questions]


def check_greedy(adapter, row, ids, budget):
    inputs = torch.tensor([ids])
    output = adapter.model.generate(
        input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
        eos_token_id=adapter.eos_ids, pad_token_id=adapter.tokenizer.pad_token_id,
        max_new_tokens=budget,
    )
    expected = output[0, len(ids):].tolist()
    assert row["prompt_tokens"] == len(ids)
    assert row["generated_token_ids"] == expected and row["generated_tokens"] == len(expected)
    assert row["prediction"] == adapter.tokenizer.decode(expected, skip_special_tokens=True)
    eos_ids = [adapter.eos_ids] if isinstance(adapter.eos_ids, int) else adapter.eos_ids
    assert row["stop_reason"] == ("eos" if expected[-1] in eos_ids else "max_new_tokens")


def test_bm25_cpu_generation_and_metrics(tiny, lora):
    settings = rag_settings(tiny, "--lora-path", str(lora), "--max-chunk-tokens", "5",
                            "--top-k", "3", "--prefill-chunk-size", "7")
    assert settings["retrieval"]["budget_tag"] == "k3_c5"
    adapter = bm25.load_adapter(settings, CPU)
    history = "aaaaabbbbbcccccddddd"
    suffixes = ["\n\nQuestion: ddddd", "\n\nQuestion: unknown"]
    rows = answers(adapter, history, suffixes)
    first, second = rows
    assert first["selected_chunk_indices"] == [0, 1, 3]
    assert second["selected_chunk_indices"] == [0, 1, 2]
    assert [r["positive_hit_chunks"] for r in rows] == [1, 0]
    assert [r["zero_score_filled_chunks"] for r in rows] == [2, 3]
    builder = QAInputBuilder(adapter.tokenizer, settings["input_format"], None)
    for row, text, suffix in zip(rows, ("aaaaabbbbb\n\nddddd", history[:15]), suffixes, strict=True):
        check_greedy(adapter, row, builder.encode(text + suffix), 3)
        count = len(adapter.tokenizer.encode(text, add_special_tokens=False))
        assert row["selected_context_tokens"] == count and row["retention_ratio"] == count / 20
        assert row["selected_chunks"] == 3 and row["decode_batch_size"] == 2
        assert row["generation_seconds"] == pytest.approx(
            row["context"]["index_seconds"] / 2 + row["retrieval_seconds"] + row["reader_seconds"]
        )
        assert "budget_tokens" not in row
    summary = {}
    add_method_metrics(summary, rows, ["doc", "doc"], rag.summarize_rag_metrics)
    metrics = summary["method_metrics"]
    assert metrics["mean_positive_hit_chunks"] == metrics["zero_hit_query_rate"] == 0.5
    assert metrics["mean_zero_score_filled_chunks"] == 2.5
    assert metrics["mean_total_chunks"] == 4
    assert metrics["mean_ecr"] == pytest.approx(fmean(20 / r["selected_context_tokens"] for r in rows))
    assert metrics["mean_index_seconds"] == first["context"]["index_seconds"]
    assert metrics["mean_reader_seconds"] > 0 and metrics["mean_retrieval_seconds"] > 0
    # 分两次运行时计时会变化，文档的确定性统计仍须严格匹配。
    second["context"] = {**second["context"], "index_seconds": 10.0}
    add_method_metrics(summary, rows, ["doc", "doc"], rag.summarize_rag_metrics)
    assert summary["method_metrics"] == metrics
    second["context"]["total_chunks"] += 1
    with pytest.raises(ValueError, match="inconsistent"):
        add_method_metrics(summary, rows, ["doc", "doc"], rag.summarize_rag_metrics)


def test_rag_ecr_by_dataset_excludes_skipped_questions():
    context = {"context_tokens": 24}
    rows = [
        {"dataset": "qasper", "context": context, "selected_context_tokens": 6},
        {"dataset": "qasper", "context": context, "selected_context_tokens": 12},
        {"dataset": "hotpotqa", "context": context, "selected_context_tokens": 3},
        skipped_answer("budget_infeasible", dataset="musique", context=context),
        skipped_answer("model_window_exceeded", dataset="qasper", context=context,
                       selected_context_tokens=24),
    ]
    metrics = rag.summarize_rag_metrics(rows, {})
    assert metrics["mean_ecr"] == pytest.approx((4 + 2 + 8) / 3)
    assert metrics["ecr_by_dataset"] == {"qasper": 3, "hotpotqa": 8, "musique": None}


def test_ratio_stops_at_first_overflow_and_reports_skips(tiny):
    history = "".join(c * 16 for c in "abcdef") + "tail"
    settings = rag_settings(tiny, "--max-chunk-tokens", "16", "--budget-ratio", "0.41")
    adapter = bm25.load_adapter(settings, CPU)
    rows = answers(adapter, history, ["?", "?" * 12])
    row, skipped = rows
    assert row["selected_chunk_indices"] == [0] and row["budget_tokens"] == 41
    builder = QAInputBuilder(adapter.tokenizer, settings["input_format"], None)
    assert len(builder.encode(history[:16] + "\n\ntail?")) <= 41 < len(builder.encode(history[:32] + "?"))
    assert row["unused_budget_tokens"] == 41 - row["prompt_tokens"]
    assert row["decode_batch_size"] == 1
    assert skipped["status"] == "skipped" and skipped["prediction"] is None
    assert skipped["skip_reason"] == "budget_infeasible" and skipped["budget_tokens"] == 41
    assert skipped["prompt_overhead_tokens"] == len(builder.encode("?" * 12))
    assert skipped["top1_chunk_tokens"] == 16
    metrics = rag.summarize_rag_metrics(rows, {"d": row["context"]})
    assert metrics["budget_infeasible_samples"] == 1 and metrics["budget_infeasible_rate"] == 0.5
    assert metrics["mean_unused_budget_tokens"] == row["unused_budget_tokens"]

    settings = rag_settings(tiny, "--max-chunk-tokens", "16", "--budget-ratio", "1",
                            "--max-chunks", "2")
    assert settings["retrieval"]["budget_tag"] == "r100_m2_c16"
    adapter = bm25.load_adapter(settings, CPU)
    row, = answers(adapter, history, ["?"])
    assert row["selected_chunk_indices"] == [0, 1] and row["budget_tokens"] == 100
    assert rag.budget_tag(None, 0.2, None, 512) == "r20"
    assert rag.budget_tag(None, 0.125, 10, 256) == "r12p5_m10_c256"


def test_exact_prompt_boundaries_window_and_musique_eos(tiny):
    # 正文末尾与后缀的换行可发生 BPE 合并。MuSiQue 刻意保留分别编码的三段。
    history, suffix = "Title: City\nOslo\n", "\nQuestion: Where?"
    settings = rag_settings(tiny)
    adapter = bm25.load_adapter(settings, CPU)
    builder = QAInputBuilder(adapter.tokenizer, settings["input_format"], None)
    ids = builder.encode(history + suffix)
    assert len(ids) < len(builder.encode(history)) + len(adapter.tokenizer.encode(suffix))
    adapter.model_window = len(ids) + 3
    row, skipped = answers(adapter, history, [suffix, suffix + "!"])
    check_greedy(adapter, row, ids, 3)
    assert row["selected_chunks"] == 1 and row["decode_batch_size"] == 1
    assert skipped["skip_reason"] == "model_window_exceeded" and skipped["prediction"] is None
    assert skipped["model_window"] == len(ids) + 3
    assert skipped["prompt_tokens"] == len(ids) + 1 and skipped["max_new_tokens"] == 3

    settings = rag_settings(tiny, context_prefix="Context:\n")
    settings["system_prompt"] = musique.SYSTEM_PROMPT
    adapter = bm25.load_adapter(settings, CPU)
    assert adapter.eos_ids == [2, 6, 7]
    parts = QAInputBuilder(adapter.tokenizer, settings["input_format"], musique.SYSTEM_PROMPT).parts()
    ids = [token for text in (parts.prefix + "Context:\n", history, suffix + parts.suffix)
           for token in adapter.tokenizer.encode(text, add_special_tokens=False)]
    row, = answers(adapter, history, [suffix])
    check_greedy(adapter, row, ids, 3)


def test_ratio_charges_real_separator_tokens(tiny):
    history = "".join(c * 16 for c in "abcdef") + "tail"
    settings = rag_settings(tiny, "--max-chunk-tokens", "16", "--budget-ratio", "0.66")
    adapter = bm25.load_adapter(settings, CPU)
    # 同为 16 token 的最高分块，第二次选择总是补第 0 块。
    # b 与第 0 块相邻，c 与第 0 块之间需另加一个双换行 token。
    adjacent, separate = answers(adapter, history, ["b" * 16, "c" * 16])
    assert adjacent["selected_chunk_indices"] == [0, 1]
    assert adjacent["prompt_tokens"] == 66 and adjacent["unused_budget_tokens"] == 0
    assert separate["selected_chunk_indices"] == [2] and separate["unused_budget_tokens"] == 16


def test_dense_pooling_instruction_and_tie_breaks(tiny):
    retriever = DenseRetriever(tiny / "embedding", CPU, batch_size=2, max_length=1024)
    assert retriever.max_length == 128 and retriever.model.dtype == torch.float32
    assert retriever.tokenizer.padding_side == "left"
    assert retriever.tokenizer.pad_token == retriever.tokenizer.eos_token
    assert retriever.format_query("City?") == f"Instruct: {DEFAULT_QUERY_INSTRUCTION}\nQuery: City?"
    texts = ["city", "Oslo is in Norway", "city"]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        vectors = retriever.index(texts)
    assert vectors.device == CPU and vectors.dtype == torch.float32
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(3))
    inputs = retriever.tokenizer(texts, padding=True, return_token_type_ids=False, return_tensors="pt")
    with torch.no_grad():
        states = retriever.model(**inputs, use_cache=False).last_hidden_state
    pooled = last_token_pool(states, inputs.attention_mask)
    torch.testing.assert_close(vectors, F.normalize(pooled.float(), p=2, dim=1))
    retriever.query_instruction = ""
    assert retriever.format_query("city") == "city"
    assert retriever.rank_batch([vectors], ["city"]) == [([0, 2, 1], None)]


def test_dense_index_cached_across_batches(tiny):
    settings = rag_settings(tiny, "--max-chunk-tokens", "5", "--top-k", "1",
                            "--query-instruction", "", "--embedding-max-length", "10",
                            method="dense_rag")
    adapter = dense.load_adapter(settings, CPU)
    assert adapter.retriever.max_length == 10
    encoded = []

    def capture(module, args, kwargs):
        encoded.append(adapter.retriever.tokenizer.batch_decode(kwargs["input_ids"],
                                                               skip_special_tokens=True))

    adapter.retriever.model.register_forward_pre_hook(capture, with_kwargs=True)
    history = "aaaaabbbbbccccc"
    queries = ["ccccc", "aaaaa", "bbbbb"]
    rows = answers(adapter, history, queries)
    assert encoded == [["aaaaa", "bbbbb", "ccccc"], queries[:2], queries[2:]]
    assert [r["selected_chunk_indices"] for r in rows] == [[2], [0], [1]]
    assert [r["decode_batch_size"] for r in rows] == [2, 2, 1]
    builder = QAInputBuilder(adapter.tokenizer, settings["input_format"], None)
    for row, query in zip(rows, queries, strict=True):
        check_greedy(adapter, row, builder.encode(query + query), 3)
    metrics = rag.summarize_rag_metrics(rows, {"doc": rows[0]["context"]})
    assert "zero_hit_query_rate" not in metrics and metrics["mean_retention_ratio"] == 1 / 3


@pytest.mark.parametrize("method", ("vanilla", "bm25-rag", "dense-rag"))
def test_comparison_identity_with_lora(tiny, method, lora):
    if method == "vanilla":
        _, settings = reader.parse_chat_evaluation(argparse.ArgumentParser(), reader_args(tiny))
    else:
        settings = rag_settings(tiny, "--budget-ratio", "0.125", "--max-chunks", "3",
                               method=method.replace("-", "_"))
    summary = {"benchmark": "locomo", "method": method, "settings": settings}
    plain = run_identity(summary)
    settings["model"]["lora_path"] = str(lora)
    adapted = run_identity(summary)
    assert plain[0] != adapted[0] and plain[1] == "reader" and adapted[1] == "reader+lora"
    if method == "vanilla":
        assert adapted == run_identity({"benchmark": "ruler", "method": method, **settings})
    else:
        assert adapted[3] == "r12p5_m3" and plain[2:] == adapted[2:]


@pytest.mark.parametrize("method", METHODS)
def test_dashboard_groups_and_displays_both_document_tasks(tiny, method, tmp_path, monkeypatch):
    rows = {
        "babilong": {
            "task": "qa1", "length": "0k", "target": "office", "predicted_answer": "office",
            "question_id": "q1", "question": "Where?", "correct": True, "score": 1.0,
        },
        "longbench_pro": {
            "question_id": "q2", "question": "City?", "answers": ["Oslo"], "prediction": "Oslo",
            "primary_task": PRIMARY_TASKS[2], "secondary_task": "T3.2 Single-Hop Fact QA",
            "token_length": "8k", "contextual_requirement": "Partial", "score": 1.0,
            "language": "English", "scoring_succeeded": True, "difficulty": "Easy",
        },
    }
    model = tmp_path / "reader"
    method_id = method.replace("_", "-")
    for k in (10, 2):
        settings = rag_settings(tiny, "--top-k", str(k), method=method)
        for task, row in rows.items():
            directory = model / f"k{k}_{task}"
            directory.mkdir(parents=True)
            score = babilong_scores if task == "babilong" else pro_scores
            write_json(directory / "summary.json", {
                "benchmark": task, "split": "test", "method": method_id,
                "settings": settings, "metrics": score([row]),
                "data": {"source_release": "test", "fingerprint": "tiny", "samples": 1},
                "scoring": {"source_commit": "test"},
            })
            write_jsonl(directory / "details.jsonl", [row])
    configs = checkpoint_dashboard._discover_configs(
        method_id, checkpoint_dashboard.TASK_LABELS, file_signature(model.iterdir(), ("summary.json",)),
    )
    assert [config["label"] for config in configs] == ["k2", "k10"]
    assert all(set(config["runs"]) == set(rows) for config in configs)
    script = BASE / method / "dashboard.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--output-dir", str(model)])
    app = AppTest.from_file(str(script)).run()
    assert not app.exception and not app.error and len(app.get("vega_lite_chart")) == 2
    app.sidebar.radio[0].set_value("逐题回答对照").run()
    assert not app.exception and not app.error and app.code[0].value == "office"
    next(s for s in app.selectbox if s.label == "评估任务").select("longbench_pro").run()
    assert not app.exception and not app.error and app.code[0].value == "Oslo"
