"""用本地微型模型核对 Vanilla 与 ICAE v2 的评估入口、模板和窗口预算。"""

from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import Mock

from peft import LoraConfig
import pytest
from tokenizers import Tokenizer, decoders, models
import torch
from transformers import (
    AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM,
)

from benchmarks.documents import QuestionInput, evaluate_documents, finish_qa_results, skipped_answer
from benchmarks.io import write_json, write_jsonl
from benchmarks.longbench_pro import evaluate as pro, worker
from benchmarks.longbench_pro.data import DATASET_FILE
from benchmarks.vendor.longbench_pro import PRIMARY_TASKS
from latent_working_memory.baselines.reader import context_ecr, ecr_metrics
from latent_working_memory.baselines.vanilla import locomo as vanilla
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.icae.evaluation import locomo_adapter as icae
from reproductions.icae.evaluation.model import ICAE, ICAELoCoMo, ModelArguments, TrainingArguments
from reproductions.icae.formatting import icae_input_format


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("locomo", "longmemeval", "qasper", "musique", "longbench_qa", "babilong", "longbench_pro")
VANILLA = "latent_working_memory.baselines.vanilla"
ICAE_EVAL = "reproductions.icae.evaluation"
QWEN = (
    "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + eos_token + '\\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
MISTRAL = (
    "{{ bos_token }}[INST] {% if messages[0].role == 'system' %}"
    "{{ messages[0].content + '\\n\\n' }}{% endif %}{{ messages[-1].content }} [/INST]"
)


def make_tokenizer(template):
    vocab = ["<pad>", "<s>", "<|im_end|>", "<unk>", "\n", *(chr(i) for i in range(32, 127))]
    raw = Tokenizer(models.BPE({s: i for i, s in enumerate(vocab)}, [], unk_token="<unk>"))
    raw.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", bos_token="<s>", eos_token="<|im_end|>",
        unk_token="<unk>", additional_special_tokens=["<|im_start|>"], chat_template=template,
    )


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    tokenizer = make_tokenizer(QWEN)
    tokenizer.save_pretrained(path)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4, max_position_embeddings=512,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )).eval()
    model.save_pretrained(path)
    return path, tokenizer, model


def icae_args(path):
    return [
        "--model-path", str(path), "--checkpoint", str(path / "model.safetensors"),
        "--stage", "finetuned", "--fixed-mem-size", "2", "--mean-compression-rate", "32",
    ]


@pytest.mark.parametrize("task", TASKS)
def test_vanilla_entrypoints(base, task, monkeypatch):
    path, _, _ = base
    entry = import_module(f"{VANILLA}.eval_{task}")
    assert entry.run_evaluation is import_module(f"benchmarks.{task}.evaluate").run_evaluation
    run = Mock()
    monkeypatch.setattr(entry, "run_evaluation", run)
    entry.main(["--model-path", str(path)])
    run.assert_called_once()
    args, method, settings, factory = run.call_args.args
    assert args.output_root == ROOT / "artifacts/baselines/vanilla"
    assert method == "vanilla"
    assert run.call_args.kwargs == {
        "output_name": "", "checkpoint_name": path.name, "summarize_method": vanilla.summarize_metrics,
    }
    if task in ("babilong", "longbench_pro"):
        assert factory is vanilla.load_adapter
        assert settings["prefill_chunk_size"] == 4096
        assert settings["model"]["backbone_dtype"] == "bfloat16"
        assert settings["model"]["attention_implementation"] == "flash_attention_2"
        assert settings["model"]["mixed_precision"] is False


@pytest.mark.parametrize("task", TASKS)
def test_icae_entrypoints(base, task, monkeypatch):
    path, tokenizer, _ = base
    entry = import_module(f"{ICAE_EVAL}.eval_{task}")
    assert entry.run_evaluation is import_module(f"benchmarks.{task}.evaluate").run_evaluation
    run = Mock()
    monkeypatch.setattr(entry, "run_evaluation", run)
    entry.main(icae_args(path))
    run.assert_called_once()
    args, method, settings, factory = run.call_args.args
    assert args.output_root == ROOT / "artifacts/reproductions/icae"
    assert method == "icae"
    expected = icae.load_longmemeval_adapter if task == "longmemeval" else icae.load_adapter
    assert factory is expected
    assert run.call_args.kwargs == {
        "output_name": "mem2_cr32", "checkpoint_name": "model",
        "summarize_method": icae.summarize_metrics,
    }
    prompt = (QA_SYSTEM_PROMPT if task in ("locomo", "longmemeval")
              else import_module(f"benchmarks.{task}.data").SYSTEM_PROMPT)
    assert settings["input_format"] == icae_input_format(
        tokenizer, "finetuned", len(tokenizer) + 1 + args.fixed_mem_size + 2, prompt,
    )
    if task in ("babilong", "longbench_pro"):
        assert settings["dtype"] == "bfloat16"
        assert settings["attention_implementation"] == "flash_attention_2"


@pytest.mark.parametrize("stage", ["pretrained", "finetuned"])
@pytest.mark.parametrize("template,prefix,suffix", [
    (QWEN, "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"),
    (MISTRAL, "<s>[INST]", " [/INST]"),
])
def test_icae_user_only_chat_templates(template, prefix, suffix, stage):
    tokenizer = make_tokenizer(template)
    fmt = icae_input_format(tokenizer, stage, 123, None)
    assert fmt["reader_prefix_ids"] == tokenizer.encode(prefix, add_special_tokens=False)
    assert fmt["question_prefix_ids"] == ([123] if stage == "finetuned" else [])
    assert fmt["answer_prefix_ids"] == tokenizer.encode(suffix, add_special_tokens=False)


def load_icae_model(path, monkeypatch):
    # 仅将外部 CUDA 模型加载换成本地 CPU 权重，保留上游分段、LoRA 和 KV 计算。
    load = AutoModelForCausalLM.from_pretrained
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        lambda path, **kwargs: load(path, attn_implementation="eager"))
    return ICAE(
        ModelArguments(model_name_or_path=str(path), train=False),
        TrainingArguments(output_dir=str(path), use_cpu=True, report_to=[],
                          fixed_mem_size=2, mean_compression_rate=32),
        LoraConfig(r=4, lora_alpha=8, bias="none", task_type="CAUSAL_LM"), mean_resizing=False,
    ).eval()


@pytest.mark.parametrize("baseline", [VANILLA, ICAE_EVAL])
def test_longbench_pro_user_only_generation(base, baseline, tmp_path, monkeypatch):
    path, tokenizer, model = base
    write_json(tmp_path / DATASET_FILE, [{
        "id": "a", "context": "Oslo", "language": "English", "token_length": "8k",
        "primary_task": PRIMARY_TASKS[2], "secondary_task": "T3.2 Single-Hop Fact QA",
        "contextual_requirement": "Partial", "difficulty": "Easy", "answer": ["Oslo"],
        "question_nonthinking": "City?", "question_thinking": "Which city?",
    }])
    entry = import_module(f"{baseline}.eval_longbench_pro")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    if baseline == VANILLA:
        argv = ["--model-path", str(path)]
        monkeypatch.setattr(
            vanilla, "load_model", lambda *_: (tokenizer, model, model.generation_config),
        )

        def load_cpu_adapter(settings):
            adapter = entry.load_adapter(settings)
            assert adapter.prompt.system_prompt is None and adapter.prefill_chunk_size == 4096
            assert entry.load_adapter(settings, prefill_chunk_size=7).prefill_chunk_size == 7
            adapter.device = torch.device("cpu")
            return adapter

        monkeypatch.setattr(vanilla, "load_adapter", load_cpu_adapter)
    else:
        argv = icae_args(path)
        icae_model = load_icae_model(path, monkeypatch)

        def load_cpu_model(model_path, checkpoint, stage, rate, slots, system_prompt):
            assert system_prompt is None
            return ICAELoCoMo(icae_model, stage, system_prompt)

        monkeypatch.setattr(icae, "load_official", load_cpu_model)

    # 在本进程执行真实 worker，确保工厂从落盘配置中读取到 null。
    def run_worker(module, directory, devices, shards, batch_size, lock, report_progress):
        monkeypatch.setattr(sys, "argv", [
            module, "--directory", str(directory), "--batch-size", str(batch_size),
            "--indices", *map(str, shards[0]),
        ])
        worker.main()

    monkeypatch.setattr(pro, "run_workers", run_worker)
    plan = entry.main([
        *argv, "--benchmark-data", str(tmp_path), "--output-root", str(tmp_path),
        "--max-new-tokens", "1", "--skip-scoring",
    ])
    assert plan["settings"]["system_prompt"] is None
    directory = Path(plan["predictions"]).parent
    row = json.loads((directory / "generation_stats.jsonl").read_text())
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Oslo\n\n\n\nCity?"}], add_generation_prompt=True,
    )
    # ICAE 将四个正文 token 换成两个记忆槽与一个 [FT]。
    assert row["prompt_tokens"] == len(ids) - (1 if baseline == ICAE_EVAL else 0)
    assert row["generated_tokens"] == row["decode_batch_size"] == 1


def test_icae_window_planning_and_mixed_decode(base, monkeypatch):
    path, _, _ = base
    reader = ICAELoCoMo(load_icae_model(path, monkeypatch), "finetuned", system_prompt=None)
    adapter = icae.ICAEAdapter(reader)
    window = len(reader.prefix_ids) + 2 + len(reader.question_ids("?")) + 1
    reader.window = window
    long_text = "w" * (window - 1)
    writer = QuestionInput("writer", long_text + "?", 1)
    overflow = QuestionInput("reader", "abc??", 1)
    exact = QuestionInput("exact", "abc?", 1)
    calls = []

    def record(module, args, kwargs):
        calls.append((kwargs["use_cache"], len(kwargs["inputs_embeds"])))

    reader.decoder.model.register_forward_pre_hook(record, with_kwargs=True)
    docs = [(long_text, [writer]), ("abc", [overflow])]
    contexts = adapter.prepare_contexts(docs)
    assert all(context.state is None for context in contexts)
    assert [context.statistics for context in contexts] == [
        {"context_tokens": window - 1, "memory_tokens": 2},
        {"context_tokens": 3, "memory_tokens": 2},
    ]
    results = {}
    adapter.answer_batch([None, None], [ctx.questions[0] for ctx in contexts],
                         lambda q, row: results.update({q.sample.id: row}))
    assert calls == []
    assert results == {
        "writer": skipped_answer("writer_window_exceeded", writer_tokens=window + 1,
                                 model_window=window, max_new_tokens=1, **contexts[0].statistics),
        "reader": skipped_answer("model_window_exceeded", prompt_tokens=window,
                                 model_window=window, max_new_tokens=1, **contexts[1].statistics),
    }

    mixed = {}
    evaluate_documents(
        [(long_text, [writer]), ("abc", [overflow, exact])], adapter, 3,
        lambda sample, answer, stats: mixed.update({sample.id: answer}),
    )
    assert calls == [(False, 1), (True, 1), (True, 1)]
    answered = mixed.pop("exact")
    assert answered["prompt_tokens"] == window - 1
    assert answered["decode_batch_size"] == answered["generated_tokens"] == 1
    assert isinstance(answered["prediction"], str)
    assert mixed == results
    (state, stats), = reader.encode_histories(["abc"])
    assert stats == contexts[1].statistics
    assert state[0].get_seq_length() == state[1] == len(reader.prefix_ids) + stats["memory_tokens"]


def test_baseline_summary_excludes_skipped_generations():
    skipped = skipped_answer("model_window_exceeded", prompt_tokens=200,
                             generated_tokens=100, stop_reason="max_new_tokens")
    rows = [
        {"prompt_tokens": 8, "generated_tokens": 2, "stop_reason": "eos", "generation_seconds": 1},
        skipped,
        {"prompt_tokens": 10, "generated_tokens": 4, "stop_reason": "max_new_tokens",
         "generation_seconds": 2},
    ]
    generated = {
        "mean_generated_tokens": 3, "max_new_tokens_samples": 1, "max_new_tokens_rate": 0.5,
    }
    assert vanilla.summarize_metrics(rows, {}) == {
        **generated, "mean_prompt_tokens": 9, "mean_generation_seconds": 1.5, "mean_ecr": 1.0,
    }
    assert vanilla.summarize_metrics([skipped], {}) == {}
    contexts = {"a": {"memory_tokens": 2, "context_tokens": 4},
                "b": {"memory_tokens": 4, "context_tokens": 16},
                "empty": {"context_tokens": 0, "memory_tokens": 0}}
    assert icae.summarize_metrics(rows, contexts) == {
        **generated, "mean_memory_tokens": 3, "mean_retention_ratio": 0.375,
    }
    assert icae.summarize_metrics([skipped], {}) == {}


@pytest.mark.parametrize("invalid", [None, True, False, 0, -1, "8"])
def test_context_ecr_requires_positive_token_counts(invalid):
    assert context_ecr({"context": {"context_tokens": invalid}}, 2) is None
    assert context_ecr({"context": {"context_tokens": 8}}, invalid) is None


def test_ecr_metrics_ignores_missing_counts_and_non_dict_records():
    def ratio(row):
        return context_ecr(row, row["view_tokens"])

    invalid = ["a", None, {"view_tokens": 2}, {"context": [], "view_tokens": 2},
               {"dataset": "qasper", "context": {}, "view_tokens": 2},
               {"dataset": "hotpotqa", "status": "skipped"}]
    assert ecr_metrics([], ratio) == ecr_metrics(invalid, ratio) == {}
    rows = [
        {"dataset": "", "context": {"context_tokens": 8}, "view_tokens": 2.0},
        {"dataset": 1, "context": {"context_tokens": 5.0}, "view_tokens": 2},
    ]
    assert ecr_metrics(rows, ratio) == {"mean_ecr": 3.25}
    metrics = ecr_metrics(invalid + rows, ratio)
    assert metrics == {"mean_ecr": 3.25, "ecr_by_dataset": {"qasper": None, "hotpotqa": None}}
    assert list(metrics["ecr_by_dataset"]) == ["qasper", "hotpotqa"]


def test_vanilla_ecr_by_dataset():
    rows = [
        skipped_answer("model_window_exceeded", dataset="qasper"),
        {"dataset": "hotpotqa"}, {"dataset": "musique"},
    ]
    assert vanilla.summarize_metrics(rows, {}) == {
        "mean_ecr": 1.0, "ecr_by_dataset": {"qasper": None, "hotpotqa": 1.0, "musique": 1.0},
    }


def test_icae_resume_backfills_per_question_ecr(tmp_path):
    a = {"context_tokens": 8, "memory_tokens": 2}
    b = {"context_tokens": 12, "memory_tokens": 6}
    rows = [
        {"dataset": "qasper", "context": a}, {"dataset": "qasper", "context": a},
        {"dataset": "hotpotqa", "context": b},
        skipped_answer("model_window_exceeded", dataset="hotpotqa", context=b),
    ]
    path = tmp_path / "summary.json"
    write_json(path, {"method_metrics": {"mean_retention_ratio": 0.375}})
    write_jsonl(tmp_path / "details.jsonl", rows)
    finish_qa_results(tmp_path, {}, None, None, ["a", "a", "b", "b"], icae.summarize_metrics)
    metrics = json.loads(path.read_text())["method_metrics"]
    assert metrics["mean_retention_ratio"] == 0.375
    assert metrics["mean_ecr"] == pytest.approx((4 + 4 + 2) / 3)
    assert metrics["ecr_by_dataset"] == {"qasper": 4, "hotpotqa": 2}
