"""使用本地微型 tokenizer、单层 Qwen3 和上游 LCLM 核对推理协议。"""

import argparse
import ast
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from safetensors.torch import save_file
from streamlit.testing.v1 import AppTest
from tokenizers import Tokenizer, decoders, models
import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3Model

# pytest 控制台入口须优先导入仓库中的 benchmarks 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import checkpoint_dashboard, comparison_runs
from benchmarks.data import LOCOMO_COMMIT
from benchmarks.documents import QuestionInput, skipped_answer
from benchmarks.locomo.records import file_identity, summarize
from benchmarks.longbench_pro.data import SYSTEM_PROMPT as LONGBENCH_PRO_SYSTEM_PROMPT
from benchmarks.output import evaluation_directory
from latent_working_memory.prompts import qa_input_format
from reproductions.lclm.evaluation import dashboard, locomo_adapter, model
from reproductions.lclm.evaluation.locomo_adapter import (
    MEMORY_END, MEMORY_PLACEHOLDER, MEMORY_START, LCLMLoCoMo, LCLMFullContextLoCoMo,
    base_vocab_size, lclm_input_format, summarize_metrics,
)
from reproductions.lclm.source.lclm.latent_context import Adapter, LCLM, LCLMProcessor


ROOT = Path(__file__).resolve().parents[1]
LCLM_ROOT = ROOT / "reproductions/lclm"
REVISION = "45de65087d910c7d6e5e478e0930a716c34d4d10"
CONFIG = {
    "compression_ratio": 4, "encoder_window_size": 8, "pooling": "mean",
    "encoder_mask_type": "causal", "boundary_overlap": 0, "adapter_type": "mlp",
}
TASKS = ("locomo", "longmemeval", "qasper", "musique", "longbench_qa", "babilong", "longbench_pro")
MODES = ("compressed", "full_context")


def test_upstream_inference_sources():
    source = LCLM_ROOT / "source"
    assert (source / "revision").read_text().strip() == REVISION
    for path in (
        "README.md", "inference/__init__.py", "inference/hf.py", "utils/__init__.py",
        "utils/checkpointing.py", "latent_context/__init__.py", "latent_context/adapter.py",
        "latent_context/encoder.py", "latent_context/model.py", "latent_context/processor.py",
    ):
        assert (source / "lclm" / path).is_file(), path
    for path in source.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assert not any(p.suffix in {".pt", ".pth", ".bin", ".jsonl", ".safetensors"}
                   for p in source.rglob("*"))


def test_eval_environment_and_executable_scripts():
    setup = LCLM_ROOT.parent / "setup_eval_env.sh"
    assert "lclm" in subprocess.check_output(["bash", setup, "--help"], text=True)
    assert "python_minor=3.12" in setup.read_text().splitlines()
    requirements = (LCLM_ROOT / "requirements-eval.txt").read_text().splitlines()
    assert [line for line in requirements if line and not line.startswith("#")] == [
        "-r ../requirements-cuda.txt", "-r ../requirements-dashboard.txt",
        "transformers==4.57.3", "peft==0.18.0", "accelerate==1.10.1", "safetensors==0.8.0",
        "nltk==3.9.2",
    ]
    cuda = (LCLM_ROOT.parent / "requirements-cuda.txt").read_text().splitlines()
    assert [line for line in cuda if line and not line.startswith("#")] == [
        "torch==2.8.0+cu128", "triton==3.4.0", "flash-attn==2.8.3",
    ]
    wheels = [line.rsplit("/", 1)[1] for line in cuda if line.startswith("# Official prebuilt wheel: ")]
    assert wheels == [
        "torch-2.8.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl",
        "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    ]
    for name in ["dashboard", *(f"eval_{task}" for task in TASKS)]:
        path = LCLM_ROOT / "scripts" / f"{name}.sh"
        assert path.stat().st_mode & 0o111
        assert f"reproductions.lclm.evaluation.{name}" in path.read_text()
        subprocess.run(["bash", "-n", path], check=True)


@pytest.fixture
def tokenizer():
    # "a" 与问题开头 "b" 合并成一个 BPE token，检验纯文本前缀切分。
    vocab = ["<pad>", "<eos>", "<unk>", "\n", *(chr(i) for i in range(32, 127)), "ab"]
    raw = Tokenizer(models.BPE({s: i for i, s in enumerate(vocab)}, [("a", "b")], unk_token="<unk>"))
    raw.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>",
                                 unk_token="<unk>")
    tok.add_special_tokens({"additional_special_tokens": [MEMORY_END, MEMORY_START, MEMORY_PLACEHOLDER]})
    tok.chat_template = (
        "{% for m in messages %}{{ m.role + '|' + m.content + eos_token }}{% endfor %}"
        "{% if add_generation_prompt %}assistant|{% endif %}"
    )
    return tok


def tiny_config(tokenizer):
    return Qwen3Config(
        vocab_size=len(tokenizer) + 2, hidden_size=8, head_dim=4, num_attention_heads=2,
        num_key_value_heads=1, intermediate_size=12, num_hidden_layers=1,
        attn_implementation="eager", max_position_embeddings=512,
    )


def make_reader(tokenizer, mode):
    decoder = Qwen3ForCausalLM(tiny_config(tokenizer)).eval()
    fmt = lclm_input_format(tokenizer, mode)
    if mode == "full_context":
        return LCLMFullContextLoCoMo(decoder, tokenizer, fmt, 7, "QA")
    processor = LCLMProcessor(tokenizer, tokenizer, compression_ratio=4)
    bridge = LCLM(
        decoder, tokenizer, Qwen3Model(tiny_config(tokenizer)), tokenizer, processor,
        train_decoder=False, train_encoder=False, max_encode_batch_size=1, **CONFIG,
    ).eval()
    return LCLMLoCoMo(bridge, tokenizer, tokenizer, fmt, 7, "QA")


def test_memory_markers_are_atomic_and_excluded_from_both_vocabularies(tokenizer, monkeypatch):
    end, start, placeholder = tokenizer.convert_tokens_to_ids([MEMORY_END, MEMORY_START, MEMORY_PLACEHOLDER])
    assert base_vocab_size(tokenizer) == end == len(tokenizer) - 3
    base = {**qa_input_format(tokenizer), "base_vocab_size": end}
    assert lclm_input_format(tokenizer) == dict(
        base, memory_start_id=start, memory_end_id=end, memory_placeholder_id=placeholder,
    )
    assert lclm_input_format(tokenizer, "full_context") == base
    with pytest.raises(ValueError, match="mode"):
        lclm_input_format(tokenizer, "invalid")
    with monkeypatch.context() as patch:
        patch.setattr(tokenizer, "convert_tokens_to_ids", lambda token: None)
        with pytest.raises(ValueError, match="one token"):
            base_vocab_size(tokenizer)
    monkeypatch.setattr(tokenizer, "encode", lambda token, add_special_tokens: [1, 2])
    with pytest.raises(ValueError, match="one token"):
        lclm_input_format(tokenizer)


@pytest.mark.parametrize("mode", MODES)
def test_prefill_and_greedy_read_with_real_kv_and_truncated_logits(tokenizer, mode, monkeypatch):
    reader = make_reader(tokenizer, mode)
    histories = ["123456789a", "xyz"]
    documents = [
        (text, [QuestionInput(f"{i}-{q}", text + q, 5) for q in questions])
        for i, (text, questions) in enumerate(zip(histories, [["b?", "where?"], ["why?"]], strict=True))
    ]
    prefill = Mock(wraps=locomo_adapter.prefill_prefixes)
    monkeypatch.setattr(locomo_adapter, "prefill_prefixes", prefill)
    contexts = reader.prepare_contexts(documents)
    prefill.assert_called_once()
    assert prefill.call_args.kwargs == {"chunk_size": 7}
    prefixes = prefill.call_args.args[1]
    states, questions = [], []
    for (text, samples), context, prefix in zip(documents, contexts, prefixes, strict=True):
        assert context.state[1] == len(prefix)
        assert context.state[0].get_seq_length() == len(prefix)
        count = len(tokenizer.encode(text, add_special_tokens=False))
        factor = 4 if mode == "compressed" else 1
        assert context.statistics == {
            "context_tokens": count, "encoder_tokens": count,
            "memory_tokens": (count + factor - 1) // factor, "compression_factor": factor,
        }
        for sample, question in zip(samples, context.questions, strict=True):
            assert question.sample is sample
            if mode == "compressed":
                task = sample.prompt.removeprefix(text)
                wrapped = reader.prompt.render(MEMORY_START + text + MEMORY_END + task)
                native = reader.model.processor.process_wrapped_batch([wrapped])
                start, stop = native["memory_positions"][0][0]
                embedded = reader.decoder.get_input_embeddings()(native["input_ids"][0])
                embedded[start:stop] = reader.model._process_latent_embeddings(native["memory_token_ids"][0])[0]
                assert reader.sink_ids == native["input_ids"][0, :start].tolist()
                assert reader.sink_ids[-1] == tokenizer.convert_tokens_to_ids(MEMORY_START)
                assert reader.end_id == tokenizer.convert_tokens_to_ids(MEMORY_END)
                torch.testing.assert_close(prefix, embedded[:stop + 1])
                assert question.inputs == native["input_ids"][0, stop + 1:].tolist()
            else:
                ids = prefix.tolist() + question.inputs
                assert ids == reader.prompt.encode(sample.prompt)
                assert max(ids) < reader.vocab_size
                if sample.id == "0-b?":
                    assert question.inputs[0] == tokenizer.convert_tokens_to_ids("ab")
            states.append(context.state)
            questions.append(question)

    # 让被截断的控制 token 和尾部补齐行始终胜出，合法词表中仅 “ y ” 和 EOS 胜出。
    choices = iter([*tokenizer.encode(" y ", add_special_tokens=False), tokenizer.eos_token_id])

    def logits(_module, _inputs, output):
        output.fill_(-1)
        output[:, reader.vocab_size:] = 10
        output[:, next(choices)] = 1
        return output

    reader.decoder.get_output_embeddings().register_forward_hook(logits)
    answers = {}
    reader.answer_batch(states, questions, lambda q, result: answers.update({q.sample.id: result}))
    assert set(answers) == {q.sample.id for q in questions}
    for row in answers.values():
        assert row["prediction"] == "y"
        assert row["stop_reason"] == "eos"
        assert row["generated_tokens"] == 4 and row["decode_batch_size"] == 3
        assert max(row["generated_token_ids"]) < reader.vocab_size
    assert all(cache.get_seq_length() == length for cache, length in states)


@pytest.mark.parametrize("mode", MODES)
def test_empty_history_and_exact_decoder_budget(tokenizer, mode):
    reader = make_reader(tokenizer, mode)
    q = QuestionInput("q", "12345?", 3)
    with pytest.raises(ValueError, match="nonempty"):
        reader.prepare_contexts([("", [q])])
    doc = [("12345", [q])]
    prepared = reader.prepare_contexts(doc)[0]
    window = prepared.state[1] + len(prepared.questions[0].inputs) + q.max_new_tokens
    reader.decoder.config.max_position_embeddings = window
    assert reader.prepare_contexts(doc)[0].state is not None
    reader.decoder.config.max_position_embeddings -= 1
    forwards = []

    def track_forward(module, inputs):
        forwards.append(module)

    reader.decoder.base_model.register_forward_pre_hook(track_forward)
    extra = {}
    if mode == "compressed":
        reader.model.encoder.register_forward_pre_hook(track_forward)
        reader.model.adapter.register_forward_pre_hook(track_forward)
        extra["memory_tokens"] = 2
    skipped = reader.prepare_contexts(doc)[0]
    assert skipped.state is None and skipped.statistics == prepared.statistics
    expected = skipped_answer(
        "model_window_exceeded", prompt_tokens=window - q.max_new_tokens, context_tokens=5,
        model_window=window - 1, max_new_tokens=q.max_new_tokens, **extra,
    )
    assert skipped.questions[0].inputs == expected
    answers = {}

    def complete(question, answer):
        answers[question.sample.id] = answer

    reader.answer_batch([None], skipped.questions, complete)
    assert answers == {"q": expected}
    assert not forwards

    short = QuestionInput("short", q.prompt, q.max_new_tokens - 1)
    mixed = reader.prepare_contexts([("12345", [q, short])])[0]
    assert mixed.state is not None
    answers.clear()
    reader.answer_batch([mixed.state] * 2, mixed.questions, complete)
    assert answers["q"] == expected
    assert answers["short"]["decode_batch_size"] == 1
    assert answers["short"]["prompt_tokens"] == window - q.max_new_tokens
    assert isinstance(answers["short"]["prediction"], str)
    assert reader.decoder.base_model in forwards
    if mode == "compressed":
        assert reader.model.encoder in forwards
        reader.decoder.config.max_position_embeddings = prepared.state[1]
        with pytest.raises(ValueError, match="prefix"):
            reader.encode_histories(["12345"])


@pytest.mark.parametrize("mode", MODES)
def test_longbench_pro_without_system_prompt(checkpoint, tokenizer, mode, monkeypatch):
    settings = configure(checkpoint, "--mode", mode)
    settings["system_prompt"] = LONGBENCH_PRO_SYSTEM_PROMPT
    with monkeypatch.context() as patch:
        patch.setattr(model.AutoModelForCausalLM, "from_pretrained",
                      Mock(return_value=Qwen3ForCausalLM(tiny_config(tokenizer))))
        patch.setattr(model.AutoModel, "from_pretrained",
                      Mock(return_value=Qwen3Model(tiny_config(tokenizer))))
        patch.setattr(torch.cuda, "is_available", lambda: True)
        reader = model.load_adapter(settings)
    assert reader.prompt.system_prompt is None
    assert reader.prompt.render("text") == "user|text<eos>assistant|"
    question = QuestionInput("q", "text\n\n\n\nwhere?", 1)
    context = reader.prepare_contexts([("text", [question])])[0]
    answers = []
    reader.answer_batch([context.state], context.questions, lambda q, row: answers.append(row))
    assert len(answers) == 1 and answers[0]["generated_tokens"] == 1


def test_compressed_frame_and_projection_contract(tokenizer, monkeypatch):
    decoder = Qwen3ForCausalLM(tiny_config(tokenizer))
    encoder = Mock(compression_ratio=4, encoder_window_size=8, return_value=[torch.ones(2, 8)])
    bridge = SimpleNamespace(decoder=decoder, encoder=encoder, adapter=lambda row: row + 2)

    def create():
        return LCLMLoCoMo(bridge, tokenizer, tokenizer, lclm_input_format(tokenizer))

    reader = create()
    ids = [3, 4, 5, 6, 7]
    torch.testing.assert_close(reader.encode_history_ids(ids), torch.full((2, 8), 3.0))
    encoder.assert_called_once_with([ids])
    with pytest.raises(ValueError, match="slots"):
        reader.encode_history_ids(ids[:4])
    monkeypatch.setattr(reader.prompt, "encode", lambda _: [1])
    with pytest.raises(ValueError, match="prefix"):
        reader.question_ids((None, 10), "?", 1)
    tokenizer.chat_template = MEMORY_PLACEHOLDER + tokenizer.chat_template
    with pytest.raises(ValueError, match="one memory placeholder"):
        create()
    tokenizer.chat_template = MEMORY_START + " " + MEMORY_PLACEHOLDER + MEMORY_END
    with pytest.raises(ValueError, match="adjacent"):
        create()


def test_summary_weights_conversations_equally():
    conversations = {"a": {"context_tokens": 4, "memory_tokens": 1},
                     "b": {"context_tokens": 10, "memory_tokens": 3}}
    assert summarize_metrics(["a", "a", "b"], conversations) == pytest.approx(
        {"mean_memory_tokens": 2, "mean_retention_ratio": (0.25 + 0.3) / 2}
    )


def test_summary_excludes_skipped_answers_and_empty_contexts():
    skipped = skipped_answer("model_window_exceeded", generated_tokens=99, stop_reason="eos")
    assert summarize_metrics([skipped], {}) == {}
    rows = [
        {"generated_tokens": 1, "stop_reason": "eos"}, skipped,
        {"generated_tokens": 5, "stop_reason": "max_new_tokens"},
    ]
    contexts = {"empty": {"context_tokens": 0}, "a": {"context_tokens": 5, "memory_tokens": 2}}
    assert summarize_metrics(rows, contexts) == {
        "mean_memory_tokens": 2, "mean_retention_ratio": 0.4, "mean_generated_tokens": 3,
        "max_new_tokens_samples": 1, "max_new_tokens_rate": 0.5,
    }


@pytest.fixture
def checkpoint(tmp_path, tokenizer):
    path = tmp_path / "tiny.4x"
    tokenizer.save_pretrained(path / "decoder")
    tokenizer.save_pretrained(path / "encoder")
    (path / "adapter").mkdir()
    save_file(Adapter(8, 8).state_dict(), path / "adapter/adapter.safetensors")
    (path / "model_config.json").write_text(json.dumps(CONFIG))
    return path


def configure(path, *options):
    parser = argparse.ArgumentParser()
    model.add_arguments(parser)
    return model.configuration(parser, parser.parse_args(["--checkpoint", str(path), *options]))


@pytest.mark.parametrize("key,value", [
    ("compression_ratio", 0), ("compression_ratio", -1), ("compression_ratio", True),
    ("compression_ratio", 4.0), ("encoder_window_size", 0), ("encoder_window_size", 7),
    ("encoder_window_size", 8.0), ("pooling", "concat"), ("encoder_mask_type", "bidirectional"),
    ("boundary_overlap", 1), ("adapter_type", "linear"),
])
def test_reject_invalid_config(key, value):
    with pytest.raises(ValueError, match=key):
        model.validate_model_config({**CONFIG, key: value})


@pytest.mark.parametrize("adapter_type", ["mlp", "mlp_attn", "attn_mlp"])
def test_supported_checkpoints(adapter_type):
    model.validate_model_config({**CONFIG, "adapter_type": adapter_type, "encoder_window_size": 1024})


def test_checkpoint_files_and_argument_contract(checkpoint, capsys):
    for flag, value in [("--max-encode-batch-size", "-1"), ("--prefill-chunk-size", "0")]:
        with pytest.raises(SystemExit):
            configure(checkpoint, flag, value)
        assert flag in capsys.readouterr().err
    for component in ["encoder", "adapter/adapter.safetensors", "decoder", "model_config.json"]:
        path = checkpoint / component
        moved = path.rename(path.with_suffix(".missing"))
        with pytest.raises(SystemExit):
            configure(checkpoint)
        assert component in capsys.readouterr().err
        if component in ("encoder", "adapter/adapter.safetensors"):
            settings = configure(checkpoint, "--mode", "full_context")
            assert settings["checkpoint_files"] == {
                **file_identity(checkpoint / "model_config.json"), **file_identity(checkpoint / "decoder"),
            }
        moved.rename(path)
    (checkpoint / "model_config.json").write_text(json.dumps({**CONFIG, "pooling": "eos"}))
    with pytest.raises(SystemExit):
        configure(checkpoint, "--mode", "full_context")
    assert "pooling" in capsys.readouterr().err


@pytest.mark.parametrize("mode", MODES)
def test_local_loading_and_strict_adapter_weights(checkpoint, tokenizer, monkeypatch, mode):
    args = ["--mode", mode, "--max-encode-batch-size", "0", "--prefill-chunk-size", "5"]
    settings = configure(checkpoint, *args)
    assert settings["checkpoint"] == str(checkpoint)
    assert settings["upstream_revision"] == REVISION
    assert settings["input_format"] == lclm_input_format(tokenizer, mode)
    assert settings["mode"] == mode and settings["checkpoint_compression_ratio"] == 4
    assert settings["compression_ratio"] == (4 if mode == "compressed" else 1)
    assert settings["max_encode_batch_size"] == 0 and settings["prefill_chunk_size"] == 5
    assert settings["dtype"] == "bfloat16" and settings["attention_implementation"] == "flash_attention_2"
    assert all(settings[k] == value for k, value in CONFIG.items() if k != "compression_ratio")
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="CUDA"):
            model.load_adapter(settings)

    # 只替代设备检测与大模型构造。tokenizer、投影权重和上游装配均走实际加载路径。
    decoder = Mock(return_value=Qwen3ForCausalLM(tiny_config(tokenizer)))
    encoder = Mock(return_value=Qwen3Model(tiny_config(tokenizer)))
    tokens = Mock(wraps=model.AutoTokenizer.from_pretrained)
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", decoder)
    monkeypatch.setattr(model.AutoModel, "from_pretrained", encoder)
    monkeypatch.setattr(model.AutoTokenizer, "from_pretrained", tokens)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    reader = model.load_longmemeval_adapter({**settings, "system_prompt": "custom"})
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, attn_implementation="flash_attention_2",
                  device_map={"": 0})
    decoder.assert_called_once_with(checkpoint / "decoder", **kwargs)
    assert reader.mode == mode and reader.prefill_chunk_size == 5
    assert reader.prompt.system_prompt == "custom"
    assert not reader.decoder.training and not any(p.requires_grad for p in reader.decoder.parameters())
    if mode == "full_context":
        encoder.assert_not_called()
        tokens.assert_called_once_with(checkpoint / "decoder", local_files_only=True)
        return
    encoder.assert_called_once_with(checkpoint / "encoder", **kwargs)
    assert tokens.call_args_list == [call(checkpoint / name, local_files_only=True)
                                      for name in ("decoder", "encoder")]
    assert not reader.model.training and not any(p.requires_grad for p in reader.model.parameters())
    assert reader.model.encoder.max_encode_batch_size == 0
    assert not reader.model.train_decoder and not reader.model.train_encoder and not reader.model.use_fused_ce
    weight_path = checkpoint / "adapter/adapter.safetensors"
    for key, value in model.load_safetensors(weight_path).items():
        torch.testing.assert_close(reader.model.adapter.state_dict()[key], value.bfloat16())
    assert settings["checkpoint_files"] == {
        **file_identity(checkpoint / "model_config.json"), **file_identity(checkpoint / "decoder"),
        **file_identity(checkpoint / "encoder"), **file_identity(weight_path),
    }
    save_file({"unexpected": torch.zeros(1)}, weight_path)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.load_adapter(settings)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("mode", MODES)
def test_benchmark_entry_points(checkpoint, task, mode, monkeypatch):
    entry = import_module(f"reproductions.lclm.evaluation.eval_{task}")
    run = Mock()
    monkeypatch.setattr(entry, "run_evaluation", run)
    argv = ["--checkpoint", str(checkpoint)]
    if mode == "full_context":
        argv.extend(["--mode", mode])
    entry.main(argv)
    run.assert_called_once()
    args, method, settings, factory = run.call_args.args
    assert method == "lclm" and settings["mode"] == mode
    assert settings["max_encode_batch_size"] == 32 and settings["prefill_chunk_size"] == 4096
    assert factory is (model.load_longmemeval_adapter if task == "longmemeval" else model.load_adapter)
    assert args.output_root == ROOT / "artifacts/reproductions/lclm"
    options = run.call_args.kwargs
    assert options["summarize_method"] is summarize_metrics
    name = "cr4" if mode == "compressed" else "full_context"
    assert options["output_name"] == name and options["checkpoint_name"] == checkpoint.name
    suffix = {"longmemeval": "longmemeval_s_cleaned",
              "qasper": "qasper/test", "musique": "musique/dev"}.get(task, task)
    directory = evaluation_directory(args, suffix, options["output_name"], options["checkpoint_name"])
    assert directory == args.output_root / "eval" / checkpoint.name / f"{name}_{suffix.replace('/', '_')}"


def test_checkpoint_and_comparison_dashboards(tmp_path, monkeypatch):
    runs = []
    for mode, ratio, sort, label in [("full_context", 1, (1, 0), "full_context"),
                                     ("compressed", 4, (0, 4), "cr4")]:
        directory = tmp_path / label
        directory.mkdir()
        settings = {"checkpoint": str(tmp_path), "mode": mode, "compression_ratio": ratio}
        record = {
            "id": "q", "metadata": {"category": 1, "conversation_id": "c", "question": "Where?"},
            "references": ["Oslo"], "prediction": "Oslo", "score": 1,
            "context": {"context_tokens": 8, "memory_tokens": 8 // ratio},
        }
        plan = {"method": "lclm", "benchmark": "locomo", "settings": settings,
                "data": {"source_commit": LOCOMO_COMMIT, "samples": 1, "fingerprint": "tiny"}}
        summary = summarize(plan, [record], summarize_metrics)
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "details.jsonl").write_text(json.dumps(record) + "\n")
        runs.append({"directory": directory, "summary": summary, "label": label})
        assert comparison_runs.run_identity(summary) == (str(tmp_path), tmp_path.name, sort, label)
    compared = comparison_runs.prepare_runs(runs)
    assert [row["setting"] for row in compared] == ["cr4", "full_context"]
    assert compared[0]["color"] != compared[1]["color"]
    monkeypatch.setattr(sys, "argv", [dashboard.__file__, "--output-dir", str(tmp_path)])
    app = AppTest.from_file(dashboard.__file__).run()
    assert not app.exception and not app.error
    assert "LCLM" in app.title[0].value and app.subheader[0].value == "LoCoMo"
    assert [box.label for box in app.sidebar.checkbox] == [f"**{tmp_path.name}**（2/2）"]
    overview, details = [table.value for table in app.dataframe[-2:]]
    assert overview["模式"].tolist() == ["compressed", "full_context"]
    assert overview["压缩倍率"].tolist() == ["4×", "1×"]
    assert overview["平均保留比例 (%)"].tolist() == [25, 100]
    assert details["记忆 token 数"].tolist() == [2, 8]


@pytest.mark.parametrize("module", [comparison_runs, checkpoint_dashboard, dashboard])
def test_no_bare_expressions_for_streamlit_magic(module):
    path = Path(module.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        node.body[0] for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    assert not [node.lineno for node in ast.walk(tree)
                if isinstance(node, ast.Expr) and node not in docstrings
                and not isinstance(node.value, (ast.Call, ast.Yield, ast.YieldFrom))]
