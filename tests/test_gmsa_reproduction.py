"""用离线微型 Qwen3 对照上游 GMSA，验证训练、两种权重格式和公共读出。"""

from functools import partial
import json
from math import ceil, isfinite
from pathlib import Path
import random
import sys
from types import SimpleNamespace

from peft import LoraConfig
import pytest
from safetensors.torch import load_file, save_file
from streamlit.testing.v1 import AppTest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

# pytest 入口优先使用仓库内的 benchmarks。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import comparison_runs
from benchmarks.data import LOCOMO_COMMIT
from benchmarks.documents import QuestionInput
from benchmarks.locomo.records import summarize
from reproductions.gmsa import training
from reproductions.gmsa.evaluation import dashboard, model
from reproductions.gmsa.evaluation.locomo_adapter import summarize_metrics
from reproductions.gmsa.modeling import (
    GMSAModel, group_mean, load_gmsa_checkpoint, read_checkpoint_config,
)
from reproductions.gmsa.source.gmsa.modeling_gmsa import GMSA, ModelArguments
from test_latentpress_reproduction import tiny_decoder
from test_reproduction_tracking import assert_training_run, mock_swanlab


CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def offline_cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.fixture
def base(tmp_path):
    path = tmp_path / "tiny"
    decoder, tokenizer = tiny_decoder()
    decoder.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path, tokenizer


def upstream_model(path, monkeypatch, depth=2, rank=2):
    # 原版构造器未指定离线加载与 CPU attention。在 HF 边界补上这两个选项，运行真实前向。
    with monkeypatch.context() as local:
        for factory in (AutoConfig, AutoTokenizer, AutoModelForCausalLM):
            options = {"attn_implementation": "eager"} if factory is AutoModelForCausalLM else {}
            local.setattr(factory, "from_pretrained",
                          partial(factory.from_pretrained, local_files_only=True, **options))
        return GMSA(
            ModelArguments(model_name_or_path=str(path), encoder_layers=depth, merge_size=4),
            SimpleNamespace(bf16=True),
            LoraConfig(r=rank, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
        ).eval()


@pytest.mark.parametrize("length", [3, 8, 11])
@torch.inference_mode()
def test_group_mean_alignment_and_teacher_forcing_match_upstream(base, monkeypatch, length):
    path, _ = base
    ref = upstream_model(path, monkeypatch)
    gmsa = GMSAModel(path, CPU, encoder_layers=2, lora_r=2,
                     lora_target_modules=["q_proj", "v_proj"]).eval()
    ids = torch.arange(2, 2 + length)[None]
    mask = torch.ones_like(ids, dtype=torch.bool)
    hidden = ref.encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    expected, pooled_mask = ref._generate_pooling_memories(hidden, mask, 4)
    assert expected.shape == (1, ceil(length / 4), 16) and pooled_mask.all()
    assert gmsa.alignment.embed_tokens is None
    assert gmsa.decoder.config._attn_implementation == "eager"
    assert all(p.dtype == torch.bfloat16 for p in gmsa.parameters())
    pooled = group_mean(hidden, 4)
    torch.testing.assert_close(pooled, torch.stack([x.mean(1) for x in hidden.split(4, 1)], dim=1))
    actual = gmsa.alignment(inputs_embeds=pooled, use_cache=False).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(gmsa.encode_windowed(ids, 4), expected, rtol=0, atol=0)
    prompt, target = torch.tensor([[25, 26]]), torch.tensor([[5, 6, 1]])
    reference = ref(input_ids=torch.cat((ids, prompt), 1), labels=target,
                    prompt_mask=torch.cat((~mask, torch.ones_like(prompt, dtype=torch.bool)), 1))
    torch.testing.assert_close(gmsa(ids, prompt, target, 4), reference.loss)


@pytest.mark.parametrize("limit,batches", [(0, [(5, 8), (1, 3)]), (2, [(2, 8), (2, 8), (1, 8), (1, 3)])])
@torch.inference_mode()
def test_only_encoder_is_windowed(base, limit, batches):
    gmsa = GMSAModel(base[0], CPU, encoder_layers=2, lora_r=2).eval()
    encoder = gmsa.encoder.get_base_model().model
    ids = torch.arange(43)[None]
    shapes = []
    with encoder.embed_tokens.register_forward_pre_hook(lambda _, args: shapes.append(args[0].shape)):
        slots = gmsa.encode_windowed(ids, 4, 8, limit)
    assert shapes == batches
    with pytest.raises(ValueError, match="merge_size"):
        group_mean(slots, 0)
    hidden = torch.cat([encoder(input_ids=part).last_hidden_state for part in ids.split(8, 1)], dim=1)
    means = torch.stack([x.mean(1) for x in hidden.split(4, 1)], dim=1)
    expected = gmsa.alignment(inputs_embeds=means, use_cache=False).last_hidden_state
    torch.testing.assert_close(slots, expected)
    for options in [(0,), (True,), (1.5,), (4, -4), (4, 7), (4, False), (4, 8, -1)]:
        with pytest.raises(ValueError):
            gmsa.encode_windowed(ids, *options)
    gmsa.alignment.config.max_position_embeddings = 10
    with pytest.raises(ValueError, match="alignment"):
        gmsa.encode_windowed(ids, 4, 8)


def official_weights(ref, vocab_size):
    ref.encoder.get_base_model().resize_token_embeddings(vocab_size, mean_resizing=False)
    ref.decoder.resize_token_embeddings(vocab_size, mean_resizing=False)
    with torch.no_grad():
        for name, p in ref.encoder.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.01)
    return {
        **ref.encoder.state_dict(prefix="llm_encoder."),
        **ref.memory_fusion_layer.state_dict(prefix="memory_fusion_layer."),
        **ref.decoder.state_dict(prefix="llm."),
    }


def test_official_architecture_and_all_keys(base, monkeypatch, tmp_path):
    path, tokenizer = base
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    config.num_hidden_layers = 36
    config.layer_types = ["full_attention"] * 36
    Qwen3ForCausalLM(config).save_pretrained(path)
    ref = upstream_model(path, monkeypatch, depth=16, rank=128)
    weights = official_weights(ref, len(tokenizer) + 1)
    checkpoint = tmp_path / "GMSA-Qwen3-4B"
    checkpoint.mkdir()
    binary = checkpoint / "pytorch_model.bin"
    torch.save(weights, binary)
    assert len(weights) == 656
    # checkpoint 中的输出头独立微调过；即使本地基座绑定词嵌入也须保留两套值。
    config.tie_word_embeddings = True
    Qwen3ForCausalLM(config).save_pretrained(path)
    assert model.checkpoint_display_name(checkpoint) == checkpoint.name
    assert model.checkpoint_display_name(binary) == "pytorch_model"
    settings = model.checkpoint_settings(path, checkpoint)
    assert settings["lora_alpha"] == 32 and model.output_name(settings) == "cr16_w0"
    adapter = model.load_longmemeval_adapter(settings)
    gmsa = adapter.model
    assert (gmsa.encoder_layers, gmsa.fusion_layers, gmsa.lora_r) == (16, 1, 128)
    assert gmsa.lora_target_modules == ["q_proj", "v_proj"]
    assert gmsa.lora_alpha == 32
    assert gmsa.vocab_size == len(tokenizer) + 1 and adapter.vocab_size == len(tokenizer)
    assert gmsa.decoder.lm_head.weight is not gmsa.decoder.model.embed_tokens.weight
    assert len(gmsa.state_dict()) == len(weights) - 2
    for module, prefix in [(gmsa.encoder, "llm_encoder."), (gmsa.alignment, "memory_fusion_layer.model."),
                           (gmsa.decoder, "llm.")]:
        for name, value in module.state_dict().items():
            assert torch.equal(value, weights[prefix + name].to(value.dtype))
    override = load_gmsa_checkpoint(path, binary, CPU, lora_alpha=16)
    assert override.encoder.get_base_model().model.layers[0].self_attn.q_proj.scaling["default"] == 16 / 128


def test_official_strict_key_checks(base, monkeypatch, tmp_path):
    path, tokenizer = base
    binary = tmp_path / "official.bin"
    weights = official_weights(upstream_model(path, monkeypatch), len(tokenizer) + 1)
    for remove in ("llm.model.norm.weight", "llm_encoder.base_model.model.lm_head.weight",
                   "memory_fusion_layer.model.norm.weight"):
        torch.save({k: v for k, v in weights.items() if k != remove}, binary)
        with pytest.raises(RuntimeError, match="Missing key"):
            load_gmsa_checkpoint(path, binary, CPU)
    for remove in ("memory_fusion_layer.model.embed_tokens.weight", "memory_fusion_layer.lm_head.weight"):
        torch.save({k: v for k, v in weights.items() if k != remove}, binary)
        with pytest.raises(ValueError, match="missing official fusion"):
            load_gmsa_checkpoint(path, binary, CPU)
    for key in ("memory_fusion_layer.model.extra", "memory_fusion_layer.model.embed_tokens.bias"):
        torch.save({**weights, key: torch.ones(1)}, binary)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            load_gmsa_checkpoint(path, binary, CPU)
    torch.save({**weights, "semantic_alignment_layer.weight": torch.ones(1)}, binary)
    with pytest.raises(ValueError, match="unexpected official"):
        load_gmsa_checkpoint(path, binary, CPU)


@pytest.mark.parametrize("restricted", [False, True])
@torch.inference_mode()
def test_greedy_shared_prefix_excludes_added_row(base, tmp_path, restricted):
    path, tok = base
    checkpoint = tmp_path / "reader"
    gmsa = GMSAModel(path, CPU, encoder_layers=1, lora_r=2, vocab_size=len(tok) + restricted)
    gmsa.save_checkpoint(checkpoint, "finetune", [4])
    settings = model.checkpoint_settings(path, checkpoint, merge_size=4, enc_window=8, prefill_chunk_size=5)
    reader = model.load_adapter({**settings, "system_prompt": "QA"})
    assert reader.vocab_size == (len(tok) if restricted else None)
    text, task = "Ed lives in Oslo.", "\nWhere?"
    sample = QuestionInput("q", text + task, 1)
    [context] = reader.prepare_contexts([(text, [sample])])
    ids = tok.encode(text, add_special_tokens=False)
    assert context.statistics["memory_tokens"] == ceil(len(ids) / 4)
    embed = reader.decoder.get_input_embeddings()
    parts = [embed(torch.tensor(tok.encode(s, add_special_tokens=False)))
             for s in ("system|QA|user|", task + "|assistant|")]
    inputs = torch.cat((parts[0], reader.encode_history_ids(ids), parts[1]))[None]
    hidden = reader.decoder.model(inputs_embeds=inputs).last_hidden_state[0, -1]
    if restricted:
        # 让词表外的额外一行赢得无约束的 argmax，确保该测试能发现越界生成。
        reader.decoder.lm_head.weight[-1].copy_(hidden)
    logits = reader.decoder.lm_head(hidden)
    if restricted:
        assert logits.argmax().item() == len(tok)
    expected = logits[:len(tok)].argmax().item()
    answers = []
    reader.answer_batch([context.state], context.questions, lambda _, row: answers.append(row))
    assert answers[0]["generated_token_ids"] == [expected]
    cache, prefix_length = context.state
    assert cache.get_seq_length() == prefix_length


def test_gmsa_swanlab_defaults_and_missing_key(tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    train_file = tmp_path / "ae.jsonl"
    train_file.touch()
    argv = [
        "--stage", "autoencoding", "--model-path", str(tmp_path),
        "--train-file", str(train_file), "--output-dir", str(tmp_path / "ae"),
    ]
    args = training.parse_args(argv)
    assert args.swanlab_mode == "online"
    assert args.swanlab_project == "gmsa-reproduction"
    with pytest.raises(ValueError, match="SWANLAB_API_KEY"):
        training.main(argv)
    init.assert_not_called()


def test_gmsa_swanlab_training(base, tmp_path, monkeypatch):
    init = mock_swanlab(monkeypatch, tmp_path)
    train_file = tmp_path / "ae.jsonl"
    train_file.write_text('{"input": "Ed lives in Oslo."}\n')
    argv = [
        "--stage", "autoencoding", "--model-path", str(base[0]), "--train-file", str(train_file),
        "--steps", "2", "--encoder-layers", "2", "--lora-r", "2", "--merge-sizes", "4",
    ]
    baseline, output = tmp_path / "baseline", tmp_path / "trial" / "ae"
    initial_state = random.getstate()
    training.main([*argv, "--output-dir", str(baseline), "--swanlab-mode", "disabled"])
    init.assert_not_called()
    python_state, torch_state = random.getstate(), torch.get_rng_state()
    random.setstate(initial_state)
    training.main([*argv, "--output-dir", str(output)])
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)
    torch.testing.assert_close(
        load_file(output / "model.safetensors"), load_file(baseline / "model.safetensors"),
        rtol=0, atol=0,
    )
    assert_training_run(init, output, "gmsa", "autoencoding")
    assert init.call_args.kwargs["name"] == "trial_ae"
    config = init.call_args.kwargs["config"]
    summary = json.loads((output / "training_summary.json").read_text())
    assert summary.pop("elapsed_seconds") > 0 and summary == config
    assert not any(key.startswith("swanlab_") for key in read_checkpoint_config(output))


def test_two_stage_training_and_strict_roundtrip(base, tmp_path):
    path, tokenizer = base
    decoder, _ = tiny_decoder()
    decoder.config.tie_word_embeddings = True
    decoder.tie_weights()
    decoder.save_pretrained(path)
    source = tmp_path / "qa.jsonl"
    rows = [
        {"input": "Ed lives in Oslo.", "prompt": "Where?", "answer": ["", "Oslo", "Norway"]},
        {"input": "Bo likes tea.", "prompt": "Who?", "answer": "Bo"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ae, ft = tmp_path / "ae", tmp_path / "ft"
    common = [
        "--model-path", str(path), "--train-file", str(source), "--max-len", "64",
        "--steps", "2", "--grad-accum", "2", "--lr", "0.002", "--enc-window", "8",
        "--merge-sizes", "4,8", "--save-steps", "1", "--logging-steps", "1",
        "--swanlab-mode", "disabled",
    ]
    before = GMSAModel(path, CPU, encoder_layers=2, lora_r=2, lora_alpha=8)
    before.set_stage("autoencoding")
    assert not before.decoder.training
    for name, p in before.named_parameters():
        assert p.requires_grad == ("lora_" in name or name.startswith("alignment.layers."))
    training.main([*common, "--stage", "autoencoding", "--output-dir", str(ae),
                   "--encoder-layers", "2", "--lora-r", "2", "--lora-alpha", "8"])
    trained = load_gmsa_checkpoint(path, ae, CPU)
    assert trained.lora_alpha == 8
    assert torch.equal(before.decoder.lm_head.weight, trained.decoder.lm_head.weight)
    assert all(torch.equal(v, trained.decoder.state_dict()[k]) for k, v in before.decoder.state_dict().items())
    assert torch.equal(before.alignment.norm.weight, trained.alignment.norm.weight)
    assert not torch.equal(before.alignment.layers[0].mlp.up_proj.weight,
                           trained.alignment.layers[0].mlp.up_proj.weight)
    assert any(p.count_nonzero() for k, p in trained.encoder.named_parameters() if "lora_B" in k)
    trained.set_stage("finetune")
    assert not trained.encoder.training and not trained.alignment.training and trained.decoder.training
    for name, p in trained.named_parameters():
        assert p.requires_grad == name.startswith("decoder.")
    training.main([*common, "--stage", "finetune", "--init-checkpoint", str(ae), "--output-dir", str(ft)])
    for stage, directory in [("autoencoding", ae), ("finetune", ft)]:
        context, prompt, labels = training.load_examples(source, tokenizer, stage, 64, max_samples=1)[0]
        assert tokenizer.decode(context) == rows[0]["input"]
        assert tokenizer.decode(prompt) == ("Restate the aforementioned Text." if directory == ae else "Where?")
        assert tokenizer.decode(labels) == (rows[0]["input"] if directory == ae else "Oslo") + "<eos>"
        cfg = read_checkpoint_config(directory)
        assert cfg["stage"] == stage and cfg["merge_sizes"] == [4, 8] and cfg["lora_alpha"] == 8
        restored = load_gmsa_checkpoint(path, directory, CPU, lora_alpha=8)
        assert restored.decoder.lm_head.weight is restored.decoder.model.embed_tokens.weight
        for key, weight in load_file(directory / "model.safetensors").items():
            assert torch.equal(weight, restored.get_parameter(key))
        metrics = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [row["step"] for row in metrics] == [1, 2]
        assert all(isfinite(row["loss"]) and row["grad_norm"] > 0 for row in metrics)
        intermediate = load_gmsa_checkpoint(path, directory / "checkpoint-1", CPU)
        assert any(not torch.equal(p, intermediate.get_parameter(k)) for k, p in restored.named_parameters())
    tuned = load_gmsa_checkpoint(path, ft, CPU)
    for name, p in trained.named_parameters():
        if not name.startswith("decoder."):
            assert torch.equal(p, tuned.get_parameter(name))
    assert not torch.equal(trained.decoder.lm_head.weight, tuned.decoder.lm_head.weight)
    with pytest.raises(ValueError, match="lora_alpha"):
        load_gmsa_checkpoint(path, ft, CPU, lora_alpha=32)


def test_internal_config_and_weights_are_strict(base, tmp_path):
    path, _ = base
    gmsa = GMSAModel(path, CPU, encoder_layers=1, lora_r=2)
    gmsa.save_checkpoint(tmp_path, "autoencoding", [4])
    config = read_checkpoint_config(tmp_path)
    for key in config:
        (tmp_path / "config.json").write_text(json.dumps({k: v for k, v in config.items() if k != key}))
        with pytest.raises(ValueError, match=key):
            read_checkpoint_config(tmp_path)
    for key, value in [("method", "other"), ("stage", "unknown"), ("encoder_layers", True),
                       ("fusion_layers", 0), ("lora_r", 0), ("lora_alpha", -1), ("lora_dropout", 1),
                       ("lora_target_modules", []), ("lora_target_modules", ["q_proj", "unknown"]),
                       ("merge_sizes", [1.5]), ("base_hidden_size", 1), ("vocab_size", False)]:
        (tmp_path / "config.json").write_text(json.dumps({**config, key: value}))
        with pytest.raises(ValueError, match=key):
            load_gmsa_checkpoint(path, tmp_path, CPU)
    (tmp_path / "config.json").write_text(json.dumps(config))
    state = load_file(tmp_path / "model.safetensors")
    del state["alignment.norm.weight"]
    state["alignment.other"] = torch.ones(1)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="(?s)Missing key.*Unexpected key"):
        load_gmsa_checkpoint(path, tmp_path, CPU)


def test_comparison_and_checkpoint_dashboard(tmp_path, monkeypatch):
    row = {
        "id": "q", "metadata": {"category": 1, "conversation_id": "c", "question": "Where?"},
        "references": ["Oslo"], "prediction": "Oslo", "score": 1,
    }
    for i, (merge, window) in enumerate([(8, 0), (4, 16), (4, 0)]):
        row["context"] = {"memory_tokens": 8 // merge, "context_tokens": 8}
        settings = {"merge_size": merge, "enc_window": window, "checkpoint": str(tmp_path)}
        plan = {"method": "gmsa", "settings": settings, "benchmark": "locomo",
                "data": {"source_commit": LOCOMO_COMMIT, "samples": 1, "fingerprint": "tiny"}}
        summary = summarize(plan, [row], summarize_metrics)
        label = f"cr{merge}_w{window}"
        assert model.output_name(settings) == label
        assert comparison_runs.run_identity(summary) == (
            str(tmp_path), tmp_path.name, (merge, window), label,
        )
        directory = tmp_path / f"run-{i}"
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "details.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(sys, "argv", [dashboard.__file__, "--output-dir", str(tmp_path)])
    app = AppTest.from_file(dashboard.__file__).run()
    assert not app.exception and not app.error
    overview, details = [table.value for table in app.dataframe[-2:]]
    assert overview["压缩倍率"].tolist() == ["4×", "4×", "8×"]
    assert overview["编码窗长"].tolist() == ["整段", "16", "整段"]
    assert overview["平均保留比例 (%)"].tolist() == [25, 25, 12.5]
    assert details["记忆 token 数"].tolist() == [2, 2, 1]
