"""用本地微型 Qwen3 验证 COCOM 分片加载、因果压缩、两阶段训练和公共评估。"""

import json
from math import ceil, isfinite
from pathlib import Path
import random
import sys

from peft import LoraConfig, get_peft_model
import pytest
from safetensors.torch import load_file, save_file
from streamlit.testing.v1 import AppTest
import torch
from torch.nn import functional as F
from transformers import Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import comparison_runs
from benchmarks.data import LOCOMO_COMMIT
from benchmarks.documents import QuestionInput
from benchmarks.locomo.records import summarize
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from reproductions.cocom import prepare_data, training
from reproductions.cocom.evaluation import dashboard, model
from reproductions.cocom.evaluation.locomo_adapter import summarize_metrics
from reproductions.cocom.modeling import (
    COCOMModel, chunk_session_slot_spans, cocom_special_tokens, load_cocom_checkpoint,
    read_checkpoint_config,
)
from test_latentpress_reproduction import tiny_decoder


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
    decoder.config.tie_word_embeddings = True
    decoder.tie_weights()
    decoder.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path, tokenizer


def write_shards(checkpoint, state):
    weight_map = {}
    for i in range(2):
        name = f"model-{i + 1:05d}-of-00002.safetensors"
        shard = {k: state[k] for k in list(state)[i::2]}
        save_file(shard, checkpoint / name)
        weight_map.update(dict.fromkeys(shard, name))
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def test_janbakker_shards_and_tied_head(base, tmp_path):
    path, tokenizer = base
    size = len(tokenizer)
    config = Qwen3ForCausalLM.config_class.from_pretrained(path, local_files_only=True)
    config.num_hidden_layers = 36
    config.layer_types = ["full_attention"] * 36
    config.vocab_size = size + 16  # 基座预留了尚未被 tokenizer 使用的行。
    Qwen3ForCausalLM(config).save_pretrained(path)
    decoder = Qwen3ForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
    )
    decoder.resize_token_embeddings(size + 5, mean_resizing=False)
    ref = get_peft_model(decoder, LoraConfig(
        task_type="CAUSAL_LM", target_modules="all-linear", r=2, lora_alpha=4, lora_dropout=0.1,
    ), autocast_adapter_dtype=False)
    state = ref.state_dict(prefix="decoder.")
    del state["decoder.base_model.model.lm_head.weight"]
    assert len(state) == 902
    embed = state["decoder.base_model.model.model.embed_tokens.weight"]
    embed[size + 1:].copy_(embed[size])
    for key, tensor in state.items():
        if "lora_B" in key:
            tensor.normal_(std=0.01)
    checkpoint = tmp_path / "cocom-wikipedia-4-qwen3-4b"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({
        "model_type": "COCOM", "compr_model_name": None, "lora": True, "lora_r": 2,
        "training_form": "both", "compr_rate": 4, "sep": False, "epl": True,
    }))
    write_shards(checkpoint, state)
    settings = model.checkpoint_settings(path, checkpoint)
    assert model.output_name(settings) == "cr4_w128"
    adapter = model.load_longmemeval_adapter(settings)
    assert adapter.vocab_size == size and len(adapter.tokenizer) == size + 5
    assert not adapter.model.has_bos
    assert adapter.tokenizer.bos_token == "<BOS>" and adapter.tokenizer.pad_token_id == 0
    assert adapter.tokenizer.convert_ids_to_tokens(list(range(size, size + 5))) == [
        "<MEM>", "<AE>", "<ENC>", "<SEP>", "<BOS>",
    ]
    lm = adapter.decoder
    assert lm.lm_head.weight is lm.model.embed_tokens.weight
    assert lm.config._attn_implementation == "eager"
    assert all(p.dtype == torch.bfloat16 for p in lm.parameters())
    actual = adapter.model.state_dict()
    assert actual.keys() - state.keys() == {"decoder.base_model.model.lm_head.weight"}
    for key, value in state.items():
        assert torch.equal(value, actual[key])
    assert lm.model.layers[0].self_attn.q_proj.scaling["default"] == 2
    ids = torch.arange(3, 11)[None]
    enc = torch.tensor([[size + 2, *ids[0].tolist(), tokenizer.eos_token_id, size, size]])
    expected = ref.eval().get_base_model().model(input_ids=enc).last_hidden_state[:, -2:]
    torch.testing.assert_close(adapter.model.encode_windowed(ids), expected)


@pytest.mark.parametrize("change,match", [
    ("missing", "Missing key"), ("unexpected", "Unexpected key"), ("prefix", "Unexpected key"),
])
def test_strict_shards(base, tmp_path, change, match):
    checkpoint = tmp_path / "bad"
    COCOMModel(base[0], CPU, lora_r=2).save_checkpoint(checkpoint)
    weights = checkpoint / "model.safetensors"
    state = load_file(weights)
    weights.unlink()
    if change == "missing":
        del state["decoder.base_model.model.model.norm.weight"]
    elif change == "unexpected":
        state["decoder.base_model.model.model.embed_tokens.bias"] = torch.ones(1)
    else:
        state["base_model.model.model.norm.weight"] = state.pop("decoder.base_model.model.model.norm.weight")
    write_shards(checkpoint, state)
    with pytest.raises(RuntimeError, match=match):
        load_cocom_checkpoint(base[0], checkpoint, CPU)


def test_untied_decoder_requires_its_own_head(tmp_path):
    path, checkpoint = tmp_path / "base", tmp_path / "untied"
    decoder, tokenizer = tiny_decoder()
    decoder.save_pretrained(path)
    tokenizer.save_pretrained(path)
    cocom = COCOMModel(path, CPU, lora_r=2)
    cocom.save_checkpoint(checkpoint)
    restored = load_cocom_checkpoint(path, checkpoint, CPU)
    head = restored.decoder.get_output_embeddings().weight
    assert head is not restored.decoder.get_input_embeddings().weight
    assert torch.equal(head, cocom.decoder.get_output_embeddings().weight)
    weights = checkpoint / "model.safetensors"
    state = load_file(weights)
    del state["decoder.base_model.model.lm_head.weight"]
    save_file(state, weights)
    with pytest.raises(RuntimeError, match="Missing keys.*lm_head"):
        load_cocom_checkpoint(path, checkpoint, CPU)


def test_checkpoint_config_contract(base, tmp_path):
    COCOMModel(base[0], CPU).save_checkpoint(tmp_path)
    config = read_checkpoint_config(tmp_path)
    path = tmp_path / "config.json"
    del config["epl"]
    path.write_text(json.dumps(config))
    assert read_checkpoint_config(tmp_path) == config
    for key, value in [("model_type", "other"), ("compr_model_name", "bert"), ("lora", 1),
                       ("lora_r", True), ("compr_rate", 0), ("compr_rate", 2.5),
                       ("training_form", "compressor"), ("sep", 0), ("epl", None)]:
        path.write_text(json.dumps({**config, key: value}))
        with pytest.raises(ValueError, match=key):
            read_checkpoint_config(tmp_path)
    for key in ("compr_model_name", "model_type", "lora", "lora_r", "compr_rate", "training_form", "sep"):
        path.write_text(json.dumps({k: v for k, v in config.items() if k != key}))
        with pytest.raises(ValueError, match=key):
            read_checkpoint_config(tmp_path)


@pytest.mark.parametrize("has_bos", [False, True])
@torch.inference_mode()
def test_causal_slots_see_last_token_and_use_only_native_bos(base, has_bos):
    path, tokenizer = base
    size = len(tokenizer)
    if has_bos:
        tokenizer.bos_token = "<pad>"  # 原生 BOS id 为 0，不能按真值判断。
    tokenizer.pad_token = None
    tokenizer.save_pretrained(path)
    model = COCOMModel(path, CPU, lora_r=2, ckpt_vocab_size=size + 5).eval()
    assert model.tokenizer.pad_token_id == model.tokenizer.bos_token_id
    assert model.tokenizer.convert_ids_to_tokens(size + 4) == ("<EPL>" if has_bos else "<BOS>")
    assert model.has_bos is has_bos
    ids = torch.arange(2, 10)[None]
    chunks = [size + 2, *([0] if has_bos else []), *ids[0].tolist(), 1, size, size]
    expected = model.decoder.get_base_model().model(input_ids=torch.tensor([chunks])).last_hidden_state
    original = model.encode_windowed(ids, 8)
    torch.testing.assert_close(original, expected[:, -2:], atol=0, rtol=0)
    ids[0, -1] = 25
    changed = model.encode_windowed(ids, 8)
    assert (original != changed).any(dim=-1).all()
    with pytest.raises(ValueError, match="vocabulary"):
        cocom_special_tokens(tokenizer, size + 6)


@pytest.mark.parametrize("sep", [False, True])
@pytest.mark.parametrize("limit,length,batches", [
    (0, 40, [(5, 12)]), (2, 43, [(2, 12), (2, 12), (1, 12), (1, 6)]),
])
@torch.inference_mode()
def test_equal_width_batches_separate_tail_and_no_trailing_sep(base, sep, limit, length, batches):
    cocom = COCOMModel(base[0], CPU, lora_r=2, sep=sep).eval()
    embed = cocom.decoder.get_input_embeddings()
    ids = torch.arange(2, length + 2)[None]
    shapes = []

    def record_batch(module, args, kwargs):
        ids = kwargs["input_ids"]
        shapes.append(ids.shape)
        assert kwargs["attention_mask"].all()
        assert torch.equal(kwargs["position_ids"], torch.arange(ids.shape[1]).expand_as(ids))

    encoder = cocom.decoder.get_base_model().model
    with encoder.register_forward_pre_hook(record_batch, with_kwargs=True):
        slots = cocom.encode_windowed(ids, 8, limit)
    assert shapes == batches
    expected = []
    for part in ids.split(8, dim=1):
        if expected and sep:
            expected.append(embed(torch.tensor([[cocom.tokenizer.convert_tokens_to_ids("<SEP>")]])))
        expected.append(cocom.encode_windowed(part, 8))
    torch.testing.assert_close(slots, torch.cat(expected, 1))
    assert slots.size(1) == ceil(length / 4) + sep * (ceil(length / 8) - 1)
    for options in [(0,), (True,), (4.0,), (7,), (-4,), (4, -1), (4, False)]:
        with pytest.raises(ValueError):
            cocom.encode_windowed(ids, *options)


@pytest.mark.parametrize("sep,expected", [
    (False, [(0, 2), (0, 4), (4, 8), (8, 9)]),
    (True, [(0, 2), (0, 6), (6, 12), (12, 13)]),
])
def test_session_spans_cover_shared_and_separator_only_windows(sep, expected):
    spans = chunk_session_slot_spans([(1, 5), (6, 15), (16, 24), (32, 34)], 35, 8, 4, sep)
    assert spans == expected
    assert set().union(*(range(a, b) for a, b in spans)) == set(range(expected[-1][1]))


def test_prepare_finetune_data_filters_and_isolates_labels(base, tmp_path):
    source = tmp_path / "pisco.jsonl"
    output = tmp_path / "cocom" / "finetune_multi_qa.jsonl"
    metadata = output.parent / "preparation.json"
    args = ["--model-path", str(base[0]), "--source", str(source), "--output", str(output)]
    row = {
        "q_id": 0, "docs": [" A ", "", "B", "C", "D", "E", "F"], "query": "q" * 128,
        "labels": ["", " " + "a" * 64, "b" * 65], "mistral_label": "teacher", "extra": True,
    }
    rows = [
        row, {**row, "query": "q" * 129}, {**row, "labels": ["b" * 65, "short"]},
        {**row, "query": " "}, {**row, "docs": [""]},
        {"docs": "A", "query": "Q", "mistral_label": "teacher"},
        {"q_id": None, "docs": " A ", "question": " Q ", "label": " A "},
        {"docs": "B", "prompt": "P", "answer": ["B"]},
    ]
    raw = "".join(json.dumps(record) + "\n" for record in rows)
    source.write_text(raw)
    prepare_data.main(args)
    assert source.read_text() == raw
    before = output.read_text()
    assert [json.loads(line) for line in before.splitlines()] == [
        {"q_id": 0, "docs": list("ABCDE"), "query": "q" * 128, "labels": ["a" * 64, "b" * 65]},
        {"docs": ["A"], "query": "Q", "labels": ["A"]},
        {"docs": ["B"], "query": "P", "labels": ["B"]},
    ]
    stats = json.loads(metadata.read_text())
    assert stats.pop("elapsed_seconds") >= 0
    assert stats == {
        "source": str(source), "output": str(output), "model_path": str(base[0]),
        "topk_docs": 5, "max_query_tokens": 128, "max_label_tokens": 64,
        "input_rows": 8, "kept_rows": 3, "dropped_empty": 3,
        "dropped_query_len": 1, "dropped_label_len": 1,
    }
    prepare_data.main([*args, "--topk-docs", "1"])
    assert output.read_text() == before
    assert json.loads(metadata.read_text())["topk_docs"] == 5
    prepare_data.main([*args, "--overwrite", "--topk-docs", "1", "--max-samples", "1"])
    assert json.loads(output.read_text())["docs"] == ["A"]
    assert json.loads(metadata.read_text())["kept_rows"] == 1
    source.write_text(raw + "invalid\n")
    with pytest.raises(json.JSONDecodeError):
        prepare_data.main([*args, "--overwrite"])
    assert json.loads(output.read_text())["docs"] == ["A"]
    assert not Path(str(output) + ".tmp").exists()
    for option in ("--topk-docs", "--max-query-tokens", "--max-label-tokens", "--max-samples"):
        with pytest.raises(SystemExit):
            prepare_data.main([*args, option, "0"])


def test_finetuning_answer_fields_and_length_limits(base):
    row = {"context": "abc", "question": "Q?", "labels": ["", " A "], "label": "B",
           "answer": "C", "mistral_label": ["teacher"]}
    assert training.load_answer(row) == "A"
    assert training.load_answer(row, "labels") == "A"
    assert training.load_answer(row, "answer") == "C"
    assert training.load_answer(row, "mistral_label") == "teacher"
    cocom = COCOMModel(base[0], CPU, lora_r=2)
    collate = training.FineTuningCollator(cocom, max_query_tokens=2, max_label_tokens=1)
    labels = collate([row])["labels"]
    assert cocom.tokenizer.decode(labels[labels != -100]) == "A<eos>"
    with pytest.raises(ValueError, match="max-query-tokens"):
        collate([{**row, "question": "Q??"}])
    with pytest.raises(ValueError, match="max-label-tokens"):
        collate([{**row, "labels": ["AB", "A"]}])
    with pytest.raises(ValueError, match="document"):
        collate([{**row, "context": " "}])
    del row["labels"]
    assert training.load_answer(row) == training.load_answer(row, "labels") == "B"
    del row["label"]
    assert training.load_answer(row) == "C"
    with pytest.raises(ValueError, match="answer"):
        training.load_answer(row, "labels")
    del row["answer"]
    with pytest.raises(ValueError, match="answer"):
        collate([row])
    teacher = training.FineTuningCollator(cocom, answer_field="mistral_label")
    labels = teacher([row])["labels"]
    assert cocom.tokenizer.decode(labels[labels != -100]) == "teacher<eos>"


@torch.no_grad()
def reference_token_losses(cocom, docs, prefix, suffix, target):
    """用既有推理接口逐篇压缩，单样本无补齐地解码。"""
    embed = cocom.decoder.get_input_embeddings()
    parts = [embed(torch.tensor([prefix], dtype=torch.long))]
    for i, doc in enumerate(docs):
        if i and cocom.sep:
            parts.append(embed(torch.tensor([[cocom.sep_id]])))
        parts.append(cocom.encode_windowed(torch.tensor([doc]), 8))
    parts.append(embed(torch.tensor([suffix + target])))
    logits = cocom.decoder(inputs_embeds=torch.cat(parts, dim=1), use_cache=False).logits
    return F.cross_entropy(logits[0, -len(target) - 1:-1].float(), torch.tensor(target),
                           reduction="none")


def test_only_target_and_eos_contribute_to_loss(base):
    cocom = COCOMModel(base[0], CPU, lora_r=2, lora_dropout=0).train()
    tok = cocom.tokenizer
    ids = list(range(2, 18))
    rng = random.Random(42)
    ae = training.pretrain_example(ids[:8], tok, 8, 1, rng)
    lm = training.pretrain_example(ids, tok, 8, 0, rng)
    assert ae == (ids[:8], [tok.convert_tokens_to_ids("<AE>")], [], ids[:8] + [tok.eos_token_id])
    assert lm == (ids[:8], [], [], ids[8:] + [tok.eos_token_id])
    assert training.pretrain_example(ids[:7], tok, 8, 0, rng) == (
        ids[:3], [], [], ids[3:7] + [tok.eos_token_id],
    )
    ae_batch = training.PretrainingCollator(cocom, 8, 1)([{"text": tok.decode(ids[:8])}])
    lm_batch = training.PretrainingCollator(cocom, 8, 0)([{"input": tok.decode(ids)}])
    qa_batch = training.FineTuningCollator(cocom, 8)([{
        "docs": ["Ed lives", "in Oslo."], "query": "Where?", "labels": ["", "Oslo", "Norway"],
    }])
    qa = [tok.encode(s, add_special_tokens=False) for s in (
        "Ed lives", "in Oslo.", f"system|{QA_SYSTEM_PROMPT}|user|", "\n\nWhere?|assistant|", "Oslo<eos>",
    )]
    encoder = cocom.decoder.get_base_model().model
    compressed = []

    def retain_encoder_output(module, args, kwargs, output):
        # 读端使用 inputs_embeds。单独检查编码端，防止共享 LoRA 掩盖断开的梯度。
        if kwargs.get("input_ids") is not None:
            output.last_hidden_state.retain_grad()
            compressed.append(output.last_hidden_state)

    for batch, docs, prefix, suffix, target in (
        (ae_batch, [ae[0]], *ae[1:]), (lm_batch, [lm[0]], *lm[1:]), (qa_batch, qa[:2], *qa[2:]),
    ):
        cocom.zero_grad(set_to_none=True)
        compressed.clear()
        with encoder.register_forward_hook(retain_encoder_output, with_kwargs=True):
            loss = cocom(**batch).loss
        assert batch["labels"][0, -len(target):].tolist() == target
        assert (batch["labels"][0, :-len(target)] == -100).all()
        expected = reference_token_losses(cocom, docs, prefix, suffix, target)
        torch.testing.assert_close(loss, expected.mean())
        loss.backward()
        assert compressed and all(h.grad is not None and h.grad[:, -1].count_nonzero()
                                  for h in compressed)
        assert any(p.grad is not None and p.grad.count_nonzero()
                   for name, p in cocom.named_parameters() if "lora_B" in name)


@pytest.mark.parametrize("sep", [False, True])
def test_batched_independent_documents_loss_and_gradients(base, sep):
    cocom = COCOMModel(base[0], CPU, lora_r=2, lora_dropout=0, sep=sep).train()
    tok = cocom.tokenizer
    tok.pad_token = None  # 右补齐与受监督的 EOS 共用 ID。
    rows = [
        {"docs": ["Ed", " ", "in Oslo.", "ignored"], "query": "Where?", "labels": ["Oslo"]},
        {"docs": ["Bo", "likes <MEM> tea."], "query": "Who likes <MEM>?", "labels": ["Bo"]},
    ]
    collate = training.FineTuningCollator(cocom, enc_window=8, topk_docs=2)
    batch = collate(rows)
    # 第一条的两篇文档分别占 1、2 个槽。第二条的长文跨窗，正文内的 <MEM> 不取槽。
    assert batch["encoder_mem_mask"].sum(1).tolist() == [1, 2, 1, 2, 1]
    assert batch["decoder_mem_mask"].sum(1).tolist() == [3, 4]
    for side in ("encoder", "decoder"):
        mask = batch[f"{side}_attention_mask"]
        assert (mask == 0).any() and (mask[:, :-1] >= mask[:, 1:]).all()
        assert (batch[f"{side}_input_ids"][mask == 0] == tok.eos_token_id).all()
        memory = batch[f"{side}_mem_mask"]
        assert memory.dtype == torch.bool and not memory[mask == 0].any()
    assert (batch["labels"][batch["decoder_attention_mask"] == 0] == -100).all()

    # 共享 LoRA 的两次调用都必须收到梯度，且所有窗口应合并为一次编码。
    lora_b = cocom.decoder.get_base_model().model.layers[0].self_attn.v_proj.lora_B["default"]
    activations = []

    def retain_lora_output(module, args, output):
        output.retain_grad()
        activations.append(output)

    with lora_b.register_forward_hook(retain_lora_output):
        output = cocom(**batch)
    assert [x.size(0) for x in activations] == [5, 2]
    output.loss.backward()
    assert all(x.grad is not None and x.grad.count_nonzero() for x in activations)
    assert lora_b.weight.grad.count_nonzero()

    expected = []
    prefix = tok.encode(f"system|{QA_SYSTEM_PROMPT}|user|", add_special_tokens=False)
    for i, (docs, counts) in enumerate([(["Ed", "in Oslo."], [1, 2]), (rows[1]["docs"], [1, 2, 1])]):
        suffix = tok.encode("\n\n" + rows[i]["query"] + "|assistant|", add_special_tokens=False)
        target = tok.encode(rows[i]["labels"][0], add_special_tokens=False) + [tok.eos_token_id]
        memory = []
        for count in counts:
            if sep and memory:
                memory.append(cocom.sep_id)
            memory.extend([cocom.mem_id] * count)
        valid = batch["decoder_attention_mask"][i].bool()
        assert batch["decoder_input_ids"][i, valid].tolist() == prefix + memory + suffix + target
        assert batch["decoder_mem_mask"][i, valid].tolist() == (
            [False] * len(prefix) + [v == cocom.mem_id for v in memory]
            + [False] * (len(suffix) + len(target))
        )
        assert batch["labels"][i, valid].tolist() == [-100] * (valid.sum().item() - len(target)) + target
        doc_ids = [tok.encode(doc, add_special_tokens=False) for doc in docs]
        losses = reference_token_losses(cocom, doc_ids, prefix, suffix, target)
        logits = output.logits[i, valid][-len(target) - 1:-1].float()
        actual = F.cross_entropy(logits, torch.tensor(target), reduction="none")
        torch.testing.assert_close(actual, losses)
        expected.append(losses)
    torch.testing.assert_close(output.loss, torch.cat(expected).mean())

    def slots(batch):
        return cocom._encode_padded(batch["encoder_input_ids"], batch["encoder_attention_mask"],
                                    batch["encoder_mem_mask"])

    with torch.no_grad():
        original = slots(batch)
        changed = slots(collate([{**rows[0], "docs": ["Al", "in Oslo."]}, rows[1]]))
        assert not torch.equal(original[0], changed[0])
        assert torch.equal(original[1:], changed[1:])
        sizes = []
        with lora_b.register_forward_pre_hook(lambda module, args: sizes.append(args[0].size(0))):
            split = cocom(**batch, max_encode_batch_size=1)
        assert sizes == [1, 1, 1, 1, 1, 2]
        torch.testing.assert_close(split.logits, output.logits)
        torch.testing.assert_close(split.loss, output.loss)


def test_batched_forward_checks_capacity_and_slot_counts(base):
    cocom = COCOMModel(base[0], CPU, lora_r=2)
    batch = training.FineTuningCollator(cocom)([{"input": "abc", "prompt": "Q", "answer": "A"}])
    for limit in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_encode_batch_size"):
            cocom(**batch, max_encode_batch_size=limit)
    with pytest.raises(ValueError, match="mismatch"):
        cocom(**{**batch, "decoder_mem_mask": torch.zeros_like(batch["decoder_mem_mask"])})
    for side in ("decoder", "encoder"):
        cocom.decoder.config.max_position_embeddings = batch[f"{side}_input_ids"].size(1) - 1
        with pytest.raises(ValueError, match="max_position_embeddings"):
            cocom(**batch)


def test_training_defaults_and_duration(base, tmp_path):
    text = tmp_path / "train.jsonl"
    text.write_text('{"text":"abc"}\n')
    common = ["--model-path", str(base[0]), "--train-file", str(text), "--output-dir", str(tmp_path)]
    pretrain = training.parse_args([*common, "--stage", "pretrain"])
    qa_args = [*common, "--stage", "finetune", "--init-checkpoint", str(base[0])]
    finetune = training.parse_args(qa_args)
    teacher = training.parse_args([*qa_args, "--answer-field", "mistral_label"])
    assert teacher.answer_field == "mistral_label"
    assert (pretrain.epochs, finetune.epochs) == (1, 2)
    for args in (pretrain, finetune):
        assert args.steps is None
        assert (args.lr, args.warmup_ratio, args.weight_decay, args.max_grad_norm) == (1e-4, 0.05, 0.1, 1)
        assert (args.batch_size, args.grad_accum, args.max_encode_batch_size) == (8, 8, 0)
        assert (args.compr_rate, args.enc_window, args.lora_r, args.lora_dropout) == (4, 128, 16, 0.1)
        assert (args.answer_field, args.topk_docs) == ("auto", 5)
        assert args.max_query_tokens is None and args.max_label_tokens is None
    with pytest.raises(SystemExit):
        training.parse_args([*common, "--stage", "pretrain", "--steps", "2", "--epochs", "1"])
    with pytest.raises(SystemExit):
        training.parse_args([*common, "--stage", "finetune"])


def test_epoch_flush_and_applied_lr_warmup_then_linear_decay(base, tmp_path):
    text = tmp_path / "train.jsonl"
    text.write_text('{"text":"one"}\n{"text":"two"}\n{"input":"three"}\n')
    common = [
        "--model-path", str(base[0]), "--stage", "pretrain", "--train-file", str(text),
        "--batch-size", "2", "--ae-ratio", "1", "--lora-r", "2", "--warmup-ratio", "0.4",
    ]
    # 每轮恰有两批。累积上限为 3 时，轮末更新应与固定累积 2 批完全相同。
    epochs, steps = tmp_path / "epochs", tmp_path / "steps"
    training.main([*common, "--epochs", "5", "--grad-accum", "3", "--output-dir", str(epochs)])
    training.main([*common, "--steps", "5", "--grad-accum", "2", "--output-dir", str(steps)])
    records = [json.loads(line) for line in (epochs / "metrics.jsonl").read_text().splitlines()]
    assert [r["lr"] for r in records] == pytest.approx([0, 5e-5, 1e-4, 2e-4 / 3, 1e-4 / 3])
    reference = [json.loads(line) for line in (steps / "metrics.jsonl").read_text().splitlines()]
    assert [r["loss"] for r in records] == [r["loss"] for r in reference]
    torch.testing.assert_close(load_file(epochs / "model.safetensors"),
                               load_file(steps / "model.safetensors"), rtol=0, atol=0)


def test_two_stage_training_and_strict_roundtrip(base, tmp_path):
    path, tokenizer = base
    text = tmp_path / "text.jsonl"
    text.write_text('{"text":"Ed lives in Oslo."}\n{"input":"Bo likes tea."}\n')
    qa = tmp_path / "qa.jsonl"
    qa.write_text('{"docs":["Ed lives","in Oslo."],"query":"Where?","labels":["Oslo"]}\n'
                  '{"input":"Bo likes tea.","prompt":"Who?","answer":"Bo"}\n')
    pretrain, finetune = tmp_path / "pretrain", tmp_path / "finetune"
    common = [
        "--model-path", str(path), "--enc-window", "8", "--steps", "2", "--batch-size", "2",
        "--grad-accum", "2", "--max-encode-batch-size", "1",
        "--lr", "0.002", "--logging-steps", "1", "--save-steps", "1", "--max-samples", "2",
    ]
    training.main([*common, "--stage", "pretrain", "--output-dir", str(pretrain),
                   "--train-file", str(text), "--lora-r", "2", "--compr-rate", "4", "--sep"])
    training.main([*common, "--stage", "finetune", "--output-dir", str(finetune),
                   "--train-file", str(qa), "--init-checkpoint", str(pretrain)])
    trained = load_cocom_checkpoint(path, pretrain, CPU)
    assert any(p.count_nonzero() for key, p in trained.named_parameters() if "lora_B" in key)
    for directory in (pretrain, finetune):
        config = read_checkpoint_config(directory)
        assert config == {
            "model_type": "COCOM", "decoder_model_name": str(path), "compr_model_name": None,
            "lora": True, "lora_r": 2, "training_form": "both", "compr_rate": 4, "sep": True,
            "epl": False, "dtype": "bfloat16", "max_new_tokens": 128, "generation_top_k": 1,
            "quantization": "no", "compr_linear_type": "concat",
        }
        metrics = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [row["step"] for row in metrics] == [1, 2]
        assert [row["lr"] for row in metrics] == pytest.approx([0.002, 0.001])
        assert all(isfinite(row["loss"]) and row["grad_norm"] > 0 for row in metrics)
        summary = json.loads((directory / "training_summary.json").read_text())
        assert summary.items() >= {
            "stage": directory.name, "epochs": None, "steps": 2, "num_samples": 2,
            "global_batch_size": 4, "world_size": 1, "max_encode_batch_size": 1,
            "compr_rate": 4, "lora_r": 2, "sep": True, "answer_field": "auto",
            "topk_docs": 5, "max_query_tokens": None, "max_label_tokens": None,
        }.items()
        settings = model.checkpoint_settings(path, directory, enc_window=8)
        adapter = model.load_adapter(settings)
        assert len(adapter.tokenizer) == len(tokenizer) + 4
        assert adapter.decoder.lm_head.weight is adapter.decoder.model.embed_tokens.weight
        state = load_file(directory / "model.safetensors")
        assert "decoder.base_model.model.lm_head.weight" not in state
        for name, value in state.items():
            assert name.startswith("decoder.base_model.model.")
            assert torch.equal(value, adapter.model.get_parameter(name))
        intermediate = load_cocom_checkpoint(path, directory / "checkpoint-1", CPU)
        assert any(not torch.equal(p, intermediate.get_parameter(k))
                   for k, p in adapter.model.named_parameters() if "lora_" in k)
    tuned = load_cocom_checkpoint(path, finetune, CPU)
    changed = [k for k, p in tuned.named_parameters() if not torch.equal(p, trained.get_parameter(k))]
    assert changed and all("lora_" in k for k in changed)
    assert all(p.requires_grad == ("lora_" in k) for k, p in tuned.named_parameters())


@torch.inference_mode()
def test_reader_restricts_greedy_logits_and_reuses_prefix(base, tmp_path):
    path, tokenizer = base
    size = len(tokenizer)
    checkpoint = tmp_path / "reader"
    cocom = COCOMModel(path, CPU, lora_r=2, ckpt_vocab_size=size + 5, sep=True)
    for key, param in cocom.named_parameters():
        if "lora_B" in key:
            param.normal_(std=0.02)
    cocom.save_checkpoint(checkpoint)
    settings = model.checkpoint_settings(path, checkpoint, enc_window=8, prefill_chunk_size=5)
    adapter = model.load_adapter({**settings, "system_prompt": "QA"})
    history, task = "Ed lives in Oslo.", "\n\nWhere?"
    question = QuestionInput("q", history + task, 1)
    [context] = adapter.prepare_contexts([(history, [question])])
    ids = tokenizer.encode(history, add_special_tokens=False)
    assert context.statistics["memory_tokens"] == ceil(len(ids) / 4) + ceil(len(ids) / 8) - 1
    embed = adapter.decoder.get_input_embeddings()
    prefix, suffix = [embed(torch.tensor(tokenizer.encode(s, add_special_tokens=False)))
                      for s in ("system|QA|user|", task + "|assistant|")]
    inputs = torch.cat((prefix, adapter.encode_history_ids(ids), suffix))[None]
    hidden = cocom.eval().decoder.get_base_model().model(inputs_embeds=inputs).last_hidden_state[0, -1]
    # 将不会出现在输入中的补位 BOS 设为无约束 argmax。
    adapter.decoder.lm_head.weight[-1].copy_(hidden)
    logits = adapter.decoder.lm_head(hidden)
    assert logits.argmax().item() == size + 4
    expected = logits[:size].argmax().item()
    answers = []
    adapter.answer_batch([context.state] * 2, context.questions * 2, lambda _, row: answers.append(row))
    assert [row["generated_token_ids"] for row in answers] == [[expected], [expected]]
    cache, prefix_length = context.state
    assert cache.get_seq_length() == prefix_length


def test_comparison_and_checkpoint_dashboard(tmp_path, monkeypatch):
    row = {
        "id": "q", "metadata": {"category": 1, "conversation_id": "c", "question": "Where?"},
        "references": ["Oslo"], "prediction": "Oslo", "score": 1,
    }
    for i, (rate, window) in enumerate([(8, 128), (4, 128), (4, 16)]):
        row["context"] = {"memory_tokens": 32 // rate, "context_tokens": 32}
        settings = {"compr_rate": rate, "enc_window": window, "checkpoint": str(tmp_path)}
        plan = {"method": "cocom", "settings": settings, "benchmark": "locomo",
                "data": {"source_commit": LOCOMO_COMMIT, "samples": 1, "fingerprint": "tiny"}}
        summary = summarize(plan, [row], summarize_metrics)
        label = f"cr{rate}_w{window}"
        assert model.output_name(settings) == label
        assert comparison_runs.run_identity(summary) == (
            str(tmp_path), tmp_path.name, (rate, window), label,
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
    assert overview["编码窗长"].tolist() == ["16", "128", "128"]
    assert overview["平均保留比例 (%)"].tolist() == [25, 25, 12.5]
    assert details["记忆 token 数"].tolist() == [8, 8, 4]
