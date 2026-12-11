"""VDS 掩码、梯度、训练产物与独立评估契约。"""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from benchmarks.io import write_json, write_jsonl
from latent_working_memory.v3_3.exploration.exp5_antibias_projector.model import (
    _adapter_parameters, load_icae_adapters,
)
from latent_working_memory.v3_3.exploration.exp6_virtual_distractor_scaling import (
    eval_bridge, summarize, tracking, train,
)
from latent_working_memory.v3_3.exploration.exp6_virtual_distractor_scaling.data import (
    VDSCollator, VDSQADataset,
)
from latent_working_memory.v3_3.exploration.exp6_virtual_distractor_scaling.mask import (
    build_vds_attention_mask, vds_alpha_max_for_step,
)
from latent_working_memory.v3_3.exploration.exp6_virtual_distractor_scaling.model import VDSICAE
from test_exp3_soft_token_geometry import write_longmemeval_fixture
from test_exp5_antibias_projector import _Tokenizer
from test_probe import tiny_model


def test_alpha_curriculum_phases_and_bounds():
    def cap(step, maximum=64, warmup=0.2, ramp=0.4):
        return vds_alpha_max_for_step(step, 10, maximum, 4, warmup, ramp)

    assert [cap(i) for i in (1, 2, 3, 4, 6, 7, 10)] == pytest.approx([2, 4, 8, 16, 64, 64, 64])
    assert cap(1, 1) == cap(5, 1) == cap(10, 1) == 1
    assert cap(2, 2) == pytest.approx(2)
    assert cap(1, warmup=0) == pytest.approx(8)
    assert cap(1, warmup=0, ramp=0) == 64
    for args in ((0, 64, 0, 0), (1, 0.5, 0, 0), (1, 1, 0.6, 0.5), (1, 1, -0.1, 0.2)):
        with pytest.raises(ValueError):
            cap(*args)


def test_mask_selects_only_allowed_distractor_keys():
    groups = torch.tensor([[-1, 0, 0, 1, 1, -2, -3], [-1, 0, 1, -2, -3, -3, -3]])
    valid, keys = groups.ne(-3), groups.eq(0)
    allowed = torch.ones(7, 7, dtype=torch.bool).tril() & valid[:, None, :]
    for mode in ("cross_doc", "qa_only"):
        mask = build_vds_attention_mask(valid, groups, keys, torch.tensor([2.5, 0]), mode)
        expected = torch.zeros_like(mask[:, 0]).masked_fill_(~allowed, -torch.inf)
        biased_queries = slice(3, 7) if mode == "cross_doc" else slice(5, 6)
        expected[0, biased_queries, 1:3] = 2.5
        assert mask.shape == (2, 1, 7, 7) and mask.dtype == torch.bfloat16
        torch.testing.assert_close(mask[:, 0], expected)
        assert mask.isfinite().any(dim=-1).all() and not mask.isnan().any()
    for invalid in (torch.tensor([-1., 0.]), torch.tensor([0., float("nan")]), torch.zeros(2, 1)):
        with pytest.raises(ValueError):
            build_vds_attention_mask(valid, groups, keys, invalid)


def test_qwen3_sdpa_matches_eager_and_checkpointed_padding_gradient_is_zero():
    eager, sdpa = (tiny_model("qwen3", impl) for impl in ("eager", "sdpa"))
    groups = torch.tensor([[-1, 0, 1, -2, -2], [-1, 0, -2, -3, -3]])
    valid = groups.ne(-3)
    mask = build_vds_attention_mask(
        valid, groups, groups.eq(0), torch.tensor([2., 1.]), dtype=torch.float32
    )
    positions = (valid.long().cumsum(1) - 1).clamp_min(0)
    embeds = torch.randn(2, 5, 32, requires_grad=True)
    inputs = dict(inputs_embeds=embeds, attention_mask=mask, position_ids=positions, use_cache=False)
    with torch.no_grad():
        expected = eager(**inputs).logits
        neutral = eager(**{**inputs, "attention_mask": mask.clamp_max(0)}).logits
        assert not torch.allclose(expected[valid], neutral[valid])
    sdpa.train().gradient_checkpointing_enable({"use_reentrant": False})
    actual = sdpa(**inputs).logits
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual[valid].square().mean().backward()
    assert all(p.grad.isfinite().all() for p in sdpa.parameters() if p.grad is not None)
    assert embeds.grad.isfinite().all() and embeds.grad[valid].count_nonzero()
    assert not embeds.grad[~valid].count_nonzero()


@pytest.fixture
def qa_path(tmp_path):
    path = tmp_path / "qa.jsonl"
    write_jsonl(path, ({"input": doc, "prompt": "Q?", "answer": ans}
                       for doc, ans in (("abcdef", "A"), ("xy", "BB"), ("xyz", "C"))))
    return path


def test_dataset_and_collator_align_documents_answers_and_padding(qa_path):
    tok = _Tokenizer()
    options = dict(first_mem_id=129, ft_token_id=133, mem_size=2, compression_rate=2,
                   system_prompt="none")
    rows = []
    for count, d0, abstain in ((1, 1, 1), (1, 0, 0), (1, 0, 1), (0, 1, 1)):
        ds = VDSQADataset(
            qa_path, tok, **options, num_distractors=count, vds_d0_prob=d0, abstention_prob=abstain
        )
        row = ds[0]
        rows.append(row)
        positive = ds.encode_document(0)
        docs = row["documents"]
        forced = bool(count and d0)
        assert len(docs) == (1 if forced else count + 1)
        assert (positive in docs) == (forced or not abstain)
        assert row["has_distractors"] == (docs != [positive])
        groups = [-1] * len(ds.template["reader_prefix_ids"])
        keys = [False] * len(groups)
        for i, doc in enumerate(docs):
            slots = math.ceil(len(doc) / 4) * 2
            groups.extend([i] * slots)
            keys.extend([doc != positive] * slots)
        ids = row["prompt_answer_ids"]
        assert [token == 129 for token in ids[:len(groups)]] == [g >= 0 for g in groups]
        assert row["doc_group_ids"] == groups + [-2] * (len(ids) - len(groups))
        assert row["distractor_key_mask"] == keys + [False] * (len(ids) - len(keys))
        targets = tok.encode(ds.abstention_answer if abstain and not forced else "A") + [tok.eos_token_id]
        assert row["labels"] == [-100] * (len(ids) - len(targets)) + targets
        assert ids[-len(targets):] == targets
    batch = VDSCollator(128)(rows)
    docs = [doc for row in rows for doc in row["documents"]]
    assert batch["document_lengths"] == list(map(len, docs))
    assert batch["input_ids"].tolist() == [t for doc in docs for t in doc]
    assert batch["document_tokens"] == batch["input_ids"].numel()
    assert batch["has_distractors"].tolist() == [False, True, True, True]
    pad = batch["prompt_answer_ids"].eq(128)
    assert pad.any() and batch["labels"][pad].eq(-100).all()
    assert batch["doc_group_ids"][pad].eq(-3).all() and not batch["distractor_key_mask"][pad].any()
    with pytest.raises(ValueError, match="vds_d0_prob"):
        VDSQADataset(qa_path, tok, **options, vds_d0_prob=1.1)


class TinyICAE(nn.Module):
    mem_size, mean_compression_rate, dim = 2, 2, 32
    pad_token_id, vocab_size, ft_token_id = 128, 129, 133

    def __init__(self):
        super().__init__()
        decoder = tiny_model("qwen3")
        decoder.resize_token_embeddings(134, mean_resizing=False)
        self.icae = get_peft_model(decoder, LoraConfig(r=2, lora_alpha=4, task_type="CAUSAL_LM"))
        self.memory_token_embed = nn.Embedding(5, self.dim)
        self.register_buffer("append_sequence", torch.tensor([[129, 130]]))
        self.tokenizer = _Tokenizer()

    def compute_num_segments(self, length):
        return math.ceil(length / (self.mem_size * self.mean_compression_rate))

    def tokens_to_embeddings(self, ids):
        embeds = self.icae.get_input_embeddings()(ids)
        special = ids >= self.vocab_size
        embeds[special] = self.memory_token_embed(ids[special] - self.vocab_size).to(embeds)
        return embeds


@pytest.mark.parametrize("mode,cap", [("encoder_only", 1), ("joint_unfreeze", 8)])
def test_training_step_dev_and_adapter_round_trip(tmp_path, qa_path, monkeypatch, mode, cap):
    output = tmp_path / mode
    args = train.parse_args([
        "--model-path", "tiny", "--checkpoint", "tiny-icae", "--train-file", str(qa_path),
        "--validation-file", str(qa_path), "--output-dir", str(output), "--train-mode", mode,
        "--max-steps", "1", "--batch-size", "2", "--gradient-accumulation-steps", "2",
        "--system-prompt", "none", "--num-distractors", "1", "--learning-rate", "0.01",
        "--lr-warmup-steps", "0", "--vds-alpha-max", str(cap),
        "--reader-lora-r", "2", "--reader-lora-alpha", "4",
    ])
    model = VDSICAE(TinyICAE(), mode, 2, 4)
    monkeypatch.setattr(VDSICAE, "from_pretrained", lambda *a, **kw: model)
    train.train(args, torch.device("cpu"), 0, 1)
    config = json.loads((output / "config.json").read_text())
    training, dev = map(json.loads, (output / "metrics.jsonl").read_text().splitlines())
    assert config["train_mode"] == mode and config["vds_alpha_max"] == training["vds_alpha_max"] == cap
    assert training["vds_d0_frac"] == pytest.approx(1 / 3)
    assert training["writer_tokens"] > training["document_tokens"]
    assert math.isfinite(dev["loss"])
    if cap > 1:
        assert 0 < training["vds_log_alpha_mean"] < math.log(cap)
        assert math.isfinite(dev["vds_loss"]) and dev["vds_loss"] != dev["loss"]
    else:
        assert training["vds_log_alpha_mean"] == 0 and "vds_loss" not in dev
    assert model._base.config._attn_implementation == "sdpa" and model._base.is_gradient_checkpointing
    ckpt = output / "checkpoints/step-000001"
    adapters = {"writer": "default"}
    if mode == "joint_unfreeze":
        adapters["reader"] = "reader"
    assert {p.name for p in ckpt.iterdir()} == {f"{role}_adapter.safetensors" for role in adapters}
    loaded = TinyICAE()
    load_icae_adapters(loaded, ckpt, 2, 4)
    assert set(loaded.icae.peft_config) == set(adapters.values())
    trained = {name for name, p in model.icae.named_parameters() if p.requires_grad}
    assert trained == {k for a in adapters.values() for k in _adapter_parameters(model.icae, a)}
    weights = loaded.state_dict()
    for a in adapters.values():
        params = _adapter_parameters(model.icae, a)
        assert all(p.grad is not None and p.grad.isfinite().all() for p in params.values())
        assert any(p.grad.count_nonzero() for p in params.values())
        for name, p in params.items():
            torch.testing.assert_close(weights[name], p, atol=0, rtol=0)


def test_tracking_registers_and_formats_only_enabled_metrics():
    config = {"train_mode": "joint_unfreeze", "vds_mask_mode": "qa_only", "vds_alpha_max": 64}
    metadata = tracking.build_swanlab_metadata(config, tracking.DEFAULT_SWANLAB_PROJECT, "vds")
    assert set(metadata["tags"]) == {
        "scope:exploration", "exp:exp6", "train_mode:joint_unfreeze", "vds_mask_mode:qa_only",
    }
    row = {"split": "train", "vds_alpha_max": 4, "vds_log_alpha_mean": 0.7, "vds_d0_frac": 0.25,
           "document_tokens": 99, "lr": float("nan")}
    assert tracking.format_swanlab_values(row, config) == {
        "vds/alpha_max": 4, "vds/log_alpha_mean": 0.7, "vds/d0_frac": 0.25,
        "resources/document_tokens": 99,
    }
    for cap in (1, 64):
        config["vds_alpha_max"] = cap
        assert ("dev/vds_loss" in tracking.defined_metrics(config)) == (cap > 1)
        expected = {"dev/loss": 2, **({"dev/vds_loss": 3} if cap > 1 else {})}
        row = {"split": "dev", "loss": 2, "vds_loss": 3}
        assert tracking.format_swanlab_values(row, config) == expected


def test_eval_bridge_and_summary_with_exp4_anchors(tmp_path, monkeypatch):
    write_longmemeval_fixture(tmp_path)
    manifest = tmp_path / "subset.json"
    write_json(manifest, {**json.loads(manifest.read_text()), "guards": []})
    run_dir = tmp_path / "runs/v2"
    checkpoint = run_dir / "checkpoints/step-000001"
    model = VDSICAE(TinyICAE(), "joint_unfreeze", 2, 4)
    model.save_checkpoint(checkpoint)
    config = dict(run_name="v2", train_mode="joint_unfreeze", model_path="Qwen3-4B-Instruct-2507",
                  checkpoint="tiny-icae.safetensors", system_prompt="qa", compression_rate=2,
                  mem_size=2, vds_mask_mode="cross_doc", vds_alpha_max=64)
    write_json(run_dir / "config.json", config)
    icae = model.eval().icae
    icae.tokenizer = SimpleNamespace(all_special_ids=[1, 2], encode=lambda *a, **kw: [6, 7, 8],
                                     build_inputs_with_special_tokens=lambda ids: [1, *ids],
                                     decode=lambda *a, **kw: "April")
    adapter = SimpleNamespace(model=icae, decoder=model._base, eos_id=2, prefix_ids=[1],
                              token_tensor=lambda ids: torch.tensor([ids]), question_ids=lambda _: [8, 9])
    monkeypatch.setattr(eval_bridge.VDSICAEBackend, "_load_adapter", staticmethod(lambda *a: adapter))
    args = ["--run-dir", str(run_dir), "--phase", "dall", "--manifest", str(manifest),
            "--benchmark-data", str(tmp_path), "--output-root", str(tmp_path), "--max-questions", "1",
            "--chunk-size", "4", "--max-new-tokens", "2"]
    directory = eval_bridge.main(args)
    assert eval_bridge.main([*args, "--resume"]) == directory and icae.icae.active_adapter == "default"
    first = summarize.summarize(tmp_path, exp4_summary=None)["conditions"]["v2/dall_s"]
    slices = first["layer_slices"]
    assert math.isfinite(slices["L0"]["di_eff_per_token_logit"])
    assert math.isfinite(slices["L1"]["q_drift_cosine_last"])
    anchors = tmp_path / "exp4.json"
    names = {"baseline", "kv_l0_6_lv0.5"}
    write_json(anchors, {"conditions": {
        name: {**first, "condition": {**first["condition"], "condition_name": name}}
        for name in (*names, "other")
    }})
    assert set(summarize.summarize(tmp_path, anchors)["anchors"]) == names
    report = (tmp_path / "report/report.md").read_text()
    assert all(header in report for header in ("L0 干扰有效 logit", "L1 Q 漂移", *names))
