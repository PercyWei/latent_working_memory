"""Stage 1 geometry, data packing, and LongMemEval output contracts."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from benchmarks.io import write_json, write_jsonl
from latent_working_memory.v3_3.exploration import score_subset
from latent_working_memory.v3_3.exploration.exp5_antibias_projector import (
    eval_bridge,
    summarize,
    tracking,
    train,
)
from latent_working_memory.v3_3.exploration.exp5_antibias_projector.data import (
    AntiBiasCollator,
    AntiBiasQADataset,
)
from latent_working_memory.v3_3.exploration.exp5_antibias_projector.projector import (
    DecoupledAntiBiasProjector,
    ProjectorConfig,
    compute_vocab_direction_stats,
    load_projector,
    save_projector,
)
from test_exp3_soft_token_geometry import write_longmemeval_fixture
from test_probe import tiny_model


class _Tokenizer:
    chat_template = "fixture"
    eos_token_id = 2

    def apply_chat_template(self, messages, **_):
        return "".join(f"{item['role']}:{item['content']}\n" for item in messages) + "assistant:"

    def encode(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = ([1] if add_special_tokens else []) + [ord(char) + 3 for char in text]
        return ids[:max_length] if truncation else ids


@pytest.fixture
def qa_data(tmp_path):
    path = tmp_path / "qa.jsonl"
    write_jsonl(
        path,
        [
            {"input": text, "prompt": prompt, "answer": answer}
            for text, prompt, answer in (
                ("abcdefgh", "Q?", "A"),
                ("ijk", "Short?", "B"),
                ("abcdefgh", "Repeat?", "C"),
                ("mno", "Other?", "D"),
                ("pqr", "Next?", "E"),
                ("stu", "Last?", "F"),
            )
        ],
    )
    return path


def test_d0_dataset_masks_prompt_and_collator_aligns_document_segments(qa_data):
    tokenizer = _Tokenizer()
    dataset = AntiBiasQADataset(
        qa_data,
        tokenizer,
        first_mem_id=512,
        ft_token_id=514,
        mem_size=2,
        compression_rate=2,
        max_doc_tokens=7,
        system_prompt="none",
    )
    first, second, repeated = dataset[0], dataset[1], dataset[2]
    assert len(dataset.documents) == 5
    assert first["segment_doc_ids"] == repeated["segment_doc_ids"]
    first_prompt = (
        tokenizer.encode("user:") + [512] * 4 + [514] + tokenizer.encode("Q?\nassistant:")
    )
    targets = tokenizer.encode("A") + [tokenizer.eos_token_id]
    assert first["prompt_answer_ids"] == first_prompt + targets
    assert first["labels"] == [-100] * len(first_prompt) + targets

    batch = AntiBiasCollator(pad_token_id=511)([first, second])
    assert batch["document_lengths"] == [7, 4]
    assert batch["document_tokens"] == 11
    assert batch["input_ids"].tolist() == first["documents"][0] + second["documents"][0]
    doc_a, doc_b = dataset.document_ids[:2]
    assert batch["segment_doc_ids"].tolist() == [doc_a, doc_a, doc_b]
    assert batch["prompt_answer_ids"].eq(512).sum(dim=1).tolist() == [4, 2]
    assert batch["labels"][batch["prompt_answer_ids"] == 511].eq(-100).all()


def test_small_d_samples_distinct_documents_and_masks_abstention(qa_data):
    tokenizer = _Tokenizer()
    options = dict(
        first_mem_id=512,
        ft_token_id=514,
        mem_size=2,
        compression_rate=2,
        num_distractors=(2, 3),
    )
    answerable = AntiBiasQADataset(qa_data, tokenizer, **options)
    abstention = AntiBiasQADataset(qa_data, tokenizer, abstention_prob=1, **options)
    positive = answerable.document_ids[0]
    orders = set()
    for epoch in range(4):
        answerable.epoch = abstention.epoch = epoch
        qa, guard = answerable[0], abstention[0]
        orders.add(qa["documents"].index(answerable.encode_document(0)))
        assert positive in qa["segment_doc_ids"] and positive not in guard["segment_doc_ids"]
        assert len(guard["documents"]) == len(qa["documents"]) in (3, 4)
        for example in (qa, guard):
            assert len(set(example["segment_doc_ids"])) == len(example["documents"])
            assert example["prompt_answer_ids"].count(512) == len(example["segment_doc_ids"]) * 2
        target = tokenizer.encode("No information available.") + [tokenizer.eos_token_id]
        mask_length = len(guard["prompt_answer_ids"]) - len(target)
        assert guard["labels"] == [-100] * mask_length + target
        assert guard["prompt_answer_ids"][-len(target) :] == target
    assert len(orders) > 1


def test_plain_identity_and_fp32_ema_with_per_slot_scale():
    samples = torch.tensor(
        [[[2.0, 0.0], [0.0, 4.0]], [[4.0, 0.0], [0.0, 8.0]]],
        dtype=torch.bfloat16,
    )
    plain = DecoupledAntiBiasProjector(ProjectorConfig("plain_mlp", 2, 2, proj_mlp_dim=3))
    out, iso, _ = plain(samples)
    torch.testing.assert_close(out, samples, rtol=0, atol=0)
    assert not plain.mlp[-1].weight.count_nonzero()
    assert not plain.mlp[-1].bias.count_nonzero()
    assert iso.item() == 0

    center = DecoupledAntiBiasProjector(
        ProjectorConfig(
            "center_scale",
            2,
            2,
            proj_mlp_depth=0,
            proj_ema_decay=0.5,
            proj_scale_mode="per_slot",
        )
    )
    center.warmup_from_samples(iter(samples))
    torch.testing.assert_close(center.ema_mean, samples.float().mean(dim=0))
    torch.testing.assert_close(center.ema_std, samples.float().std(dim=0, correction=0))

    updated = samples * 3
    batch_var, batch_mean = torch.var_mean(updated.float(), dim=0, correction=0)
    before_mean, before_var = center.ema_mean.clone(), center.ema_std.square()
    scale = torch.tensor([[3.0], [6.0]])
    expected = F.normalize(updated.float() - batch_mean, dim=-1) * scale
    out, iso, stats = center(updated)
    torch.testing.assert_close(out, expected.bfloat16())
    assert iso.item() == 0
    assert stats["proj_scale_mean"].item() == pytest.approx(4.5)
    ema_mean = (before_mean + batch_mean) / 2
    ema_std = ((before_var + batch_var) / 2 + (batch_mean - before_mean).square() / 4).sqrt()
    expected = F.normalize(updated.float() - ema_mean, dim=-1) * scale
    single_out, _, _ = center(updated[:1])
    eval_out, _, _ = center.eval()(updated)
    torch.testing.assert_close(single_out, expected[:1].bfloat16())
    torch.testing.assert_close(eval_out, expected.bfloat16())
    torch.testing.assert_close(center.ema_mean, ema_mean)
    torch.testing.assert_close(center.ema_std, ema_std)


def test_vocab_alignment_matches_original_vocabulary_directions():
    embed = torch.tensor([[3.0, 0.0], [0.0, 2.0], [0.0, -1.0]], dtype=torch.bfloat16)
    mean, std = compute_vocab_direction_stats(embed)
    directions = F.normalize(embed.float(), dim=-1)
    torch.testing.assert_close(mean, directions.mean(dim=0))
    torch.testing.assert_close(std, directions.std(dim=0, correction=0))

    projector = DecoupledAntiBiasProjector(
        ProjectorConfig(
            "vocab_align",
            2,
            1,
            proj_mlp_depth=0,
            proj_center_granularity="global",
            proj_init_scale=3.0,
        ),
        mean,
        std,
    ).eval()
    projector.warmup_from_samples([torch.tensor([[[1.0, 2.0]], [[3.0, 6.0]]])])
    with torch.no_grad():
        projector.scale_param.fill_(3.0)
    source = torch.tensor([[[6.0, 3.0]]])
    aligned = (source - projector.ema_mean) / (projector.ema_std + 1e-6) * std + mean
    out, iso, _ = projector(source)
    torch.testing.assert_close(
        out, F.normalize(aligned, dim=-1) * F.softplus(projector.scale_param)
    )
    assert iso.item() == 0


@pytest.mark.parametrize("mode", ["whiten_scale", "whiten_iso"])
def test_whitening_is_zero_mean_and_invariant_to_training_drift(mode):
    mean = torch.tensor([0.1, -0.2, 0.3])
    std = torch.tensor([0.5, 0.3, 0.7])
    config = ProjectorConfig(mode, 3, 1, proj_mlp_depth=0)
    projector = DecoupledAntiBiasProjector(config, mean, std)
    offsets = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
    centered = torch.stack((offsets, -offsets), dim=1).reshape(4, 1, 3)
    samples = (centered + torch.tensor([5.0, -3.0, 2.0])).requires_grad_()
    drift = 1000 * torch.tensor([2.0, -3.0, 7.0])

    out, _, _ = projector(samples)
    shifted, _, _ = projector(samples + drift)
    torch.testing.assert_close(shifted, out, rtol=0, atol=0)
    eps = config.proj_eps
    whitened = centered / ((centered.square().mean(dim=0) + eps).sqrt() + eps) * std
    expected = F.normalize(whitened, dim=-1, eps=eps) * F.softplus(projector.scale_param)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(out.mean(dim=0), torch.zeros_like(out[0]))
    (grad,) = torch.autograd.grad(out[0, 0, 0], samples)
    assert grad.count_nonzero() > 0
    torch.testing.assert_close(grad.sum(dim=0), torch.zeros_like(grad[0]), atol=1e-5, rtol=0)


@pytest.mark.parametrize("mode", ["center_iso", "whiten_iso"])
def test_isotropy_fifo_has_no_self_pairs_and_penalizes_low_rank_directions(mode):
    vocab_mean, vocab_std = torch.zeros(8), torch.ones(8)
    projector = DecoupledAntiBiasProjector(
        ProjectorConfig(
            mode,
            8,
            1,
            proj_mlp_depth=0,
            proj_queue_size=2,
            proj_ema_decay=0.99,
        ),
        vocab_mean,
        vocab_std,
    )
    eye = torch.eye(8)
    _, first, _ = projector(eye[:1, None], torch.tensor([11]))
    _, same_doc, _ = projector(2 * eye[:1, None], torch.tensor([11]))
    assert first.item() == same_doc.item() == 0
    distinct = (eye[1] - eye[0])[None, None].requires_grad_()
    _, distinct_doc, _ = projector(distinct, torch.tensor([12]))
    assert distinct_doc.item() == pytest.approx(0.5 - 0.15**2)
    (grad,) = torch.autograd.grad(distinct_doc, distinct)
    assert grad.count_nonzero() > 0
    assert projector.queue_count.item() == 2 and projector.queue_ptr.item() == 1
    assert projector.doc_queue_ids.tolist() == [12, 11]
    assert projector.doc_queue.grad_fn is None

    projector = DecoupledAntiBiasProjector(
        ProjectorConfig(
            mode,
            8,
            1,
            proj_mlp_depth=0,
        ),
        vocab_mean,
        vocab_std,
    ).eval()
    doc_ids = torch.arange(8)
    low_rank = torch.cat((eye[:4], -eye[:4]))[:, None]
    _, spread_loss, _ = projector(eye[:, None], doc_ids)
    _, collapsed_loss, stats = projector(low_rank, doc_ids)
    with torch.no_grad():
        projector.scale_param.add_(20)
    _, rescaled_loss, _ = projector(low_rank, doc_ids)
    assert spread_loss.item() == 0
    assert collapsed_loss.item() > 0
    assert stats["proj_iso_cos2"].item() == pytest.approx(1 / 7)
    torch.testing.assert_close(collapsed_loss, rescaled_loss)


def test_projector_checkpoint_round_trip(tmp_path):
    projector = DecoupledAntiBiasProjector(
        ProjectorConfig(
            "center_iso",
            3,
            2,
            proj_mlp_dim=4,
            proj_queue_size=2,
        )
    )
    assert projector.mlp[-1].bias is None
    slots = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]])
    projector(slots, torch.tensor([3]))
    save_projector(tmp_path, projector)
    loaded = load_projector(tmp_path)
    assert loaded.config == projector.config
    assert {p.name for p in tmp_path.iterdir()} == {
        "projector_config.json",
        "projector.safetensors",
    }
    for name, tensor in projector.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)
    expected, _, _ = projector.eval()(slots + 1, torch.tensor([3]))
    actual, _, _ = loaded.eval()(slots + 1, torch.tensor([3]))
    torch.testing.assert_close(actual, expected)


def test_swanlab_iso_loss_only_for_isotropy_modes():
    for mode in (
        "plain_mlp",
        "center_scale",
        "center_iso",
        "vocab_align",
        "whiten_scale",
        "whiten_iso",
    ):
        config = {"proj_mode": mode}
        names = tracking.defined_metrics(config)
        uses_isotropy = mode in {"center_iso", "whiten_iso"}
        for split in ("train", "dev"):
            row = {"split": split, "loss": 2, "task_loss": float("nan"), "iso_loss": 0.25}
            iso_name = f"{split}/iso_loss"
            expected = {f"{split}/loss": 2.0}
            if uses_isotropy:
                expected[iso_name] = 0.25
            assert (iso_name in names) == uses_isotropy
            assert tracking.format_swanlab_values(row, config) == expected


def test_swanlab_replay_matches_live_worker_payloads(tmp_path, monkeypatch):
    run_dir = tmp_path / "round1"
    run_dir.mkdir()
    config = {"train_mode": "projector_only", "proj_mode": "center_iso"}
    rows = [
        {"step": 10, "split": "train", "loss": 2, "proj_scale_mean": 135, "document_tokens": 200},
        {"step": 10, "split": "dev", "loss": 1.5, "proj_scale_mean": 134, "iso_loss": 0.25},
    ]
    write_json(run_dir / "config.json", config)
    write_jsonl(run_dir / "metrics.jsonl", rows)

    worker_log = tmp_path / "worker.jsonl"
    worker_script = """
import json
import sys

with open(sys.argv[1], "w", encoding="utf-8") as log:
    for index, line in enumerate(sys.stdin):
        log.write(line)
        reply = {"id": "stub", "mode": "offline", "url": None} if index == 0 else None
        print(json.dumps(reply), flush=True)
        if "finish" in json.loads(line):
            break
"""
    popen = tracking.subprocess.Popen

    def stub_worker(command, **kwargs):
        assert command == [
            tracking.ROOT / ".venv/bin/python",
            "-m",
            "reproductions.icae.tracking_worker",
        ]
        return popen([sys.executable, "-c", worker_script, str(worker_log)], **kwargs)

    monkeypatch.setattr(tracking.subprocess, "Popen", stub_worker)
    options = {"mode": "offline", "project": tracking.DEFAULT_SWANLAB_PROJECT, "group": "round1"}
    with tracking.Exp5SwanLabTracker(run_dir, config, **options) as tracker:
        for row in rows:
            tracker.log_row(row)
    live_payloads = [json.loads(line) for line in worker_log.read_text().splitlines()]

    identity, num_rows = tracking.replay_run(run_dir, **options)
    replay_payloads = [json.loads(line) for line in worker_log.read_text().splitlines()]
    assert num_rows == len(rows)
    assert identity == tracker.identity == json.loads((run_dir / "swanlab.json").read_text())
    assert replay_payloads == live_payloads
    assert replay_payloads[0]["config"] == {
        **config,
        "run_name": "round1",
        "output_dir": str(run_dir),
    }
    assert replay_payloads[1:] == [
        {"define": tracking.defined_metrics(config)},
        {
            "step": 10,
            "values": {
                "train/loss": 2.0,
                "projector/scale_mean": 135.0,
                "resources/document_tokens": 200.0,
            },
        },
        {"step": 10, "values": {"dev/loss": 1.5, "dev/scale_mean": 134.0, "dev/iso_loss": 0.25}},
        {"finish": "success"},
    ]


def test_exp5_eval_resume_scoring_and_summary(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    questions, _ = write_longmemeval_fixture(data_dir)
    alignment_path = data_dir / "longmemeval_alignment.json"
    pools_dir = data_dir / "pools"

    decoder = tiny_model("qwen3")
    lora = LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM")
    peft = get_peft_model(decoder, lora)
    peft.add_adapter("reader", lora)
    peft.eval()
    tokenizer = SimpleNamespace(
        all_special_ids=(0, 1, 2, 3),
        encode=lambda text, **_: [5 + sum(map(ord, text)) % 27] * 5,
        build_inputs_with_special_tokens=lambda ids: ids,
        decode=lambda ids, **_: "April",
    )
    model = SimpleNamespace(
        icae=peft,
        tokenizer=tokenizer,
        mem_size=2,
        dim=32,
        vocab_size=44,
        compute_num_segments=lambda length: (length + 3) // 4,
        append_sequence=torch.tensor([[43, 44]]),
        tokens_to_embeddings=lambda ids: decoder.get_input_embeddings()(ids % 43),
    )
    adapter = SimpleNamespace(
        model=model,
        decoder=decoder,
        eos_id=3,
        prefix_ids=[1, 2],
        question_ids=lambda text: [3, 4],
        token_tensor=lambda ids: torch.tensor([ids]),
    )
    config = ProjectorConfig(
        proj_mode="center_scale",
        hidden_size=32,
        mem_size=2,
        proj_mlp_depth=0,
    )
    projector = DecoupledAntiBiasProjector(config)
    backend = eval_bridge.ProjectedICAEBackend(adapter, projector)
    run_dir = tmp_path / "runs" / "tiny"
    checkpoint = run_dir / "checkpoints" / "step-000200"
    checkpoint.mkdir(parents=True)
    (checkpoint.parent / "step-000100").mkdir()
    write_json(
        run_dir / "config.json",
        {
            "model_path": "models/tiny",
            "checkpoint": "models/tiny-icae.safetensors",
            "train_mode": "joint_unfreeze",
            "system_prompt": "qa",
            "compression_rate": 4,
            "run_name": "tiny",
            "projector": {"proj_mode": config.proj_mode},
        },
    )
    seen = []

    def load(config, path):
        assert path == checkpoint
        seen.append(path)
        return backend

    original_probe = eval_bridge.decode_with_diagnostics

    def probe(*args, **kwargs):
        assert peft.active_adapter == "reader"
        assert kwargs["fold_basis"] == {}
        result = original_probe(*args, **kwargs)
        assert result.l0_metadata == {}
        return result

    monkeypatch.setattr(eval_bridge.ProjectedICAEBackend, "from_checkpoint", load)
    monkeypatch.setattr(eval_bridge, "decode_with_diagnostics", probe)
    args = [
        "--run-dir",
        str(run_dir),
        "--phase",
        "dall",
        "--alignment",
        str(alignment_path),
        "--pools-dir",
        str(pools_dir),
        "--benchmark-data",
        str(data_dir),
        "--output-root",
        str(tmp_path),
        "--max-questions",
        "1",
        "--chunk-size",
        "4",
        "--max-new-tokens",
        "2",
    ]
    directory = eval_bridge.main(args)
    assert directory == tmp_path / "eval/tiny/dall_s"
    condition = json.loads((directory / "condition.json").read_text(encoding="utf-8"))
    assert condition["alignment"] == str(alignment_path.resolve())
    assert condition["pool_path"] == str((pools_dir / "tiny-icae.json").resolve())
    assert (condition["pool"], condition["pool_kind"]) == ("tiny-icae", "independent")
    assert peft.active_adapter == "default"
    records = directory / "records.jsonl"
    row = json.loads(records.read_text(encoding="utf-8"))
    assert row["question_id"] == questions[0]
    assert row["context"]["memory_tokens"] == 12
    assert row["layers"][0]["q_norm_ratio_vs_d0"] is not None
    with records.open("a", encoding="utf-8") as stream:
        stream.write('{"question_id":')
    assert eval_bridge.main([*args, "--resume"]) == directory
    assert len(seen) == 1 and json.loads(records.read_text(encoding="utf-8")) == row

    monkeypatch.setattr(
        score_subset,
        "judge_answer",
        lambda *_: {
            "model": score_subset.JUDGE_MODEL,
            "label": True,
        },
    )
    predictions = directory / "predictions.jsonl"
    assert json.loads(predictions.read_text(encoding="utf-8")) == {
        "question_id": questions[0],
        "hypothesis": "April",
    }
    score_subset.score_subset(predictions, data_dir, concurrency=1)
    report = summarize.summarize(tmp_path, exp4_summary=None)
    result = report["conditions"]["tiny/dall_s"]
    assert result["judge_answerable_acc"] == 1.0
    assert result["layer_slices"]["L0"]["ev_minus_di_eff"] is not None
    assert (tmp_path / "report" / "summary.json").is_file()
    assert "tiny/dall_s" in (tmp_path / "report" / "report.md").read_text(encoding="utf-8")


def test_select_dev_subset_is_deterministic_and_keeps_distractor_pool(qa_data):
    dataset = AntiBiasQADataset(
        qa_data,
        _Tokenizer(),
        first_mem_id=512,
        ft_token_id=514,
        mem_size=2,
        compression_rate=2,
    )
    assert train._select_dev_subset(dataset, None, seed=42) is dataset
    assert train._select_dev_subset(dataset, len(dataset), seed=42) is dataset

    first = train._select_dev_subset(dataset, 3, seed=42)
    second = train._select_dev_subset(dataset, 3, seed=42)
    assert len(first) == 3 and first.indices == second.indices
    assert first.dataset.documents is dataset.documents
