from contextlib import nullcontext
import json
import sys
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from latent_working_memory.v3_3.exploration import checkpoint_name, model_name, validate_name
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism import (
    experiment, step1, step2, step3,
)
from latent_working_memory.v3_3.exploration.exp1_collapse_mechanism.summarize_results import summarize
from latent_working_memory.v3_3.exploration.results import generation_metrics
from latent_working_memory.v3_3.exploration.soft_inputs import SoftHistory, assemble_input
from test_subset import write_question_pool


class TinyBackend:
    """用真实微型解码器走 CLI；每场的两个手工槽用于辨认层级与干预分支。"""

    def __init__(self):
        config = Qwen3Config(
            hidden_size=8,
            intermediate_size=12,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=32,
            attn_implementation="eager",
        )
        self.decoder = Qwen3ForCausalLM(config).eval()
        self.tokenizer = Mock()
        self.tokenizer.decode.return_value = "April"
        self.eos_id, self.vocab_size = 3, 32
        self.encoded = 0

    def encode(self, texts, order, core, cache, ratio):
        self.encoded += 1
        ids = torch.tensor([len(texts[i]) % 32 for i in order]).repeat_interleave(2)
        slots = self.decoder.get_input_embeddings()(ids)
        evidence = {idx: (2 * j, 2 * j + 2) for j, idx in enumerate(order) if idx in core}
        return SoftHistory(slots, evidence, [17], {"memory_tokens": len(slots)})

    def prepare(self, history, question, budget, control=False):
        embed = self.decoder.get_input_embeddings()
        return assemble_input(
            history, embed(torch.tensor([0, 1])), embed(torch.tensor([2])), embed, control
        )

    def read_mode(self):
        return nullcontext()


def write_fixture(tmp_path, sdcc_ids=("q",)):
    questions = {
        key: {"core": [0], "distractors": [1, 2], "question_type": "single-session-user"}
        for key in ["q", "q2", "q_abs"]
    }
    rows = [
        {
            "question_id": q,
            "question": "When?",
            "answer": "April",
            "question_date": "2026/04/20",
            "question_type": "single-session-user",
            "haystack_dates": ["2026/04/01"],
            "haystack_sessions": [[{"role": "user", "content": "In April."}]],
        }
        for q in questions
    ]
    (tmp_path / "longmemeval_oracle.json").write_text(json.dumps(rows))
    for row in rows:
        row.update(
            question_date="2026/05/20", haystack_dates=["2026/05/01", "2026/05/02", "2026/05/03"]
        )
        row["haystack_sessions"].extend([[{"role": "assistant", "content": "Other"}]] * 2)
    (tmp_path / "longmemeval_s_cleaned.json").write_text(json.dumps(rows))
    for checkpoint, ids in (("mistral_7b_ft_icae", ["q"]), ("qwen-step2", ["q2"])):
        write_question_pool(tmp_path, checkpoint, ids, questions, ["q_abs"])
    return write_question_pool(tmp_path, "tiny-sdcc", sdcc_ids, questions, ["q_abs"])


def run_cli(module, tmp_path, monkeypatch, options, method="sdcc", model="tiny", ckpt="tiny-sdcc"):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            module.__name__,
            "--method",
            method,
            "--model-path",
            f"models/{model}",
            "--checkpoint",
            f"checkpoints/{ckpt}",
            "--output-root",
            str(tmp_path / "output"),
            "--benchmark-data",
            str(tmp_path),
            "--alignment",
            str(tmp_path / "longmemeval_alignment.json"),
            "--pools-dir",
            str(tmp_path / "pools"),
            "--max-new-tokens",
            "2",
            *options,
        ],
    )
    module.main()


@pytest.mark.parametrize("module", [step1, step2, step3])
def test_longmemeval_cli_writes_scoreable_paired_conditions(tmp_path, monkeypatch, module):
    write_fixture(tmp_path)
    monkeypatch.setattr(experiment, "load_backend", lambda *args: TinyBackend())
    options = ["--source", "s", "--levels", "0", "all", "--ratio", "0.125", "--start-layer", "1"]
    if module is step3:
        options += ["--gamma", "0", "1"]
    run_cli(module, tmp_path, monkeypatch, options)
    conditions = {}
    for path in (tmp_path / "output").rglob("condition.json"):
        settings = json.loads(path.read_text())
        assert (settings["method"], settings["checkpoint"], settings["model"]) == (
            "sdcc", "tiny-sdcc", "tiny",
        )
        rows = [
            json.loads(line) for line in path.with_name("records.jsonl").read_text().splitlines()
        ]
        predictions = path.with_name("predictions.jsonl").read_text().splitlines()
        assert [json.loads(x)["question_id"] for x in predictions] == [
            r["question_id"] for r in rows
        ]
        assert len(rows) == (1 if module is step2 else 2)
        conditions[path.parent.name] = rows[0]
        assert rows[0]["m0"] == 2
        if module is not step1:
            assert len(rows[0]["layers"]) == 2
        if settings["source"] == "s":
            assert rows[0]["metadata"]["question_date"] == "2026/05/20"
    report = summarize(tmp_path / "output")
    assert len(report["runs"]) == len(conditions)
    assert "source" in {pair["contrast"] for pair in report["paired"]}
    base = conditions["s_dall_full_g0"]
    assert "oracle_d0_full_g0" in conditions
    assert conditions["s_d0_full_g0"]["context"]["memory_tokens"] == 2
    assert base["session_order"] == [0, 1, 2]
    if module is step1:
        sliced = conditions["s_dall_slice_g0"]
        assert sliced["regions"]["distractor_soft"] == []
        assert sliced["slice_fidelity"]["mean_slot_cosine"] == pytest.approx(1)
        assert sliced["context"]["memory_tokens"] == 2
    if module is step2:
        assert conditions["s_dall_text_g0"]["regions"] == base["regions"]
        assert len(base["hidden_state"]) == 8
    if module is step3:

        def mass(row):
            return sum(row["layers"][1][k] for k in ("evidence_soft", "distractor_soft"))

        assert mass(conditions["s_dall_full_g1"]) < mass(base)


def test_icae_checkpoints_share_output_root_and_use_their_own_pools(tmp_path, monkeypatch):
    write_fixture(tmp_path)
    monkeypatch.setattr(experiment, "load_backend", lambda *args: TinyBackend())
    for checkpoint, model, qid in (
        ("mistral_7b_ft_icae", "Mistral-7B-Instruct-v0.2", "q"),
        ("qwen-step2", "Qwen3-4B-Instruct-2507", "q2"),
    ):
        run_cli(step1, tmp_path, monkeypatch, ["--levels", "2"], "icae", model,
                f"{checkpoint}.safetensors")
        run = tmp_path / "output/step1/longmemeval/independent/icae" / checkpoint / "cr4_chronological_s"
        plan = json.loads((run / "plan.json").read_text())
        condition_dir = run / "s_d2_full_g0"
        condition = json.loads((condition_dir / "condition.json").read_text())
        assert condition["checkpoint"] == plan["checkpoint"] == checkpoint
        assert condition["pool"] == plan["pool"] == checkpoint
        assert condition["pool_kind"] == plan["pool_kind"] == "independent"
        assert condition["model"] == plan["model"] == model
        assert condition["source"] == plan["args"]["source"] == "s"
        assert plan["args"]["alignment"] == str(tmp_path / "longmemeval_alignment.json")
        assert plan["args"]["pools_dir"] == str(tmp_path / "pools")
        assert condition["distractors"] == 2
        predictions = (condition_dir / "predictions.jsonl").read_text().splitlines()
        assert [json.loads(r)["question_id"] for r in predictions] == plan["question_ids"]
        assert plan["question_ids"] == [qid, "q_abs"]
    assert len(summarize(tmp_path / "output")["runs"]) == 2


def test_unknown_checkpoint_lists_available_pools(tmp_path, monkeypatch):
    write_fixture(tmp_path)
    with pytest.raises(ValueError, match="missing.*Available pools:.*mistral_7b_ft_icae"):
        run_cli(step1, tmp_path, monkeypatch, [], ckpt="missing")
    assert not (tmp_path / "output").exists()


def test_method_name_cannot_supply_a_checkpoint_pool(tmp_path, monkeypatch):
    write_question_pool(tmp_path, "sdcc", ["q"], {"q": {"question_type": "single-session-user"}})
    with pytest.raises(ValueError, match=r"tiny-sdcc.*Available pools: \['sdcc'\]"):
        run_cli(step1, tmp_path, monkeypatch, [])


def test_checkpoint_and_model_path_names():
    assert checkpoint_name("icae", "~/weights/training.step2.safetensors") == "training.step2"
    assert checkpoint_name("sdcc", "~/weights/ctxcomp-ratio=0.125") == "ctxcomp-ratio=0.125"
    assert model_name("~/models/Mistral-7B-Instruct-v0.2") == "Mistral-7B-Instruct-v0.2"


@pytest.mark.parametrize("name", ["", " ", ".", "..", "a/b", r"a\b"])
def test_identifiers_must_be_single_directory_names(name):
    with pytest.raises(ValueError, match="single nonempty"):
        validate_name(name)


def test_locomo_uses_one_history_and_native_category_scoring(tmp_path, monkeypatch):
    (tmp_path / "locomo10.json").write_text(
        json.dumps(
            [
                {
                    "sample_id": "c",
                    "conversation": {
                        "speaker_a": "A",
                        "speaker_b": "B",
                        "session_1_date_time": "April 1",
                        "session_1": [{"speaker": "A", "text": "Hi"}],
                    },
                    "qa": [
                        {"category": 2, "question": "When?", "answer": "April"},
                        {"category": 3, "question": "Which month?", "answer": "April; October"},
                        {"category": 5, "question": "Ignored"},
                    ],
                }
            ]
        )
    )
    backend = TinyBackend()
    monkeypatch.setattr(experiment, "load_backend", lambda *args: backend)
    native_prefill = Mock(wraps=experiment.prefill)
    monkeypatch.setattr(experiment, "prefill", native_prefill)
    run_cli(
        step3,
        tmp_path,
        monkeypatch,
        ["--benchmark", "locomo", "--gamma", "0", "1", "--m0", "256", "--demean-soft-values"],
    )
    assert backend.encoded == native_prefill.call_count == 1
    paths = list((tmp_path / "output").rglob("records.jsonl"))
    assert {path.parent.name for path in paths} == {"locomo_dall_full_g0", "locomo_dall_full_g1"}
    for path in paths:
        condition = json.loads(path.with_name("condition.json").read_text())
        assert (condition["source"], condition["distractors"]) == ("locomo", "all")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["metadata"]["category"] for r in rows] == [2, 3]
        assert all(r["m0"] == 256 and r["score"] == 1 for r in rows)


def test_generation_metrics_distinguish_terminal_eos_budget_and_repetition():
    empty = generation_metrics([2], "eos", "", "apples")
    assert empty["first_eos"] and empty["generated_tokens"] == 1
    assert not empty["template_refusal"] and not empty["budget_repetition"]
    repeated = generation_metrics([3, 4] * 20, "max_new_tokens", "red apples", "apples")
    assert repeated["budget_repetition"] and "contains_reference" not in repeated
    assert repeated["token_f1"] == pytest.approx(2 / 3)
    assert generation_metrics([1, 2], "eos", "No information available.", "x")["template_refusal"]
