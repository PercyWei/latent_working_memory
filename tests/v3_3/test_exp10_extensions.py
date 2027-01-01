from collections import Counter
import hashlib
from itertools import batched
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from benchmarks.longbench_qa.data import LongBenchQASample
from benchmarks.longmemeval import judge
from latent_working_memory.v3_3.exploration.exp10_slot_retrieval import (
    _intervention,
    _length_windows,
    adaptive_budget,
    aligned,
    controlled_length,
    cross_family,
    decode_batch_size,
    geometry,
    longbench_cross,
    mech_repair,
    official_judge,
    position_curve,
    require_single_gpu,
    write_predictor,
)


@pytest.mark.parametrize("available,count", [(False, 1), (True, 0), (True, 1), (True, 2)])
def test_require_single_gpu(monkeypatch, available, count):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    if available and count == 1:
        assert require_single_gpu() == "3"
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
        assert require_single_gpu() == ""
    else:
        with pytest.raises(RuntimeError, match="one visible"):
            require_single_gpu()


def test_decode_batch_size():
    assert decode_batch_size("sdcc") == decode_batch_size("latentpress") == 32
    assert decode_batch_size("lclm") == 64
    assert decode_batch_size("lclm", 5) == 5
    with pytest.raises(ValueError):
        decode_batch_size("sdcc", 0)


def test_centered_spectrum():
    x = torch.tensor([[2, 0], [-2, 0], [0, 1], [0, -1]], dtype=torch.bfloat16) + 10
    expected = math.exp(-0.8 * math.log(0.8) - 0.2 * math.log(0.2))
    assert geometry.effective_rank(x) == pytest.approx(expected)
    assert geometry.common_mode_energy(x) == pytest.approx({"cm_top1": 0.8, "cm_top4": 1})
    for constant in (torch.zeros(3, 2), torch.full((7, 3), 0.1)):
        assert geometry.effective_rank(constant) == 0
        assert geometry.common_mode_energy(constant) == {"cm_top1": 0, "cm_top4": 0}


def test_block_and_slot_cosines():
    a = torch.tensor([[2.0, 0], [0, 1]])
    b = torch.tensor([[1.0, 0], [0, -3]])
    assert geometry.inter_block_cosine([a, -a, a]) == pytest.approx(-1 / 3)
    assert geometry.pair_alignment([b, a], [b, b], [1]) == pytest.approx(
        {"cos": 0, "norm_ratio": 3 / 4}
    )
    with pytest.raises(ValueError):
        geometry.pair_alignment([a], [b[:1]], [0])


def test_document_telemetry():
    x, y = torch.eye(2).split(1)
    g, local = [2 * x, -2 * x, y, -y], [x, -x, -y, y]
    metrics = geometry.document_telemetry(g, local, [0, 1], [4, 5, 2, 6], [3, 9, 11, 13])
    assert metrics == pytest.approx(
        {
            "ev_cos_GL": 1,
            "ev_norm_ratio_GL": 2,
            "bg_cos_GL": -1,
            "cm_top1_G": 0.8,
            "cm_top4_G": 1,
            "cm_top1_L": 0.5,
            "cm_top4_L": 1,
            "erank_G": geometry.effective_rank(torch.cat(g)),
            "erank_L": 2,
            "inter_block_cos_G": -1 / 3,
            "inter_block_cos_L": -1 / 3,
            "query_margin_G": 1,
            "query_margin_L": -3,
        }
    )


@pytest.fixture
def judge_api(monkeypatch, tmp_path):
    def complete(model, messages, provider=None, **options):
        answer = "yes" if "Model Response: blue\n" in messages[0]["content"] else "no"
        return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}

    api = Mock(side_effect=complete)
    monkeypatch.setattr(official_judge, "ROOT", tmp_path)
    monkeypatch.setattr(official_judge, "resolve_credentials", lambda provider: ("", "", None))
    monkeypatch.setattr(judge, "chat_completion", api)
    return api


def test_judge_cache_exact_keys_and_resume(tmp_path, judge_api):
    key = ("single-session-user", False, "Which color?", "blue", "blue")
    other = (*key[:-1], "blue ")
    guard = (key[0], True, *key[2:])
    labels = {key: True, other: False, guard: True}
    keys = [key, other, key, guard]
    assert official_judge.judge_cached(keys, concurrency=2, judge_provider="test") == (labels, 3)
    path = tmp_path / "official_judge/cache.jsonl"
    cached = path.read_text().splitlines()
    assert len(cached) == 3
    for line in cached:
        entry = json.loads(line)
        assert entry["model"] == "gpt-6-luna" and type(entry["label"]) is bool
        assert labels[tuple(entry["key"])] is entry["label"]
    assert official_judge.judge_cached(keys) == (labels, 0)
    assert judge_api.call_count == 3
    for call in judge_api.call_args_list:
        assert call.args[0] == "gpt-6-luna"
        assert call.kwargs == {
            "provider": "test",
            "reasoning_effort": "none",
            "temperature": 0,
            "max_completion_tokens": 10,
        }


def test_judge_errors_are_not_cached_or_exposed(judge_api, monkeypatch):
    keys = [("single-session-user", False, "Which color?", "blue", "blue")]
    with monkeypatch.context() as patch:
        patch.setattr(
            official_judge, "resolve_credentials", Mock(side_effect=ValueError("private"))
        )
        with pytest.raises(RuntimeError, match="credentials") as error:
            official_judge.judge_cached(keys)
        assert "private" not in str(error.value)
        judge_api.assert_not_called()
    with monkeypatch.context() as patch:
        patch.setattr(judge, "chat_completion", Mock(side_effect=ConnectionError("private")))
        with pytest.raises(RuntimeError, match="judge API failed") as error:
            official_judge.judge_cached(keys)
        assert "private" not in str(error.value)
    assert official_judge.judge_cached(keys) == ({keys[0]: True}, 1)


def test_judge_file_nested_and_blank(tmp_path, judge_api):
    details, out = tmp_path / "details.jsonl", tmp_path / "labels.json"
    sample = {"category": "single-session-user", "query": "Which color?", "reference": "blue"}
    answer = {"generation": {"GG": {"prediction": "blue"}}}
    blank = {"generation": {"LL": {"prediction": "  "}}}
    rows = [
        {"id": "a", "lengths": {"4096": answer, "8192": blank}},
        {"id": "b", "placements": {"7": answer}},
        {"id": "c", **answer},
    ]
    details.write_text("".join(json.dumps(sample | row) + "\n" for row in rows))
    result = official_judge.judge_file(details, out, concurrency=2)
    assert json.loads(out.read_text()) == result
    assert result["details_sha256"] == hashlib.sha256(details.read_bytes()).hexdigest()
    assert result["labels"] == {
        "a": {"lengths/4096/generation/GG": True, "lengths/8192/generation/LL": False},
        "b": {"placements/7/generation/GG": True},
        "c": {"generation/GG": True},
    }
    assert result["judge_model"] == "gpt-6-luna"
    assert result["n_unique"] == result["n_newly_judged"] == judge_api.call_count == 2
    assert result["n_errors"] == 0 and result["coverage"] == 1
    assert result["blank_responses"] == 1
    assert any("Model Response:   \n" in c.args[1][0]["content"] for c in judge_api.call_args_list)


@pytest.mark.parametrize(
    "placement,indices",
    [("early", (0, 1, 2, 4)), ("middle", (2, 4, 8, 16)), ("late", (2, 6, 14, 30))],
)
def test_nested_document(placement, indices):
    ids = list(range(32768))
    spec = {
        "target_start": 0,
        "background_starts": list(range(1024, 32768, 1024)),
        "placement": placement,
        "block_offset": 3,
    }
    previous = []
    for length, idx in zip(controlled_length.LENGTHS, indices, strict=True):
        tokens, layout = controlled_length.nested_document(ids, spec, length, -1)
        assert len(tokens) == length and tokens[-1] == -1 and tokens.count(-1) == 1
        assert sorted(layout["window_starts"]) == list(range(0, length, 1024))
        assert layout["evidence_window_idx"] == idx
        assert layout["evidence_center_block"] == idx * 4 + 3
        assert layout["evidence_block_indices"] == list(range(idx * 4, idx * 4 + 4))
        assert tokens[idx * 1024 : (idx + 1) * 1024] == ids[:1024]
        blocks = list(batched(tokens, 256))
        if length == 4096:
            core = blocks
        assert [blocks[i] for i in layout["core_block_indices"]] == core
        assert [b for b in blocks if b in set(previous)] == previous
        previous = blocks


def test_single_window_containment_and_disjointness():
    offsets = [(i, i + 1) for i in range(35 * 1024)]
    evidence = [(990, 1030), (1700, 1724)]
    spec = _length_windows.window_spec(offsets, evidence, "q")
    assert spec == _length_windows.window_spec(offsets, evidence, "q")
    start = spec["target_start"]
    assert start <= 990 and start + 1024 >= 1724
    assert spec["block_offset"] == (1009 - start) // 256
    assert len(set(spec["background_starts"])) == 31
    assert all(abs(start - b) >= 1024 for b in spec["background_starts"])
    assert _length_windows.window_spec(offsets, [(20, 21), (1044, 1045)], "q") is None
    assert _length_windows.window_spec(offsets[:32767], evidence, "q") is None
    with pytest.raises(ValueError, match="disjoint"):
        _length_windows.verify_windows(
            offsets, evidence, spec | {"background_starts": [start, *spec["background_starts"][1:]]}
        )
    with pytest.raises(ValueError, match="all annotated evidence"):
        _length_windows.verify_windows(offsets, [*evidence, (3100, 3220)], spec)
    with pytest.raises(ValueError, match="center block"):
        _length_windows.verify_windows(offsets, evidence, spec | {"block_offset": -1})


def test_fixed16_removes_distractors_before_top4():
    core = list(range(8)) + list(range(24, 32))
    outside = list(range(8, 24))
    ranks = {"G": outside + core, "L": outside + core[::-1], "B": outside + core}
    fixed = controlled_length.fixed16_pool(ranks, core)
    assert fixed == {"G": core, "L": core[::-1]}
    with pytest.raises(ValueError):
        controlled_length.fixed16_pool(ranks, core[1:] + core[1:2])
    trial = {"rank": ranks, "fixed16_pool": fixed, "evidence_block_indices": core[:4]}
    base = {"GG", "GL", "LG", "LL", "OG", "OL", "GG_fix", "GL_fix", "LG_fix", "LL_fix"}
    selected = _intervention.choices(trial)
    assert set(selected) == base | {"BG", "BL"}
    assert selected["GG"] == selected["GL"] == outside[:4]
    assert selected["GG_fix"] == selected["GL_fix"] == core[:4]
    assert selected["LG_fix"] == selected["LL_fix"] == core[-4:]
    ranks["N"] = core + outside
    selected = _intervention.choices(trial)
    assert set(selected) == base | {"NN", "ON"}
    assert selected["OG"] == selected["OL"] == selected["ON"] == core[:4]


def test_position_swap_preserves_all_windows_and_center():
    chunks = [[i] * 1024 for i in range(16)]
    baseline = [tuple(c) for c in chunks]
    baseline[-1] = (*baseline[-1][:-1], -1)
    assert position_curve.POSITIONS == (1, 4, 7, 11, 14)
    for position in position_curve.POSITIONS:
        tokens, layout = position_curve.position_document(chunks, position, 2, -1)
        windows = list(batched(tokens, 1024))
        assert Counter(windows) == Counter(baseline)
        assert windows[position] == baseline[1] and windows[1] == baseline[position]
        assert windows == [baseline[i] for i in layout["window_order"]]
        assert layout["evidence_center_block"] == position * 4 + 2
        assert layout["evidence_block_indices"] == list(range(position * 4, position * 4 + 4))
        other = position_curve.position_layout(layout["background_reference"], 2)
        assert other["window_order"][position] != 1
    assert chunks[-1][-1] == 15


def test_length_interactions_and_oracle():
    names = ("GG", "GL", "LG", "LL", "OG", "OL", "GG_fix", "GL_fix", "LG_fix", "LL_fix")
    trial = {
        "rank": {"G": [2, 0, 1, 3], "L": [0, 1, 3, 4]},
        "evidence_center_block": 2,
        "fixed16_pool": {"G": [0, 1, 3, 4], "L": [1, 2, 3, 4]},
        "generation": dict.fromkeys(names),
    }
    labels = {f"lengths/32768/generation/{k}": k in ("GG", "LL", "OL", "LG_fix") for k in names}
    metrics = controlled_length._measurements(trial, "32768", labels)
    assert metrics["Oracle Gap"] == 1
    assert metrics["Interaction"] == 2 and metrics["Fixed16 Interaction"] == -1
    assert metrics["R@4_G"] and not metrics["R@4_L"]
    assert metrics["fixed16_R@4_L"] and not metrics["fixed16_R@4_G"]
    at_4k = controlled_length._measurements(trial, "4096", None)
    assert at_4k["fixed16_R@4_G"] == at_4k["R@4_G"]


def test_existing_runs_share_labels_and_calibrate(tmp_path, judge_api):
    def jsonl(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    header = {"category": "single-session-user", "query": "Which color?", "reference": "blue"}
    responses = {"fine": "blue", "full": "red"}
    with pytest.raises(FileNotFoundError):
        official_judge.judge_existing()
    for name in official_judge.LME + official_judge.GUARDS:
        qid = "a_abs" if name in official_judge.GUARDS else "a"
        row = {
            **header,
            "id": qid,
            "generation": {k: {"prediction": v} for k, v in responses.items()},
        }
        jsonl(tmp_path / "eval" / name / "details.jsonl", [row])
        if qid == "a":
            jsonl(
                tmp_path / "budget" / name / "details.jsonl",
                [
                    {
                        "id": qid,
                        "reference": "blue",
                        "generation": {
                            "fine4": {"prediction": "red"},
                            "fine16": {"prediction": "blue"},
                        },
                    }
                ],
            )
    review = tmp_path / "review"
    jsonl(
        review / "inputs.jsonl",
        [
            {
                "item": i,
                "question": header["query"],
                "category": header["category"],
                "unanswerable": False,
                "reference": "blue",
                "response": response,
            }
            for i, response in enumerate(responses.values())
        ],
    )
    jsonl(
        review / "links.jsonl",
        [
            {"item": i, "run": official_judge.LME[0], "qid": "a", "method": name, "history": None}
            for i, name in enumerate(responses)
        ]
        + [{"item": 0, "run": "anchor", "history": {"model": "gpt-6-luna", "label": True}}],
    )
    jsonl(review / "local.jsonl", [{"item": 0, "label": True}, {"item": 1, "label": False}])
    jsonl(review / "mapping.jsonl", [{"card": 0, "items": [0, 1]}])
    jsonl(review / "labels.jsonl", [{"card": 0, "labels": "01"}])
    result = official_judge.judge_existing(anchors=review / "links.jsonl")
    assert result["n_unique"] == 4 and judge_api.call_count == 3
    assert len(result["runs"]) == 6
    assert result["calibration"]["local"]["kappa"] == 1
    assert result["calibration"]["blind"]["kappa"] == -1
    assert result["tests"] and all(t["p"] <= t["holm"] <= 1 for t in result["tests"])
    assert official_judge.judge_existing()["n_newly_judged"] == 0


def test_position_contrasts_pair_questions_before_averaging():
    values = {}
    for p in position_curve.POSITIONS:
        scores = {
            f"{s}/{m}": (p == 14 if s == "G" else True)
            for s in "GL"
            for m in position_curve.METRICS
        }
        for key in ("ev_cos_to_doc_mean", "query_ev_maxsim", "query_bg_median_maxsim"):
            scores.update({f"{key}_G": 0, f"{key}_L": 0})
        values[str(p)] = [scores, dict.fromkeys(scores, 0)]
    tests = position_curve.position_tests(["a", "b"], values)
    deltas = {(t["contrast"], t["metric"]): t["delta"] for t in tests}
    assert deltas["pos14-pos1", "G/hit4"] == 0.5
    assert deltas["pos7-edges", "G/hit4"] == -0.25
    assert deltas["L-G average", "hit4"] == pytest.approx(0.4)


def test_length_compare_checks_slots_and_exact_label_file(tmp_path, judge_api, monkeypatch):
    for module in (_intervention, controlled_length):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    root = tmp_path / "controlled_length"
    root.mkdir()
    spec = {
        "id": "a",
        "target_start": 0,
        "background_starts": list(range(1024, 32768, 1024)),
        "placement": "early",
        "block_offset": 0,
    }
    (root / "manifest.json").write_text(json.dumps({"n_questions": 1, "questions": [spec]}))
    labels = tmp_path / "judged"
    for method in ("sdcc", "lclm"):
        directory = root / method
        directory.mkdir()
        plan = {
            "method": method,
            "lengths": [4096, 32768],
            "question_ids": ["a"],
            "n_questions": 1,
            "factor": 8,
            "block_tokens": 256,
            "window_tokens": 1024,
            "k": 4,
        }
        row = {
            "id": "a",
            "spec": spec,
            "category": "single-session-user",
            "query": "Which color?",
            "reference": "blue",
            "lengths": {},
        }
        for length in plan["lengths"]:
            sources = "GLNB" if method == "lclm" else "GLB"
            trial = _length_windows.nested_layout(spec, length)
            rank = {s: list(range(length // 256)) for s in sources}
            core = trial["core_block_indices"]
            trial.update(
                {
                    "rank": rank,
                    "n_blocks": length // 256,
                    "memory_slots": length // 8,
                    "fixed16_pool": controlled_length.fixed16_pool(rank, core)
                    if length > 4096
                    else {},
                    "telemetry": {"ev_cos_GL": 0.9},
                }
            )
            trial["generation"] = {
                name: {
                    "prediction": "blue" if name == "OL" and length == 32768 else "red",
                    "blocks": blocks,
                    "slots": 128,
                    "token_f1": 0.0,
                }
                for name, blocks in _intervention.choices(trial).items()
            }
            row["lengths"][str(length)] = trial
        details = directory / "details.jsonl"
        details.write_text(json.dumps(row) + "\n")
        (directory / "plan.json").write_text(json.dumps(plan))
        (directory / "summary.json").write_text(
            json.dumps(controlled_length.summarize([row], plan))
        )
        official_judge.judge_file(details, labels / f"{method}.json")
    assert judge_api.call_count == 2
    assert len(controlled_length.compare()["tests"]) == 4
    report = controlled_length.compare(labels)
    assert report["lengths"]["sdcc"]["32768"]["Oracle Gap"] == 1
    slopes = [t for t in report["tests"] if t["contrast"] == "32K-4K"]
    assert len(slopes) == 14
    assert all(t["ci95"] == [1, 1] for t in slopes if t["metric"] == "Oracle Gap")
    details.write_text(json.dumps(row, separators=(",", ":")) + "\n")
    with pytest.raises(ValueError, match="mismatched judge"):
        controlled_length.compare(labels)
    row["lengths"]["4096"]["generation"]["GG"]["slots"] -= 1
    details.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="selection/readout"):
        controlled_length.compare()


def test_canonical_manifest_pilot_sessions_and_writer_alignment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data/benchmarks/longmemeval/longmemeval_s_cleaned.json"
    data.parent.mkdir(parents=True)
    records = []
    for i in range(56):
        session = "shared" if i in (24, 25) else f"s{i}"
        records.append(
            {
                "question_id": f"q{i}",
                "question": "Which color?",
                "answer": "blue",
                "question_type": _length_windows.PREFERRED[i % 5],
                "question_date": "2027",
                "answer_session_ids": [session],
                "haystack_session_ids": [session],
                "haystack_dates": ["2026"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "blue", "has_answer": True},
                        {"role": "assistant", "content": "x" * 33000},
                    ]
                ],
            }
        )
    data.write_text(json.dumps(records))
    root = _length_windows.ROOT
    pilot = root / "eval/pilot-sdcc8/plan.json"
    pilot.parent.mkdir(parents=True)
    pilot.write_text(json.dumps({"question_ids": [f"q{i}" for i in range(24)]}))

    def tokenize(text, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        return SimpleNamespace(
            input_ids=list(map(ord, text)), offset_mapping=[(i, i + 1) for i in range(len(text))]
        )

    loader = Mock(return_value=tokenize)
    monkeypatch.setattr(_length_windows.AutoTokenizer, "from_pretrained", loader)
    first = controlled_length.select_questions(tokenize, limit=2)
    assert controlled_length.select_questions(tokenize, limit=2) == first
    loader.assert_called_once()
    assert loader.call_args.kwargs == {"local_files_only": True}
    manifest = json.loads((root / "controlled_length/manifest.json").read_text())
    specs = manifest["questions"]
    assert manifest["contained"] == 32 and manifest["eligible"] == len(specs) == 31
    assert set(manifest["pilot_ids"]).isdisjoint(s["id"] for s in specs)
    assert len({s["answer_session_ids"][0] for s in specs}) == 31
    for category in _length_windows.PREFERRED:
        counts = Counter(s["placement"] for s in specs if s["category"] == category)
        assert len(counts) == 3 and max(counts.values()) - min(counts.values()) <= 1

    def different_writer(text, **kwargs):
        result = tokenize(text, **kwargs)
        result.offset_mapping[-1] = (0, 1)
        return result

    with pytest.raises(ValueError, match="differ from Qwen3"):
        controlled_length.select_questions(different_writer, limit=1)


def test_mech_repair_reference_mean_and_orthogonal_control():
    x = torch.tensor([[1.0, 2, 3], [5.0, 4, 1]])
    reference = torch.tensor([[2.0, 4, 6], [1.0, 3, 5], [6.0, 2, 4]])
    mu, rms = mech_repair.fit_ref_stats([reference[:1], reference[1:]])
    torch.testing.assert_close(mu, reference.mean(0))
    torch.testing.assert_close(rms, (reference - mu).square().mean().sqrt())
    shifted = mech_repair.apply_mean_shift(x, mu)
    torch.testing.assert_close(shifted.mean(0), mu)
    torch.testing.assert_close(shifted - mu, x - x.mean(0))
    ctrl = mech_repair.apply_random_shift(x, mu, "doc-1")
    assert torch.equal(ctrl, mech_repair.apply_random_shift(x, mu, "doc-1"))
    assert not torch.equal(ctrl, mech_repair.apply_random_shift(x, mu, "doc-2"))
    torch.testing.assert_close((ctrl - x).norm(dim=1), (shifted - x).norm(dim=1))
    torch.testing.assert_close(((ctrl - x) * (shifted - x)).sum(1), torch.zeros(2))
    assert torch.equal(x, mech_repair.apply_random_shift(x, x.mean(0), "doc-1"))


def test_mech_repair_pc4_and_affine_preserve_scale():
    axes = torch.diag(torch.arange(6, 0, -1, dtype=torch.float32))
    x = torch.cat((axes, -axes)) + 1
    mu = torch.arange(6, dtype=torch.float32)
    repaired = mech_repair.apply_pc_denoise(x, mu, 2.0)
    torch.testing.assert_close(repaired.mean(0), mu)
    torch.testing.assert_close((repaired - mu)[:, :4], torch.zeros(12, 4))
    assert (repaired - mu).square().mean().sqrt().item() == pytest.approx(2.0)
    local = 3 * x.flip(0) + mu
    affine = mech_repair.apply_block_affine(x, local)
    torch.testing.assert_close(affine.mean(0), local.mean(0))
    torch.testing.assert_close(affine - affine.mean(0), 3 * (x - x.mean(0)))
    assert torch.equal(mech_repair.apply_block_affine(x[:1], local[:1]), local[:1])


def test_mech_repair_ridge_fits_opposite_fold_without_leakage():
    x = torch.tensor([[1.0, 0], [-1.0, 0], [0, 1.0], [0, -1.0]])
    pairs = [(x, x * (i + 1) + i) for i in range(4)]
    before = dict(mech_repair.fit_predict_ridge(pairs))
    # XᵀX = 4 I，两折的 α 都为 4，故斜率恰为训练折平均斜率的一半。
    torch.testing.assert_close(before[0], 1.5 * x + 2)
    torch.testing.assert_close(before[1], x + 1)
    pairs[2] = (x, torch.full_like(x, 10000))
    after = dict(mech_repair.fit_predict_ridge(pairs))
    for i in (0, 2):
        assert torch.equal(before[i], after[i])
    assert not torch.equal(before[1], after[1])
    with pytest.raises(ValueError, match="at least two"):
        dict(mech_repair.fit_predict_ridge(pairs[:1]))


def test_cross_family_query_resolution_and_pisco_window_alignment():
    blocks = [
        torch.tensor([[1.0, 0.0], [-1.0, 1.0]]),
        torch.tensor([[0.8, 0.6]]),
        torch.tensor([[0.0, -1.0]]),
    ]
    mem, fine = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, -1.0]])
    ranks = cross_family.query_ranks(blocks, [(mem, fine)], [-fine])[0]
    assert ranks["mean"] == [1, 0, 2]
    assert ranks["mem"] == ranks["static"] == [0, 1, 2]
    assert ranks["fine"] == ranks["white"] == [2, 0, 1]

    # 两个整窗各 33 个原生 MEM，最后 5 个正文 token 单独写出两个槽。
    raw = torch.arange(68).reshape(-1, 1)
    aligned_slots = cross_family.align_pisco(raw, 261, 128, 4)
    assert aligned_slots.flatten().tolist() == [i for i in range(68) if i not in (32, 65)]
    assert torch.equal(cross_family.align_pisco(raw[:66], 261, 4096, 4), raw[:66])


def test_cross_family_mismatch_oracle_and_fixed_crossings():
    rows = [
        {"centers": [3, 3], "rank": {"fine": [0, 1, 2, 3], "random": [2, 3, 1, 0]}},
        {"centers": [2, 0], "rank": {"fine": [3, 1, 0, 2], "random": [3, 0, 2, 1]}},
    ]
    plan = {"k": 2, "window_cross": False, "decode": ["fine", "mismatch", "oracle", "full"]}
    first, second = cross_family.choices(rows, plan)
    assert first["mismatch"] == second["fine"] == [1, 3]
    assert second["mismatch"] == first["fine"] == [0, 1]
    assert first["oracle"] == [2, 3] and second["oracle"] == [0, 2]
    with pytest.raises(ValueError, match="mismatch"):
        cross_family.choices(rows[:1], plan)
    rank = {"G": [3, 1, 2, 0], "L": [2, 0, 3, 1], "B": [1, 0, 2, 3]}
    pair = cross_family.choices([{"rank": rank}], plan | {"window_cross": True})[0]
    assert pair["GG"] == pair["GL"] == [1, 3]
    assert pair["LG"] == pair["LL"] == [0, 2]
    assert pair["BG"] == pair["BL"] == [0, 1]


def test_cross_family_mistral_full_overflow_only():
    assert not cross_family.full_overflow(32000, 32768, True)
    assert cross_family.full_overflow(32001, 32768, True)
    assert not cross_family.full_overflow(32001, 131072, False)
    plan = {
        "method": "icae",
        "split": "lme",
        "mistral": True,
        "max_positions": 32768,
        "factor": 4,
        "block_tokens": 512,
        "k": 2,
        "decode": ["fine", "full"],
        "window_cross": False,
        "question_ids": ["q"],
    }
    row = {
        "id": "q",
        "doc": "q",
        "tokens": 512 * 250,
        "memory_slots": 32000,
        "n_blocks": 250,
        "rank": {"fine": list(range(250))},
        "centers": [0],
        "generation": {
            "fine": {"blocks": [0, 1], "prediction": "blue", "slots": 256, "token_f1": 1}
        },
        "skipped_window_overflow": True,
        "skipped_condition": "full",
        "full_reader_tokens": 32200,
    }
    summary = cross_family.summarize([row], plan)
    assert summary["skipped_window_overflow"] == 1
    assert summary["generation"]["fine"]["slots"] == 256
    assert summary["generation"]["full"] == {"n": 0}
    assert list(official_judge._predictions(row)) == [("generation/fine", "blue")]
    with pytest.raises(ValueError, match="conditions"):
        cross_family.summarize([row | {"generation": {}}], plan)
    with pytest.raises(ValueError, match="overflow"):
        cross_family.summarize([row | {"full_reader_tokens": 31999}], plan)


def test_adaptive_score_geometry_and_thresholds():
    # 第五大 z 恰对应“高于阈值的块数 > 4”，熵包括第 16 名以外的所有块。
    scores = [0.0] * 15 + [1.0] * 5
    stats = adaptive_budget.score_geometry(scores, temperature=1 / math.log(2))
    expected_entropy = (math.log(25) - 10 / 25 * math.log(2)) / math.log(20)
    assert stats == pytest.approx(
        {
            "z_tail": math.sqrt(3),
            "top1_top5_margin": 0,
            "norm_entropy": expected_entropy,
            "top4_mass_drop": 11 / 12,
        }
    )
    even = adaptive_budget.score_geometry([0.25] * 20)
    assert even == pytest.approx(
        {"z_tail": 0, "top1_top5_margin": 0, "norm_entropy": 1, "top4_mass_drop": 0}
    )
    sharp = adaptive_budget.score_geometry([1.0] * 4 + [0.0] * 16)
    features = [sharp, stats]
    thresholds = adaptive_budget.calibrate(features, 0.5)
    for policy, tau in thresholds.items():
        assert adaptive_budget.decisions(features, policy, tau) == [False, True]
        assert adaptive_budget.decisions([stats], policy, stats[policy]) == [False]
    with pytest.raises(ValueError, match="16 blocks"):
        adaptive_budget.score_geometry([0.5] * 15)
    with pytest.raises(ValueError, match="finite"):
        adaptive_budget.score_geometry([0.5] * 16 + [math.nan])


def test_adaptive_equal_slot_random():
    expand = [True, False, False, True, False, True]
    extra = [384, 384, 384, 360, 360, 375]
    short, long = [0, 1, 0, 0, 1, 1], [1, 0, 1, 1, 0, 0]
    expected = adaptive_budget.equal_slot_random(expand, extra, short, long)
    # 3 × 2 种同层置换等可能，单例层始终扩容。
    draws = [{i, j, 5} for i in (0, 1, 2) for j in (3, 4)]
    assert all(sum(extra[i] for i in draw) == 384 + 360 + 375 for draw in draws)
    assert expected == pytest.approx(
        [sum(long[i] if i in draw else short[i] for draw in draws) / len(draws) for i in range(6)]
    )
    with pytest.raises(ValueError, match="more slots"):
        adaptive_budget.equal_slot_random([True], [0], [0], [1])


def test_adaptive_verify_full_scores():
    row = {"id": "q", "doc": "d"}
    source = row | {"n_blocks": 20, "rank": {"fine": list(range(8))}}
    budget = row | {"rank": {"fine": list(range(16))}}
    scores = [0.5] * 20
    adaptive_budget.verify_scores(row | {"fine_scores": scores}, source, budget)
    for values in (scores[:16], scores[:-1] + [1], scores[:10] + [0] + scores[11:]):
        with pytest.raises(ValueError, match="rankings"):
            adaptive_budget.verify_scores(row | {"fine_scores": values}, source, budget)


def test_adaptive_uses_exact_judge_predictions(tmp_path, monkeypatch, judge_api):
    monkeypatch.setattr(adaptive_budget, "ROOT", tmp_path)
    name = official_judge.LME[0]
    base = {
        "q": {
            "id": "q",
            "query": "Which color?",
            "reference": "blue",
            "category": "single-session-user",
            "generation": {"fine": {"prediction": "red"}},
        }
    }
    rows = [
        {
            "id": "q",
            "reference": "blue",
            "generation": {"fine4": {"prediction": "red"}, "fine16": {"prediction": "blue"}},
        }
    ]
    for stage, row in (("eval", base["q"]), ("budget", rows[0])):
        directory = tmp_path / stage / name
        directory.mkdir(parents=True)
        (directory / "details.jsonl").write_text(json.dumps(row) + "\n")
    official_judge.judge_existing(allow_missing=True)
    judge_api.reset_mock()
    assert adaptive_budget._labels(name, base, rows, None) == (
        "gpt-6-luna",
        {"fine4": [False], "fine16": [True]},
    )
    rows[0]["generation"]["fine16"]["prediction"] = "blue "
    with pytest.raises(ValueError, match="missing official judgment"):
        adaptive_budget._labels(name, base, rows, None)
    judge_api.assert_not_called()


@pytest.mark.parametrize("factor,slots", [(4, 64), (8, 32), (16, 16)])
def test_aligned_pooling_boundaries(factor, slots):
    for left in (False, True):
        assert aligned.pooling_layout(512, factor, left) == ([256, 256], [slots, slots])
        sizes, counts = aligned.pooling_layout(513, factor, left)
        assert sizes == ([257 - factor, 256, factor] if left else [256, 256, 1])
        assert counts == [slots, slots, 1]
        for n in range(1, 3 * 256):
            sizes, counts = aligned.pooling_layout(n, factor, left)
            assert sum(sizes) == n and sum(counts) == math.ceil(n / factor)
            assert all(c == slots for c in counts[:-1])
            for width in (1, 4, 16, 64):
                assert [math.ceil(sum(part) / factor) for part in batched(sizes, width)] == [
                    sum(part) for part in batched(counts, width)
                ]
    with pytest.raises(ValueError, match="factor"):
        aligned.pooling_layout(256, 3, False)


@pytest.mark.parametrize("method", ["sdcc", "lclm"])
def test_longbench_cross_official_score_and_overflows(method):
    plan = {"method": method, "encoder_limit": 32768, "reader_limit": 8192, "k": 8}
    rows = []
    for tokens in (32767, 32768, 32769):
        q = LongBenchQASample(
            str(tokens),
            str(tokens),
            "hotpotqa",
            "multi_doc_qa",
            f"context {tokens}",
            "Where?",
            ("NYC", "New York"),
            tokens,
        )
        length = tokens + (method == "sdcc")
        n = math.ceil(length / 256)
        skip = length > 32768
        names = longbench_cross.conditions(method, skip)
        assert {"LL", "BL", "RL"} <= set(names)
        assert ("NN" in names) == (method == "lclm")
        assert (set(names) & {"GL", "LG", "GG", "BG"}) == (
            set() if skip else {"GL", "LG", "GG", "BG"}
        )
        row = {
            "id": q.id,
            "doc": q.document_id,
            "subset": q.dataset,
            "query": q.question,
            "references": list(q.references),
            "tokens": tokens,
            "n_blocks": n,
            "memory_slots": math.ceil(length / 8),
            "full_reader_tokens": math.ceil(length / 8) + 100,
            "skipped_global_overflow": skip,
            "skipped_full_overflow": False,
            "rank": {name[0]: list(range(n)) for name in names},
            "generation": {
                name: {
                    "blocks": list(range(8)),
                    "slots": 256,
                    "prediction": "The NEW York!",
                    "f1": 1,
                }
                for name in names
            },
        }
        row["generation"]["full"] = {
            "blocks": None,
            "slots": row["memory_slots"],
            "prediction": "new",
            "f1": 2 / 3,
        }
        longbench_cross.verify(row, q, plan)
        with pytest.raises(ValueError, match="overflow"):
            longbench_cross.verify(row | {"skipped_global_overflow": not skip}, q, plan)
        rows.append(row)
    summary = longbench_cross.summarize(rows)["pooled"]
    assert summary["n_total"] == 3 and summary["n_paired"] == (1 if method == "sdcc" else 2)
    for t in longbench_cross.contrasts(rows, method):
        if t["contrast"] == "LL-full":
            assert t["n_paired"] == 3 and t["delta"] == pytest.approx(1 / 3)
        else:
            assert t["n_paired"] == summary["n_paired"] and t["delta"] == 0
    row["generation"]["LL"]["f1"] = 0
    with pytest.raises(ValueError, match="official F1"):
        longbench_cross.verify(row, q, plan)


def test_write_predictor_geometry_and_nonmonotone_thresholds():
    x, y = torch.eye(2, dtype=torch.bfloat16).split(1)
    a, b = torch.cat((x, y)), torch.cat((y, x))
    stats = write_predictor.window_metrics([b, 3 * b], [a, a])
    assert stats["drift_slot"] == pytest.approx(1)
    assert stats["drift_block"] == pytest.approx(0, abs=1e-6)
    assert stats["norm_ratio_vs_min"] == pytest.approx(2)
    assert stats["pos_norm_cv"] == pytest.approx(0.5)
    assert stats["pos_cos_std"] == pytest.approx(0, abs=1e-6)
    assert stats["inter_block_cos"] == pytest.approx(1)
    assert stats["erank"] == pytest.approx(geometry.effective_rank(torch.cat([b, 3 * b])))
    assert stats["cm_top4"] == pytest.approx(1)
    tilted = write_predictor.window_metrics([x, -3 * x], [x, x])
    assert tilted["pos_cos_std"] == tilted["drift_block"] == 1
    assert tilted["cm_top1"] == tilted["erank"] == 1
    assert write_predictor.safe_windows({256: 0, 512: 0.2, 1024: 0.1, 2048: 0.3}) == {
        "0.05": 256,
        "0.10": 1024,
        "0.15": 1024,
        "0.20": 1024,
        "0.30": 2048,
    }
    with pytest.raises(ValueError, match="aligned"):
        write_predictor.window_metrics([x, y], [x])


def test_adaptive_labels_require_paired_official_answers(tmp_path, judge_api, monkeypatch):
    monkeypatch.setattr(adaptive_budget, "ROOT", tmp_path)
    name = "lme-sdcc8-block"
    base = {"q": {"category": "single-session-user", "query": "Which color?", "reference": "blue"}}
    rows = [
        {
            "id": "q",
            "generation": {"fine4": {"prediction": "blue"}, "fine16": {"prediction": "red"}},
        }
    ]
    path = tmp_path / "report/official_judge_existing.json"
    path.parent.mkdir()
    report = {
        "judge_model": "gpt-6-luna",
        "judge_options": official_judge.JUDGE_OPTIONS,
        "coverage": 1,
        "n_errors": 0,
        "runs": {f"budget/{name}": {"n": 1, "rates": {"fine4": 1, "fine16": 0}}},
    }
    path.write_text(json.dumps(report))
    review = tmp_path / "budget/review/labels.json"
    review.parent.mkdir(parents=True)
    review.write_text(json.dumps({name: {"q": {"fine4": False, "fine16": False}}}))
    assert adaptive_budget._labels(name, base, rows, None) == (
        "local_review",
        {"fine4": [False], "fine16": [False]},
    )
    official_judge.judge_cached(
        [("single-session-user", False, "Which color?", "blue", x) for x in ("blue", "red")]
    )
    assert adaptive_budget._labels(name, base, rows, None) == (
        "gpt-6-luna",
        {"fine4": [True], "fine16": [False]},
    )
    rows[0]["generation"]["fine16"]["prediction"] = "Red"
    with pytest.raises(ValueError, match="missing official judgment"):
        adaptive_budget._labels(name, base, rows, path)
    assert judge_api.call_count == 2


def test_predictor_correlates_matching_windows_and_separate_endpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(write_predictor, "ROOT", tmp_path)
    runs = {}
    for method, factor, names, drift in (
        ("sdcc", 8, ["w1", "w4", "G"], 0.1),
        ("pisco", 4, ["L", "G"], 0.25),
    ):
        plan = {"method": method, "factor": factor, "k": 4, "split": "locomo"}
        if method == "sdcc":
            directory = tmp_path / "aligned/locomo-sdcc8-native"
            windows = [256, 1024, 16384]
        else:
            directory = tmp_path / "cross_family/run"
            plan.update(window_cross=True, windows={"L": 128, "G": 4096})
            windows = [128, 4096]
        directory.mkdir(parents=True)
        (directory / "plan.json").write_text(json.dumps(plan))
        summary = {
            "n": 1540,
            "retrieval": {k: {"recall4": 1 - (drift if i else 0)} for i, k in enumerate(names)},
            "generation": {"LL": {"f1": 1}, "GG": {"f1": 1 - drift}},
        }
        (directory / "summary.json").write_text(json.dumps(summary))
        runs[f"{method}{factor}"] = {
            "windows": {str(w): {"drift_block": drift if i else 0} for i, w in enumerate(windows)}
        }
    result = write_predictor._downstream(runs)
    assert [r["window"] for r in result["matched_windows"]] == [256, 1024, 128, 4096]
    assert [r["downstream_window"] for r in result["endpoints"]] == ["global", 4096]
    assert all(v == pytest.approx(1) for v in result["pearson"].values())


def test_slow_icae_bounds_monotonic_with_and_without_bos():
    class FakeSlowTok:
        def __init__(self, bos_token_id):
            self.bos_token_id = bos_token_id

        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(ord("a") + (i % 26)) for i in ids)

    text = "x" * 20
    native = list(range(12))
    # Without BOS: 12 tokens, width=5 -> 3 chunks
    b_nobos = cross_family._slow_icae_bounds(FakeSlowTok(None), native, native, text, 5)
    assert len(b_nobos) == 4
    assert b_nobos[0] == 0 and b_nobos[-1] == len(text)
    assert all(a < b for a, b in zip(b_nobos, b_nobos[1:]))
    assert b_nobos == [0, 5, 10, 20]
    # With BOS: 13 tokens, width=5 -> 3 chunks, body_offset=1
    b_bos = cross_family._slow_icae_bounds(FakeSlowTok(99), native, [99, *native], text, 5)
    assert len(b_bos) == 4
    assert b_bos[0] == 0 and b_bos[-1] == len(text)
    assert all(a < b for a, b in zip(b_bos, b_bos[1:]))
    assert b_bos == [0, 4, 9, 20]
