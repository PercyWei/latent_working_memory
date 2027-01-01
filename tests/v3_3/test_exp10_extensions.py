from collections import Counter
import hashlib
from itertools import batched
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from benchmarks.longmemeval import judge
from latent_working_memory.v3_3.exploration.exp10_slot_retrieval import (
    _intervention,
    _length_windows,
    controlled_length,
    decode_batch_size,
    geometry,
    official_judge,
    position_curve,
    require_single_gpu,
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
