"""诊断子集在原生两种日期轴上的抽样与会话级对齐。"""

from collections import Counter
import copy
import json
import sys

import pytest

from benchmarks.longmemeval.data import QUESTION_TYPES, format_history, load_longmemeval
from latent_working_memory.v3_3.exploration.build_subset import (
    _pair_sessions,
    assemble_sessions,
    build_subset,
    main,
)


MISTRAL = "mistral_7b_ft_icae"
QWEN = "qwen3-4b-instruct-2507_finetune-e2_mem128-cr4"
SDCC = "ctxcomp-semi-dynamic-mean_pooling-doclen=1200to64-ratios=0.5_0.03125"


def row(qid, kind, sessions, answer_ids):
    return {
        "question_id": qid, "question_type": kind,
        "question": "Which detail?", "answer": "detail", "question_date": "2023/04/11",
        "haystack_dates": [date for _, date, _ in sessions],
        "haystack_session_ids": [sid for sid, _, _ in sessions],
        "haystack_sessions": [[{"role": "user", "content": text}] for _, _, text in sessions],
        "answer_session_ids": answer_ids,
    }


def write_rows(path, rows):
    path.write_text(json.dumps(rows), encoding="utf-8")


@pytest.fixture
def scored_benchmark(tmp_path):
    counts = {
        SDCC: [40, 20, 15, 10, 8, 7], MISTRAL: [20, 30, 4, 36, 10, 20],
        QWEN: [10, 30, 35, 20, 20, 12],
    }
    oracle, full = [], []
    labels = {checkpoint: [] for checkpoint in counts}
    pools = {checkpoint: set() for checkpoint in counts}
    for t, kind in enumerate(QUESTION_TYPES):
        for i in range(45):
            guard = i >= 40
            qid = f"{t}.{i}" + ("_abs" if guard else "")
            core = ("core", "2023/04/10", f"The detail for {qid}.")
            earlier = ("background", "2023/04/09", "An unrelated conversation.")
            ids = [] if guard else ["core"]
            oracle.append(row(qid, kind, [core], ids))
            full.append(row(qid, kind, [core, earlier], ids))
            for checkpoint in labels:
                correct = i < counts[checkpoint][t]
                if correct:
                    pools[checkpoint].add(qid)
                labels[checkpoint].append({
                    "question_id": qid,
                    "metadata": {"question_date": "2023/04/11"},
                    "autoeval_label": {"label": correct or guard},
                })
    write_rows(tmp_path / "longmemeval_oracle.json", oracle)
    write_rows(tmp_path / "longmemeval_s_cleaned.json", list(reversed(full)))
    paths = {k: tmp_path / "eval" / k / "run=oracle" / "details.jsonl" for k in labels}
    for k, rows in labels.items():
        paths[k].parent.mkdir(parents=True)
        paths[k].write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)), encoding="utf-8")
    return paths, pools


def test_independent_strata_shared_guards_and_deterministic_manifest(tmp_path, scored_benchmark):
    paths, pools = scored_benchmark
    manifest = build_subset(tmp_path, paths)
    assert manifest == build_subset(tmp_path, dict(reversed(paths.items())))
    assert set(manifest["intersection"]) == pools[SDCC] & pools[MISTRAL] & pools[QWEN]
    for checkpoint, quotas in ((SDCC, [32, 16, 12, 8, 6, 6]), (MISTRAL, [13, 20, 3, 24, 7, 13])):
        sampled = manifest["answerable"][checkpoint]
        assert len(set(sampled)) == len(sampled) == 80
        assert set(sampled) <= pools[checkpoint]
        assert Counter(manifest["questions"][q]["question_type"] for q in sampled) == dict(
            zip(QUESTION_TYPES, quotas, strict=True)
        )
    assert manifest["guard_pool_size"] == 30
    assert len(set(manifest["guards"])) == len(manifest["guards"]) == 20
    assert all("_abs" in q for q in manifest["guards"])
    assert "An unrelated conversation" not in json.dumps(manifest)
    assert manifest["date_audit"] == {
        "questions": 270, "core_sessions": 270, "changed_question_dates": 0,
        "changed_core_dates": 0, "changed_core_order_questions": 0,
    }
    paths[SDCC].write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="missing Oracle judgments"):
        build_subset(tmp_path, paths)


def test_append_via_cli_preserves_existing_pools_and_adds_only_new_questions(
    tmp_path, scored_benchmark, monkeypatch,
):
    paths, pools = scored_benchmark
    expected = build_subset(tmp_path, paths)
    output = tmp_path / "subset.json"
    cli = ["build_subset", "--benchmark-data", str(tmp_path), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", [*cli, "--oracle-details", f"{SDCC}={paths[SDCC]}"])
    main()
    original = json.loads(output.read_text())
    assert original["intersection"] == sorted(pools[SDCC])
    assert original["details"] == {SDCC: str(paths[SDCC])}

    # 已有题的排序和配对来自落盘清单，追加时即使原裁判文件离线也应保留。
    original["guards"].reverse()
    original["answerable"][SDCC].reverse()
    old_qid = original["guards"][0]
    original["questions"][old_qid]["question_dates"]["s"] = "2023/04/12"
    write_rows(output, original)
    paths[SDCC].unlink()
    monkeypatch.setattr(sys, "argv", [
        *cli, "--append", "--oracle-details", str(paths[MISTRAL]),
        "--oracle-details", f"{QWEN}={paths[QWEN]}",
    ])
    main()
    appended = json.loads(output.read_text())
    assert appended["guards"] == original["guards"]
    for field in ("details", "strata", "answerable"):
        assert appended[field][SDCC] == original[field][SDCC]
        for checkpoint in (MISTRAL, QWEN):
            assert appended[field][checkpoint] == expected[field][checkpoint]
    assert appended["intersection"] == expected["intersection"]
    assert appended["date_audit"] == original["date_audit"]
    assert appended["questions"] == expected["questions"] | original["questions"]


def test_rejects_duplicate_names_and_mismatched_append_metadata(
    tmp_path, scored_benchmark, monkeypatch, capsys,
):
    paths, _ = scored_benchmark
    output = tmp_path / "subset.json"
    cli = ["build_subset", "--benchmark-data", str(tmp_path), "--output", str(output)]
    inferred = ["--oracle-details", str(paths[SDCC])]
    monkeypatch.setattr(sys, "argv", [*cli, *inferred, "--oracle-details", f"{SDCC}={paths[QWEN]}"])
    with pytest.raises(SystemExit):
        main()
    assert f"duplicate checkpoint in --oracle-details: {SDCC}" in capsys.readouterr().err
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", [*cli, *inferred])
    main()
    saved = output.read_bytes()
    monkeypatch.setattr(sys, "argv", [*cli, "--append", *inferred])
    with pytest.raises(ValueError, match="already in subset"):
        main()
    assert output.read_bytes() == saved
    existing = json.loads(saved)
    for key, wrong in (("seed", 999), ("benchmark_data", "/different"), ("guard_pool_size", 0)):
        with pytest.raises(ValueError, match=key):
            build_subset(tmp_path, {QWEN: paths[QWEN]}, existing=existing | {key: wrong})
    with pytest.raises(ValueError, match="at least one"):
        build_subset(tmp_path, {})


@pytest.mark.parametrize("qid", ["example", "example_abs"])
def test_source_dates_and_decoy_matching(tmp_path, qid):
    a = ("a", "2023/05/01", "Text A")
    b = ("b", "2023/05/02", "Text B")
    ids = ["a", "b"] if "_abs" not in qid else []
    oracle = row(qid, "multi-session", [b, a], ids)
    full = row(qid, "multi-session", [
        ("b", "2023/05/01", "Text B"), ("x", "2023/05/01", "Text X"),
        ("a", "2023/05/04", "Text A"), ("x", "2023/05/03", "Text X2"),
    ], list(reversed(ids)))
    full["question_date"] = "2023/05/07"
    full["haystack_sessions"][2][0]["has_answer"] = True
    write_rows(tmp_path / "longmemeval_oracle.json", [oracle])
    write_rows(tmp_path / "longmemeval_s_cleaned.json", [full])
    (o,) = load_longmemeval("longmemeval_oracle", tmp_path)
    (s,) = load_longmemeval("longmemeval_s_cleaned", tmp_path)
    entry = _pair_sessions(oracle, full, 123)
    assert entry["core"] == [3, 0] and set(entry["distractors"]) == {1, 2}
    assert [d["s_index"] for d in entry["core_date_changes"]] == [3, 0]
    assert assemble_sessions(o, s, entry, distractors=0, source="oracle") == (o.input, (3, 0))
    assert assemble_sessions(o, s, entry, "all") == (s.input, (0, 1, 2, 3))
    mixed, order = assemble_sessions(o, s, entry, "all", source="oracle")
    assert mixed.question_date == o.input.question_date
    assert order == (3, 1, 2, 0)
    assert tuple(mixed.sessions[i] for i, j in enumerate(order) if j in entry["core"]) == (
        o.input.sessions
    )
    with pytest.raises(ValueError, match="single-session"):
        assemble_sessions(o, s, entry, 2, "front")


def test_oracle_source_keeps_s_interleaved_slot_positions_across_different_days(tmp_path):
    core = ("c", "2023/05/28", "Core event")
    full_sessions = [
        ("d0", "2023/05/24 01:00", "Early distractor"),
        ("c", "2023/05/24 12:00", "Core event"),
        ("d1", "2023/05/24 22:00", "Late distractor"),
    ]
    oracle = row("q", "temporal-reasoning", [core], ["c"])
    full = row("q", "temporal-reasoning", full_sessions, ["c"])
    write_rows(tmp_path / "longmemeval_oracle.json", [oracle])
    write_rows(tmp_path / "longmemeval_s_cleaned.json", [full])
    (o,) = load_longmemeval("longmemeval_oracle", tmp_path)
    (s,) = load_longmemeval("longmemeval_s_cleaned", tmp_path)
    entry = _pair_sessions(oracle, full, 7)
    _, order = assemble_sessions(o, s, entry, "all", source="oracle")
    assert order == (0, 1, 2)


def test_nested_distractors_stable_equal_dates_and_position_controls(tmp_path):
    core = ("c", "2020/01/01", "Core")
    original = [
        (str(i), "2020/01/01", f"Distractor {i}") for i in range(40)
    ]
    original.insert(15, core)
    oracle = row("q", "single-session-assistant", [core], ["c"])
    full = row("q", "single-session-assistant", original, ["c"])
    write_rows(tmp_path / "longmemeval_oracle.json", [oracle])
    write_rows(tmp_path / "longmemeval_s_cleaned.json", [full])
    (o,) = load_longmemeval("longmemeval_oracle", tmp_path)
    (s,) = load_longmemeval("longmemeval_s_cleaned", tmp_path)
    entry = _pair_sessions(oracle, full, 41)
    assert entry == _pair_sessions(oracle, full, 41)
    assert entry["distractors"] != _pair_sessions(oracle, full, 42)["distractors"]
    previous = set()
    for distractors in (0, 2, 4, 8, 16, 32, "all"):
        n = 40 if distractors == "all" else distractors
        history, order = assemble_sessions(o, s, entry, distractors)
        assert set(order) == {15, *entry["distractors"][:n]}
        assert set(order) > previous
        assert order == tuple(sorted(order))
        assert history.sessions == tuple(s.input.sessions[i] for i in order)
        previous = set(order)
    assert format_history(history) == format_history(s.input)
    for position, index in (("front", 0), ("middle", 2), ("back", 4)):
        _, indices = assemble_sessions(o, s, entry, 4, position)
        assert indices[index] == 15
        assert [i for i in indices if i != 15] == sorted(entry["distractors"][:4])


def test_uses_date_to_disambiguate_and_rejects_missing_or_ambiguous_sessions():
    core = ("x", "2020/01/01", "Same text")
    alternate = ("x", "2020/01/02", "Same text")
    oracle = row("q", "knowledge-update", [core], ["x"])
    full = row("q", "knowledge-update", [alternate, core], ["x"])
    assert _pair_sessions(oracle, full, 0)["core"] == [0]
    full["haystack_dates"][0] = core[1]
    with pytest.raises(ValueError, match="ambiguous"):
        _pair_sessions(oracle, full, 0)
    mismatch = copy.deepcopy(oracle)
    mismatch["haystack_sessions"][0][0]["content"] += "!"
    with pytest.raises(ValueError, match="missing"):
        _pair_sessions(oracle, mismatch, 0)


def test_identical_oracle_dates_preserve_tied_core_order(tmp_path):
    a, b = ("a", "2020/01/01", "A"), ("b", "2020/01/01", "B")
    o_row = row("q", "multi-session", [a, b], ["b", "a"])
    s_row = row("q", "multi-session", [b, ("c", a[1], "C"), a], ["a", "b"])
    write_rows(tmp_path / "longmemeval_oracle.json", [o_row])
    write_rows(tmp_path / "longmemeval_s_cleaned.json", [s_row])
    (o,) = load_longmemeval("longmemeval_oracle", tmp_path)
    (s,) = load_longmemeval("longmemeval_s_cleaned", tmp_path)
    entry = _pair_sessions(o_row, s_row, 1)
    assert assemble_sessions(o, s, entry, 0, source="oracle")[0] == o.input
    assert assemble_sessions(o, s, entry, "all", source="oracle")[1] == (2, 1, 0)
    assert assemble_sessions(o, s, entry, "all")[0] == s.input
