"""LongMemEval 全量会话对齐、独立与共同题池及实验读取契约。"""

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random

import pytest

from benchmarks.longmemeval.data import (
    LONGMEMEVAL_FILES, QUESTION_TYPES, format_history, load_longmemeval,
)
from latent_working_memory.v3_3.exploration import (
    DEFAULT_ALIGNMENT,
    DEFAULT_POOLS_DIR,
    DiagnosticParser,
    checkpoint_name,
    diagnostic_settings,
    diagnostic_variants,
    load_question_pool,
    longmemeval_pool_bucket,
    longmemeval_run_dir,
    pool_path,
)
from latent_working_memory.v3_3.exploration.build_subset import (
    _pair_sessions,
    assemble_sessions,
    build_alignment,
    build_common_pool,
    build_pool,
    longmemeval_fingerprints,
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


def write_question_pool(directory, pool_name, answerable, questions, guards=(), pool_kind="independent"):
    """为小模型实验写入共享对齐文件和指定题池。"""
    alignment = directory / "longmemeval_alignment.json"
    pools_dir = directory / "pools"
    pools_dir.mkdir(exist_ok=True)
    metadata = {
        "seed": 42,
        "data_fingerprints": {"longmemeval_oracle": "a" * 64, "longmemeval_s_cleaned": "b" * 64},
    }
    write_rows(alignment, {
        **metadata, "guard_pool_size": sum("_abs" in qid for qid in questions),
        "date_audit": {}, "questions": questions,
    })
    counts = Counter(questions[qid]["question_type"] for qid in answerable)
    write_rows(pools_dir / f"{pool_name}.json", {
        **metadata, "pool_name": pool_name, "pool_kind": pool_kind,
        "checkpoint": pool_name if pool_kind == "independent" else None,
        "answerable": list(answerable), "guards": list(guards), "guard_count": len(guards),
        "answerable_count": len(answerable), "strata": {"pool": counts, "selected": counts},
        "oracle_details": "/other-machine/details.jsonl" if pool_kind == "independent" else None,
    })
    return alignment, pools_dir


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


def test_alignment_covers_entire_benchmark_and_fingerprints_raw_bytes(tmp_path, scored_benchmark):
    fingerprints = {
        name: hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()
        for name, filename in LONGMEMEVAL_FILES.items()
    }
    assert longmemeval_fingerprints(tmp_path) == fingerprints
    alignment = build_alignment(tmp_path)
    assert alignment == build_alignment(str(tmp_path))
    assert set(alignment) == {
        "seed", "data_fingerprints", "guard_pool_size", "date_audit", "questions",
    }
    assert alignment["seed"] == 42
    assert alignment["data_fingerprints"] == fingerprints
    assert alignment["guard_pool_size"] == 30
    oracle = json.loads((tmp_path / "longmemeval_oracle.json").read_text())
    assert list(alignment["questions"]) == sorted(r["question_id"] for r in oracle)
    assert all(entry["core"] == [1] and entry["distractors"] == [0]
               for entry in alignment["questions"].values())
    assert "An unrelated conversation" not in json.dumps(alignment)
    assert alignment["date_audit"] == {
        "questions": 270, "core_sessions": 270, "changed_question_dates": 0,
        "changed_core_dates": 0, "changed_core_order_questions": 0,
    }


def test_pool_samples_each_checkpoint_independently(tmp_path, scored_benchmark):
    paths, correct = scored_benchmark
    alignment = build_alignment(tmp_path)
    types = {qid: entry["question_type"] for qid, entry in alignment["questions"].items()}
    abstentions = sorted(qid for qid in types if "_abs" in qid)
    guards = sorted(random.Random("42/guards").sample(abstentions, 20))
    for checkpoint, quotas in ((SDCC, [32, 16, 12, 8, 6, 6]), (MISTRAL, [13, 20, 3, 24, 7, 13])):
        pool = build_pool(tmp_path, checkpoint, paths[checkpoint])
        selected = pool["answerable"]
        assert len(selected) == 80 and selected == sorted(set(selected))
        assert set(selected) <= correct[checkpoint]
        assert Counter(types[q] for q in selected) == dict(zip(QUESTION_TYPES, quotas, strict=True))
        expected = []
        for kind, count in zip(QUESTION_TYPES, quotas, strict=True):
            candidates = sorted(q for q in correct[checkpoint] if types[q] == kind)
            expected.extend(random.Random(f"42/{checkpoint}/{kind}").sample(candidates, count))
        assert selected == sorted(expected)
        assert pool == {
            "pool_name": checkpoint, "pool_kind": "independent",
            "checkpoint": checkpoint, "seed": 42, "data_fingerprints": alignment["data_fingerprints"],
            "answerable_count": 80, "answerable": selected,
            "guard_count": 20, "guards": guards,
            "strata": {
                "pool": dict(Counter(types[q] for q in correct[checkpoint])),
                "selected": dict(zip(QUESTION_TYPES, quotas, strict=True)),
            },
            "oracle_details": str(paths[checkpoint].resolve()),
        }


def test_fixed_seed_preserves_guard_and_checkpoint_samples(tmp_path, scored_benchmark):
    paths, _ = scored_benchmark
    pool = build_pool(tmp_path, SDCC, paths[SDCC], seed=123, answerable_count=8, guard_count=5)
    assert pool["guards"] == [
        "0.44_abs", "1.43_abs", "2.41_abs", "4.41_abs", "4.44_abs",
    ]
    assert pool["answerable_count"] == 8
    assert pool["answerable"] == ["0.32", "0.36", "0.4", "1.11", "1.6", "2.1", "3.8", "4.0"]


def test_common_pool_samples_all_non_abstentions_by_type(tmp_path, scored_benchmark):
    alignment = build_alignment(tmp_path)
    questions = alignment["questions"]
    abstentions = sorted(q for q in questions if "_abs" in q)
    pool = build_common_pool(tmp_path)
    assert pool == {
        "pool_name": "common-a120-g30", "pool_kind": "common", "checkpoint": None,
        "seed": 42, "data_fingerprints": alignment["data_fingerprints"],
        "answerable_count": 120, "guard_count": 30,
        "strata": {"pool": dict.fromkeys(QUESTION_TYPES, 40), "selected": dict.fromkeys(QUESTION_TYPES, 20)},
        "answerable": sorted(
            qid for t, kind in enumerate(QUESTION_TYPES)
            for qid in random.Random(f"42/common-a120-g30/{kind}").sample(
                sorted(f"{t}.{i}" for i in range(40)), 20,
            )
        ),
        "guards": abstentions, "oracle_details": None,
    }
    small = build_common_pool(tmp_path, "paired", seed=7, answerable_count=8, guard_count=3)
    assert list(small["strata"]["selected"].values()) == [2, 2, 1, 1, 1, 1]
    assert small["guards"] == sorted(random.Random("7/paired/guards").sample(abstentions, 3))


def test_builders_reject_invalid_counts_names_and_unpaired_data(tmp_path, scored_benchmark):
    paths, _ = scored_benchmark
    for count in (0, 31):
        with pytest.raises(ValueError, match=f"cannot draw {count} guards"):
            build_pool(tmp_path, SDCC, paths[SDCC], guard_count=count)
        with pytest.raises(ValueError, match=f"cannot draw {count} guards"):
            build_common_pool(tmp_path, guard_count=count)
    with pytest.raises(ValueError, match="independent"):
        build_common_pool(tmp_path, "independent")
    with pytest.raises(ValueError, match="directory name"):
        build_common_pool(tmp_path, "../other")
    with pytest.raises(ValueError, match="cannot draw 101 answerable"):
        build_pool(tmp_path, SDCC, paths[SDCC], answerable_count=101)
    with pytest.raises(ValueError, match="directory name"):
        build_pool(tmp_path, "../other", paths[SDCC])
    full = tmp_path / "longmemeval_s_cleaned.json"
    write_rows(full, json.loads(full.read_text())[1:])
    with pytest.raises(ValueError, match="question IDs differ"):
        build_alignment(tmp_path)


def test_build_pool_requires_complete_unique_oracle_judgments(tmp_path, scored_benchmark):
    paths, _ = scored_benchmark
    details = paths[SDCC]
    first, rest = details.read_text().split("\n", 1)
    details.write_text(rest)
    with pytest.raises(ValueError, match="missing Oracle judgments"):
        build_pool(tmp_path, SDCC, details)
    details.write_text(first + "\n" + first + "\n" + rest)
    with pytest.raises(ValueError, match="duplicate"):
        build_pool(tmp_path, SDCC, details)
    invalid = json.loads(first)
    invalid["metadata"]["question_date"] = "2024/01/01"
    details.write_text(json.dumps(invalid) + "\n" + rest)
    with pytest.raises(ValueError, match="date differs from Oracle"):
        build_pool(tmp_path, SDCC, details)


@pytest.fixture
def build_cli(tmp_path):
    alignment = tmp_path / "shared" / "longmemeval_alignment.json"
    pools_dir = tmp_path / "pools"
    args = [
        "--benchmark-data", str(tmp_path), "--alignment", str(alignment), "--pools-dir", str(pools_dir),
    ]
    return args, alignment, pools_dir


def test_cli_alignment_only_then_independent_pools(tmp_path, scored_benchmark, build_cli):
    paths, _ = scored_benchmark
    args, alignment, pools_dir = build_cli
    main(args)
    assert json.loads(alignment.read_text()) == build_alignment(tmp_path)
    assert not pools_dir.exists()
    # 改用紧凑 JSON，确保后续复用不会重写内容。
    write_rows(alignment, json.loads(alignment.read_text()))
    original = alignment.read_bytes()
    main([*args, "--oracle-details", f"{SDCC}={paths[SDCC]}"])
    target = pools_dir / f"{SDCC}.json"
    saved = target.read_bytes()
    assert json.loads(saved) == build_pool(tmp_path, SDCC, paths[SDCC])
    paths[SDCC].unlink()
    main([*args, "--oracle-details", str(paths[MISTRAL]), "--oracle-details", f"{QWEN}={paths[QWEN]}"])
    assert alignment.read_bytes() == original
    assert target.read_bytes() == saved
    for checkpoint in (MISTRAL, QWEN):
        pool = json.loads((pools_dir / f"{checkpoint}.json").read_text())
        assert pool == build_pool(tmp_path, checkpoint, paths[checkpoint])
    loaded, ids, guards, pool = load_question_pool(alignment, pools_dir, {"checkpoint": SDCC})
    assert loaded == json.loads(original)
    assert pool == json.loads(saved)
    assert ids == pool["answerable"] and guards == pool["guards"]


def test_cli_common_pool_and_count_overrides(tmp_path, scored_benchmark, build_cli):
    paths, _ = scored_benchmark
    args, alignment, pools_dir = build_cli
    main([*args, "--common-pool", "common-a120-g30"])
    settings = {"checkpoint": SDCC, "pool": "common-a120-g30"}
    loaded, ids, guards, pool = load_question_pool(alignment, pools_dir, settings, 2)
    assert loaded == build_alignment(tmp_path)
    assert pool == build_common_pool(tmp_path)
    assert ids == pool["answerable"][:2] and guards == pool["guards"]
    counts = ["--answerable-count", "8", "--guard-count", "3"]
    main([*args, "--common-pool", "small", *counts])
    assert json.loads((pools_dir / "small.json").read_text()) == build_common_pool(
        tmp_path, "small", answerable_count=8, guard_count=3,
    )
    main([*args, "--oracle-details", str(paths[SDCC]), *counts])
    assert json.loads((pools_dir / f"{SDCC}.json").read_text()) == build_pool(
        tmp_path, SDCC, paths[SDCC], answerable_count=8, guard_count=3,
    )


def test_cli_rejects_conflicting_sources_and_invalid_counts(scored_benchmark, build_cli, capsys):
    paths, _ = scored_benchmark
    args, alignment, pools_dir = build_cli
    with pytest.raises(SystemExit):
        main([*args, "--oracle-details", str(paths[SDCC]), "--common-pool", "paired"])
    assert "not allowed with argument" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*args, "--common-pool", "independent"])
    assert "independent" in capsys.readouterr().err
    for flag in ("--answerable-count", "--guard-count"):
        with pytest.raises(SystemExit):
            main([*args, flag, "5"])
        assert f"{flag} requires" in capsys.readouterr().err
        with pytest.raises(SystemExit):
            main([*args, "--common-pool", "paired", flag, "0"])
        assert f"{flag} must be positive" in capsys.readouterr().err
    assert not alignment.exists() and not pools_dir.exists()


def test_cli_rejects_duplicate_checkpoints_before_writing(scored_benchmark, build_cli, capsys):
    paths, _ = scored_benchmark
    args, alignment, pools_dir = build_cli
    with pytest.raises(SystemExit):
        main([*args, "--oracle-details", str(paths[SDCC]), "--oracle-details", f"{SDCC}={paths[QWEN]}"])
    assert f"duplicate checkpoint in --oracle-details: {SDCC}" in capsys.readouterr().err
    assert not alignment.exists() and not pools_dir.exists()


def test_cli_rejects_conflicts_until_overwrite(tmp_path, scored_benchmark, build_cli):
    paths, _ = scored_benchmark
    args, alignment, pools_dir = build_cli
    args = [*args, "--oracle-details", str(paths[MISTRAL])]
    main([*args, "--oracle-details", str(paths[QWEN])])
    target = pools_dir / f"{MISTRAL}.json"
    other = pools_dir / f"{QWEN}.json"
    other_original = other.read_bytes()
    original = alignment.read_bytes(), target.read_bytes()
    with pytest.raises(FileExistsError, match=MISTRAL):
        main(args)
    with pytest.raises(ValueError, match="seed"):
        main([*args, "--seed", "7"])
    full = tmp_path / "longmemeval_s_cleaned.json"
    full.write_bytes(full.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="data_fingerprints"):
        main(args)
    assert (alignment.read_bytes(), target.read_bytes()) == original
    main([*args, "--seed", "7", "--overwrite"])
    assert json.loads(alignment.read_text()) == build_alignment(tmp_path, seed=7)
    assert json.loads(target.read_text()) == build_pool(tmp_path, MISTRAL, paths[MISTRAL], seed=7)
    assert other.read_bytes() == other_original
    with pytest.raises(ValueError, match="seed"):
        load_question_pool(alignment, pools_dir, {"checkpoint": QWEN})


def test_pool_paths_defaults_and_checkpoint_validation(tmp_path, monkeypatch):
    args = DiagnosticParser("test").parse_args(["--method", "lclm", "--checkpoint", "ckpt"])
    root = Path("artifacts/v3-3/exploration")
    assert args.alignment == DEFAULT_ALIGNMENT == root / "longmemeval_alignment.json"
    assert args.pools_dir == DEFAULT_POOLS_DIR == root / "pools"
    monkeypatch.setenv("HOME", str(tmp_path))
    assert pool_path("~/pools", SDCC) == tmp_path / "pools" / f"{SDCC}.json"
    with pytest.raises(ValueError, match="directory name"):
        pool_path(tmp_path, "../outside")


@pytest.mark.parametrize(("pool_kind", "pool", "expected"), [
    ("independent", "model", "independent/lclm/model/cr8_s"),
    ("independent", "other", "independent/lclm/model/cr8_s__pool-other"),
    ("common", "common-a120-g30", "common-a120-g30/lclm/model/cr8_s"),
])
def test_longmemeval_run_dir(tmp_path, pool_kind, pool, expected):
    settings = {"method": "lclm", "checkpoint": "model", "pool": pool, "pool_kind": pool_kind}
    assert longmemeval_run_dir(str(tmp_path), settings, "cr8_s") == tmp_path / "longmemeval" / expected


def test_pool_bucket_rejects_collision_and_invalid_kind():
    with pytest.raises(ValueError, match="independent"):
        longmemeval_pool_bucket("independent", "common")
    with pytest.raises(ValueError, match="pool_kind"):
        longmemeval_pool_bucket("model", "invalid")


def test_full_context_uses_base_model_and_only_full_variant():
    args = DiagnosticParser("test").parse_args([
        "--method", "full_context", "--model-path", "models/base.v1", "--pool", QWEN,
    ])
    assert args.checkpoint is None
    assert checkpoint_name(args.method, args.model_path) == "base.v1"
    settings = diagnostic_settings(args)
    assert settings == {
        "method": "full_context", "checkpoint": "base.v1", "model": "base.v1",
        "compression": "full_context", "pool": QWEN, "ratio": None,
    }
    for d in (0, 2, "all"):
        assert diagnostic_variants(settings, d) == ("full",)


def test_full_context_requires_model_path_and_rejects_checkpoint(capsys):
    parser = DiagnosticParser("test")
    with pytest.raises(SystemExit):
        parser.parse_args(["--method", "full_context"])
    assert "--model-path is required for full_context" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parser.parse_args(["--method", "full_context", "--model-path", "base"])
    assert "--pool is required for full_context" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parser.parse_args(["--method", "full_context", "--model-path", "base", "--checkpoint", "ckpt"])
    assert "--checkpoint is not used with --method full_context" in capsys.readouterr().err


@pytest.mark.parametrize("method", ["icae", "sdcc", "lclm", "latentpress", "gmsa", "cocom", "pisco"])
def test_compression_methods_require_checkpoint(method, capsys):
    with pytest.raises(SystemExit):
        DiagnosticParser("test").parse_args(["--method", method, "--model-path", "base"])
    assert f"--checkpoint is required for {method}" in capsys.readouterr().err


@pytest.fixture
def question_pool(tmp_path):
    questions = {qid: {"question_type": QUESTION_TYPES[0]} for qid in ("a", "b", "g_abs")}
    return write_question_pool(tmp_path, "model.v1", ["a", "b"], questions, ["g_abs"])


def test_load_pool_override_expansion_and_limit(tmp_path, monkeypatch, question_pool):
    alignment, pools_dir = question_pool
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = {"checkpoint": "another", "pool": "model.v1"}
    loaded, ids, guards, pool = load_question_pool("~/longmemeval_alignment.json", "~/pools", settings, 1)
    assert loaded == json.loads(alignment.read_text())
    assert ids == ["a"] and guards == ["g_abs"]
    assert pool == json.loads((pools_dir / "model.v1.json").read_text())
    with pytest.raises(ValueError, match="no answerable questions"):
        load_question_pool(alignment, pools_dir, settings, 0)


def test_load_missing_pool_lists_available_pools(question_pool):
    alignment, pools_dir = question_pool
    (pools_dir / "other.json").touch()
    (pools_dir / "ignored.tmp").touch()
    for directory, expected in ((pools_dir, ["model.v1", "other"]), (pools_dir / "absent", [])):
        with pytest.raises(ValueError, match="no question pool named 'missing'") as exc:
            load_question_pool(alignment, directory, {"checkpoint": "missing"})
        assert f"Available pools: {expected}" in str(exc.value)


@pytest.mark.parametrize(("key", "value"), [
    ("pool_name", "other"), ("pool_kind", "unknown"),
    ("oracle_details", ""), ("oracle_details", None), ("oracle_details", 1),
    ("checkpoint", "other"), ("seed", 0), ("data_fingerprints", {"longmemeval_oracle": "changed"}),
    ("answerable_count", 1), ("answerable_count", 2.0), ("guard_count", -1), ("guard_count", True),
    ("answerable", []), ("answerable", "a"), ("answerable", ["a", 1]),
    ("answerable", ["a", "b", "b"]), ("answerable", None),
    ("guards", "g_abs"), ("guards", ["g_abs", "g_abs"]), ("guards", [{}]), ("guards", None),
    ("guards", ["b"]),
])
def test_load_rejects_inconsistent_metadata_and_invalid_ids(question_pool, key, value):
    alignment, pools_dir = question_pool
    path = pools_dir / "model.v1.json"
    write_rows(path, json.loads(path.read_text()) | {key: value})
    with pytest.raises(ValueError, match=key):
        load_question_pool(alignment, pools_dir, {"checkpoint": "model.v1"}, max_questions=1)


@pytest.mark.parametrize(("key", "value"), [
    ("seed", None), ("data_fingerprints", {}), ("questions", []),
])
def test_load_rejects_invalid_alignment(question_pool, key, value):
    alignment, pools_dir = question_pool
    write_rows(alignment, json.loads(alignment.read_text()) | {key: value})
    with pytest.raises(ValueError, match=key):
        load_question_pool(alignment, pools_dir, {"checkpoint": "model.v1"})


@pytest.mark.parametrize(("name", "overrides", "error"), [
    ("independent", {}, "independent"),
    ("shared", {"checkpoint": "shared"}, "checkpoint"),
    ("shared", {"oracle_details": "details.jsonl"}, "oracle_details"),
    ("shared", {"guards": ["a"], "guard_count": 1}, "disjoint"),
    ("shared", {"guard_count": 1}, "guard_count"),
    ("shared", {"answerable": [], "answerable_count": 0}, "answerable"),
])
def test_load_rejects_invalid_common_pool(tmp_path, name, overrides, error):
    alignment, pools = write_question_pool(
        tmp_path, name, ["a"], {"a": {"question_type": QUESTION_TYPES[0]}}, pool_kind="common",
    )
    target = pools / f"{name}.json"
    write_rows(target, json.loads(target.read_text()) | overrides)
    with pytest.raises(ValueError, match=error):
        load_question_pool(alignment, pools, {"checkpoint": SDCC, "pool": name})


@pytest.mark.parametrize("missing", ["a", "b", "g_abs"])
def test_load_requires_alignment_for_selected_questions_and_guards(question_pool, missing):
    alignment, pools_dir = question_pool
    data = json.loads(alignment.read_text())
    del data["questions"][missing]
    write_rows(alignment, data)
    with pytest.raises(ValueError, match=f"missing questions.*'{missing}'"):
        load_question_pool(alignment, pools_dir, {"checkpoint": "model.v1"}, max_questions=1)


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
    assert entry["distractors"][:8] == [11, 37, 10, 23, 2, 28, 0, 21]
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
