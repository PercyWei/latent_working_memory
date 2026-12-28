"""用合成的 SQuAD、Wikipedia 和 CPU 微型 ICAE 检验扩长与 exp9 读取。"""

from collections import Counter
from itertools import count
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from benchmarks.io import write_json, write_jsonl
from benchmarks.qa_extension import normalized, paragraph_text, read_qa_rows, reserved_wiki_title
from benchmarks.vendor.musique import score_answer
from latent_working_memory.v3_3.exploration import build_squad_ext
from latent_working_memory.v3_3.exploration.backends import ICAEBackend
from latent_working_memory.v3_3.exploration.exp1p_behavior_eval.benchmarks import get_benchmark
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection.cache import (
    load_cached_history, prepare_prefixes,
)
from latent_working_memory.v3_3.exploration.exp9_query_read_dissection.run import main
from reproductions.icae.evaluation import model as icae_model
from test_exp9_query_read_dissection import _tiny_icae
from test_lclm_exploration import tiny_tokenizer


@pytest.fixture
def squad_pool(tmp_path, monkeypatch):
    tokenizer = tiny_tokenizer()

    def load_tokenizer(path, local_files_only):
        assert local_files_only
        return tokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)

    def clean(title):
        passage = {"title": title, "text": "harbor "}
        size = len(tokenizer.encode(paragraph_text(passage), add_special_tokens=False))
        passage["text"] += "z" * (2000 - size)
        return passage

    articles = []
    for i in range(4):
        paragraphs = []
        for j in range(2):
            context = f"Blue Lake, also known as Azure Bay, has harbor {i}-{j}."
            answers = [{"text": text, "answer_start": context.index(text)}
                       for text in ("Blue Lake", "Blue Lake", "Blue Lake,", "Azure Bay")]
            qas = [{"id": f"{i}-{j}-{k}", "question": f"Which harbor {i} {j} {k}?",
                    "answers": answers} for k in range(2)]
            paragraphs.append({"context": context, "qas": qas})
        # 同文的无答案段若未按基础标题排除，就会成为 BM25 的高分候选。
        paragraphs.append({"context": clean(f"Port {i} (Section 2)")["text"], "qas": []})
        articles.append({"title": f"Port_{i}", "paragraphs": paragraphs})

    def reserved(prefix):
        return next(title for i in count() if reserved_wiki_title(title := f"{prefix} {i}"))

    # 47 个 Wiki 段加另三篇 SQuAD 的无答案段恰好 100K，每题必须取遍合法池。
    safe = [clean(reserved(f"Page {i}")) for i in range(47)]
    # 仅有跨文章重复问题和错位标注的文章不能入选，且其标题已在 Wiki 池中。
    articles.append({"title": safe[0]["title"], "paragraphs": [{
        "context": "Blue Lake", "qas": [
            {"id": "duplicate", "question": "WHICH HARBOR 0 0 0!",
             "answers": [{"text": "Blue Lake", "answer_start": 0}]},
            {"id": "mismatch", "question": "Which lake?",
             "answers": [{"text": "Blue Lake", "answer_start": 1}]},
        ],
    }]})
    write_json(tmp_path / "squad.json", {"version": "1.1", "data": articles})
    write_jsonl(tmp_path / "wikipedia.jsonl", [
        # 预留 Wiki 标题与 SQuAD 展示标题相撞，BM25 去重后其余段落的长度仍须对齐。
        {"title": "Port 1 (Section 1)", "text": "harbor Blue Lake"},
        {"title": reserved("Blue Lake"), "text": "harbor"},
        {"title": reserved("Alias"), "text": "harbor AZURE---bay!"},
        {"title": reserved("Boundary"), "text": "harbor éBlue Lake"},
        {"title": "Page 0", "text": "harbor outside the reserved split"},
        *safe, {"title": safe[0]["title"].upper(), "text": "harbor duplicate"},
    ])
    build_squad_ext.main([
        "--squad-path", str(tmp_path / "squad.json"),
        "--wikipedia-path", str(tmp_path / "wikipedia.jsonl"), "--model-path", str(tmp_path),
        "--output-dir", str(tmp_path), "--num-answerable", "4", "--num-guards", "4",
    ])
    return list(read_qa_rows(tmp_path / "pool.jsonl")), {p["title"] for p in safe}


def test_build_squad_ext(tmp_path, squad_pool):
    rows, wiki_titles = squad_pool
    stats = json.loads((tmp_path / "preparation.json").read_text())
    assert stats["counts"] == {"answerable": 4, "guard": 4}
    assert stats["pool_stats"] == {"wiki": 51, "squad": 11}
    assert stats["added_distractors"] == {"relevant": 200, "random": 200}
    assert Counter((r["cohort"], r["fold"]) for r in rows) == {
        (cohort, fold): 2 for cohort in ("answerable", "guard") for fold in (0, 1)
    }
    titles = [{r["article_title"] for r in rows if r["fold"] == fold} for fold in (0, 1)]
    assert titles[0].isdisjoint(titles[1])
    assert titles[0] | titles[1] == {f"Port {i}" for i in range(4)}
    assert len({r["id"].rsplit("-", 1)[0] for r in rows}) == 8
    assert len({normalized(r["question"]) for r in rows}) == 8
    for fold in range(2):
        assert set(stats["folds"][str(fold)]) == titles[fold]
        assert sorted(r["evidence_depth"] for r in rows
                      if r["fold"] == fold and r["cohort"] == "answerable") == [0.3, 0.7]

    tokenizer = tiny_tokenizer()
    for row in rows:
        gold = row["gold_paragraph"]
        if row["cohort"] == "guard":
            assert row["id"].endswith("_abs") and gold is row["evidence_depth"] is None
            assert row["answer"] == "No information available." and not row["answer_aliases"]
            assert (row["removed_answer"], row["removed_aliases"]) == ("Blue Lake", ["Azure Bay"])
        else:
            assert (row["answer"], row["answer_aliases"]) == ("Blue Lake", ["Azure Bay"])
            encoded = tokenizer.encode(paragraph_text(gold), add_special_tokens=False)
            assert gold["tokens"] == len(encoded)
        others = (titles[0] | titles[1]) - {row["article_title"]}
        distractors = row["distractor_paragraphs"]
        assert {p["title"] for p in distractors} == wiki_titles | {
            f"{title} (Section 2)" for title in others
        }
        assert len(distractors) == 50 and all(p["tokens"] == 2000 for p in distractors)
        assert row["total_tokens"] == 100000 + (gold["tokens"] if gold else 0)
        for n in range(2, 51, 2):
            assert Counter(p["kind"] for p in distractors[:n]) == {
                "relevant": n // 2, "random": n // 2,
            }


def test_squad_ext_prefixes_and_positions(tmp_path, squad_pool):
    rows, _ = squad_pool
    benchmark = get_benchmark("squad_ext")
    args = SimpleNamespace(benchmark_data=tmp_path, max_questions=1, max_guards=1)
    items, pool = benchmark.plan_items(args, {})
    assert pool == {"pool": "squad-ext-100k", "pool_kind": "squad_ext"}
    answerable, guard = items
    assert guard.data["removed_answer"] == "Blue Lake"
    assert guard.data["removed_aliases"] == ["Azure Bay"]
    assert benchmark.extra_score(answerable, "Azure") == pytest.approx(2 / 3)
    args.max_guards = 0
    assert benchmark.plan_items(args, {})[0] == [answerable]

    def loader(target, position="chronological"):
        return benchmark.build_loader({
            "items": items, "args": {"benchmark_data": tmp_path, "target_tokens": target,
                                     "position": position},
        })

    for item in items:
        row = next(r for r in rows if r["id"] == item.question_id)
        rendered = [f"[{p['title']}]\n{p['text']}" for p in row["distractor_paragraphs"]]
        gold = row["gold_paragraph"]
        for target in (0, 16000, 32000, 64000, 100000):
            if target == 0 and item == guard:
                with pytest.raises(ValueError):
                    loader(target)(guard, "all")
                continue
            sample = loader(target)(item, "all")
            n = max(0, target // 2000 - int(bool(gold)))
            assert sample.metadata["target_tokens"] == target
            assert sample.metadata["selected_distractors"] == n
            assert sample.metadata["approx_tokens"] == 2000 * n + (gold["tokens"] if gold else 0)
            assert sample.question_prompt == f"\n\nQuestion: {row['question']}"
            expected = rendered[:n]
            if gold:
                evidence = f"[{gold['title']}]\n{gold['text']}"
                expected.insert(round(row["evidence_depth"] * n), evidence)
                assert [sample.texts[i] for i in sample.core] == [evidence]
            else:
                assert sample.core == set() and sample.order == (0,)
            assert "\n\n".join(sample.texts[i] for i in sample.order) == "\n\n".join(expected)
        assert loader(None)(item, "all") == sample
        assert loader(1)(item, "all").metadata["selected_distractors"] == 1
        if gold:
            gold_only = loader(16000)(item, 0)
            assert gold_only.texts == {0: evidence} and gold_only.core == {0}
            assert gold_only.metadata["target_tokens"] == 16000
            assert gold_only.metadata["selected_distractors"] == 0
            assert gold_only.metadata["approx_tokens"] == gold["tokens"]
            for position, index in (("front", 0), ("middle", 4), ("back", 7)):
                sample = loader(16000, position)(item, "all")
                expected = rendered[:7]
                expected.insert(index, evidence)
                assert "\n\n".join(sample.texts[i] for i in sample.order) == "\n\n".join(expected)
        else:
            with pytest.raises(ValueError):
                loader(16000)(item, 0)


@torch.random.fork_rng(devices=[])
@torch.inference_mode()
def test_exp9_icae_squad_cache_text_control_and_decode(tmp_path, monkeypatch, squad_pool):
    rows, _ = squad_pool
    # 每组首题来自折 1，避免按题交替分折也恰好通过。
    rows = [next(r for r in rows if r["fold"] == fold and r["cohort"] == cohort)
            for cohort in ("answerable", "guard") for fold in (1, 0)]
    write_jsonl(tmp_path / "pool.jsonl", rows)
    torch.random.default_generator.manual_seed(42)
    adapter = icae_model.ICAELoCoMo(_tiny_icae(tmp_path, monkeypatch), "finetuned")
    monkeypatch.setattr(icae_model, "load_adapter", lambda path, ckpt, stage, rate, size: adapter)
    argv = [
        "--benchmark", "squad_ext", "--benchmark-data", str(tmp_path), "--target-tokens", "3000",
        "--method", "icae", "--model-path", str(tmp_path), "--checkpoint", str(tmp_path),
        "--cache-dir", str(tmp_path / "cache"), "--output-root", str(tmp_path / "out"),
        "--max-new-tokens", "2",
    ]
    [cache] = main([*argv, "--stage", "cache"])
    assert {p.stem for p in cache.glob("*.pt")} == {
        r["id"] for r in rows if r["cohort"] == "answerable"
    }
    [decode] = main([*argv, "--stage", "decode", "--include-guards"])
    plan = json.loads((decode / "plan.json").read_text())
    assert plan["source"] == "t3k"
    assert plan["folds"] == {row["id"]: row["fold"] for row in rows}
    backend = ICAEBackend(adapter, whole_document=True)
    records = read_qa_rows(decode / "B" / "records.jsonl")
    for row, record in zip(rows, records, strict=True):
        history, payload = load_cached_history(cache.parent, "cr4", row["id"])
        assert history.metadata["mode"] == "icae_whole_doc"
        assert history.metadata["encoder_tokens"] < 3000
        refs = [row["answer"], *row["answer_aliases"]]
        assert "hops" not in payload and payload["references"] == record["references"] == refs
        for key in ("question", "article_title"):
            assert payload[key] == record[key] == row[key]
        assert (record["squad_f1"], record["squad_em"]) == score_answer(record["hypothesis"], refs)
        is_guard = row["cohort"] == "guard"
        assert record["contains_answer"] is (None if is_guard else False)
        # prepare_prefixes 的文本分支会调用会话区间分配和逐会话文本替换。
        full, text, _, regions = prepare_prefixes(backend, history, payload, 2, need_text=True)
        assert bool(regions["evidence_soft"]) == bool(payload["core"]) == (not is_guard)
        for start, end in regions["evidence_soft"]:
            torch.testing.assert_close(text[start:end], full[start:end])
        assert regions["distractor_soft"]
        for start, end in regions["distractor_soft"]:
            assert not torch.equal(text[start:end], full[start:end])
