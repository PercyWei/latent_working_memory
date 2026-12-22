"""固定段落集 QA 的检索、扩长、排段和字符区间。"""

import random

import pytest

from benchmarks.io import write_jsonl
from benchmarks.qa_extension import (
    BM25,
    expand_qa_sample,
    extract_native_qa,
    load_wiki_distractors,
    normalized,
    order_qa_paragraphs,
    render_ordered_paragraphs,
    reserved_wiki_title,
)


def test_bm25_normalization_ranking_and_negative_filter():
    assert normalized("Ｓtraße_ＡＢＣ—二 3!") == "strasse abc 二 3"
    pool = BM25([
        {"title": "River", "text": "River river."},
        {"title": "ＲＩＶＥＲ!", "text": "duplicate"},
        {"title": "Flood", "text": "New_York river."},
        {"title": "Lake", "text": "Big Apple river."},
        {"title": "New York", "text": "Yes or no?"},
        {"title": "City", "text": "New Yorker."},
    ])
    assert len(pool.passages) == 5
    assert pool.rank("the river") == [0, 1, 2]
    assert pool.rank("river", limit=2) == [0, 1]
    allowed = pool.negative_filter(["RIVER!"], ["New York", "Big Apple", "YES", "no"])
    assert [i for i in range(5) if allowed(i)] == [3, 4]


def test_musique_support_indices_and_hop_order():
    raw = {
        "paragraphs": [
            {"idx": 8, "title": "A", "paragraph_text": "first", "is_supporting": True},
            {"idx": 3, "title": "B", "paragraph_text": "second", "is_supporting": False},
            {"idx": 5, "title": "C", "paragraph_text": "third", "is_supporting": True},
        ],
        "question_decomposition": [
            {"paragraph_support_idx": i, "answer": a} for i, a in [(5, "x"), (8, "y"), (5, "z")]
        ],
    }
    paragraphs, supports, hops, entities = extract_native_qa(raw, "musique")
    assert paragraphs[1] == {"title": "B", "text": "second"}
    assert supports == [0, 2] and hops == [2, 0]
    assert entities == ["x", "y", "z", "A", "C"]


@pytest.mark.parametrize("source", ["hotpotqa", "2wiki"])
def test_title_based_supports(source):
    raw = {
        "context": [["Other", ["Noise"]], ["A_B", [" First. ", " Second."]]],
        "supporting_facts": [["a b", 1]],
    }
    if source == "2wiki":
        raw["evidences"] = [["X", "relation", "Y"]]
    paragraphs, supports, hops, entities = extract_native_qa(raw, source)
    assert paragraphs[1] == {"title": "A_B", "text": "First. Second."}
    assert supports == [1] and hops == []
    assert entities == (["X", "Y", "A_B"] if source == "2wiki" else ["A_B"])


def test_unlabeled_and_fineweb_rejection():
    paragraphs = [{"title": "A", "text": "body"}]
    raw = {"paragraphs": paragraphs}
    assert extract_native_qa(raw, "unlabeled") == (paragraphs, [], [], ["A"])
    with pytest.raises(ValueError, match="FineWeb"):
        extract_native_qa(dict(raw, source="FineWeb"), "unlabeled")
    with pytest.raises(ValueError, match="FineWeb"):
        extract_native_qa({"paragraphs": [dict(paragraphs[0], source="fineweb")]}, "unlabeled")


def test_wikipedia_reserved_titles_and_length_caps(tmp_path):
    assert reserved_wiki_title("ＰＡＧＥ_４")
    assert not reserved_wiki_title("Page 0")
    first, second = "a" * 300, "b" * 300
    path = tmp_path / "wiki.jsonl"
    write_jsonl(path, [
        {"title": f"Page {i}", "text": "\n".join((first, second, "c" * 1500))}
        for i in (0, 4, 12, 27)
    ])

    def tokenizer(texts, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [text.encode() for text in texts]}

    passages = load_wiki_distractors(
        path, tokenizer, 2048, reserved_only=True, excluded_titles={"page 27"},
    )
    assert list(passages) == [
        ({"title": "Page 4", "text": first}, 311),
        ({"title": "Page 12", "text": first + "\n\n" + second}, 614),
    ]
    train = load_wiki_distractors(path, tokenizer, 2048)
    assert [p["title"] for p, _ in train] == ["Page 0"]


def test_expansion_balances_streams_and_preserves_rng_across_questions():
    pool = BM25([
        {"title": str(i), "text": "river" if i < 6 else "ocean"} for i in range(10)
    ])
    rng = random.Random(42)
    for titles in ("012435", "201843"):
        qa = {"question": "Where?", "paragraphs": [], "answer": "Nile", "answer_aliases": []}
        total, counts = expand_qa_sample(qa, pool, [1] * 10, ["river"], 0, 6, 6, rng)
        assert total == 6 and counts == {"relevant": 3, "random": 3}
        assert [p["title"] for p in qa["paragraphs"]] == list(titles)


def test_dispersion_and_pairing_at_ninety_percent_quota():
    lengths = dict.fromkeys(range(10), 256)
    supports = {1, 4, 8}
    assert order_qa_paragraphs(lengths, supports, 0, 512, 0.9, 42) == [7, 3, 4, 9, 5, 1, 2, 6, 8, 0]
    assert order_qa_paragraphs(lengths, supports, 9, 512, 0.9, 42) == [4, 8, 6, 1, 5, 0, 9, 7, 3, 2]


def test_rendered_evidence_follows_context_order_without_trailing_newlines():
    paragraphs = [
        {"title": "甲", "text": "X\n"},
        {"title": "B", "text": "ab"},
        {"title": "C", "text": "Z"},
    ]
    context, spans, evidence = render_ordered_paragraphs(paragraphs, [2, 1, 0], [0, 2])
    assert context == "[C]\nZ\n\n[B]\nab\n\n[甲]\nX\n\n\n"
    assert spans == {2: (0, 5), 1: (7, 13), 0: (15, 20)}
    assert evidence == [(0, 5), (15, 20)]
    assert [context[start:end] for start, end in evidence] == ["[C]\nZ", "[甲]\nX"]
