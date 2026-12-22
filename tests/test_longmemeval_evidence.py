"""用乱序、同日会话和多行文本核对 LongMemEval 两种证据定义。"""

from dataclasses import asdict

from benchmarks.io import write_json
from benchmarks.longmemeval.data import (
    LONGMEMEVAL_FILES, format_history, load_longmemeval, load_longmemeval_with_evidence,
    load_s_evidence_only,
)
from benchmarks.protocol import data_identity


def test_evidence_offsets_and_s_question_date(tmp_path):
    split = "longmemeval_s_cleaned"
    path = tmp_path / LONGMEMEVAL_FILES[split]
    row = {
        "question_id": "q", "question": "Where?", "answer": "Oslo",
        "question_type": "multi-session", "question_date": "S date",
        "haystack_dates": ["2025/03/01", "2025/01/01", "2025/01/01"],
        "haystack_session_ids": ["late", "first", "second"],
        "answer_session_ids": ["late", "first"],
        "haystack_sessions": [
            [{"role": "user", "content": "Oslo", "has_answer": True}],
            [{"role": "user", "content": "Oslo", "has_answer": False}],
            [{"role": "user", "content": "今天\n🙂", "has_answer": True},
             {"role": "assistant", "content": "Oslo", "has_answer": True}],
        ],
    }
    write_json(path, [row])
    (sample, evidence), = load_longmemeval_with_evidence(split, tmp_path)
    assert load_longmemeval(split, tmp_path) == (sample,)
    assert asdict(sample.input.sessions[0]) == {
        "date": "2025/01/01", "turns": ({"role": "user", "content": "Oslo"},),
    }
    first = "Session date: 2025/01/01\nuser: Oslo"
    second = "Session date: 2025/01/01\nuser: 今天\n🙂\nassistant: Oslo"
    late = "Session date: 2025/03/01\nuser: Oslo"
    history = format_history(sample.input)
    assert history == "\n\n".join((first, second, late))
    assert [s.session_id for s in evidence.sessions] == ["first", "second", "late"]
    assert [s.is_answer_session for s in evidence.sessions] == [True, False, True]
    assert [s.date for s in evidence.sessions] == [s.date for s in sample.input.sessions]
    assert [history[slice(*s.char_span)] for s in evidence.sessions] == [first, second, late]
    assert [history[a:b] for a, b in evidence.answer_session_spans] == [first, late]
    assert evidence.has_answer_session_ids == ("second", "late")
    assert [history[a:b] for a, b in evidence.answer_turn_spans] == [
        "user: 今天\n🙂", "assistant: Oslo", "user: Oslo",
    ]
    assert evidence.answer_turn_spans[-1][1] == len(history)
    diagnostic, = load_s_evidence_only(tmp_path)
    assert diagnostic.input.question_date == "S date"
    assert format_history(diagnostic.input) == first + "\n\n" + late
    assert diagnostic.id == sample.id and diagnostic.answer == sample.answer

    # 默认路径不依赖标注。移除全部证据键，样本及其数据指纹都应保持一致。
    del row["haystack_session_ids"], row["answer_session_ids"]
    for turns in row["haystack_sessions"]:
        for turn in turns:
            del turn["has_answer"]
    write_json(path, [row])
    plain = load_longmemeval(split, tmp_path)
    assert plain == (sample,)
    assert data_identity(plain, tmp_path, split) == data_identity([sample], tmp_path, split)
