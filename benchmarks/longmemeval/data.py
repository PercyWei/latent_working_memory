"""读取 LongMemEval 的原始 JSON，仅将日期、对话角色、正文和问题暴露给方法。"""

from dataclasses import dataclass, replace
import json
from pathlib import Path


DATASET_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
LONGMEMEVAL_FILES = {
    "longmemeval_s_cleaned": "longmemeval_s_cleaned.json",
    "longmemeval_oracle": "longmemeval_oracle.json",
}
QUESTION_TYPES = (
    "single-session-user", "single-session-preference", "single-session-assistant",
    "multi-session", "temporal-reasoning", "knowledge-update",
)
SESSION_HEADER = "Session date: {date}"
TURN_FORMAT = "{role}: {content}"
QUESTION_FORMAT = "\n\nQuestion date: {question_date}\n\nQuestion: {question}"


@dataclass(frozen=True, slots=True)
class Turn:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class Session:
    date: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True, slots=True)
class LongMemEvalInput:
    sessions: tuple[Session, ...]
    question: str
    question_date: str


@dataclass(frozen=True, slots=True)
class LongMemEvalSample:
    id: str
    input: LongMemEvalInput
    question_type: str
    answer: str | int


@dataclass(frozen=True, slots=True)
class SessionEvidence:
    session_id: str
    date: str
    char_span: tuple[int, int]
    is_answer_session: bool


@dataclass(frozen=True, slots=True)
class LongMemEvalEvidence:
    sessions: tuple[SessionEvidence, ...]
    answer_turn_spans: tuple[tuple[int, int], ...]
    has_answer_session_ids: tuple[str, ...]

    @property
    def answer_session_spans(self):
        return tuple(s.char_span for s in self.sessions if s.is_answer_session)


def _session_lines(session):
    yield SESSION_HEADER.format(date=session.date)
    for turn in session.turns:
        yield TURN_FORMAT.format(role=turn.role, content=turn.content)


def format_history(item: LongMemEvalInput) -> str:
    """按数据读取顺序渲染完整会话，仅包含日期、角色和原始正文。"""
    return "\n\n".join("\n".join(_session_lines(session)) for session in item.sessions)


def format_question(item: LongMemEvalInput) -> str:
    """问题与提问日期只在读出时追加，开头的空行分隔最后一场会话。"""
    return QUESTION_FORMAT.format(question_date=item.question_date, question=item.question)


def _required_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected a nonempty string")
    return value


def _read_session(date, turns, location):
    _required_text(date, f"{location}.date")
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"{location}: expected a nonempty list of turns")
    dialogue = []
    for turn in turns:
        role, content = turn["role"], turn["content"]
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise ValueError(f"{location}: expected user or assistant role and text content")
        dialogue.append(Turn(role, content))
    return Session(date, tuple(dialogue))


def _iter_samples(benchmark, data_dir):
    path = Path(data_dir) / LONGMEMEVAL_FILES[benchmark]
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty list of questions")
    seen = set()
    for row in rows:
        qid = _required_text(row["question_id"], "question_id")
        if qid in seen:
            raise ValueError(f"{path}: duplicate question_id {qid}")
        seen.add(qid)
        kind, answer = row["question_type"], row["answer"]
        if kind not in QUESTION_TYPES or type(answer) not in (str, int):
            raise ValueError(f"{qid}: unsupported question_type or reference answer")
        dates, history = row["haystack_dates"], row["haystack_sessions"]
        if not isinstance(dates, list) or not isinstance(history, list) or not history:
            raise ValueError(f"{qid}: expected lists of dates and sessions")
        sessions = [
            _read_session(date, turns, f"{qid}.haystack_sessions[{i}]")
            for i, (date, turns) in enumerate(zip(dates, history, strict=True))
        ]
        # 官方时间戳 YYYY/MM/DD (Day) HH:MM 可按字典序排列；同一时刻保留原顺序。
        order = sorted(range(len(sessions)), key=dates.__getitem__)
        inputs = LongMemEvalInput(
            tuple(sessions[i] for i in order), _required_text(row["question"], f"{qid}.question"),
            _required_text(row["question_date"], f"{qid}.question_date"),
        )
        yield LongMemEvalSample(qid, inputs, kind, answer), row, order


def load_longmemeval(benchmark, data_dir):
    """常规评估不读取证据字段，返回的样本及其指纹仅取决于原评估输入。"""
    return tuple(sample for sample, _, _ in _iter_samples(benchmark, data_dir))


def _annotated_sessions(sample, row, order):
    session_ids = row["haystack_session_ids"]
    if len(session_ids) != len(order):
        raise ValueError(f"{sample.id}: session IDs and history differ in length")
    answer_ids = set(row["answer_session_ids"])
    for session, i in zip(sample.input.sessions, order, strict=True):
        sid = session_ids[i]
        yield session, sid, sid in answer_ids, row["haystack_sessions"][i]


def load_longmemeval_with_evidence(benchmark, data_dir):
    """返回 (样本, 证据) 对。区间按 format_history 中的字符计，含起点、不含终点。"""
    pairs = []
    for sample, row, order in _iter_samples(benchmark, data_dir):
        sessions, turn_spans, hit_ids = [], [], []
        offset = 0
        for session, sid, is_answer, turns in _annotated_sessions(sample, row, order):
            start = offset
            lines = _session_lines(session)
            offset += len(next(lines))
            has_answer = False
            for line, raw in zip(lines, turns, strict=True):
                offset += 1  # 轮次前的换行
                end = offset + len(line)
                if raw.get("has_answer") is True:
                    turn_spans.append((offset, end))
                    has_answer = True
                offset = end
            if has_answer:
                hit_ids.append(sid)
            sessions.append(SessionEvidence(sid, session.date, (start, offset), is_answer))
            offset += 2  # 会话间空行
        evidence = LongMemEvalEvidence(tuple(sessions), tuple(turn_spans), tuple(hit_ids))
        pairs.append((sample, evidence))
    return tuple(pairs)


def load_s_evidence_only(data_dir):
    """诊断用。仅保留 S 标注的证据会话，沿用 S 的问题、提问日期和答案。"""
    samples = []
    for sample, row, order in _iter_samples("longmemeval_s_cleaned", data_dir):
        sessions = tuple(
            s for s, _, is_answer, _ in _annotated_sessions(sample, row, order) if is_answer
        )
        samples.append(replace(sample, input=replace(sample.input, sessions=sessions)))
    return tuple(samples)
