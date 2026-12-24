"""把同一正文分配给同一 worker，按批准备正文并独立解码各题。"""

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Protocol

from benchmarks.io import write_json, write_jsonl


@dataclass(frozen=True)
class QuestionInput:
    id: str
    prompt: str
    max_new_tokens: int


@dataclass
class PreparedQuestion:
    sample: Any
    inputs: Any


@dataclass
class PreparedConversation:
    state: Any
    questions: list[PreparedQuestion]
    statistics: dict = field(default_factory=dict)


class DocumentAdapter(Protocol):
    def prepare_contexts(self, documents) -> list[PreparedConversation]:
        """按输入顺序为每个 (正文, 问题列表) 准备一份只读状态。"""
        ...

    def answer_batch(self, states, questions, complete):
        """逐题回调字符串预测或 skipped_answer。跳过整篇时可传入空状态。"""
        ...


def skipped_answer(reason, **extra):
    """显式跳过一题。空字符串仍表示作答，按常规评分。"""
    return {**extra, "prediction": None, "status": "skipped", "skip_reason": reason}


def validate_answer(answer, qid, field="prediction"):
    if answer.get("status") == "skipped":
        reason = answer.get("skip_reason")
        if (field not in answer or answer[field] is not None
                or not isinstance(reason, str) or not reason.strip()):
            raise ValueError(f"{qid}: expected null prediction and skip_reason")
    elif not isinstance(answer.get(field), str):
        raise ValueError(f"{qid}: adapter must return a string prediction")


def answer_fields(answer, statistics):
    """返回适配器的附加字段，调用方在其后写入基准的权威字段。"""
    fields = {k: v for k, v in answer.items() if k not in ("prediction", "context")}
    if statistics:
        fields["context"] = statistics
    return fields


def document_id(history):
    """为没有原生文档编号的正文生成与题序、分卡无关的标识。"""
    return hashlib.blake2b(history.encode("utf-8"), digest_size=16).hexdigest()


def add_method_metrics(summary, rows, context_ids, summarize_method):
    """同一正文只统计一次。方法仍可按题读取所有回答和跳过记录。"""
    contexts = {}
    for row, cid in zip(rows, context_ids, strict=True):
        stats = row.get("context", {})
        previous = contexts.setdefault(cid, stats)
        # 续评可能为剩余题目重建同一索引。按文档保留首份耗时，逐题保留实测值。
        if "index_seconds" in previous and "index_seconds" in stats:
            stats = {**stats, "index_seconds": previous["index_seconds"]}
        if previous != stats:
            raise ValueError(f"inconsistent conversation statistics: {cid}")
    if summarize_method is not None:
        metrics = summarize_method(rows, contexts)
        if metrics:
            summary["method_metrics"] = metrics
    return contexts


def finish_qa_results(directory, config, evaluate, score, context_ids, summarize_method):
    """汇总随生成逐题评分的 QA。续评可重算方法指标，保留裁判绑定的明细。"""
    path = directory / "summary.json"
    details = directory / "details.jsonl"
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summarize_method is None:
            return summary
        rows = [json.loads(line) for line in details.read_text(encoding="utf-8").splitlines()]
        summary.pop("method_metrics", None)
    else:
        rows = evaluate()
        summary = {**config, "metrics": score(rows)}
        write_jsonl(details, rows)
        write_jsonl(directory / "predictions.jsonl", (
            {"question_id": row["question_id"], "predicted_answer": row["predicted_answer"]}
            for row in rows
        ))
    if summarize_method is not None:
        add_method_metrics(summary, rows, context_ids, summarize_method)
    write_json(path, summary)
    return summary


def coverage(rows):
    total = len(rows)
    skipped = sum(row.get("status") == "skipped" for row in rows)
    return {
        "samples": total, "answered_samples": total - skipped, "skipped_samples": skipped,
        "coverage": (total - skipped) / total if total else None,
    }


def mean_score(rows, field="score"):
    values = [row[field] for row in rows if row.get("status") != "skipped"]
    return sum(values) / len(values) if values else None


def format_percent(value):
    return f"{value:.2%}" if value is not None else "—"


def group_by_document(items, key):
    groups = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return list(groups.values())


def shard_groups(groups, workers):
    """整组分配，在 worker 之间按待处理条数平衡。"""
    if not groups:
        return []
    if workers < 1:
        raise ValueError("workers must be positive")
    shards = [[] for _ in range(min(workers, len(groups)))]
    for group in sorted(groups, key=len, reverse=True):
        min(shards, key=len).extend(group)
    return shards


def _prepare(adapter, documents):
    prepared = adapter.prepare_contexts(documents)
    for (_, samples), document in zip(documents, prepared, strict=True):
        for sample, question in zip(samples, document.questions, strict=True):
            if question.sample.id != sample.id:
                raise ValueError(f"adapter returned questions out of order for {sample.id}")
            yield document.state, question, document.statistics


def _answer(adapter, batch, commit):
    states, questions, stats = zip(*batch)
    pending = {q.sample.id: s for q, s in zip(questions, stats)}

    def completed(question, answer):
        if question.sample.id not in pending:
            raise ValueError(f"duplicate or unexpected answer: {question.sample.id}")
        validate_answer(answer, question.sample.id)
        commit(question.sample, answer, pending.pop(question.sample.id))

    adapter.answer_batch(states, questions, completed)
    if pending:
        raise ValueError(f"adapter did not answer: {sorted(pending)}")


def evaluate_documents(documents, adapter: DocumentAdapter, batch_size, commit, before_batch=None):
    """用上篇正文剩余的问题优先填批，只为本批首次遇到的正文准备状态。"""
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    documents = iter(documents)
    ready = deque()
    while True:
        available = len(ready)
        new_documents = []
        while available < batch_size:
            document = next(documents, None)
            if document is None:
                break
            new_documents.append(document)
            available += len(document[1])
        if not available:
            return
        if before_batch is not None:
            before_batch()
        if new_documents:
            ready.extend(_prepare(adapter, new_documents))
        _answer(adapter, [ready.popleft() for _ in range(min(batch_size, len(ready)))], commit)
