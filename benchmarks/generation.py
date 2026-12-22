"""分阶段评估的官方预测、逐题生成统计和评分汇总。"""

import hashlib
import json

from benchmarks.documents import add_method_metrics, validate_answer
from benchmarks.io import write_json, write_jsonl


GENERATION_STATS = "generation_stats.jsonl"


def write_generation(directory, samples, rows, field):
    """保留原题序。先落盘统计，以官方预测文件的原子替换标记生成完成。"""
    for sample, row in zip(samples, rows, strict=True):
        if row["question_id"] != sample.id:
            raise ValueError(f"invalid prediction order, expected {sample.id}")
        validate_answer(row, sample.id, field)
    write_jsonl(directory / GENERATION_STATS, (
        {key: value for key, value in row.items() if key != field} for row in rows
    ))
    write_jsonl(directory / "predictions.jsonl", (
        {"question_id": row["question_id"], field: row[field] or ""} for row in rows
    ))


def read_generation(directory, samples, field, config, allow_prefix=False):
    """按题号核对两份文件。独立提交的纯官方预测可不带生成统计。"""
    digests = {}

    def read(path):
        raw = path.read_bytes()
        digests[f"{path.stem}_sha256"] = hashlib.sha256(raw).hexdigest()
        return [json.loads(line) for line in raw.splitlines()]

    predictions = read(directory / "predictions.jsonl")
    if len(predictions) > len(samples) or (not allow_prefix and len(predictions) != len(samples)):
        raise ValueError(f"generation incomplete: {len(predictions)} of {len(samples)} predictions")
    stats_path = directory / GENERATION_STATS
    stats = None
    if "generation_stats" in config and config["generation_stats"] != GENERATION_STATS:
        raise ValueError("invalid generation statistics filename")
    if "generation_stats" in config or stats_path.exists():
        stats = read(stats_path)
        if len(stats) != len(predictions):
            raise ValueError("generation statistics and predictions differ in length")
    for index, row in enumerate(predictions):
        qid = samples[index].id
        if (not isinstance(row, dict) or set(row) != {"question_id", field}
                or row["question_id"] != qid or not isinstance(row[field], str)):
            raise ValueError(f"{qid}: invalid official prediction")
        if stats is not None:
            extra = stats[index]
            if not isinstance(extra, dict) or extra.get("question_id") != qid or field in extra:
                raise ValueError(f"{qid}: invalid generation statistics or question order")
            if extra.get("status") == "skipped":
                if row[field] != "":
                    raise ValueError(f"{qid}: expected an empty skipped prediction")
                row[field] = None
            row = predictions[index] = {**extra, **row}
        validate_answer(row, qid, field)
    return predictions, digests


def write_scored_summary(directory, summary, rows, summarize_method):
    """按正文汇总方法指标，绑定实际评分记录以便续评。"""
    if summarize_method is not None:
        add_method_metrics(summary, rows, (row["document_id"] for row in rows), summarize_method)
    with (directory / "details.jsonl").open("rb") as stream:
        summary["details_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(directory / "summary.json", summary)
    return summary


def load_scored_summary(directory, summarize_method):
    """在评分进程退出后，允许方法在自己的 Python 环境执行汇总回调。"""
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    details = (directory / "details.jsonl").read_bytes()
    if hashlib.sha256(details).hexdigest() != summary["details_sha256"]:
        raise ValueError("saved scoring details differ")
    if summarize_method is not None:
        rows = [json.loads(line) for line in details.splitlines()]
        summary.pop("method_metrics", None)
        add_method_metrics(summary, rows, (row["document_id"] for row in rows), summarize_method)
        write_json(directory / "summary.json", summary)
    return summary
