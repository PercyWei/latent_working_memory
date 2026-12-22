"""LoCoMo 产物、逐题恢复与标准 F1 汇总。"""

import json
from pathlib import Path

from benchmarks.documents import add_method_metrics
from benchmarks.io import write_json as write_json
from benchmarks.scoring import summarize_scores


def read_progress(directory, samples, repair=False):
    expected = {sample.id: sample for sample in samples}
    records = {}
    for path in sorted(directory.glob("progress/*.jsonl")):
        with path.open("r+b" if repair else "rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    if repair:
                        stream.truncate(offset)
                    break
                row = json.loads(line)
                if row["id"] not in expected or row["id"] in records:
                    raise ValueError(f"unexpected or duplicate question in {path}: {row['id']}")
                sample = expected[row["id"]]
                if row["references"] != list(sample.references) or row["metadata"] != sample.metadata:
                    raise ValueError(f"saved question differs: {sample.id}")
                records[row["id"]] = row
    return records


def summarize(plan, records, summarize_method=None):
    """方法回调接收全部逐题记录及按对话去重的统计，返回额外指标。"""
    summary = {**plan, "metrics": summarize_scores("locomo", records)}
    ids = (row["metadata"]["conversation_id"] for row in records)
    contexts = add_method_metrics(summary, records, ids, summarize_method)
    if any(contexts.values()):
        summary["conversations"] = contexts
    return summary


def file_identity(path):
    path = Path(path).expanduser().absolute()
    files = [path] if path.is_file() else sorted(
        child for child in path.iterdir()
        if child.suffix in {".json", ".model", ".safetensors", ".bin", ".pt"}
    )
    return {str(child): child.stat().st_mtime_ns for child in files}
