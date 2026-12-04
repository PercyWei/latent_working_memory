"""多跳 QA 的共用校验与 JSONL 写入。"""

from contextlib import contextmanager
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from unicodedata import normalize


def normalized_title(text):
    return " ".join(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def valid_multihop_qa(row):
    context, facts = row.get("context"), row.get("supporting_facts")
    if not (row.get("answer") or "").strip() or not context or facts is None:
        return False
    context_titles = {normalized_title(title) for title, _ in context}
    return all(normalized_title(title) in context_titles for title, _ in facts)


def separate_output(output, inputs):
    if Path(output).resolve() in {Path(path).resolve() for path in inputs}:
        raise ValueError("a separate output file is required")


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_clean_rows(rows, output_path):
    kept = dropped = 0
    with atomic_output(output_path) as stream:
        for row in rows:
            if valid_multihop_qa(row):
                write_row(stream, dict(row, split="train"))
                kept += 1
            else:
                dropped += 1
    return {"kept": kept, "dropped": dropped}


def run_clean(name, fn, input_path, output_path):
    start = time.perf_counter()
    print(f"[cleaning] {name}: {input_path} -> {output_path}", flush=True)
    stats = fn(input_path, output_path)
    elapsed = time.perf_counter() - start
    print(
        f"[cleaning] {name} done: kept={stats['kept']:,} dropped={stats['dropped']:,} ({elapsed:.1f}s)",
        flush=True,
    )
    return stats
