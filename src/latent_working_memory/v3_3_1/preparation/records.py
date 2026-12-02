"""本地语料读写与数据来源边界。"""

from contextlib import contextmanager
from hashlib import blake2b
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .bm25 import normalized


def paragraph_text(p):
    return f"[{p['title']}]\n{p['text']}\n\n"


def read_rows(path, split=None):
    path = Path(path)
    markers = set(re.split(r"[^a-z0-9]+", path.stem.casefold()))
    if split:
        if not markers & {"train", "test", "validation", "dev"}:
            markers.add(path.parent.name.casefold())
        forbidden = {"test", "validation", "dev"} if split == "train" else {"test", "train"}
        if markers & forbidden:
            raise ValueError(f"{path} conflicts with requested {split} split")
    with path.open(encoding="utf-8") as stream:
        # MuSiQue / Wikipedia / FineWeb 使用 JSONL，HotpotQA 与 2Wiki 官方发布 JSON 数组。
        rows = json.load(stream) if path.suffix == ".json" else (json.loads(s) for s in stream)
        for row in rows:
            actual = row.get("split", split)
            if actual == "validation":
                actual = "dev"
            if split is not None and actual != split:
                raise ValueError(f"unexpected {actual!r} split in {path}, expected {split!r}")
            yield row


def reserved_wiki_title(title):
    # 按标题永久预留 10% 的 Wikipedia train 文章，仅供 dev-ext 扩长。
    digest = blake2b(normalized(title).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 10 == 0


def separate_output(output, inputs):
    if Path(output).resolve() in {Path(p).resolve() for p in inputs}:
        raise ValueError("preparation requires a separate output file")


def wikipedia_row(row):
    source = str(row.get("source", "wikipedia")).casefold()
    if "wiki" not in source or "fineweb" in source or not row["title"].strip():
        raise ValueError("expected a titled Wikipedia source passage")
    return {"title": row["title"].strip(), "text": row["text"].strip()}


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
