#!/usr/bin/env bash
set -euo pipefail

exec python3 -u - "${BASH_SOURCE[0]}" "$@" <<'PY'
import argparse
import os
from pathlib import Path
import shutil
import sys
import tarfile
from urllib.request import urlopen

script = Path(sys.argv[1]).resolve()
endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
default_url = (
    f"{endpoint}/datasets/namespace-Pt/projects/resolve/main/long-llm.tar.gz?download=true"
)
parser = argparse.ArgumentParser(
    prog=script.name, description="只提取 long-llm 的六份训练数据"
)
source = parser.add_mutually_exclusive_group()
source.add_argument("--archive", type=Path)
source.add_argument("--url")
parser.add_argument(
    "--output-dir", type=Path, default=script.parents[3] / "data/raw/long-llm"
)
args = parser.parse_args(sys.argv[2:])

wanted = [
    "long-llm/redpajama/train.json",
    "long-llm/longalpaca/train.json",
    "long-llm/booksum/train.16K.json",
    "long-llm/gpt/one_detail_book.train.16K.json",
    "long-llm/gpt/one_detail_paper.train.16K.json",
    "long-llm/needle/train.16K.json",
]
targets = {name: args.output_dir / name.removeprefix("long-llm/") for name in wanted}
pending = {
    name: path
    for name, path in targets.items()
    if not (path.is_file() and path.stat().st_size > 0)
}
if not pending:
    print(f"已存在全部六个训练文件，跳过提取：{args.output_dir}")
    raise SystemExit(0)

url = args.url or default_url
print(f"long-llm | source={args.archive or url} | output={args.output_dir}")
stream = args.archive.open("rb") if args.archive else urlopen(url)
with stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
    for member in archive:
        name = member.name.removeprefix("./")
        if name not in pending or not member.isfile():
            continue
        path = pending.pop(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"提取 {path}")
        partial = path.with_suffix(".json.part")
        with archive.extractfile(member) as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        partial.replace(path)
        if not pending:
            break
if pending:
    raise SystemExit(f"归档中未找到训练文件 {', '.join(sorted(pending))}")
PY
