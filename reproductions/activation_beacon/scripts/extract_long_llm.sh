#!/usr/bin/env bash
set -euo pipefail

exec python3 -u - "${BASH_SOURCE[0]}" "$@" <<'PY'
import argparse
from pathlib import Path
import shutil
import sys
import tarfile
from urllib.request import urlopen

script = Path(sys.argv[1]).resolve()
parser = argparse.ArgumentParser(
    prog=script.name, description="只提取 long-llm 的六份训练数据"
)
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--archive", type=Path)
source.add_argument("--url")
parser.add_argument(
    "--output-dir", type=Path, default=script.parents[3] / "data/reproductions/long-llm"
)
args = parser.parse_args(sys.argv[2:])

wanted = {
    "long-llm/redpajama/train.json",
    "long-llm/longalpaca/train.json",
    "long-llm/booksum/train.16K.json",
    "long-llm/gpt/one_detail_book.train.16K.json",
    "long-llm/gpt/one_detail_paper.train.16K.json",
    "long-llm/needle/train.16K.json",
}
stream = args.archive.open("rb") if args.archive else urlopen(args.url)
with stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
    for member in archive:
        name = member.name.removeprefix("./")
        if name not in wanted or not member.isfile():
            continue
        path = args.output_dir / name.removeprefix("long-llm/")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"提取 {path}")
        partial = path.with_suffix(".json.part")
        with archive.extractfile(member) as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        partial.replace(path)
        wanted.remove(name)
        if not wanted:
            break
if wanted:
    raise SystemExit(f"归档中未找到训练文件 {', '.join(sorted(wanted))}")
PY
