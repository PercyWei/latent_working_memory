"""全量清洗 HotpotQA 训练集。"""

import argparse
import json
from pathlib import Path

from .common import run_clean, separate_output, write_clean_rows


DEFAULT_INPUT = Path("data/raw/hotpotqa/hotpot_train_v1.json")
DEFAULT_OUTPUT = Path("data/processed/hotpotqa/train.jsonl")


def clean_hotpotqa(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT) -> dict[str, int]:
    separate_output(output_path, [input_path])
    input_path = Path(input_path)
    with input_path.open(encoding="utf-8") as stream:
        rows = json.load(stream) if input_path.suffix == ".json" else (json.loads(s) for s in stream)
        return write_clean_rows(rows, output_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    return run_clean("hotpotqa", clean_hotpotqa, args.input, args.output)


if __name__ == "__main__":
    main()
