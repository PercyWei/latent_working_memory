"""解码并全量清洗 2WikiMultihopQA 训练集。"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from .common import run_clean, separate_output, write_clean_rows


DEFAULT_INPUT = Path("data/raw/2wikimultihopqa/train.parquet")
DEFAULT_OUTPUT = Path("data/processed/2wikimultihopqa/train.jsonl")


def _decoded_rows(input_path):
    for batch in pq.ParquetFile(input_path).iter_batches():
        for row in batch.to_pylist():
            for column in ("context", "supporting_facts", "evidences"):
                if isinstance(row.get(column), str):
                    row[column] = json.loads(row[column])
            yield row


def clean_two_wiki(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT) -> dict[str, int]:
    separate_output(output_path, [input_path])
    return write_clean_rows(_decoded_rows(input_path), output_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    return run_clean("2wiki", clean_two_wiki, args.input, args.output)


if __name__ == "__main__":
    main()
