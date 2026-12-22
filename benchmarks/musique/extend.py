"""从扩长段落池或 MuSiQue-Ans dev 与 Wikipedia 生成固定评测正文。"""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from transformers import AutoTokenizer

from benchmarks.qa_extension import (
    atomic_output, build_extended_qa_pool, materialize_extended_rows, read_qa_rows,
    separate_output, write_row,
)
from latent_working_memory.benchmark_defaults import RULER_MODEL_PATH

from .data import EXTENDED_FILE


DEFAULT_POOL = Path("data/v3-3-1/musique-dev-ext/dev.jsonl")


def _pool_rows(path):
    for row in read_qa_rows(path, split="dev"):
        if row["source"] != "musique-dev-ext":
            raise ValueError(f"{row['id']}: expected a MuSiQue-dev-ext pool")
        yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--pool", type=Path, help=f"已有扩长段落池，默认 {DEFAULT_POOL}")
    inputs.add_argument("--qa", type=Path, help="MuSiQue-Ans v1.0 官方 dev JSONL")
    parser.add_argument("--wikipedia", type=Path, help="含 title、text 的 Wikipedia train JSONL")
    parser.add_argument(
        "--exclude-pool", type=Path, action="append", default=[],
        help="核对题号，从新增干扰段排除指定 QA 池的标题，可重复指定",
    )
    parser.add_argument("--save-pool-dir", type=Path, help="保留 dev.jsonl 和 preparation.json")
    parser.add_argument("--output-dir", type=Path, default=Path("data/benchmarks/musique"))
    parser.add_argument("--model-path", type=Path, default=Path(RULER_MODEL_PATH))
    args = parser.parse_args(argv)
    if (args.qa is None) != (args.wikipedia is None):
        parser.error("--qa and --wikipedia must be supplied together")
    if args.qa is None and (args.exclude_pool or args.save_pool_dir):
        parser.error("--exclude-pool and --save-pool-dir require --qa and --wikipedia")

    started = time.perf_counter()
    output = args.output_dir / EXTENDED_FILE
    if args.qa is None:
        pool = args.pool or DEFAULT_POOL
        separate_output(output, [pool])
        mode = f"mode=pool pool={pool}"
    else:
        separate_output(output, [args.qa, args.wikipedia, *args.exclude_pool])
        mode = f"mode=build qa={args.qa} wikipedia={args.wikipedia}"
        if args.exclude_pool:
            mode += f" exclude={','.join(map(str, args.exclude_pool))}"
    print(f"[musique-ext] {mode} tokenizer={args.model_path} -> {output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path.expanduser(), local_files_only=True)
    with ExitStack() as stack:
        if args.qa is not None:
            folder = args.save_pool_dir or Path(stack.enter_context(TemporaryDirectory()))
            stats = build_extended_qa_pool(
                args.qa, args.wikipedia, folder, tokenizer, source="musique", split="dev",
                reserved_wiki=True, excluded_pools=args.exclude_pool,
            )
            pool = folder / "dev.jsonl"
            saved = f" saved={pool}" if args.save_pool_dir else ""
            samples = stats["samples"].get("musique", 0)
            print(f"[musique-ext] pool samples={samples:,}{saved}", flush=True)
        count = 0
        with atomic_output(output) as stream:
            for row in materialize_extended_rows(_pool_rows(pool), tokenizer):
                write_row(stream, row)
                count += 1
            if not count:
                raise ValueError(f"{pool}: empty dataset")
    elapsed = time.perf_counter() - started
    print(f"[musique-ext] samples={count:,} saved={output} elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
