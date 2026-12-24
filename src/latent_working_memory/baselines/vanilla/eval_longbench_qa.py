"""使用完整上下文评估 LongBench-QA，生成回答后计算官方 Answer F1。"""

import argparse
from pathlib import Path

from benchmarks.longbench_qa.evaluate import add_evaluation_arguments, run_evaluation
from latent_working_memory.baselines.reader import parse_chat_evaluation, reader_checkpoint_name

from .locomo import load_adapter as load_document_adapter, summarize_metrics


def load_adapter(settings):
    return load_document_adapter(settings, prefill_chunk_size=settings["prefill_chunk_size"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[4]
    add_evaluation_arguments(
        parser, root / "artifacts/baselines/vanilla", checkpoint_layout=True,
    )
    args, settings = parse_chat_evaluation(parser, argv)
    settings["prefill_chunk_size"] = 4096
    return run_evaluation(
        args, "vanilla", settings, load_adapter, output_name="",
        checkpoint_name=reader_checkpoint_name(settings), summarize_method=summarize_metrics,
    )


if __name__ == "__main__":
    # python -m 启动时需记录 worker 能导入的模块名。
    load_adapter.__module__ = __spec__.name
    main()
