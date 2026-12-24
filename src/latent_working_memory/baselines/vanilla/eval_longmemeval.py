"""使用完整上下文评估 LongMemEval-S 与 Oracle，生成回答后自动评分。"""

import argparse
from pathlib import Path

from benchmarks.longmemeval.evaluate import run_evaluation
from latent_working_memory.baselines.reader import reader_checkpoint_name

from .locomo import load_adapter, summarize_metrics
from .longmemeval import parse_longmemeval_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[4]
    args, settings = parse_longmemeval_evaluation(parser, argv, root / "artifacts/baselines/vanilla")
    return run_evaluation(
        args, "vanilla", settings, load_adapter, output_name="",
        checkpoint_name=reader_checkpoint_name(settings), summarize_method=summarize_metrics,
    )


if __name__ == "__main__":
    main()
