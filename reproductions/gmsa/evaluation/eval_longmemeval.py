"""使用 GMSA 生成 LongMemEval 回答并自动评分。"""

import argparse
from pathlib import Path

from benchmarks.longmemeval.evaluate import add_evaluation_arguments, run_evaluation
from .model import (
    add_arguments, checkpoint_display_name, configuration, load_longmemeval_adapter, output_name,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    add_evaluation_arguments(parser, root / "artifacts/reproductions/gmsa", checkpoint_layout=True)
    add_arguments(parser)
    args = parser.parse_args(argv)
    settings = configuration(parser, args)
    return run_evaluation(args, "gmsa", settings, load_longmemeval_adapter,
                          checkpoint_name=checkpoint_display_name(settings["checkpoint"]),
                          output_name=output_name(settings))


if __name__ == "__main__":
    main()
