"""使用 LCLM 生成 LongMemEval 回答并自动评分。"""

import argparse
from pathlib import Path

from benchmarks.longmemeval.evaluate import add_evaluation_arguments, run_evaluation
from .locomo_adapter import summarize_metrics
from .model import add_arguments, configuration, load_longmemeval_adapter, output_name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    add_evaluation_arguments(parser, root / "artifacts/reproductions/lclm", checkpoint_layout=True)
    add_arguments(parser)
    args = parser.parse_args(argv)
    settings = configuration(parser, args)
    return run_evaluation(args, "lclm", settings, load_longmemeval_adapter,
                          checkpoint_name=Path(settings["checkpoint"]).name,
                          output_name=output_name(settings),
                          summarize_method=summarize_metrics)


if __name__ == "__main__":
    main()
