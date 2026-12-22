"""使用 Activation Beacon 生成 LongMemEval 回答并自动评分。"""

import argparse
from pathlib import Path

from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from benchmarks.longmemeval.evaluate import add_evaluation_arguments, run_evaluation
from .adapter import summarize_metrics
from .model import add_arguments, configuration, load_adapter, output_name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    output_root = root / "artifacts/reproductions/activation_beacon"
    add_evaluation_arguments(parser, output_root, checkpoint_layout=True)
    add_arguments(parser)
    args = parser.parse_args(argv)
    settings = {**configuration(parser, args), "system_prompt": QA_SYSTEM_PROMPT}
    return run_evaluation(
        args, "activation-beacon", settings, load_adapter,
        checkpoint_name=Path(settings["checkpoint"]).name,
        output_name=output_name(settings),
        summarize_method=summarize_metrics,
    )


if __name__ == "__main__":
    main()
