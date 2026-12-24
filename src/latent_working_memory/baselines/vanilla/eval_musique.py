"""使用完整上下文评估 MuSiQue-Ans，生成回答后计算官方 Answer F1 与 EM。"""

import argparse
from pathlib import Path

from benchmarks.musique.evaluate import add_evaluation_arguments, run_evaluation
from latent_working_memory.baselines.reader import parse_chat_evaluation, reader_checkpoint_name

from .locomo import summarize_metrics
from .musique import load_adapter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[4]
    add_evaluation_arguments(parser, root / "artifacts/baselines/vanilla", checkpoint_layout=True)
    args, settings = parse_chat_evaluation(parser, argv)
    settings["prefill_chunk_size"] = 4096
    if args.input_variant == "ext" and args.output_id is None:
        args.output_id = "musique-dev-ext"
    return run_evaluation(
        args, "vanilla", settings, load_adapter, output_name="",
        checkpoint_name=reader_checkpoint_name(settings), summarize_method=summarize_metrics,
    )


if __name__ == "__main__":
    main()
