"""使用 Dense-RAG 评估 LongBench Pro。"""

import argparse
from pathlib import Path

from benchmarks.longbench_pro.evaluate import add_evaluation_arguments, run_evaluation
from latent_working_memory.baselines.rag import summarize_rag_metrics
from latent_working_memory.baselines.reader import reader_checkpoint_name

from .adapter import load_adapter, parse_dense_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[4]
    add_evaluation_arguments(
        parser, root / "artifacts/baselines/dense_rag", checkpoint_layout=True,
        scoring_embedding_prefix="scoring-embedding",
    )
    args, settings = parse_dense_evaluation(parser, argv)
    tag = settings["retrieval"]["budget_tag"]
    return run_evaluation(
        args, "dense-rag", settings, load_adapter, output_name=tag,
        checkpoint_name=reader_checkpoint_name(settings), summarize_method=summarize_rag_metrics,
    )


if __name__ == "__main__":
    main()
