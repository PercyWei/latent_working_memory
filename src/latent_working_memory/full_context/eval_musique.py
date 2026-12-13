"""使用完整上下文评估 MuSiQue-Ans，生成回答后计算官方 Answer F1 与 EM。"""

import argparse
from pathlib import Path

from benchmarks.musique.data import INPUT_VARIANTS
from benchmarks.musique.evaluate import add_evaluation_arguments, run_evaluation
from latent_working_memory.v3_3_1.evaluation.qa import (
    DISPERSION_RATIO, FULL_CONTEXT_CHUNK_TOKENS, MAX_CONTEXT_TOKENS,
)
from latent_working_memory.v3_3_1.training.samples import QA_SYSTEM_PROMPT

from .model import parse_chat_evaluation
from .musique import load_adapter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    add_evaluation_arguments(parser, root / "artifacts/baselines/full_context", checkpoint_layout=True)
    parser.add_argument("--input-variant", choices=INPUT_VARIANTS, default="official",
                        help="全部候选按官方顺序输入（默认），或使用 v3.3.1 的扩长版")
    parser.set_defaults(benchmark_data=None, max_new_tokens=32)
    args, settings = parse_chat_evaluation(parser, argv)
    extended = args.input_variant == "v331-ext"
    if args.benchmark_data is None:
        args.benchmark_data = root / ("data/v3-3-1/musique-dev-ext" if extended else "data/benchmarks/musique")
    settings.update(input_variant=args.input_variant, system_prompt=QA_SYSTEM_PROMPT,
                    max_tokens=MAX_CONTEXT_TOKENS, prefill_chunk_size=4096)
    if extended:
        if args.output_id is None:
            args.output_id = "musique-dev-ext"
        settings.update(max_chunk_tokens=FULL_CONTEXT_CHUNK_TOKENS, dispersion_ratio=DISPERSION_RATIO)
    model_name = Path(settings["model"]["model_name_or_path"]).name
    return run_evaluation(args, "full-context", settings, load_adapter,
                          output_name="", checkpoint_name=model_name)


if __name__ == "__main__":
    main()
