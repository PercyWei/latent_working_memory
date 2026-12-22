"""七种基线共用的 LongMemEval 评估入口，生成回答后调用项目根环境逐题评分。"""

from pathlib import Path

from benchmarks.generation import load_scored_summary
from benchmarks.io import run_lock
from benchmarks.judge_launch import add_judge_provider_argument, run_answer_judge
from benchmarks.output import add_output_arguments, evaluation_directory
from benchmarks.parallel import resolve_generation_devices
from latent_working_memory.prompts import QA_SYSTEM_PROMPT
from .data import LONGMEMEVAL_FILES, QUESTION_FORMAT, SESSION_HEADER, TURN_FORMAT
from .generate import run_generation


def add_evaluation_arguments(parser, output_root, checkpoint_layout=False):
    root = Path(__file__).resolve().parents[2]
    # 要求完整参数名，避免把 --benchmark 解析为 --benchmark-data。
    parser.allow_abbrev = False
    parser.add_argument("--split", choices=LONGMEMEVAL_FILES, default="longmemeval_s_cleaned",
                        help="选择 LongMemEval 的 S 或 Oracle 设置，默认 longmemeval_s_cleaned")
    parser.add_argument("--benchmark-data", type=Path, default=root / "data/benchmarks/longmemeval")
    add_output_arguments(parser, output_root, checkpoint_layout)
    add_judge_provider_argument(parser)
    parser.add_argument("--batch-size-per-gpu", type=int, default=1, help="每卡批处理数，默认 1")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="每题的回答 token 上限")
    parser.add_argument("--resume", action="store_true",
                        help="沿用原输出目录和配置，补齐未完成的回答和评分")


def run_evaluation(
    args, method, settings, load_adapter, output_name, checkpoint_name=None, summarize_method=None,
):
    directory = evaluation_directory(args, args.split, output_name, checkpoint_name)
    devices = resolve_generation_devices(args)
    settings = {
        **settings, "max_new_tokens": args.max_new_tokens, "decoding": "greedy",
        "system_prompt": QA_SYSTEM_PROMPT, "session_header": SESSION_HEADER,
        "turn_format": TURN_FORMAT, "question_format": QUESTION_FORMAT,
    }
    predictions = run_generation(
        args.split, args.benchmark_data, args.output_root, args.output_id, method, settings,
        load_adapter, args.batch_size_per_gpu, args.resume, devices=devices,
        output_directory=directory,
    )
    run_answer_judge(
        predictions.parent, args.resume, args.judge_provider, module="benchmarks.longmemeval.score",
    )
    if summarize_method is not None:
        with run_lock(directory):
            load_scored_summary(directory, summarize_method)
    return predictions
