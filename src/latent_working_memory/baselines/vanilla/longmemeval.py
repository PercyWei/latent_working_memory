"""LongMemEval 使用公共问答阅读器，长历史按块预填以控制激活显存。"""

from benchmarks.longmemeval.evaluate import add_evaluation_arguments
from latent_working_memory.baselines.reader import parse_chat_evaluation


def parse_longmemeval_evaluation(parser, argv, output_root):
    add_evaluation_arguments(parser, output_root, checkpoint_layout=True)
    args, settings = parse_chat_evaluation(parser, argv)
    settings["prefill_chunk_size"] = 4096
    return args, settings
