"""为评估入口配置裁判开关，并在项目根环境启动评分。"""

import argparse
from pathlib import Path
import re
import subprocess


def _provider_name(value):
    if not re.fullmatch(r"[a-zA-Z0-9_]+", value):
        raise argparse.ArgumentTypeError("渠道名只能包含英文字母、数字和下划线")
    return value.lower()


def add_judge_provider_argument(parser):
    parser.add_argument("--judge-provider", type=_provider_name,
                        help="裁判 API 渠道，如 official 读取 OPENAI_API_KEY_OFFICIAL 和 OPENAI_BASE_URL_OFFICIAL，省略时使用无后缀配置")


def add_judge_arguments(parser):
    add_judge_provider_argument(parser)
    parser.add_argument("--judge", action="store_true", default=True,
                        help="在保存官方指标后计算 Judge Accuracy，默认开启")
    parser.add_argument("--no-llm-as-judge", dest="judge", action="store_false",
                        help="只计算官方指标")


def run_answer_judge(directory, resume, judge_provider=None, module="benchmarks.judge_score"):
    root = Path(__file__).resolve().parents[1]
    command = ["uv", "run", "--frozen", "python", "-m", module,
               "--run-dir", str(directory)]
    if resume:
        command.append("--resume")
    if judge_provider is not None:
        command.extend(["--judge-provider", judge_provider])
    print(f"Judge | {judge_provider or 'default'} | scoring | {directory}", flush=True)
    subprocess.run(command, cwd=root, check=True)
