"""Step 1：沿嵌套干扰梯度生成回答，固定倍率时附加证据切片剥离对照。"""

from .experiment import common_parser, run_longmemeval


def main():
    parser = common_parser(__doc__, step=1, levels=["0", "2", "4", "8", "16", "32", "all"])
    run_longmemeval(parser.parse_args())


if __name__ == "__main__":
    main()
