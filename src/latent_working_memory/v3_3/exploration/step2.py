"""Step 2：逐层采集首步状态，在相同物理位置上对比软词元与普通文本。"""

from .experiment import common_parser, run_longmemeval


def main():
    parser = common_parser(__doc__, step=2, levels=["0", "8", "32", "all"])
    run_longmemeval(parser.parse_args())


if __name__ == "__main__":
    main()
