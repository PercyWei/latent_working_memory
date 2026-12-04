"""Step 3：在 LongMemEval 或 LoCoMo 扫描中深层注意力长度校准。"""

from .experiment import common_parser, run_locomo, run_longmemeval


def main():
    parser = common_parser(__doc__, step=3, levels=["all"])
    parser.add_argument("--benchmark", choices=["longmemeval", "locomo"], default="longmemeval")
    parser.add_argument("--gamma", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5])
    parser.add_argument("--m0", type=int, help="软词元基准数")
    parser.add_argument("--demean-soft-values", action="store_true")
    parser.add_argument("--unclamped-ratio", action="store_true", help="M < M0 时使用原始对数项")
    args = parser.parse_args()
    if args.benchmark == "locomo":
        run_locomo(args)
    else:
        run_longmemeval(args)


if __name__ == "__main__":
    main()
