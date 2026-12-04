"""全量清洗 2WikiMultihopQA 和 HotpotQA。"""

import argparse
from pathlib import Path

from . import hotpotqa, two_wiki
from .common import run_clean, separate_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "2wiki", "hotpotqa"), default="all")
    parser.add_argument("--two-wiki-input", type=Path, default=two_wiki.DEFAULT_INPUT)
    parser.add_argument("--two-wiki-output", type=Path, default=two_wiki.DEFAULT_OUTPUT)
    parser.add_argument("--hotpot-input", type=Path, default=hotpotqa.DEFAULT_INPUT)
    parser.add_argument("--hotpot-output", type=Path, default=hotpotqa.DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.dataset == "all":
        inputs = [args.two_wiki_input, args.hotpot_input]
        separate_output(args.two_wiki_output, inputs)
        separate_output(args.hotpot_output, [*inputs, args.two_wiki_output])
    if args.dataset in ("all", "2wiki"):
        run_clean("2wiki", two_wiki.clean_two_wiki, args.two_wiki_input, args.two_wiki_output)
    if args.dataset in ("all", "hotpotqa"):
        run_clean("hotpotqa", hotpotqa.clean_hotpotqa, args.hotpot_input, args.hotpot_output)


if __name__ == "__main__":
    main()
