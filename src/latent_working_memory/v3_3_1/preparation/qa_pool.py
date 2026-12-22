"""保留原生段落标注，用高相关干扰段和随机干扰段扩长 QA。"""

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

from transformers import AutoTokenizer

from benchmarks.qa_extension.pool import build_extended_qa_pool, write_row

from ..config import DEFAULT_MODEL_PATH
from . import parametric_filter


def _filter_source(
    rows, seed, max_keep, model, tokenizer, model_path, device, batch_size, max_new_tokens,
):
    order = list(range(len(rows)))
    if max_keep is not None:
        random.Random(seed).shuffle(order)
    # 子进程按候选顺序截断配额，写出 QA 时再恢复来源行序。
    records = [
        {
            "index": i, "question": row["question"],
            "references": [row["answer"], *row.get("answer_aliases", [])],
        }
        for i, row in enumerate(rows[j] for j in order)
    ]
    if model is not None:
        kept, stats = parametric_filter.filter_parametric_records(
            records, model, tokenizer, batch_size=batch_size, max_new_tokens=max_new_tokens,
            max_keep=max_keep,
        )
        indices = [r["index"] for r in kept]
    else:
        with TemporaryDirectory(prefix="lwm-parametric-") as temp:
            input_path, output_path = Path(temp) / "candidates.jsonl", Path(temp) / "result.json"
            with input_path.open("w", encoding="utf-8") as stream:
                for record in records:
                    write_row(stream, record)
            args = [
                "--input", str(input_path), "--output", str(output_path),
                "--model-path", str(model_path), "--device", str(device),
                "--batch-size", str(batch_size),
                "--max-new-tokens", str(max_new_tokens),
            ]
            if max_keep is not None:
                args.extend(("--max-keep", str(max_keep)))
            parametric_filter.main(args)
            result = json.loads(output_path.read_text(encoding="utf-8"))
        indices, stats = result["kept_indices"], result["stats"]
    return [rows[i] for i in sorted(order[j] for j in indices)], stats


def build_qa_pool(
    qa_path,
    wikipedia_path,
    output_dir,
    tokenizer,
    source,
    min_tokens=16384,
    max_tokens=32768,
    seed=42,
    dev_ext=False,
    max_paragraph_tokens=2048,
    train_pool: str | Path | Sequence[str | Path] | None = None,
    max_per_source=None,
    relevant_ratio=0.5,
    include_qa_distractors=True,
    filter_parametric=False,
    filter_model=None,
    filter_batch_size=64,
    filter_max_new_tokens=32,
    model_path=DEFAULT_MODEL_PATH,
    device="cuda",
):
    if dev_ext and filter_parametric:
        raise ValueError("parametric filtering is forbidden for dev-ext")
    if max_per_source is not None and dev_ext:
        raise ValueError("max_per_source is only used for training QA")
    sources = [source] if isinstance(source, str) else list(source)
    if dev_ext and sources != ["musique"]:
        raise ValueError("dev-ext requires an isolated MuSiQue dev input")
    train_pools = (train_pool,) if isinstance(train_pool, (str, Path)) else train_pool or ()
    if train_pools and not dev_ext:
        raise ValueError("train_pool is only used for MuSiQue-dev-ext")

    parametric_stats = Counter(evaluated=0, kept=0, filtered=0)
    filter_stats = {"parametric_filter": dict(parametric_stats) if filter_parametric else None}

    def filter_rows(rows, source_seed):
        kept, filtered = _filter_source(
            rows, f"{source_seed}:parametric", max_per_source, filter_model, tokenizer,
            model_path, device, filter_batch_size, filter_max_new_tokens,
        )
        parametric_stats.update(filtered)
        filter_stats["parametric_filter"] = dict(parametric_stats)
        return kept

    return build_extended_qa_pool(
        qa_path, wikipedia_path, output_dir, tokenizer, sources,
        min_tokens=min_tokens, max_tokens=max_tokens, seed=seed,
        split="dev" if dev_ext else "train", reserved_wiki=dev_ext,
        max_paragraph_tokens=max_paragraph_tokens, excluded_pools=train_pools,
        max_per_source=max_per_source, relevant_ratio=relevant_ratio,
        include_qa_distractors=include_qa_distractors,
        row_filter=filter_rows if filter_parametric else None, filter_stats=filter_stats,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", required=True, action="append", help="本地 QA 文件，可按来源重复")
    parser.add_argument(
        "--source",
        choices=("musique", "hotpotqa", "2wiki", "unlabeled"),
        required=True,
        action="append",
    )
    parser.add_argument("--wikipedia", required=True, help="含 title、text 的 Wikipedia train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-tokens", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-paragraph-tokens", type=int, default=2048)
    parser.add_argument("--max-per-source", type=int, default=None, help="每个 QA 输入的抽样上限")
    parser.add_argument("--relevant-ratio", type=float, default=0.5)
    parser.add_argument("--no-qa-distractors", action="store_true", help="不混入同 split QA 干扰段")
    parser.add_argument("--filter-parametric", action="store_true", help="过滤基座模型可裸答的训练题")
    parser.add_argument("--filter-batch-size", type=int, default=64)
    parser.add_argument("--filter-max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ext", action="store_true", help="单独构造 MuSiQue-dev-ext")
    parser.add_argument("--train-pool", action="append", help="dev-ext 去重所用的 Gold QA 文件，可重复")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda", help="裸答过滤设备")
    args = parser.parse_args(argv)
    if args.dev_ext and args.filter_parametric:
        raise ValueError("parametric filtering is forbidden for dev-ext")
    output = Path(args.output_dir) / ("dev.jsonl" if args.dev_ext else "all.jsonl")
    mode = "dev-ext" if args.dev_ext else "train"
    sources = dict.fromkeys(args.source)
    limit = f" max_per_source={args.max_per_source:,}" if args.max_per_source is not None else ""
    start = time.perf_counter()
    print(f"[qa_pool] mode={mode} sources={','.join(sources)}{limit} -> {output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.model_path).expanduser()), local_files_only=True
    )
    stats = build_qa_pool(
        args.qa,
        args.wikipedia,
        args.output_dir,
        tokenizer,
        args.source,
        args.min_tokens,
        args.max_tokens,
        args.seed,
        args.dev_ext,
        max_paragraph_tokens=args.max_paragraph_tokens,
        train_pool=args.train_pool,
        max_per_source=args.max_per_source,
        relevant_ratio=args.relevant_ratio,
        include_qa_distractors=not args.no_qa_distractors,
        filter_parametric=args.filter_parametric,
        filter_batch_size=args.filter_batch_size,
        filter_max_new_tokens=args.filter_max_new_tokens,
        model_path=args.model_path,
        device=args.device,
    )
    elapsed = time.perf_counter() - start
    samples = " ".join(f"{source}={stats['samples'].get(source, 0):,}" for source in sources)
    distractors = stats["added_distractors"]
    pool = stats["distractor_pool"]
    parametric = stats["parametric_filter"]
    filtered = "" if parametric is None else (
        f" parametric(kept={parametric['kept']:,}/{parametric['evaluated']:,} "
        f"filtered={parametric['filtered']:,})"
    )
    print(
        f"[qa_pool] done: samples({samples}) "
        f"pool(wikipedia={pool['wikipedia']:,} qa={pool['qa']:,}) "
        f"distractors(relevant={distractors['relevant']:,} random={distractors['random']:,})"
        f"{filtered} saved={output} ({elapsed:.1f}s)",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    main()
