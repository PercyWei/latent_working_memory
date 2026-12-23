"""用 Qwen3 分词器把 long-llm 训练集转换为 SSA 的预训练或微调样本。"""

import argparse
from bisect import bisect_left, bisect_right
import json
from operator import itemgetter
from pathlib import Path
import random
import re
from time import perf_counter

from transformers import AutoTokenizer

from benchmarks.io import write_json, write_jsonl
from .modeling_qwen3 import GIST_TOKENS, add_gist_tokens
from .source.ssa.src.data import gist


RAW = Path("data/reproductions/long-llm")
DEFAULT_FILES = {
    "pt": ["redpajama/train.json"],
    "ft": [
        "gpt/one_detail_book.train.16K.json", "gpt/one_detail_paper.train.16K.json",
        "longalpaca/train.json", "booksum/train.16K.json", "needle/train.16K.json",
        "redpajama/train.json[5000]",
    ],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pt", "ft"), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-file", nargs="+", action="extend", help="路径末尾可加 [N] 限量")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, nargs="+", default=[8])
    parser.add_argument("--meta-gist", type=int, choices=(0, 1), default=0)
    parser.add_argument("--sink-size", type=int, default=3)
    parser.add_argument("--min-length", type=int, default=7000)
    parser.add_argument("--max-length", type=int, default=20000)
    parser.add_argument("--prefix-ratio-min", type=float, default=0.5)
    parser.add_argument("--prefix-ratio-max", type=float, default=0.8)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not args.train_file:
        args.train_file = [str(RAW / name) for name in DEFAULT_FILES[args.mode]]
    if len(args.chunk_size) != args.meta_gist + 1 or min(args.chunk_size) < 1:
        parser.error("--chunk-size requires one positive size per gist level")
    if args.sink_size < 0 or not 1 <= args.min_length <= args.max_length:
        parser.error("expected --sink-size >= 0 and 1 <= --min-length <= --max-length")
    if not 0 < args.prefix_ratio_min <= args.prefix_ratio_max < 1:
        parser.error("expected 0 < --prefix-ratio-min <= --prefix-ratio-max < 1")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    return args


def _records(path):
    """顺序解析 JSON 数组和 JSONL，long-llm 的 .json 也可能是逐行记录。"""
    with path.open(encoding="utf-8") as stream:
        decoder = json.JSONDecoder()

        def skip_space(buf):
            while not buf.strip():
                buf = stream.read(65536)
                if not buf:
                    return ""
            return buf.lstrip()

        buf = skip_space("")
        array = buf.startswith("[")
        if array:
            buf = skip_space(buf[1:])
        first = True
        while buf and not (array and buf.startswith("]")):
            if array and not first:
                if not buf.startswith(","):
                    raise ValueError(f"{path}: expected a comma between records")
                buf = skip_space(buf[1:])
            while True:
                try:
                    row, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError as error:
                    # 分块边界可能落在字符串或六字符的 Unicode 转义内部。
                    if error.pos + 6 < len(buf) and not error.msg.startswith("Unterminated string"):
                        raise
                    chunk = stream.read(65536)
                    if not chunk:
                        raise
                    buf += chunk
            yield row
            first = False
            buf = skip_space(buf[end:])
        if array and (not buf or skip_space(buf[1:])):
            raise ValueError(f"{path}: invalid end of JSON array")


def _chat_targets(messages, text, encoded, tokenizer):
    # 整段对话只分词一次，以模板字符偏移界定助手正文和 EOS，排除模板的换行。
    labels = [-100] * len(encoded.input_ids)
    offsets = encoded.offset_mapping
    prefix_end = None
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        if prefix_end is None:
            if not i or messages[i - 1]["role"] != "user":
                raise ValueError("expected user context before the first assistant reply")
            context = tokenizer.apply_chat_template(messages[:i], tokenize=False)
            context = context.rstrip().removesuffix(tokenizer.eos_token)
            prefix_end = bisect_right(offsets, len(context), key=itemgetter(1))
        prompt = tokenizer.apply_chat_template(
            messages[:i], tokenize=False, add_generation_prompt=True,
        )
        reply = tokenizer.apply_chat_template(messages[:i + 1], tokenize=False).rstrip()
        if not text.startswith(reply) or not reply.startswith(prompt):
            raise ValueError("inconsistent assistant prefix in chat template")
        start = bisect_left(offsets, len(prompt), key=itemgetter(0))
        stop = bisect_right(offsets, len(reply), key=itemgetter(1))
        if stop <= start or encoded.input_ids[stop - 1] != tokenizer.eos_token_id:
            raise ValueError("expected an EOS token after the assistant reply")
        labels[start:stop] = encoded.input_ids[start:stop]
    return prefix_end, labels


def _encode(row, tokenizer, gist_ids, args, rng):
    messages = None
    if "text" in row:
        contents = [row["text"]]
    elif args.mode == "ft":
        roles = {"human": "user", "gpt": "assistant"}
        messages = []
        for turn in row["conversations"]:
            if "from" in turn:
                role = roles.get(turn["from"], turn["from"])
                turn = {"role": role, "content": turn["value"]}
            messages.append(turn)
        contents = [turn["content"] for turn in messages]
    else:
        raise ValueError("pt requires a text field")
    if any(token in content for content in contents for token in GIST_TOKENS):
        raise ValueError("SSA input contains reserved gist tokens")
    text = (row["text"] if messages is None
            else tokenizer.apply_chat_template(messages, tokenize=False))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=messages is not None)
    ids = encoded.input_ids
    if not args.min_length <= len(ids) <= args.max_length:
        return None
    if messages is None:
        if len(ids) < 2:
            return None
        ratio = rng.uniform(args.prefix_ratio_min, args.prefix_ratio_max)
        split = max(1, int(len(ids) * ratio))
        if ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
        labels = ids
    else:
        # 选择注意力从最后一个 gist 后开始，全部答复及后续对话都留在这个后缀中。
        split, labels = _chat_targets(messages, text, encoded, tokenizer)
        if not split:
            return None
    if args.meta_gist:
        prefix = gist.insert_hierarchical_gist_tokens(
            ids[:split], gist_ids[:2], *args.chunk_size, tokenizer, args.sink_size,
        )
    else:
        prefix = gist.insert_gist_tokens_word_aware(
            ids[:split], gist_ids, args.chunk_size[0], tokenizer, args.sink_size,
        )
    inputs = prefix + ids[split:]
    targets = [-100] * len(prefix) + labels[split:]
    return {"input_ids": inputs, "labels": targets, "length": len(inputs)}


def _examples(args, tokenizer, gist_ids, stats):
    rng = random.Random(args.seed)
    for spec in args.train_file:
        match = re.fullmatch(r"(.+?)(?:\[(\d+)\])?", spec)
        path = Path(match[1]).expanduser()
        cap = int(match[2]) if match[2] else None
        if cap == 0:
            continue
        if path.resolve() == (args.output_dir / "train.jsonl").resolve():
            raise ValueError("train.jsonl must differ from the input files")
        accepted = 0
        for row in _records(path):
            sample = _encode(row, tokenizer, gist_ids, args, rng)
            if sample is None:
                continue
            yield sample
            accepted += 1
            stats["num_samples"] += 1
            stats["max_augmented_length"] = max(stats["max_augmented_length"], sample["length"])
            if accepted == cap or stats["num_samples"] == args.max_samples:
                break
        print(f"input={spec} | samples={accepted:,}", flush=True)
        if stats["num_samples"] == args.max_samples:
            break


def main(argv=None):
    args = parse_args(argv)
    start = perf_counter()
    output = args.output_dir / "train.jsonl"
    print(f"SSA {args.mode} | model={args.model_path} | output={output}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    gist_ids = add_gist_tokens(tokenizer)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        **vars(args), "output_dir": str(args.output_dir), "model_path": str(args.model_path),
        "gist_token_ids": gist_ids, "num_samples": 0, "max_augmented_length": 0,
    }
    write_jsonl(output, _examples(args, tokenizer, gist_ids, stats))
    stats["elapsed_seconds"] = perf_counter() - start
    write_json(args.output_dir / "preparation.json", stats)
    print(
        f"samples={stats['num_samples']:,} | max_augmented_length={stats['max_augmented_length']:,}"
        f" | elapsed={stats['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
