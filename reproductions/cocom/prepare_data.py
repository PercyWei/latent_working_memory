"""从 PISCO 的检索结果中提取带参考答案的 COCOM 微调数据。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from benchmarks.io import write_json


def clean_strings(value):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [s.strip() for s in value if isinstance(s, str) and s.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path,
                        default=Path("data/reproductions/pisco/finetune_pisco_rag.jsonl"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/reproductions/cocom/finetune_multi_qa.jsonl"))
    parser.add_argument("--model-path", type=Path, required=True, help="本地 tokenizer 目录")
    parser.add_argument("--topk-docs", type=int, default=5)
    parser.add_argument("--max-query-tokens", type=int, default=128)
    parser.add_argument("--max-label-tokens", type=int, default=64)
    parser.add_argument("--max-samples", type=int, help="最多写入的有效样本数")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    for key in ("topk_docs", "max_query_tokens", "max_label_tokens", "max_samples"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be a positive integer")

    source = args.source.expanduser()
    output = args.output.expanduser()
    model_path = args.model_path.expanduser()
    temporary = Path(str(output) + ".tmp")
    metadata = output.parent / "preparation.json"
    if source.resolve() in {output.resolve(), temporary.resolve(), metadata.resolve()}:
        parser.error("--output must be separate from --source")
    if output == metadata:
        parser.error("--output must be separate from preparation.json")
    if not args.overwrite and output.is_file() and output.stat().st_size:
        print(f"skip existing output={output}")
        return

    started = perf_counter()
    print(f"COCOM | source={source} | output={output}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    input_rows = kept_rows = dropped_empty = dropped_query_len = dropped_label_len = 0
    try:
        with source.open(encoding="utf-8") as stream, temporary.open("w", encoding="utf-8") as dest:
            for input_rows, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{source}:{input_rows}: expected a JSON object")
                docs = clean_strings(row.get("docs"))[:args.topk_docs]
                query = row.get("query", row.get("question", row.get("prompt")))
                query = query.strip() if isinstance(query, str) else ""
                labels = clean_strings(row.get("labels", row.get("label", row.get("answer"))))
                if not docs or not query or not labels:
                    dropped_empty += 1
                elif len(tokenizer.encode(query, add_special_tokens=False)) > args.max_query_tokens:
                    dropped_query_len += 1
                elif len(tokenizer.encode(labels[0], add_special_tokens=False)) > args.max_label_tokens:
                    dropped_label_len += 1
                else:
                    clean = {"q_id": row["q_id"]} if row.get("q_id") is not None else {}
                    clean.update(docs=docs, query=query, labels=labels)
                    dest.write(json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n")
                    kept_rows += 1
                if input_rows % 50_000 == 0:
                    print(f"rows={input_rows} | kept={kept_rows} "
                          f"| elapsed={perf_counter() - started:.1f}s")
                if kept_rows == args.max_samples:
                    break
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    elapsed = perf_counter() - started
    write_json(metadata, {
        "source": str(source), "output": str(output), "model_path": str(model_path),
        "topk_docs": args.topk_docs, "max_query_tokens": args.max_query_tokens,
        "max_label_tokens": args.max_label_tokens, "input_rows": input_rows, "kept_rows": kept_rows,
        "dropped_empty": dropped_empty, "dropped_query_len": dropped_query_len,
        "dropped_label_len": dropped_label_len, "elapsed_seconds": elapsed,
    })
    print(f"source={source} | output={output} | rows={input_rows} | kept={kept_rows} "
          f"| empty={dropped_empty} | long_query={dropped_query_len} "
          f"| long_label={dropped_label_len} | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
