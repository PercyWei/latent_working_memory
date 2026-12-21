#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
dataset=all
output_dir=data/reproductions/pisco
pretrain_samples=500000
finetune_samples=500000

fail() { printf '错误：%s\n' "$1" >&2; exit 2; }
while (( $# )); do
  case "$1" in
    -h|--help)
      cat <<'EOF'
用法：download_data.sh [--dataset pretrain|finetune|all] [--output-dir PATH]
                       [--pretrain-samples N] [--finetune-samples N]
默认将两个训练集各取前 500000 条，写至 data/reproductions/pisco。
EOF
      exit 0 ;;
    --dataset|--output-dir|--pretrain-samples|--finetune-samples)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 缺少参数值" ;;
    *) fail "未知参数：$1" ;;
  esac
  case "$1" in
    --dataset) dataset="$2" ;;
    --output-dir) output_dir="$2" ;;
    --pretrain-samples) pretrain_samples="$2" ;;
    --finetune-samples) finetune_samples="$2" ;;
  esac
  shift 2
done
[[ $pretrain_samples =~ ^[1-9][0-9]*$ ]] || fail "--pretrain-samples 需要正整数"
[[ $finetune_samples =~ ^[1-9][0-9]*$ ]] || fail "--finetune-samples 需要正整数"

download() {
  local destination="$output_dir/$2"
  if [[ -s "$destination" ]]; then
    printf '已存在，跳过下载：%s\n' "$destination"
    return 0
  fi
  mkdir -p "$output_dir"
  python -u - "$1" "$destination" "$3" <<'PY'
from itertools import islice
import json
from pathlib import Path
import sys
from time import perf_counter

from datasets import load_dataset

source, output, limit = sys.argv[1:]
start = perf_counter()
print(f"dataset={source} | samples<={limit} | output={output}")
rows = load_dataset(source, split="train", streaming=True)
temp = Path(output + ".tmp")
count = 0
with temp.open("w", encoding="utf-8") as stream:
    for count, row in enumerate(islice(rows, int(limit)), 1):
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if count % 50000 == 0:
            print(f"samples={count} | elapsed={perf_counter() - start:.1f}s")
temp.replace(output)
print(f"saved={output} | samples={count} | elapsed={perf_counter() - start:.1f}s")
PY
}

case "$dataset" in
  pretrain|finetune|all) ;;
  *) fail "未知数据集：${dataset}（可选 pretrain、finetune、all）" ;;
esac
if [[ $dataset != finetune ]]; then
  download EleutherAI/SmolLM2-135M-10B pretrain_smollm2.jsonl "$pretrain_samples"
fi
if [[ $dataset != pretrain ]]; then
  download maxoul/pisco_finetuning_data finetune_pisco_rag.jsonl "$finetune_samples"
fi
