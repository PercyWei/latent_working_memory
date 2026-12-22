#!/usr/bin/env bash
set -euo pipefail

LWM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$LWM_ROOT"

fail() { printf '错误：%s\n' "$*" >&2; exit 2; }
require_value() {
  [[ $# -ge 2 && -n $2 && $2 != --* ]] || fail "$1 缺少参数值"
}
expand_user_path() {
  case "$1" in
    '~') printf '%s\n' "$HOME" ;;
    '~/'*) printf '%s/%s\n' "$HOME" "${1#\~/}" ;;
    *) printf '%s\n' "$1" ;;
  esac
}

benchmark=all
raw_root=data/raw
data_root=data/benchmarks
ruler_revision=c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a
longmemeval_revision=98d7416c24c778c2fee6e6f3006e7a073259d48f
musique_revision=a7d9f9adf6191604fc67cde318ee1a86fcf7babc
longbench_revision=5e628be450b7e67fb7ae6e201bd6d8f7056f7672
babilong_revision=ee0d588794c7ac098062ee0d247c733d62e94fe2
longbench_pro_revision=4996884deae51f5e5d23c88da9d857fc54e5fa15
hf_endpoint="${HF_ENDPOINT:-https://hf-mirror.com}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --benchmark) require_value "$@"; benchmark="$2"; shift 2 ;;
    --raw-root) require_value "$@"; raw_root="$2"; shift 2 ;;
    --data-root) require_value "$@"; data_root="$2"; shift 2 ;;
    *) fail "未知参数：$1" ;;
  esac
done

case "$benchmark" in
  all|ruler|locomo|longmemeval|qasper|musique|longbench_qa|babilong|longbench_pro) ;;
  *) fail '--benchmark 只能为 all、ruler、locomo、longmemeval、qasper、musique、longbench_qa、babilong 或 longbench_pro' ;;
esac
raw_root="$(expand_user_path "$raw_root")"
data_root="$(expand_user_path "$data_root")"
[[ $raw_root == /* ]] || raw_root="$LWM_ROOT/$raw_root"
[[ $data_root == /* ]] || data_root="$LWM_ROOT/$data_root"

download_file() {
  local url="$1" destination="$2"
  local tmp="${destination}.tmp"
  local status=0
  if [[ -s "$destination" ]]; then
    printf '已存在，跳过下载：%s\n' "$destination"
    return 0
  fi
  curl -fL -C - --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$tmp" || status=$?
  if [[ $status -eq 33 ]]; then
    rm -f -- "$tmp"
    status=0
    curl -fL --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$tmp" || status=$?
  fi
  if [[ $status -ne 0 ]]; then
    return "$status"
  fi
  mv -- "$tmp" "$destination"
}

link_benchmark_file() {
  local source_file="$1" link_dir="$2" link_target
  mkdir -p "$link_dir"
  link_target="$(uv run --frozen python - "$source_file" "$link_dir" <<'PY'
import os
import sys

src, link_dir = sys.argv[1], sys.argv[2]
real_src = os.path.realpath(src)
real_dst_dir = os.path.realpath(link_dir)
if real_src != os.path.join(real_dst_dir, os.path.basename(src)):
    print(os.path.relpath(real_src, start=real_dst_dir))
PY
)"
  if [[ -n $link_target ]]; then
    ln -sfn "$link_target" "$link_dir/$(basename "$source_file")"
  fi
}

if [[ $benchmark == all || $benchmark == ruler ]]; then
  ruler_source_dir="$raw_root/ruler-v1-source"
  mkdir -p "$ruler_source_dir"
  if [[ ! -f "$ruler_source_dir/scripts/synthetic.yaml" ]]; then
    download_file "https://github.com/NVIDIA/RULER/archive/$ruler_revision.tar.gz" "$ruler_source_dir/ruler-source.tar.gz"
    tar -xzf "$ruler_source_dir/ruler-source.tar.gz" --strip-components=1 -C "$ruler_source_dir"
    rm -- "$ruler_source_dir/ruler-source.tar.gz"
  else
    printf '已存在，跳过解压：%s\n' "$ruler_source_dir"
  fi
  # 仅为 NLTK 下载允许使用现有代理，调用方可通过同名环境变量覆盖。
  NLTK_DATA="$raw_root/nltk_data" \
  NLTK_ALLOW_PROXIED_URLOPEN="${NLTK_ALLOW_PROXIED_URLOPEN:-1}" \
    uv run --frozen python - <<'PY'
import os

import nltk

for package in ("punkt", "punkt_tab"):
    nltk.download(
        package,
        download_dir=os.environ["NLTK_DATA"],
        force=True,
        raise_on_error=True,
    )
PY
  (
    cd "$ruler_source_dir/scripts/data/synthetic/json"
    download_file "https://media.githubusercontent.com/media/NVIDIA/RULER/$ruler_revision/scripts/data/synthetic/json/english_words.json" english_words.json
    uv run --frozen --project "$LWM_ROOT" python download_paulgraham_essay.py
    download_file https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json squad.json
    download_file "${hf_endpoint%/}/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json" hotpotqa.json
  )
  printf 'RULER 素材已准备：%s\n' "$ruler_source_dir"
fi

if [[ $benchmark == all || $benchmark == locomo ]]; then
  locomo_raw="$raw_root/locomo/locomo10.json"
  locomo_link_dir="$data_root/locomo"
  mkdir -p "$raw_root/locomo"
  download_file https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json "$locomo_raw"
  link_benchmark_file "$locomo_raw" "$locomo_link_dir"
  printf 'LoCoMo 数据已准备：%s/locomo10.json（源：%s）\n' "$locomo_link_dir" "$locomo_raw"
fi

if [[ $benchmark == all || $benchmark == longmemeval ]]; then
  base_url="${hf_endpoint%/}/datasets/xiaowu0162/longmemeval-cleaned/resolve/$longmemeval_revision"
  longmemeval_raw_dir="$raw_root/longmemeval"
  longmemeval_link_dir="$data_root/longmemeval"
  mkdir -p "$longmemeval_raw_dir"
  for file in longmemeval_oracle.json longmemeval_s_cleaned.json; do
    download_file "$base_url/$file" "$longmemeval_raw_dir/$file"
    link_benchmark_file "$longmemeval_raw_dir/$file" "$longmemeval_link_dir"
  done
  printf 'LongMemEval-S 和 Oracle 数据已准备：%s（源：%s）\n' "$longmemeval_link_dir" "$longmemeval_raw_dir"
fi

if [[ $benchmark == all || $benchmark == qasper ]]; then
  qasper_raw_dir="$raw_root/qasper"
  qasper_link_dir="$data_root/qasper"
  qasper_endpoint=https://qasper-dataset.s3.us-west-2.amazonaws.com
  package=qasper-test-and-evaluator-v0.3.tgz
  file=qasper-test-v0.3.json
  mkdir -p "$qasper_raw_dir"
  if [[ ! -s "$qasper_raw_dir/$file" ]]; then
    download_file "$qasper_endpoint/$package" "$qasper_raw_dir/$package"
    tar -xzO -f "$qasper_raw_dir/$package" "$file" > "$qasper_raw_dir/$file.tmp"
    mv -- "$qasper_raw_dir/$file.tmp" "$qasper_raw_dir/$file"
    rm -- "$qasper_raw_dir/$package"
  else
    printf '已存在，跳过下载：%s\n' "$qasper_raw_dir/$file"
  fi
  link_benchmark_file "$qasper_raw_dir/$file" "$qasper_link_dir"
  printf 'QASPER test 数据已准备：%s/%s（源：%s/%s）\n' "$qasper_link_dir" "$file" "$qasper_raw_dir" "$file"
fi

if [[ $benchmark == all || $benchmark == musique ]]; then
  base_url="${hf_endpoint%/}/datasets/voidful/MuSiQue/resolve/$musique_revision"
  musique_file="$raw_root/musique/musique_ans_v1.0_dev.jsonl"
  musique_link_dir="$data_root/musique"
  mkdir -p "$raw_root/musique"
  download_file "$base_url/musique_ans_v1.0_dev.jsonl" "$musique_file"
  link_benchmark_file "$musique_file" "$musique_link_dir"
  printf 'MuSiQue-Ans dev 数据已准备：%s/musique_ans_v1.0_dev.jsonl（源：%s）\n' "$musique_link_dir" "$musique_file"
fi

if [[ $benchmark == all || $benchmark == longbench_qa ]]; then
  longbench_raw_dir="$raw_root/longbench"
  longbench_zip="$raw_root/longbench/data.zip"
  longbench_link_dir="$data_root/longbench_qa"
  longbench_subsets=(narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique)
  mkdir -p "$longbench_raw_dir"
  missing_files=()
  for subset in "${longbench_subsets[@]}"; do
    if [[ ! -s "$longbench_raw_dir/$subset.jsonl" ]]; then
      missing_files+=("$subset.jsonl")
    fi
  done
  if [[ ${#missing_files[@]} -gt 0 ]]; then
    downloaded_zip=0
    if [[ ! -s "$longbench_zip" ]]; then
      download_file "${hf_endpoint%/}/datasets/THUDM/LongBench/resolve/$longbench_revision/data.zip" "$longbench_zip"
      downloaded_zip=1
    fi
    uv run --frozen python - "$longbench_zip" "$longbench_raw_dir" "${missing_files[@]}" <<'PY'
from pathlib import Path
import shutil
import sys
import zipfile

archive, directory, *files = sys.argv[1:]
with zipfile.ZipFile(archive) as package:
    for filename in files:
        path = Path(directory) / filename
        temporary = path.with_suffix(".jsonl.tmp")
        with package.open(f"data/{filename}") as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        temporary.replace(path)
PY
    if [[ $downloaded_zip == 1 ]]; then
      rm -- "$longbench_zip"
    fi
  fi
  for subset in "${longbench_subsets[@]}"; do
    link_benchmark_file "$longbench_raw_dir/$subset.jsonl" "$longbench_link_dir"
  done
  printf 'LongBench-QA test 数据已准备：%s（源：%s）\n' "$longbench_link_dir" "$longbench_raw_dir"
fi

if [[ $benchmark == all || $benchmark == babilong ]]; then
  base_url="${hf_endpoint%/}/datasets/RMT-team/babilong/resolve/$babilong_revision/data"
  for task in qa1 qa2 qa3; do
    mkdir -p "$raw_root/babilong/data/$task"
    for length in 0k 8k 16k; do
      raw_file="$raw_root/babilong/data/$task/$length.json"
      download_file "$base_url/$task/$length.json" "$raw_file"
      link_benchmark_file "$raw_file" "$data_root/babilong/$task"
    done
  done
  printf 'BABILong 数据已准备：%s/babilong（源：%s/babilong/data）\n' "$data_root" "$raw_root"
fi

if [[ $benchmark == all || $benchmark == longbench_pro ]]; then
  base_url="${hf_endpoint%/}/datasets/caskcsg/LongBench-Pro/resolve/$longbench_pro_revision"
  raw_file="$raw_root/longbench_pro/longbench_pro.json"
  mkdir -p "$raw_root/longbench_pro"
  download_file "$base_url/longbench_pro.json" "$raw_file"
  link_benchmark_file "$raw_file" "$data_root/longbench_pro"
  printf 'LongBench Pro 数据已准备：%s/longbench_pro/longbench_pro.json（源：%s）\n' "$data_root" "$raw_file"
fi
