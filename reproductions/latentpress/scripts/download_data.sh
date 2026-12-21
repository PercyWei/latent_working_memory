#!/usr/bin/env bash
set -euo pipefail

LWM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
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

dataset=sourceqa
output_dir=data/reproductions/latentpress
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) require_value "$@"; dataset="$2"; shift 2 ;;
    --output-dir) require_value "$@"; output_dir="$2"; shift 2 ;;
    -h|--help)
      printf '用法：%s [--dataset sourceqa|ultrachat|all] [--output-dir PATH]\n默认下载 sourceqa，保存到 data/reproductions/latentpress。\n' "$0"
      exit 0
      ;;
    *) fail "未知参数：$1" ;;
  esac
done

output_dir="$(expand_user_path "$output_dir")"
[[ $output_dir == /* ]] || output_dir="$LWM_ROOT/$output_dir"
revision_file=reproductions/latentpress/source/revision
[[ -f "$revision_file" ]] || fail "缺少固定提交文件：$revision_file"
revision="$(tr -d '[:space:]' < "$revision_file")"
[[ -n $revision ]] || fail "固定提交为空：$revision_file"

download() {
  local destination="$output_dir/${1##*/}"
  if [[ -s "$destination" ]]; then
    printf '已存在，跳过下载：%s\n' "$destination"
    return 0
  fi

  mkdir -p "$output_dir"
  local url="https://raw.githubusercontent.com/HJSang/LatentPress/$revision/experiments/vtc_memory_validation/$1"
  local tmp="${destination}.tmp" status=0 start=$SECONDS
  curl -fL -C - --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$tmp" || status=$?
  if [[ $status -eq 33 ]]; then
    rm -f -- "$tmp"
    curl -fL --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$tmp"
  elif [[ $status -ne 0 ]]; then
    exit "$status"
  fi
  mv -- "$tmp" "$destination"
  printf 'LatentPress 训练数据已准备：%s（耗时 %d 秒）\n' "$destination" "$((SECONDS - start))"
}

sourceqa=longbench_evaluation_training_data/longbench_sourceqa_train_balanced.json
ultrachat=longmemeval_evaluation_training_data/ultrachat_train.json
case "$dataset" in
  sourceqa) download "$sourceqa" ;;
  ultrachat) download "$ultrachat" ;;
  all) download "$sourceqa"; download "$ultrachat" ;;
  *) fail "未知数据集：${dataset}（可选 sourceqa、ultrachat、all）" ;;
esac
