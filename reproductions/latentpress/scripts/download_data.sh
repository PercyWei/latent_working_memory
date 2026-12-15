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

output_dir=data/reproductions/latentpress
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) require_value "$@"; output_dir="$2"; shift 2 ;;
    -h|--help)
      printf '用法：%s [--output-dir PATH]\n下载 LatentPress 训练数据，默认保存到 data/reproductions/latentpress。\n' "$0"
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

file=longbench_sourceqa_train_balanced.json
destination="$output_dir/$file"
if [[ -s "$destination" ]]; then
  printf '已存在，跳过下载：%s\n' "$destination"
  exit 0
fi

mkdir -p "$output_dir"
url="https://raw.githubusercontent.com/HJSang/LatentPress/$revision/experiments/vtc_memory_validation/longbench_evaluation_training_data/$file"
tmp="${destination}.tmp"
status=0
curl -fL -C - --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$tmp" || status=$?
if [[ $status -eq 33 ]]; then
  rm -f -- "$tmp"
  curl -fL --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$tmp"
elif [[ $status -ne 0 ]]; then
  exit "$status"
fi
mv -- "$tmp" "$destination"
printf 'LatentPress 训练数据已准备：%s（耗时 %d 秒）\n' "$destination" "$SECONDS"
