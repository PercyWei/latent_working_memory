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
require_hf() {
  command -v hf >/dev/null 2>&1 || fail "未找到 hf 命令，请先安装：uv tool install huggingface_hub"
}

dataset=all
raw_root=data/raw
pile_include='train/*.jsonl.zst'
with_val=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) require_value "$@"; dataset="$2"; shift 2 ;;
    --raw-root) require_value "$@"; raw_root="$2"; shift 2 ;;
    --pile-include) require_value "$@"; pile_include="$2"; shift 2 ;;
    --with-val) with_val=true; shift ;;
    -h|--help)
      printf '用法：%s [--dataset all|pretrain|finetune] [--raw-root PATH] [--pile-include PATTERN] [--with-val]\n' "$0"
      printf '默认下载 The Pile 训练分片（train/*.jsonl.zst）和 PwC 到 data/raw。加 --with-val 同时下载 The Pile 验证集。\n'
      exit 0
      ;;
    *) fail "未知参数：$1" ;;
  esac
done

case "$dataset" in
  all|pretrain|finetune) ;;
  *) fail '--dataset 只能为 all、pretrain 或 finetune' ;;
esac
raw_root="$(expand_user_path "$raw_root")"
[[ $raw_root == /* ]] || raw_root="$LWM_ROOT/$raw_root"

if [[ $dataset == all || $dataset == pretrain ]]; then
  pile_dir="$raw_root/the-pile"
  mkdir -p "$pile_dir"
  require_hf
  HF_XET_HIGH_PERFORMANCE=1 hf download xvjiarui/pile --repo-type dataset \
    --include "$pile_include" --local-dir "$pile_dir"
  if [[ $with_val == true ]]; then
    if [[ -s "$pile_dir/val.jsonl.zst" ]]; then
      printf '已存在，跳过下载：%s\n' "$pile_dir/val.jsonl.zst"
    else
      require_hf
      HF_XET_HIGH_PERFORMANCE=1 hf download xvjiarui/pile val.jsonl.zst \
        --repo-type dataset --local-dir "$pile_dir"
    fi
  fi
  printf 'ICAE The Pile 原始数据已准备：%s\n' "$pile_dir"
fi

if [[ $dataset == all || $dataset == finetune ]]; then
  pwc_dir="$raw_root/pwc"
  mkdir -p "$pwc_dir"
  if [[ -s "$pwc_dir/PwC_train.jsonl" && -s "$pwc_dir/PwC_test.jsonl" ]]; then
    printf '已存在，跳过下载：%s\n' "$pwc_dir"
  else
    require_hf
    hf download sggetao/PwC PwC_train.jsonl PwC_test.jsonl --repo-type dataset --local-dir "$pwc_dir"
  fi
  printf 'ICAE PwC 原始数据已准备：%s\n' "$pwc_dir"
fi
