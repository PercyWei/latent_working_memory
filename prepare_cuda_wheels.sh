#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
  printf '用法：bash prepare_cuda_wheels.sh [wheel目录]\n' >&2
  exit 2
fi

wheel_dir="${1:-$HOME/wheels}"
if [[ "$wheel_dir" != /* ]]; then
  wheel_dir="$PWD/$wheel_dir"
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$project_root/scripts/prepare_wheel.sh"
mkdir -p -- "$project_root/.wheels"

# 与复现安装器共用 Torch 和 FlashAttention 的官方构建，主项目额外使用 FlashInfer。
while IFS= read -r url; do
  wheel="$(prepare_wheel "$wheel_dir" "$url")"
  target="$project_root/.wheels/${wheel##*/}"
  if [[ ! -f "$target" || -L "$target" ]]; then
    ln -sfn -- "$wheel" "$target"
  fi
  printf '已准备 wheel：%s\n' "$target"
done < <(
  sed -n 's/^# Official prebuilt wheel: //p' "$project_root/reproductions/requirements-cuda.txt"
  printf '%s\n' 'https://download.pytorch.org/whl/test/cu128/flashinfer/flashinfer_python-0.2.6.post1%2Bcu128torch2.8-cp39-abi3-linux_x86_64.whl'
)
