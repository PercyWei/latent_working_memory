#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
  printf '用法：bash prepare_cuda_wheels.sh [wheel目录]\n' >&2
  exit 2
fi

wheel_dir="${1:-$HOME/wheels}"
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$project_root/scripts/prepare_wheel.sh"

# 与复现安装器共用 Torch 和 FlashAttention 的官方构建，主项目额外使用 FlashInfer。
while IFS= read -r url; do
  wheel="$(prepare_wheel "$wheel_dir" "$url")"
  link_project_wheel "$wheel" "$project_root"
done < <(
  sed -n 's/^# Official prebuilt wheel: //p' "$project_root/reproductions/requirements-cuda.txt"
  printf '%s\n' 'https://download.pytorch.org/whl/test/cu128/flashinfer/flashinfer_python-0.2.6.post1%2Bcu128torch2.8-cp39-abi3-linux_x86_64.whl'
)
