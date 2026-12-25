#!/usr/bin/env bash
# 由主环境和复现环境的安装器加载。prepare_wheel 的标准输出只返回 wheel 路径。
prepare_wheel() (
  set -euo pipefail
  wheel_dir="$1"
  if [[ "$wheel_dir" != /* ]]; then
    wheel_dir="$PWD/$wheel_dir"
  fi
  url="$2"
  name="${url##*/}"
  file="$wheel_dir/${name//%2B/+}"
  if [[ ! -f "$file" ]]; then
    mkdir -p -- "$wheel_dir"
    printf '下载 wheel：%s\n' "$file" >&2
    partial_file="$(mktemp "$file.part.XXXXXX")"
    trap '[[ ! -f "$partial_file" ]] || unlink "$partial_file"' EXIT
    curl --fail --location --retry 3 --output "$partial_file" "$url"
    mv -- "$partial_file" "$file"
    trap - EXIT
  fi
  printf '%s\n' "$file"
)

link_project_wheel() {
  local wheel="$1" target="$2/.wheels/${1##*/}"
  mkdir -p -- "$2/.wheels"
  if [[ ! -f "$target" || -L "$target" ]]; then
    ln -sfn -- "$wheel" "$target"
  fi
  printf '已准备 wheel：%s\n' "$target"
}
