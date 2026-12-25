#!/usr/bin/env bash
# 由主环境和复现环境的安装器加载。标准输出只返回 wheel 路径。
prepare_wheel() (
  set -euo pipefail
  wheel_dir="$1"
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
