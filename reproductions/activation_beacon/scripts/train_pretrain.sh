#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$project_root:$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$project_root"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-cpu}"
exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-${#devices[@]}}" \
    -m reproductions.activation_beacon.training pretrain "$@"
