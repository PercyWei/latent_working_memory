#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd -- "$project_root"
exec uv run -m latent_working_memory.v3_3_1.evaluation.diagnostics.answer_ablation "$@"
