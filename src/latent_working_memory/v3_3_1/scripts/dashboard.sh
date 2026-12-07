#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd -- "$project_root"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  exec uv run -m latent_working_memory.v3_3_1.evaluation.dashboard "$@"
fi

export STREAMLIT_SERVER_HEADLESS="${STREAMLIT_SERVER_HEADLESS:-true}"
exec uv run streamlit run src/latent_working_memory/v3_3_1/evaluation/dashboard.py -- "$@"
