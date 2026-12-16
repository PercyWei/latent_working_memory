#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python -m streamlit run \
  src/latent_working_memory/v3_3/exploration/tmp/downstream_dynamics/dashboard.py -- "$@"
