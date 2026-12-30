#!/bin/bash
# Requires a LLaMA-Factory installation with fine-grained KTO support.
set -eu
if [[ $# -lt 1 || ! -f "$1" ]]; then
    echo "Usage: bash training/run_training.sh CONFIG.yaml [overrides ...]" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export DATA_DIR="${DATA_DIR:-$root/data}"
export DATA_FLAG="${DATA_FLAG:-ALL_NO_OOD}"

export KTO_LOG_BOOL="${KTO_LOG_BOOL:-False}"
export KTO_EM="${KTO_EM:-True}"
export KTO_AVG="${KTO_AVG:-False}"
export KTO_SINGLE_LABEL="${KTO_SINGLE_LABEL:-False}"

exec llamafactory-cli train "$@"
