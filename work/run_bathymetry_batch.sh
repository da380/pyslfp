#!/usr/bin/env bash
#
# Run bathymetry_generator.py for a batch of melt scenarios.
#
# Each case is "<gmsl> <antarctic_fraction>". Figures are not produced by default
#
# Usage: ./run_bathymetry_batch.sh
set -euo pipefail

# Line-buffer Python's stdout so progress appears in the log immediately when
# output is piped or redirected (e.g. nohup, tee) rather than sitting in an 8 KB
# buffer until the process exits.
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Prefer the project virtualenv, fall back to whatever python3 is on PATH.
PYTHON="${SCRIPT_DIR}/../.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="python3"
fi

# Each entry: "<gmsl> <antarctic_fraction>"
cases=(
    "0 0"
    "6 0"
    "6 1"
    "13 0.442"
    "13 1"
    "25 0.710"
)

for case in "${cases[@]}"; do
    read -r gmsl frac <<< "${case}"
    echo "=================================================================="
    echo "Running: gmsl=${gmsl} m, antarctic_fraction=${frac}"
    echo "=================================================================="
    "${PYTHON}" "${SCRIPT_DIR}/bathymetry_generator.py" \
        --gmsl "${gmsl}" \
        --antarctic-fraction "${frac}"
done

echo "All runs complete."
