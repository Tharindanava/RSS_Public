#!/usr/bin/env bash
# Stage A-B: inventory, verification checks, events/splits, RSS calibration, one-bout pilot (IK residuals only;
# no optical scoring).  Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/../code"
PY=${PY:-/conda_stuff/envs/wearable_env/bin/python}
$PY -m rgv inventory
$PY -m rgv checks
$PY -m rgv prepare
$PY -m rgv calibrate --workers ${WORKERS:-40}
$PY -m rgv pilot --workers 8
