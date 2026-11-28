#!/usr/bin/env bash
# Stage C-D: freeze (first time only), IK for all evaluation bouts x branches, optical-template scoring,
# secondary misalignment test, figures, PDF report.  Requires bin/run_pilot.sh to have run.
set -euo pipefail
cd "$(dirname "$0")/../code"
PY=${PY:-/conda_stuff/envs/wearable_env/bin/python}
[ -f ../manifests/freeze_manifest.json ] || $PY -m rgv freeze
$PY -m rgv ik --workers ${WORKERS:-40}
$PY -m rgv evaluate
$PY -c "from rgv.paths import activate; activate(); from rgv import misalign; print(misalign.run())"
$PY -m rgv figures
$PY -m rgv report
