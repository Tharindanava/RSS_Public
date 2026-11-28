#!/usr/bin/env bash
# Reproduces rss_gait_validation_processed end to end (~2 min; IK dominates).  Reads Sample_Data/Inhouse_Gait_Dataset_Processed,
# ../rss_gait_validation (split, events, template, P1/P2 IK) and ../rss_gait_validation_final (figure helpers) read-only.
# IK stages skip bouts whose .mot already exists.  Re-freezing after a change needs:  python -m rgvp freeze --note "..."
set -euo pipefail
cd "$(dirname "$0")/../code"
PY=${PY:-/conda_stuff/envs/wearable_env/bin/python}
for s in modes ik direct sensitivity checks ranges; do $PY -m rgvp "$s"; done
if [ ! -f ../manifests/freeze_manifest.json ]; then $PY -m rgvp freeze; fi
for s in evaluate figures report; do $PY -m rgvp "$s"; done
