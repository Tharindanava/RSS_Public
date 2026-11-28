#!/usr/bin/env bash
# Reproduces rss_gait_validation_final end to end (~5 min; IK dominates).  Reads ../rss_gait_validation and
# ../rss_gait_validation_revision read-only.  IK/direct stages skip outputs that already exist.
set -euo pipefail
cd "$(dirname "$0")/../code"
PY=${PY:-/conda_stuff/envs/wearable_env/bin/python}
for s in tables ik direct checks ranges; do $PY -m rgvf "$s"; done
if [ ! -f ../manifests/final_freeze_manifest.json ]; then $PY -m rgvf freeze; fi
for s in evaluate figures report; do $PY -m rgvf "$s"; done
# Addendum: OpenSense reference frame-allocation check (~10 min, RSS fits on 40 cores) and P3 comparison
$PY -c "from rgvf import osref as o; print(o.prepare(40)); print(o.run_ik_all(40)); print(o.score()); print(o.frame_errors())"
$PY -c "from rgvf import p3compare, addfig, addreport; print(p3compare.run()); print(addfig.run()); print(addreport.build()['returncode'])"
