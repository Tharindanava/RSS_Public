#!/usr/bin/env bash
# Reproduce the revision end to end (reads the frozen original in ../rss_gait_validation read-only).
set -euo pipefail
cd "$(dirname "$0")/../code"
PY=/conda_stuff/envs/wearable_env/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY -m rgvr model-audit
$PY -m rgvr symmetry --workers 40     # ~12 min: L(PA) for 24 P x all restarts
$PY -m rgvr restarts
$PY -m rgvr cache --workers 32        # per-sensor streams with the original processing
$PY -m rgvr attitude
$PY -c "from rgvr import attitude; attitude.relative_heading_vs_hip_rotation()"
$PY -m rgvr functional
$PY -c "from rgvr import pelvis; pelvis.run()"
$PY -m rgvr conventions
$PY -m rgvr duplicates
$PY -m rgvr injection --workers 40    # ~5 min
$PY -m rgvr ik --workers 20           # 12 branches x 31 bouts
[ -f ../manifests/revision_freeze_manifest.json ] || $PY -m rgvr freeze
$PY -m rgvr evaluate                  # refuses unless the freeze matches
$PY -m rgvr limits
$PY -m rgvr figures
$PY -m rgvr report
