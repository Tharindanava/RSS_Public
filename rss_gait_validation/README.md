# rss_gait_validation — RSS Gait Validation Protocol 1.0 (24 Nov 2026)

Implementation and run of `RSS_Gait_Validation_Protocol.pdf` on the in-house OrbiX walking data
(`Sample_Data/Inhouse_Gait_Dataset`, read-only). Final report: **`report/RSS_Gait_Validation_Report.pdf`**.

## Result in one paragraph
**P3 (SSA + RSS mounting correction) does not improve on P2 (SSA, nominal frames) by the prespecified rule.** The
primary aggregate is Δr = +0.011 for P01 and −0.015 for P02; the threshold was ≥ +0.05 in every participant.
Underneath that, the result is split:
- P3 raises ankle-dorsiflexion template correlation in all 4 participant-sides (+0.17 to +0.67).
- P3 lowers hip internal rotation in all 4.
- The ankle gain disappears with the nominal-geometry-only assignment rule (P3n), so it comes from the amplitude
  heuristic, not from the RSS loss alone.
- SSA filtering (P2 − P1) gives Δr = +0.029 / +0.077.

The RSS objective is not identifiable here. The loss is ≈ 0 for almost every restart, restarts land a median 16°
apart, and corrections sit 13–71° from nominal. In the controlled-misalignment test, RSS tracks injected rotations,
but its solution sits a median ≈ 33° from the nominal frame whatever was injected. All agreement is with an
**external population template (WBDS)**, not same-trial optical ground truth, and there are only two participants.

## Commands (run from anywhere; Python = `/conda_stuff/envs/wearable_env/bin/python`)
```bash
bin/run_pilot.sh   # inventory -> checks -> events/splits -> RSS calibration -> one-bout pilot (no optical scoring)
bin/run_full.sh    # freeze (if absent) -> IK all bouts x branches -> scoring -> misalignment test -> figures -> PDF
# single stages: cd code && python -m rgv {inventory,checks,prepare,calibrate,pilot,freeze,ik,evaluate,figures,report}
```
Runtime on this machine: about 1.5 min for calibration (147 RSS jobs × 10 restarts), about 7 min for IK (240 runs,
40 workers), about 6 min for the misalignment test. `evaluate` refuses to run if any frozen input changed
(`manifests/freeze_manifest.json`; amendment history in `manifests/freeze_history/`). Every CLI call is logged in
`logs/commands.log`.

## Layout
| Folder | Content |
|---|---|
| `code/rgv/` | `register` (sensors, nominal frames), `orient` (integration, orientation-domain SSA, existing SSA), `events`, `rssfit` + `assign` (adapter, restarts, P rules), `opensense` (explicit-offset IK), `reference` (WBDS), `pipeline`, `evaluate`, `misalign`, `checks`, `figures`, `report`, `cli` |
| `configs/frozen_config.json` | every frozen choice (scope, rules, SSA, RSS, assignment, events, IK, metrics, thresholds) |
| `manifests/` | `data_manifest.csv`, `sensor_validity.csv`, `sensor_model_map.csv`, `frame_audit.csv`, `accel_sign_evidence*.csv`, `reference_manifest.json`, `reference_template.csv`, `split_manifest.csv`, `gait_events.csv`, `sensor_inclusion.csv`, `code_inventory.json`, `freeze_manifest.json` |
| `checks/` | `adapter_checks.json`, `opensim_checks.json`, `checks_summary.json` (all pass), work files |
| `processed/` | per-bout orientation `.sto` (raw / ssa / ssa_h / gssa), per-session `.osim` models (nom, chat, chat_n, chat_raw, chat_g), `rss/*.json` (all restarts, losses, A, P, Ĉ, diagnostics) |
| `results/` | `rss_matrices.json`, `ik/<bout>/<branch>/` (setup XML, `.mot`, orientation errors), `cycle_metrics.csv`, `participant_metrics.csv`, `paired_summary.csv`, `waveforms.csv`, `coverage.csv`, `ik_orientation_residuals.csv`, `signal_diagnostics.csv`, `frame_diagnostics.csv`, `misalignment_*.csv`, `ik_runtimes.csv`, `pilot_summary.json` |
| `figures/` | waveform atlases, paired effects, cycle-r distributions, frame/optimizer, IK residuals, SSA drift, events, failure case, known-offset (PNG + PDF) |

## Decisions that are not obvious from the protocol (all frozen before optical scoring)
- **Optical reference.** No in-house optical data exist. The only optical level-walking mean on disk is WBDS
  overground, comfortable speed (42 subjects, ipsilateral stride, 101 points, Visual3D Z-X-Y, left side mirrored). It
  is used as an external template only.
- **Scope.** Flat Terrain, footwear 0,0, both participants. A session is one participant on one recording date, i.e.
  one mounting. Per session, the first eligible bout is the IMU-only RSS calibration bout and all other eligible bouts
  are evaluation bouts. Bouts with annotated faults or remounts are excluded.
- **Frame conventions** (`register.py`, `manifests/frame_audit.csv`):
  - The drawn right-limb triad is left-handed. It is resolved to +z outward using the owner's statement plus a
    sign-definite gyro swing test, confirmed in every calibration bout.
  - The accelerometer sign cannot be separated from the +x direction using accelerometer data alone.
    - The reversed sign (the reading is the gravity vector) makes the drawing hold for limbs and feet, which are
      12–15° and 42–52° from the drawn up axis.
    - Under that sign, the torso sensors 5.3 and 9.3 point +x up, opposite to the drawing. Adopted with a flag.
  - Feet use the drawn axis-aligned idealisation. It is 35–57° from the measured stance gravity, so it carries a
    warning.
  - Hip-region 5.1/5.2, the shoulders and the upper body are not used.
- **Absolute attitude.** There is no magnetometer or device attitude. R_OS(t0) = R_tilt C_nom, built from the
  measured gravity tilt and a zero body heading, with the same procedure in all branches. P2 and P3 share the
  orientation table and differ only in the model IMU offsets (no IMUPlacer, G applied once).
- **SSA.** The repository SSA filters component-wise integrated gyro channels, which are not an orientation. Under
  coning they trend, and removing the trend distorts orientation (median 65° from P1). The primary P2/P3 therefore use
  the protocol's manifold-aware fallback: multichannel SSA of rotation vectors about the bout's Karcher mean, with the
  repository window L = 2·fs and the repository drift rule. The existing SSA is kept as branches P2g/P3g.
- **Gait events.** No heel-strike detector existed in the repo. A declared shank-gyro heel-strike rule was added; it is
  run once on raw gyro and shared by all branches.
- **Assignment P.** The primary rule is amplitude-informed: the dominant recovered rotation goes to body flexion (Z)
  for femur, tibia and calcn, the nearest proper signed permutation is chosen within 90° of nominal, and the pelvis
  uses nominal geometry. The sensitivity rule is nominal-geometry only (P3n).

## Open items / blockers
1. A bench test of the accelerometer sign (chip face up: is a_z = +9.81?) would settle the x-direction convention and
   the torso deviation.
2. Synchronised same-trial optical data are needed for accuracy claims. Measured mountings or a static pose are needed
   to test true mounting recovery.
3. The scanned plan [S1] and `Orbix_Sensor_Placement_UPDATED.pdf` [S2] were not on disk; the protocol's transcription
   and Appendix A were used. Related material: `../RMD/Documents/Sensor_Mounting_Specification.md` (owner answers,
   2026-10-11).

Nothing in this folder is committed to git.
