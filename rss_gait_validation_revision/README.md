# rss_gait_validation_revision: hip and ankle frame allocation (24 Nov 2026)

This revision re-examines how RSS outputs were assigned to body frames in `../rss_gait_validation/`. That original experiment is
**read-only and unchanged**: the revision reuses its data, SSA, RSS fits, events, splits, model and metric definitions.
Final report: **`report/RSS_Gait_Validation_Revision_Report.pdf`**.

## Answers
- **Ankle gains do not require RSS.** In the original P3, the ankle improves because a ~45–60° wrong foot frame gets
  corrected. The revised foot calibration (ankle hinge axis + flat-foot stance gravity, no RSS) gives the same ankle r as
  the RSS foot, and ankle RMSE drops from 20–36° to 7–10°.
- **Hip failures partly persist.** Holding the pelvis at C_nom removes P3's hip clamp contact (9.9% → 0% of hip samples)
  and cuts hip RMSE. Hip rotation still declines whenever the femurs receive RSS or functional-axis corrections, even
  with the pelvis held and zero heading applied.
- **Revised primary R1 (`F_HG`: everything nominal except calcn = hinge + gravity).** Against P2 on identical cycles, aggregate
  Δr = +0.097 (P01) and +0.087 (P02), which meets the +0.05 rule. The original P3−P2 on the same cycles is +0.011 / −0.015.

## Confirmed bugs in the original (code unchanged; cited lines)
1. `rgv/rssfit.py:79-88` assumes the RSS loss is invariant to all 24 signed permutations. The repository decoder is a
   fixed-order Euler decoder (`rss/model.py:127`), so only the 4 Klein sign flips leave the loss unchanged. Measured modulo
   that true symmetry, the restart spread is a median 87°, not 16°.
2. `rgv/assign.py:60`: for 63% of fits the applied P lies outside the Klein group. The resulting P·A has a median loss of
   0.026, against 7.5e-7 for the fitted A, so P3's C_hat is usually not an RSS solution.
3. `rgv/pipeline.py:253-256` + the P3 offsets: the sensor attitude comes from C_nom but the IK offset is C_hat. This puts
   a median 14° heading (max 55°) on each P3 body at t0, and the femur−pelvis heading correlates r = 0.60 with the hip-rotation shift.

## Commands
```bash
bin/run_all.sh                 # everything (~25 min on this machine)
cd code && python -m rgvr <stage>   # model-audit symmetry restarts cache attitude functional conventions duplicates injection ik freeze evaluate limits figures report
```
`evaluate` refuses to run unless `manifests/revision_freeze_manifest.json` matches the current config, code and matrices.
Every CLI call is logged in `logs/commands.log`.

## Layout
| Path | Content |
|---|---|
| `code/rgvr/` | revision package (imports the original `rgv` read-only) |
| `configs/revision_config.json` | branch definitions, heading conventions, revised-primary rule, contrasts |
| `diagnostics/` | template-free diagnostics: model axes, 24-P symmetry, restart re-analysis, attitude identities, heading link, hinge/functional axes, convention tests, duplicate-IMU agreement, known-offset and adapter tests, pelvis identifiability |
| `processed/` | per-sensor cache, `functional_matrices.json`, per-branch models and orientation `.sto` files |
| `results/` | `ik/<bout>/<branch>/`, `revised_mountings.json`, cycle/participant/paired metrics, waveforms, limit contact, per-bout offsets |
| `figures/`, `report/` | figures (PNG + PDF) and the final PDF (LaTeX source included) |

## Still open (physical checks)
1. Bench test: chip face-up, is a_z = +9.81 (standard sign) or −9.81 (reversed; gyro evidence favours reversed)?
2. Photos of a worn thigh sensor (header toward hip or knee?) and a worn foot sensor.
3. Whether 5.3 sits on the sacrum or the lumbar spine.
4. Synchronised optical data, needed for any accuracy claim (the WBDS template is a population mean).
