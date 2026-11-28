# rss_gait_validation_processed: gait validation with the processed RSS mode files (24 Nov 2026)

Report: **`report/RSS_Gait_Validation_Processed_Report.pdf`**.

The two RSS conditions of `../rss_gait_validation_final` are rebuilt from the processed RSS output
`Sample_Data/Inhouse_Gait_Dataset_Processed`: `limb_angle_mode.csv`, which holds 3 flip-corrected source angles per IMU from the RMD pipeline.
IK raw and IK SSA are reused unchanged, and so are the split, gait events, WBDS template and metrics.

| Condition | Input | Joint angles |
|---|---|---|
| IK_RAW | gyro integration, nominal mounting | OpenSense IK (original P1, reused) |
| IK_SSA | orientation-domain SSA, nominal mounting | OpenSense IK (original P2, reused) |
| IK_SSA_RSS | RSS modes -> anatomical axes by amplitude, sign-fixed vs GT, upright base pose | OpenSense IK (new) |
| DIRECT_SSA_RSS | same sign-fixed modes | planar distal - proximal mode difference + GT offset (no IK) |

Key choices are in `configs/config.json`:
- **Amplitude order:** femur/tibia/calcn Z > X > Y; pelvis Y > X > Z.
- **Signs:** fitted per bout by an exhaustive 2^13 search against the template.
- **Offsets:** per bout and coordinate, for the direct method only.
- **Missing session:** P01_2025-10-11 is not in the processed set, so its 7 evaluation bouts are dropped from all conditions (24/31 bouts are scored).

Sensitivity variants (section 5 of the report): calibration-bout signs, IK with the GT base pose, and a cross-fit of the direct method.

Run: `bin/run_all.sh`, or `cd code && python -m rgvp <modes|ik|direct|sensitivity|checks|ranges|freeze|evaluate|figures|report>`.
Calls are logged in `logs/commands.log`.
