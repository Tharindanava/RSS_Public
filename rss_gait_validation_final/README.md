# rss_gait_validation_final: joint angles under four processing conditions (24 Nov 2026)

Final report: **`report/RSS_Gait_Validation_Final_Report.pdf`**. Inputs (data, split, gait events, orientation-domain SSA,
RSS fits, WBDS template, metrics) are those of the frozen `../rss_gait_validation/`. The SSA cache and the Klein-consistent RSS
matrices come from `../rss_gait_validation_revision/`. Both folders are read-only here.

| Condition | Orientation | Mounting | Joint angles |
|---|---|---|---|
| IK_RAW | gyro integration, no filter | nominal | OpenSense IK (original P1 output, reused) |
| IK_SSA | orientation-domain SSA | nominal | OpenSense IK (original P2 output, reused) |
| IK_SSA_RSS | SSA | RSS fix C_K = K A C_nom (Klein-consistent), all segments | OpenSense IK (new) |
| DIRECT_SSA_RSS | SSA | RSS fix C_K | relative rotation of proximal/distal segment frames, no IK (new) |

All conditions use zero initial heading (C_ref = own mounting). The direct method uses the Rajagopal model's own joint definitions
(`code/rgvf/jointkin.py`). It recovers the coordinates of random model poses and of OpenSense's own IK poses to within 1e-5 deg
(`diagnostics/`).

Commands: `bin/run_all.sh`, or `cd code && python -m rgvf <tables|ik|direct|checks|ranges|freeze|evaluate|figures|report>`.
`evaluate` refuses to run unless `manifests/final_freeze_manifest.json` matches. Every call is logged in `logs/commands.log`.

Outputs:
- `results/joint_angles/<bout>/<condition>/*.mot`
- `results/condition_aggregate.csv`, `results/participant_metrics.csv`, `results/paired_summary.csv`
- `results/cycle_metrics.csv`, `results/waveforms.csv`
- `results/coordinate_range_contact*.csv`, `results/direct_offpath_residuals.csv`, `results/mountings_IK_SSA_RSS.json`
- `figures/`

## Addendum (24 Nov 2026): frame allocation vs the OpenSense reference, and P3 vs new RSS
`report/Frame_Allocation_OpenSense_Addendum.pdf`
- `code/rgvf/osref.py`: the OpenSense dataset (10 subjects, optical IK as truth), run through the same allocation code under six frame conditions. Outputs in `opensense_check/`.
- `code/rgvf/p3compare.py`: decomposes the change from P3 to the new conditions on identical cycles. Outputs in `p3_comparison/`.
- `code/rgvf/addfig.py`, `code/rgvf/addreport.py`: figures and PDF.
