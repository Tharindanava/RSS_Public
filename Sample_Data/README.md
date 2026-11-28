# Sample_Data

Raw input recordings. Only the QArm practical-validation set is distributed:

```text
Sample_Data/QArm/
    session_2026-09-09/   7 batches (35 tests), wrist IMU = OrbiX-Node-4
    session_2026-09-18/   7 batches (batch 7 has no Node-10 gyro columns), wrist IMU = OrbiX-Node-10

each session folder contains
    setup.txt                                  which IMU node was mounted on the wrist / forearm / shoulder
    <batch>/combined_log_wide_<epoch>.csv      raw multi-IMU log, 100 Hz, five tests per batch
    Ground_Truth/results/test_N.csv            QArm encoder log (commanded and measured joint angles)
    Ground_Truth/results/test_N.json           parameters of the commanded multisine trajectory
```

See [`qarm_rss_experiments/README.md`](../qarm_rss_experiments/README.md) for the protocol and how to analyse it.
Column names follow `OrbiX-Node-<n>_IMU1_{AX,AY,AZ,GX,GY,GZ}` (accelerometer in the A columns, gyroscope in the G columns;
the QArm analysis uses the gyroscope of the wrist node in **deg/s**).

## Your own recordings

`python -m rss run-config` reads human-motion recordings as wide-format logs with `device<k>_IMU<j>_{AX..GZ}` columns (the
segment ↔ sensor mapping is `SEGMENT_SENSOR_MAPPING` in `rss/sensor_layout.py`) and mirrors the input folder hierarchy under
the output root. No human recordings are distributed with this repository.

The gait study of the paper (`rss_gait_validation*/`) expects, locally and git-ignored:

* `Inhouse_Gait_Dataset/<participant>/<terrain>/<condition>/<trial>/combined_log_wide_*_Phase_*.csv` — the raw in-house recordings;
* `Inhouse_Gait_Dataset_Processed/` — the processed RSS mode files (`limb_angle_mode.csv`) for the same recordings;
* `Public_Datasets/` — the WBDS overground-walking dataset (Fukuchi et al., 2018) and the OpenSense gait dataset
  (for `model_Rajagopal2015_Generic.osim`); exact paths in `rss_gait_validation/code/rgv/paths.py`.
