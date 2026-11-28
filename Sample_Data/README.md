# Sample_Data

Raw input recordings. Two sets are distributed: the QArm practical-validation set, and the gait recordings of the paper's gait study
(see [Gait recordings](#gait-recordings)). The QArm set:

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
the output root.

## Gait recordings

The gait study of the paper (`rss_gait_validation*/`) reads:

* `Inhouse_Gait_Dataset/<P01|P02>/Flat Terrain/0,0_Walking/<recording>/combined_log_wide_<ts>_Phase_<NN>.csv` — **included**.
  Raw recordings of the synchronized multi-IMU platform (BMI120, 100 Hz, gyroscope in deg/s, `Timestamp` is a sample
  counter), one file per straight walking pass (45 bouts). Recording folder names carry the Unix start time, date, trial
  number and experimenter annotations; bouts annotated with a sensor fault are excluded by the pipeline.
* `Inhouse_Gait_Dataset_Processed/` — **included** for the same condition: `limb_angle_mode.csv` (three flip-corrected RSS
  modes per segment) per phase, plus `manifest.csv` and a README.
* `Public_Datasets/` — **download separately**: the WBDS overground-walking dataset (Fukuchi et al., 2018) and the
  OpenSense gait dataset (for `model_Rajagopal2015_Generic.osim`); exact paths in `rss_gait_validation/code/rgv/paths.py`.

Participants are pseudonymised (P01, P02). The data were collected under Ethical Clearance ERC/FoE/2025/001 (Faculty of
Engineering, University of Peradeniya) with informed consent; recordings of other terrains and footwear conditions are not
distributed.
