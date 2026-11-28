# Flat-terrain walking: P01 and P02 (3 modes per limb angle)

> **Distributed subset.** The public repository ships only the `0,0_Walking` condition (the scope of the paper's gait
> study) for both participants, plus `manifest.csv`. The manifest and the description below still list every flat-terrain
> condition of the full local set. Participants are pseudonymised (P01, P02); `source_file` paths refer to the
> development machine and are given for provenance only.

Source: `outputs/rss/Gait_and_Posture_NewDataSet_SGD_SO3_500Epochs_FlipCorrected/Gait_and_Posture/New_Data_Set/<Subject>/Flat Terrain/`
(the main flip-corrected RSS data set). Only `limb_angle_mode.csv` was taken from each phase folder
(`limb_axes_mode.csv` was not copied). Files are byte-identical copies (SHA-256 checked); nothing was recomputed.

Layout mirrors the source: `data/<Subject>/Flat Terrain/<shoe condition>_Walking/<recording>/<..._Phase_NN>/limb_angle_mode.csv`.
`manifest.csv` lists every file (subject, shoe condition, recording, phase, samples, segments present/missing, source path).

## Contents
- 156 files, 80 recordings: P01 42 recordings / 82 phase files, P02 38 / 74.
- All shoe conditions of the Flat Terrain scenario are included (0,0 / 1,5 / 2,3 / 2,5 / 4,5 / 5,5.3).
- Columns: `frame`, `time`, then `<segment>_mode_1/2/3` for each limb angle (segment), plus the
  composed `<segment>_original_angle` columns that RSS writes in the same file.
- 18 segments when all IMUs were recorded. 38 files lack `mid_to_upper_spine` and `pelvis_to_lower_spine`
  (16 segments), and one P01 file also lacks `right_knee_to_ankle` (15) -- missing IMUs at acquisition.
  Every segment that is present has all 3 modes.
- One P02 recording (4,5 Black boot, Trial04, 1761980846) has no `_Phase_NN` suffix on its folder
  (a single, unsplit phase); its `phase` is blank in the manifest.
