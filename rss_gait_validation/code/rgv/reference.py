"""External optical gait template: WBDS (Fukuchi et al. 2018, PeerJ 6:e4640) overground walking, comfortable speed.

Provenance (verified from the dataset's own Visual3D pipeline wbdsOvergroundDA.v3s and wbdsExploratoryDA.m):
  * per-subject mean curves  WBDS<nn>walkOCang.txt, 101 samples, 0-100 % gait cycle;
  * right-side signals exported over RON+RON (right foot contact to next right foot contact = ipsilateral stride),
    left side over LON+LON; force-plate/kinematic gait events (Automatic_Gait_Events);
  * joint angles: Cardan sequence Z-X-Y (AXIS1=Z flexion/extension, AXIS2=X ab/adduction, AXIS3=Y axial rotation),
    left side NEGATEX/NEGATEY (mirrored), knee NEGATEZ; labels in wbdsExploratoryDA.m:
      Hip  X ABD(-)/ADD(+), Y ER(-)/IR(+), Z EXT(-)/FLX(+);  Knee Z EXT(-)/FLX(+);  Ankle Z PF(-)/DF(+).
  * OpenSim Rajagopal2015 conventions: hip_flexion +flexion, hip_adduction +adduction, hip_rotation +internal,
    knee_angle +flexion, ankle_angle +dorsiflexion (sign check in checks/opensim_model_probe.json).
The template is a POPULATION MEAN of other people: agreement is 'template agreement / template deviation', never
subject-specific accuracy.  No synchronised optical data exist for the in-house recordings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import WBDS_ROOT, sha256_file

COORD_TO_WBDS = {
    "hip_flexion": ("Hip", "Z"), "hip_adduction": ("Hip", "X"), "hip_rotation": ("Hip", "Y"),
    "knee_angle": ("Knee", "Z"), "ankle_angle": ("Ankle", "Z"),
}


def files(speed: str = "C") -> list:
    return sorted((WBDS_ROOT / "WBDSascii").glob(f"WBDS[0-9][0-9]walkO{speed}ang.txt"))


def build(speed: str = "C") -> tuple[pd.DataFrame, dict]:
    fs = files(speed)
    rows = []
    per_subject = {}
    for f in fs:
        d = pd.read_csv(f, sep="\t")
        subj = f.name[4:6]
        for coord, (joint, ax) in COORD_TO_WBDS.items():
            for side, pre in (("r", "R"), ("l", "L")):
                col = f"{pre}{joint}Angle{ax}"
                per_subject.setdefault((coord, side), []).append(d[col].to_numpy(float))
    phase = np.linspace(0, 100, 101)
    for (coord, side), curves in per_subject.items():
        C = np.vstack(curves)
        for i, p in enumerate(phase):
            col = C[:, i]
            rows.append({"coordinate": f"{coord}_{side}", "phase_pct": p, "mean_deg": float(np.nanmean(col)),
                         "sd_deg": float(np.nanstd(col, ddof=1)), "n_subjects": int(np.isfinite(col).sum())})
    tab = pd.DataFrame(rows)
    manifest = {
        "reference_type": "external optical mean template (population), NOT synchronised, NOT same participant",
        "label_in_outputs": "optical gait reference (WBDS template)",
        "dataset": "WBDS: A public dataset of overground and treadmill walking kinematics and kinetics in healthy individuals (Fukuchi, Fukuchi & Duarte, PeerJ 2018)",
        "local_path": str(WBDS_ROOT),
        "condition": f"overground walking, speed tag '{speed}' (comfortable/self-selected)",
        "n_subjects": len(fs),
        "subject_selection": "all subjects with a walkO{speed}ang.txt file (frozen before scoring; participants' ages unknown)",
        "aggregation": "mean (and SD) across per-subject mean curves, equal subject weight",
        "gait_interval": "ipsilateral stride: right RON->RON, left LON->LON, 101 samples incl. both endpoints",
        "angle_definitions": "Visual3D Cardan Z-X-Y; left side X/Y negated (anatomical signs on both sides)",
        "coordinate_map": {k: f"{{R|L}}{v[0]}Angle{v[1]}" for k, v in COORD_TO_WBDS.items()},
        "uncertainty": "between-subject SD band; marker/soft-tissue error of the reference not quantified",
        "provenance_files": {"v3s": str(WBDS_ROOT / "wbdsOvergroundDA.v3s"), "matlab": str(WBDS_ROOT / "wbdsExploratoryDA.m")},
        "file_sha256": {f.name: sha256_file(f) for f in fs},
        "unavailable": "subtalar inversion/eversion (welded in the Rajagopal model); pelvis and foot progression not prespecified",
    }
    return tab, manifest


def template(tab: pd.DataFrame, coordinate: str) -> tuple[np.ndarray, np.ndarray]:
    t = tab[tab.coordinate == coordinate].sort_values("phase_pct")
    return t["mean_deg"].to_numpy(), t["sd_deg"].to_numpy()
