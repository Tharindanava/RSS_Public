"""Step 1: OpenSim model and sensor-register audit (numerical, no data).

For every scored coordinate, the coordinate is perturbed by +delta about several base poses.  The resulting
rotation of the CHILD body relative to the PARENT body is extracted as an axis-angle and expressed in
  (a) parent-body coordinates, (b) child-body coordinates (at the base pose), and
  (c) the native frames of the nominal parent and child sensors (C_nom^T axis).
This reveals each coordinate's actual axis, sign and pose dependence (ordered rotations), independent of any
convention text.  It also reports the body-frame alignment of the model's sensor slots and the nominal
"flexion axis = body Z" assumption used by the original amplitude assignment rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import DIAG, activate, write_json

activate()
from rgv import rot  # noqa: E402
from rgv.paths import MODEL_GENERIC  # noqa: E402
from rgv.register import BY_SID, c_nom  # noqa: E402

JOINTS = {  # coordinate -> (parent body, child body)
    "hip_flexion": ("pelvis", "femur"), "hip_adduction": ("pelvis", "femur"), "hip_rotation": ("pelvis", "femur"),
    "knee_angle": ("femur", "tibia"), "ankle_angle": ("tibia", "calcn"),
}
SENSOR_OF = {"pelvis": "5.3", "femur_l": "3.2", "femur_r": "1.2", "tibia_l": "8.3", "tibia_r": "10.3",
             "calcn_l": "8.1", "calcn_r": "10.1"}
BASE_POSES = {
    "neutral": {},
    "hip_flex_30": {"hip_flexion_{s}": 30.0},
    "hip_flex_30_add_10": {"hip_flexion_{s}": 30.0, "hip_adduction_{s}": 10.0},
    "knee_60": {"knee_angle_{s}": 60.0},
    "ankle_df_15": {"ankle_angle_{s}": 15.0},
    "ankle_pf_25": {"ankle_angle_{s}": -25.0},
}


def _model():
    import opensim as osim

    osim.Logger.setLevelString("Error")
    m = osim.Model(str(MODEL_GENERIC))
    s = m.initSystem()
    return osim, m, s


def _R(body, s):
    T = body.getTransformInGround(s).R()
    return np.array([[T.get(i, j) for j in range(3)] for i in range(3)])


def _set(m, s, values_deg: dict):
    cs = m.getCoordinateSet()
    for i in range(cs.getSize()):
        c = cs.get(i)
        if c.getMotionType() == 1:  # rotational
            c.setValue(s, 0.0, False)
    for k, v in values_deg.items():
        cs.get(k).setValue(s, np.radians(v), False)
    m.realizePosition(s)


def run(delta_deg: float = 5.0) -> dict:
    osim, m, s = _model()
    bs = m.getBodySet()
    rows = []
    for side in ("l", "r"):
        for coord, (par, chi) in JOINTS.items():
            cname = f"{coord}_{side}"
            pb = par if par == "pelvis" else f"{par}_{side}"
            cb = f"{chi}_{side}"
            Cp, Cc = c_nom(SENSOR_OF[pb]), c_nom(SENSOR_OF[cb])
            for pose, spec in BASE_POSES.items():
                base = {k.format(s=side): v for k, v in spec.items()}
                _set(m, s, base)
                Rp0, Rc0 = _R(bs.get(pb), s), _R(bs.get(cb), s)
                rel0 = Rp0.T @ Rc0
                pert = dict(base)
                pert[cname] = base.get(cname, 0.0) + delta_deg
                _set(m, s, pert)
                Rp1, Rc1 = _R(bs.get(pb), s), _R(bs.get(cb), s)
                rel1 = Rp1.T @ Rc1
                dR_parent = rel1 @ rel0.T                  # rotation of child expressed in parent-body coords
                rv = rot.R_to_rotvec(dR_parent)
                ang = float(np.degrees(np.linalg.norm(rv)))
                ax_p = rv / np.linalg.norm(rv)
                ax_c = rel0.T @ ax_p                        # same axis in child-body coords (base pose)
                ax_g = Rp0 @ ax_p
                rows.append({
                    "coordinate": cname, "base_pose": pose, "parent": pb, "child": cb,
                    "delta_deg": delta_deg, "rotation_angle_deg": ang,
                    "axis_parent_x": ax_p[0], "axis_parent_y": ax_p[1], "axis_parent_z": ax_p[2],
                    "axis_child_x": ax_c[0], "axis_child_y": ax_c[1], "axis_child_z": ax_c[2],
                    "axis_ground_x": ax_g[0], "axis_ground_y": ax_g[1], "axis_ground_z": ax_g[2],
                    "angle_child_axis_to_bodyZ_deg": float(np.degrees(np.arccos(np.clip(abs(ax_c[2]), -1, 1)))),
                    "child_axis_in_nominal_child_sensor": np.round(Cc.T @ ax_c, 4).tolist(),
                    "parent_axis_in_nominal_parent_sensor": np.round(Cp.T @ ax_p, 4).tolist(),
                    "child_sensor": SENSOR_OF[cb], "parent_sensor": SENSOR_OF[pb],
                })
    df = pd.DataFrame(rows)
    df.to_csv(DIAG / "model_joint_axes.csv", index=False)
    # body frames in the default pose, and clamps/ranges
    _set(m, s, {})
    frames = {b: _R(bs.get(b), s).round(6).tolist() for b in
              ["pelvis", "femur_l", "femur_r", "tibia_l", "tibia_r", "talus_l", "talus_r", "calcn_l", "calcn_r"]}
    cs = m.getCoordinateSet()
    ranges = {}
    for side in ("l", "r"):
        for c in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"):
            cc = cs.get(f"{c}_{side}")
            ranges[f"{c}_{side}"] = {"min_deg": float(np.degrees(cc.getRangeMin())),
                                     "max_deg": float(np.degrees(cc.getRangeMax())), "clamped": bool(cc.getDefaultClamped())}
    # nominal sensor axes in body coordinates
    sens = {}
    for b, sid in SENSOR_OF.items():
        C = c_nom(sid)
        sens[sid] = {"body": b, "sclass": BY_SID[sid].sclass, "C_nom_columns_xyz_in_body": C.T.round(3).tolist(),
                     "det": float(np.linalg.det(C)),
                     "native_axis_closest_to_bodyZ": "xyz"[int(np.argmax(np.abs(C[2, :])))] +
                     ("+" if C[2, int(np.argmax(np.abs(C[2, :])))] > 0 else "-")}
    neutral = df[df.base_pose == "neutral"].set_index("coordinate")
    summary = {
        "default_pose_body_rotations_in_ground": frames,
        "coordinate_ranges": ranges,
        "nominal_sensor_frames": sens,
        "neutral_axes_child_coords": {c: [round(float(neutral.loc[c, k]), 4) for k in ("axis_child_x", "axis_child_y", "axis_child_z")]
                                      for c in neutral.index},
        "neutral_angle_child_axis_to_bodyZ_deg": neutral["angle_child_axis_to_bodyZ_deg"].round(2).to_dict(),
        "rotation_angle_equals_delta": bool(np.allclose(df.rotation_angle_deg, delta_deg, atol=0.05)),
        "max_rotation_angle_dev_deg": float(np.max(np.abs(df.rotation_angle_deg - delta_deg))),
    }
    write_json(DIAG / "model_audit.json", summary)
    return summary
