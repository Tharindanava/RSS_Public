"""OpenSense IMU inverse kinematics with EXPLICIT, frozen IMU frame offsets (preferred route, protocol page 6/9).

No IMUPlacer is run (it would re-estimate the offsets from the first frame and absorb the tested mounting).
Model: generic Rajagopal2015 (OpenSense dataset copy, sha256 in manifests); orientation-only IK does not depend on
segment lengths.  Upper-body coordinates (lumbar, arms) are locked at 0 because no upper-body sensors are used;
pelvis translations are left free (unconstrained by orientation tracking).  Coordinate clamps of the model are kept.
Each IMU is a PhysicalOffsetFrame named like the .sto column (e.g. femur_l_imu_3_2) on its body with orientation
R_BS (= C_nom in P1/P2, C_hat in P3) given as body-fixed XYZ angles.  The orientation file already holds sensor
orientations in OpenSim ground, so sensor_to_opensim_rotations = (0, 0, 0)  (G applied exactly once, upstream).
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from . import rot
from .paths import MODEL_GENERIC, activate

UPPER_BODY_COORDS = ["lumbar_extension", "lumbar_bending", "lumbar_rotation", "arm_flex_r", "arm_add_r", "arm_rot_r",
                     "elbow_flex_r", "pro_sup_r", "arm_flex_l", "arm_add_l", "arm_rot_l", "elbow_flex_l", "pro_sup_l"]
SCORED = ["hip_flexion_l", "hip_adduction_l", "hip_rotation_l", "knee_angle_l", "ankle_angle_l",
          "hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r"]


def _osim():
    activate()
    import opensim as osim

    osim.Logger.setLevelString("Error")
    return osim


def build_model(offsets: dict[str, tuple[str, np.ndarray]], out_path: Path, lock_upper: bool = True) -> Path:
    """offsets: label -> (body name, R_BS 3x3)."""

    osim = _osim()
    m = osim.Model(str(MODEL_GENERIC))
    for label, (body, R) in offsets.items():
        ok, orth, det = rot.is_proper_rotation(R, 1e-6)
        if not ok:
            raise ValueError(f"offset for {label} is not a proper rotation (orth {orth:.2e}, det {det:.6f})")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # gimbal lock for axis-aligned frames: scipy keeps R exact (checked)
            e = rot.euler_xyz_body_fixed(R)
        f = osim.PhysicalOffsetFrame(label, m.getBodySet().get(body), osim.Transform(osim.Vec3(0, 0, 0)))
        f.set_orientation(osim.Vec3(float(e[0]), float(e[1]), float(e[2])))
        m.getBodySet().get(body).addComponent(f)
    if lock_upper:
        cs = m.getCoordinateSet()
        for c in UPPER_BODY_COORDS:
            cs.get(c).set_locked(True)
            cs.get(c).set_default_value(0.0)
    m.finalizeConnections()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.printToXML(str(out_path))
    return out_path


def frame_orientations_in_ground(model_path: Path, labels: list[str], coord_values: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """R_O,frame for model frames at a given pose (radians); used by the verification checks."""

    osim = _osim()
    m = osim.Model(str(model_path))
    s = m.initSystem()
    for k, v in (coord_values or {}).items():
        m.getCoordinateSet().get(k).setValue(s, float(v), False)
    m.assemble(s)
    m.realizePosition(s)
    out = {}
    for lab in labels:
        comp = m.getComponent(_find_path(m, lab))
        fr = osim.Frame.safeDownCast(comp)
        R = fr.getTransformInGround(s).R()
        out[lab] = np.array([[R.get(i, j) for j in range(3)] for i in range(3)])
    return out


def _find_path(m, name: str) -> str:
    found = None
    for c in m.getComponentsList():
        if found is None and c.getName() == name:
            found = c.getAbsolutePathString()
    if found is None:
        raise KeyError(name)
    return found


def write_orientation_sto(path: Path, time: np.ndarray, q_by_label: dict[str, np.ndarray], rate_hz: float) -> None:
    names = list(q_by_label)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"DataRate={rate_hz:.6f}\nDataType=Quaternion\nversion=3\nOpenSimVersion=4.6\nendheader\n")
        fh.write("time\t" + "\t".join(names) + "\n")
        Q = {n: rot.qnormalize(np.asarray(q_by_label[n], float)) for n in names}
        for i, t in enumerate(time):
            fh.write(f"{t:.6f}\t" + "\t".join("%.12g,%.12g,%.12g,%.12g" % tuple(Q[n][i]) for n in names) + "\n")


def run_ik(model_path: Path, sto_path: Path, out_dir: Path, weights: dict[str, float], t_range: tuple[float, float],
           accuracy: float = 1e-6) -> dict:
    osim = _osim()
    out_dir.mkdir(parents=True, exist_ok=True)
    ik = osim.IMUInverseKinematicsTool()
    ik.set_model_file(str(model_path))
    ik.set_orientations_file(str(sto_path))
    ik.set_sensor_to_opensim_rotations(osim.Vec3(0, 0, 0))
    ik.set_results_directory(str(out_dir))
    ik.set_time_range(0, float(t_range[0]))
    ik.set_time_range(1, float(t_range[1]))
    ik.set_accuracy(accuracy)
    try:
        ik.set_report_errors(True)
    except Exception:
        pass
    ws = ik.upd_orientation_weights()
    for name, w in weights.items():
        ws.cloneAndAppend(osim.OrientationWeight(name, float(w)))
    setup = out_dir / "imu_ik_setup.xml"
    ik.printToXML(str(setup))
    ik.run(False)
    mots = [p for p in sorted(out_dir.glob("*.mot")) if "orientationErrors" not in p.name]
    if not mots:
        raise RuntimeError("IMU IK produced no motion file")
    tab = read_mot(mots[-1])
    errs = sorted(out_dir.glob("*orientationErrors*.sto"))
    tab["errors"] = read_mot(errs[-1]) if errs else None
    tab["mot_path"] = str(mots[-1])
    return tab


def read_mot(path: Path) -> dict:
    with open(path) as fh:
        lines = fh.readlines()
    i = next(k for k, l in enumerate(lines) if l.strip().lower() == "endheader")
    header = {l.split("=")[0].strip(): l.split("=", 1)[1].strip() for l in lines[:i] if "=" in l}
    labels = lines[i + 1].strip().split("\t")
    data = np.array([[float(x) for x in l.strip().split("\t")] for l in lines[i + 2:] if l.strip()])
    return {"labels": labels, "time": data[:, 0], "data": data[:, 1:], "in_degrees": header.get("inDegrees", "no").lower() == "yes",  # orientationErrors files carry no flag: radians
            "columns": {lab: data[:, j] for j, lab in enumerate(labels[1:], start=1)} if data.size else {}}


def coordinate_deg(tab: dict, name: str) -> np.ndarray:
    v = tab["columns"][name] if name in tab["columns"] else np.full(len(tab["time"]), np.nan)
    return np.asarray(v, float) if tab["in_degrees"] else np.degrees(v)
