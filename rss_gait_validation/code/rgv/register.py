"""Sensor-to-segment register ([S2] Appendix A / protocol page 4) and the audited nominal mounting C_nom.

Model body frame B = OpenSim Rajagopal2015 body frame in the default pose: +X anterior, +Y superior, +Z right
(verified: every body frame equals ground in the default pose, checks/opensim_model_probe.json).
C_nom = R_BS: its columns are the sensor x, y, z axes expressed in body coordinates.

Provenance of every number is written to manifests/frame_audit.csv by inventory.py; the resolution of the two
conflicts between the drawing and the physical evidence is documented in README.md section "Frame conventions".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# body axes in OpenSim body coordinates
ANT = np.array([1.0, 0.0, 0.0])
SUP = np.array([0.0, 1.0, 0.0])
RIGHT = np.array([0.0, 0.0, 1.0])

# Accelerometer reading convention adopted for the OrbiX recordings (see README "Frame conventions"):
# s = -1 means the reading at rest is +9.81 m/s^2 along the sensor axis that points DOWN (the gravity vector),
# i.e. up_S = s * mean(accel) / |mean(accel)|.
ACCEL_SIGN = -1.0


@dataclass(frozen=True)
class Sensor:
    sid: str            # OrbiX reference id "segment.IMU", e.g. "3.2"
    device: str         # CSV column prefix, e.g. "device3_IMU2"
    connection: str     # anatomical connection as written in [S2]
    side: str           # "l", "r", "mid"
    sclass: str         # limb_l, limb_r, foot_l, foot_r, torso, shoulder, hip_region
    body: str | None    # OpenSim body (None = not mapped / not used)
    in_ik: bool         # included in the lower-body IMU IK


def _s(sid, connection, side, sclass, body, in_ik):
    seg, imu = sid.split(".")
    return Sensor(sid, f"device{seg}_IMU{imu}", connection, side, sclass, body, in_ik)


SENSORS: list[Sensor] = [
    _s("5.3", "Pelvis -> lower spine", "mid", "torso", "pelvis", True),
    _s("9.3", "Mid spine -> upper spine", "mid", "torso", "torso", False),
    _s("9.1", "Neck -> left shoulder", "l", "shoulder", "torso", False),
    _s("9.2", "Neck -> right shoulder", "r", "shoulder", "torso", False),
    _s("4.2", "Left shoulder -> elbow", "l", "limb_l", "humerus_l", False),
    _s("4.1", "Left shoulder -> elbow", "l", "limb_l", "humerus_l", False),
    _s("7.3", "Left elbow -> hand", "l", "limb_l", "radius_l", False),
    _s("7.2", "Left elbow -> hand", "l", "limb_l", "radius_l", False),
    _s("7.1", "Left hand -> wrist", "l", "limb_l", "hand_l", False),
    _s("2.2", "Right shoulder -> elbow", "r", "limb_r", "humerus_r", False),
    _s("2.1", "Right shoulder -> elbow", "r", "limb_r", "humerus_r", False),
    _s("6.3", "Right elbow -> hand", "r", "limb_r", "radius_r", False),
    _s("6.2", "Right elbow -> hand", "r", "limb_r", "radius_r", False),
    _s("6.1", "Right hand -> wrist", "r", "limb_r", "hand_r", False),
    _s("5.1", "Pelvis -> left hip", "l", "hip_region", "pelvis", False),
    _s("5.2", "Pelvis -> right hip", "r", "hip_region", "pelvis", False),
    _s("3.2", "Left hip -> knee", "l", "limb_l", "femur_l", True),
    _s("3.1", "Left hip -> knee", "l", "limb_l", "femur_l", True),
    _s("8.3", "Left knee -> ankle", "l", "limb_l", "tibia_l", True),
    _s("8.2", "Left knee -> ankle", "l", "limb_l", "tibia_l", True),
    _s("8.1", "Left ankle -> foot", "l", "foot_l", "calcn_l", True),
    _s("1.2", "Right hip -> knee", "r", "limb_r", "femur_r", True),
    _s("1.1", "Right hip -> knee", "r", "limb_r", "femur_r", True),
    _s("10.3", "Right knee -> ankle", "r", "limb_r", "tibia_r", True),
    _s("10.2", "Right knee -> ankle", "r", "limb_r", "tibia_r", True),
    _s("10.1", "Right ankle -> foot", "r", "foot_r", "calcn_r", True),
]
BY_SID = {s.sid: s for s in SENSORS}
IK_SENSORS = [s for s in SENSORS if s.in_ik]
IK_BODIES = ["pelvis", "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r"]
EVENT_SENSORS = {"l": ["8.3", "8.2"], "r": ["10.3", "10.2"]}  # shank gyro, primary then fallback


def cols(*axes: np.ndarray) -> np.ndarray:
    return np.column_stack(axes)


# ---------------------------------------------------------------- nominal mounting C_nom per sensor class
# As drawn in [S2] (axes read from Appendix A; page-left = L; legend: (x) front/into page, (.) back/out of page)
DRAWN = {
    "limb_l": cols(SUP, ANT, -RIGHT),        # +x proximal, +y front, +z outward      det +1
    "limb_r": cols(SUP, -ANT, -RIGHT),       # +x proximal, +y back,  +z INWARD (drawn) det -1  <- reflection
    "foot_l": cols(-ANT, RIGHT, SUP),        # +x toward ankle (posterior), +y toward body (medial = +Z), +z up
    "foot_r": cols(-ANT, RIGHT, SUP),        # +x toward ankle, +y away from body (lateral = +Z), +z up
    "torso": cols(-SUP, RIGHT, -ANT),        # +x down, +y page-right (subject right), +z back/out of page
}

# Adopted (audited) nominal frames: proper rotations only.
ADOPTED = {
    "limb_l": DRAWN["limb_l"],
    # right limbs: the drawing's +z-inward is a reflection (det -1).  Resolved by the owner's statement
    # "z faces away from the body" and the sign-definite gyro swing test (forward swing reads +z on right legs in
    # every calibration bout): +z outward, keeping the drawn +x proximal and +y back.
    "limb_r": cols(SUP, -ANT, RIGHT),
    "foot_l": DRAWN["foot_l"],
    "foot_r": DRAWN["foot_r"],
    # torso 5.3: under the accelerometer convention that makes the drawing hold for the 24 limb/foot/shoulder
    # sensors (ACCEL_SIGN = -1), the measured gravity puts +x UP for 5.3 (and 9.3), with +z out of the back
    # (owner).  Adopted: +x up, +y subject-left, +z back (= drawing rotated 180 deg about z).  Deviation flagged.
    "torso": cols(SUP, -RIGHT, -ANT),
}

NOMINAL_PROVENANCE = {
    "limb_l": "as drawn in [S2]; owner: z away from body; gyro swing polarity check per session",
    "limb_r": "drawn triad is left-handed (det -1); z sign resolved by owner statement + gyro swing polarity (sign-definite); x,y as drawn",
    "foot_l": "as drawn in [S2] (oblique projection -> axis-aligned idealisation; exact tilt NOT determined)",
    "foot_r": "as drawn in [S2] (oblique projection -> axis-aligned idealisation; exact tilt NOT determined)",
    "torso": "drawing (x down) contradicts gravity data under ACCEL_SIGN=-1; adopted x up, y left, z back (owner z outward); flagged deviation",
}


def c_nom(sid: str) -> np.ndarray:
    s = BY_SID[sid]
    if s.sclass not in ADOPTED:
        raise KeyError(f"no audited nominal frame for {sid} ({s.sclass})")
    return ADOPTED[s.sclass].copy()


def drawn(sid: str) -> np.ndarray | None:
    return DRAWN.get(BY_SID[sid].sclass)


def expected_up_sensor(sid: str) -> np.ndarray:
    """Body 'up' (+Y) expressed in nominal sensor coordinates: C_nom^T e_Y."""

    return c_nom(sid).T @ SUP


def expected_swing_sign(sid: str) -> float | None:
    """Sign of the sensor-z gyro reading during forward swing (rotation about +Z_body, i.e. subject's right).

    Only defined for thigh/shank sensors whose +z is mediolateral in C_nom."""

    s = BY_SID[sid]
    if s.sclass not in ("limb_l", "limb_r") or s.body is None or not s.body.startswith(("femur", "tibia")):
        return None
    z_body = c_nom(sid)[:, 2]
    return float(np.sign(z_body @ RIGHT))


def body_weights(included: list[str]) -> dict[str, float]:
    """Total weight 1 per body, divided equally among its included IMUs (protocol page 4)."""

    per_body: dict[str, list[str]] = {}
    for sid in included:
        per_body.setdefault(BY_SID[sid].body, []).append(sid)
    return {sid: 1.0 / len(v) for v in per_body.values() for sid in v}


def ik_label(sid: str) -> str:
    s = BY_SID[sid]
    return f"{s.body}_imu_{sid.replace('.', '_')}"
