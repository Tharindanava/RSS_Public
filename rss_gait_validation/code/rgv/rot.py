"""Rotation utilities.  Active rotations, column vectors, Hamilton product, scalar-first quaternions [w, x, y, z].

R_AB maps coordinates expressed in frame B to frame A.  q <-> R are the same active rotation:
v_A = R v_B  <=>  [0, v_A] = q (x) [0, v_B] (x) q*.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial.transform import Rotation


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw), axis=-1)


def qconj(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qnormalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qcontinuous(q: np.ndarray) -> np.ndarray:
    """Enforce sign continuity of a (T, 4) quaternion series (q and -q are the same rotation)."""

    q = np.array(q, float, copy=True)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def q_to_R(q: np.ndarray) -> np.ndarray:
    q = qnormalize(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def R_to_q(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    xyzw = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()
    q = np.concatenate([xyzw[:, 3:4], xyzw[:, :3]], axis=1)
    q = np.where(q[:, :1] < 0, -q, q)
    return q.reshape(R.shape[:-2] + (4,))


def rotvec_to_R(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape[:-1] + (3, 3))


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def axis_angle_R(axis, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    return rotvec_to_R(a * angle_rad)


def geodesic_deg(Ra: np.ndarray, Rb: np.ndarray | None = None) -> np.ndarray:
    """Angle of Ra Rb^T in degrees (eq. 9 of the protocol), clipped acos."""

    Ra = np.asarray(Ra, float)
    M = Ra if Rb is None else Ra @ np.swapaxes(np.asarray(Rb, float), -1, -2)
    c = (np.trace(M, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def q_angle_deg(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(qnormalize(qa) * qnormalize(qb), axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(d, -1.0, 1.0)))


def minimal_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation R with R a = b (unit vectors)."""

    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return axis_angle_R(perp, np.pi)
    return axis_angle_R(v / s, np.arctan2(s, c))


def is_proper_rotation(R: np.ndarray, tol: float = 1e-6) -> tuple[bool, float, float]:
    R = np.asarray(R, float)
    orth = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det = float(np.linalg.det(R))
    return (orth <= tol and abs(det - 1.0) <= tol), orth, det


def proper_signed_permutations() -> list[np.ndarray]:
    """The 24 proper signed permutation matrices (det = +1), in a fixed deterministic order."""

    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for row, (col, sg) in enumerate(zip(perm, signs)):
                P[row, col] = sg
            if np.linalg.det(P) > 0:
                out.append(P)
    assert len(out) == 24
    return out


def random_rotation(seed: int) -> np.ndarray:
    return Rotation.random(random_state=np.random.default_rng(seed)).as_matrix()


def euler_xyz_body_fixed(R: np.ndarray) -> np.ndarray:
    """OpenSim PhysicalOffsetFrame orientation: body-fixed X-Y-Z angles (R = Rx(a) Ry(b) Rz(c))."""

    return Rotation.from_matrix(R).as_euler("XYZ")


def R_from_euler_xyz_body_fixed(angles) -> np.ndarray:
    return Rotation.from_euler("XYZ", angles).as_matrix()


def log_map_series(q: np.ndarray) -> np.ndarray:
    """Rotation vectors of a (T, 4) quaternion series."""

    q = qnormalize(q)
    xyzw = np.concatenate([q[:, 1:], q[:, :1]], axis=1)
    return Rotation.from_quat(xyzw).as_rotvec()
