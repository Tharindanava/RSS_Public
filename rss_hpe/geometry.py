"""Convention-checked quaternion / SO(3) helpers (NumPy, float64 reference implementation).

Contracts (see ``docs/hpe/CONVENTIONS.md``):

* internal quaternions are ``[N, 4]`` scalar-first ``wxyz``; angles are ``[N, 3]`` radians;
* composition is ``q_S = q_z(theta_3) (x) q_y(theta_2) (x) q_x(theta_1)``, i.e. SciPy's lower-case extrinsic ``xyz``;
* the true unmixing matrix satisfies ``v_s = A_true @ v_r`` with ``A_true`` in SO(3). With row arrays the generator is
  ``v_r = v_s @ A_true`` and the recovery is ``v_s_hat = v_r @ A_hat.T``;
* the legacy ``rss`` package uses the *same* geometry (``compose_source_quaternions(theta, A)`` rotates about the rows of
  ``A``; ``fit_rss`` returns ``recovery_matrix`` with ``source_vec = recovery @ observer_vec``). The only differences are
  array layout (legacy angles are ``(3, N)``) and the legacy ``w >= 0`` sign canonicalisation. The helpers at the bottom of
  this module convert explicitly; the equivalence is asserted by ``tests/hpe/test_hpe_geometry.py``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

QUATERNION_EPS = 1e-12
PITCH_SUPPORT_RAD = 1.25


class GeometryError(ValueError):
    """Raised for malformed geometry inputs (shape, finiteness, near-zero norm, improper rotation)."""


# --------------------------------------------------------------------------------------------------------------------
# quaternion basics
# --------------------------------------------------------------------------------------------------------------------
def unit_quaternions(q: np.ndarray, eps: float = QUATERNION_EPS) -> np.ndarray:
    array = np.asarray(q, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all():
        raise GeometryError("Expected finite [N,4] wxyz quaternions.")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms < eps):
        raise GeometryError("Near-zero quaternion norm.")
    return array / norms


def coherent_signs(q: np.ndarray) -> np.ndarray:
    """Flip signs so consecutive samples have non-negative dot products (temporal coherence).

    The first sample keeps its sign. Vectorised: the sign of sample ``n`` is the running product of the signs of the
    consecutive dot products, which is exactly the sequential rule ``q_n <- -q_n if q_n . q_{n-1} < 0``.
    """

    array = unit_quaternions(q)
    if len(array) < 2:
        return array.copy()
    consecutive = np.einsum("ij,ij->i", array[1:], array[:-1])
    step_sign = np.where(consecutive < 0.0, -1.0, 1.0)
    # The sequential rule compares with the *already flipped* previous sample, which is the same as comparing raw
    # consecutive dots and accumulating the flips.
    flips = np.concatenate(([1.0], np.cumprod(step_sign)))
    return array * flips[:, None]


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a (x) b`` for scalar-first quaternions (broadcasting)."""

    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    scalar = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    vector = aw * bv + bw * av + np.cross(av, bv)
    return np.concatenate((scalar, vector), axis=-1)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    result = np.array(q, dtype=np.float64, copy=True)
    result[..., 1:] *= -1.0
    return result


def quat_distance(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Sign-invariant geodesic distance in radians: ``2 atan2(|v|, |w|)`` of ``conj(q1) (x) q2``.

    The atan2 form is stable for very small errors, where ``arccos`` loses precision.
    """

    q1 = unit_quaternions(np.atleast_2d(q1))
    q2 = unit_quaternions(np.atleast_2d(q2))
    w = np.sum(q1 * q2, axis=1)
    v = q1[:, :1] * q2[:, 1:] - q2[:, :1] * q1[:, 1:] - np.cross(q1[:, 1:], q2[:, 1:])
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=1), np.abs(w))


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Rotation vectors ``[..., 3]`` (radians) to unit quaternions, with the exact small-angle limit."""

    a = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(a, axis=-1, keepdims=True)
    # sin(r/2)/r = 0.5 * sinc(r / (2 pi)) with numpy's normalised sinc; exact at r = 0.
    scale = 0.5 * np.sinc(angle / (2.0 * np.pi))
    return np.concatenate((np.cos(0.5 * angle), scale * a), axis=-1)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Shortest rotation vectors of unit quaternions (``|rotvec| <= pi``)."""

    array = np.asarray(q, dtype=np.float64)
    array = np.where(array[..., :1] < 0.0, -array, array)
    vector_norm = np.linalg.norm(array[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(vector_norm, array[..., :1])
    scale = np.where(vector_norm > 1e-12, angle / np.maximum(vector_norm, 1e-300), 2.0)
    return scale * array[..., 1:]


# --------------------------------------------------------------------------------------------------------------------
# angles <-> quaternions
# --------------------------------------------------------------------------------------------------------------------
def angles_to_quat(theta: np.ndarray) -> np.ndarray:
    """``q = q_z(theta_3) (x) q_y(theta_2) (x) q_x(theta_1)`` for ``theta`` of shape ``[N, 3]`` (radians)."""

    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 2 or theta.shape[1] != 3 or not np.isfinite(theta).all():
        raise GeometryError("Expected finite [N,3] angles in radians.")
    c1, c2, c3 = np.cos(0.5 * theta[:, 0]), np.cos(0.5 * theta[:, 1]), np.cos(0.5 * theta[:, 2])
    s1, s2, s3 = np.sin(0.5 * theta[:, 0]), np.sin(0.5 * theta[:, 1]), np.sin(0.5 * theta[:, 2])
    q = np.stack(
        (
            c3 * c2 * c1 + s3 * s2 * s1,
            c3 * c2 * s1 - s3 * s2 * c1,
            c3 * s2 * c1 + s3 * c2 * s1,
            s3 * c2 * c1 - c3 * s2 * s1,
        ),
        axis=1,
    )
    return coherent_signs(q)


def quat_to_angles(q: np.ndarray) -> np.ndarray:
    """Extrinsic ``xyz`` Euler angles ``[N, 3]``: ``atan2`` roll/yaw and clipped ``asin`` pitch."""

    w, x, y, z = unit_quaternions(q).T
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.stack((roll, pitch, yaw), axis=1)


def pitch_margin(q: np.ndarray) -> np.ndarray:
    """``pi/2 - |theta_2|``: distance of each sample from the Euler gimbal singularity (radians)."""

    w, x, y, z = unit_quaternions(q).T
    return 0.5 * np.pi - np.abs(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """``atan2(sin a, cos a)``: wraps to ``(-pi, pi]``."""

    a = np.asarray(a, dtype=np.float64)
    return np.arctan2(np.sin(a), np.cos(a))


# --------------------------------------------------------------------------------------------------------------------
# SO(3)
# --------------------------------------------------------------------------------------------------------------------
def require_so3(a: np.ndarray, atol: float = 1e-8) -> np.ndarray:
    matrix = np.asarray(a, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise GeometryError("Expected a finite [3,3] matrix.")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=atol, rtol=0.0) or not math.isclose(
        float(np.linalg.det(matrix)), 1.0, abs_tol=atol
    ):
        raise GeometryError("Expected a proper orthogonal frame (A^T A = I, det A = +1).")
    return matrix


def skew(w: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(w, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def exp_so3(omega: np.ndarray) -> np.ndarray:
    """``A(omega) = Exp([omega]_x)`` (Rodrigues) with the series limits near ``alpha = 0``."""

    w = np.asarray(omega, dtype=np.float64).reshape(3)
    alpha = float(np.linalg.norm(w))
    k = skew(w)
    if alpha < 1e-4:
        a = 1.0 - alpha**2 / 6.0 + alpha**4 / 120.0
        b = 0.5 - alpha**2 / 24.0 + alpha**4 / 720.0
    else:
        a = math.sin(alpha) / alpha
        b = (1.0 - math.cos(alpha)) / alpha**2
    return np.eye(3) + a * k + b * (k @ k)


def log_so3(a: np.ndarray) -> np.ndarray:
    """Principal rotation vector of a proper rotation matrix (``|omega| <= pi``)."""

    matrix = require_so3(a, atol=1e-6)
    cosine = float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    vee = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]])
    if angle < 1e-8:
        return 0.5 * vee
    if math.pi - angle < 1e-6:
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
        axis = eigenvectors[:, int(np.argmax(eigenvalues))]
        if float(axis @ vee) < 0.0:
            axis = -axis
        return angle * axis
    return (angle / (2.0 * math.sin(angle))) * vee


def geodesic_distance(a_hat: np.ndarray, a_true: np.ndarray) -> float:
    """``d_A = arccos(clip((tr(A_hat A_true^T) - 1) / 2, -1, 1))`` in radians."""

    product = np.asarray(a_hat, dtype=np.float64) @ np.asarray(a_true, dtype=np.float64).T
    # atan2 form of the same angle: stable near 0 and pi.
    vee = np.array(
        [product[2, 1] - product[1, 2], product[0, 2] - product[2, 0], product[1, 0] - product[0, 1]]
    )
    return float(math.atan2(0.5 * float(np.linalg.norm(vee)), 0.5 * (float(np.trace(product)) - 1.0)))


def haar_quaternion(rng: np.random.Generator) -> np.ndarray:
    """A Haar-uniform unit quaternion (normalised 4-D Gaussian)."""

    while True:
        q = rng.standard_normal(4)
        norm = float(np.linalg.norm(q))
        if norm > 1e-8:
            return q / norm


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Active rotation matrix of a single unit quaternion."""

    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def haar_so3(rng: np.random.Generator) -> np.ndarray:
    """A Haar-distributed rotation matrix; the simulator's ``A_true`` generator."""

    return quat_to_matrix(haar_quaternion(rng))


def signed_permutation_group() -> np.ndarray:
    """The 24 proper signed permutation matrices ``[24, 3, 3]`` (the declared equivalence group ``G``)."""

    matrices = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            matrix = np.zeros((3, 3))
            for row, (column, sign) in enumerate(zip(perm, signs)):
                matrix[row, column] = sign
            if math.isclose(float(np.linalg.det(matrix)), 1.0, abs_tol=1e-12):
                matrices.append(matrix)
    group = np.stack(matrices)
    assert group.shape == (24, 3, 3)
    return group


# --------------------------------------------------------------------------------------------------------------------
# source <-> observer
# --------------------------------------------------------------------------------------------------------------------
def mix_source_quat(q_s: np.ndarray, a_true: np.ndarray) -> np.ndarray:
    """``q_R = (w_S, A^T v_S)``; row arrays: ``v_r = v_s @ A_true``. Signs are made temporally coherent."""

    a = require_so3(a_true)
    q = unit_quaternions(q_s).copy()
    q[:, 1:] = q[:, 1:] @ a
    return coherent_signs(q)


def recover_source_quat(q_r: np.ndarray, a_hat: np.ndarray) -> np.ndarray:
    """``v_s_hat = A_hat v_r``; row arrays: ``v_s_hat = v_r @ A_hat.T``."""

    a = require_so3(a_hat)
    q = unit_quaternions(q_r).copy()
    q[:, 1:] = q[:, 1:] @ a.T
    return coherent_signs(q)


def recover_source_angles(q_r: np.ndarray, a_hat: np.ndarray) -> np.ndarray:
    """``theta_hat = E(w_R, A_hat v_R)`` as ``[N, 3]`` radians."""

    return quat_to_angles(recover_source_quat(q_r, a_hat))


def tangent_corrupt(q: np.ndarray, tangent: np.ndarray, side: str = "left") -> np.ndarray:
    """``Q(a) (x) q`` (``side='left'``, observer frame) or ``q (x) Q(a)`` (``side='right'``, body frame)."""

    delta = rotvec_to_quat(np.asarray(tangent, dtype=np.float64))
    base = unit_quaternions(q)
    if side == "left":
        return coherent_signs(quat_multiply(delta, base))
    if side == "right":
        return coherent_signs(quat_multiply(base, delta))
    raise GeometryError("side must be 'left' or 'right'.")


def quaternion_mean(q: np.ndarray) -> np.ndarray:
    """Markley's quaternion average: the principal eigenvector of ``sum q q^T`` (sign-invariant)."""

    array = unit_quaternions(q)
    eigenvalues, eigenvectors = np.linalg.eigh(array.T @ array)
    mean = eigenvectors[:, int(np.argmax(eigenvalues))]
    return mean if mean[0] >= 0.0 else -mean


# --------------------------------------------------------------------------------------------------------------------
# explicit conversions to / from the legacy ``rss`` package conventions
# --------------------------------------------------------------------------------------------------------------------
def angles_to_legacy(theta: np.ndarray) -> np.ndarray:
    """``[N, 3]`` angles -> legacy ``(3, N)`` array accepted by ``rss.fit_rss`` (radians, same Euler order)."""

    return np.ascontiguousarray(np.asarray(theta, dtype=np.float64).T)


def angles_from_legacy(angles: np.ndarray) -> np.ndarray:
    array = np.asarray(angles, dtype=np.float64)
    if array.shape[0] != 3:
        raise GeometryError("Legacy angles must have shape (3, N).")
    return np.ascontiguousarray(array.T)


def legacy_canonical_quaternions(q: np.ndarray) -> np.ndarray:
    """Legacy convention: unit quaternions in the ``w >= 0`` hemisphere (loses temporal coherence)."""

    array = unit_quaternions(q)
    return np.where(array[:, :1] < 0.0, -array, array)
