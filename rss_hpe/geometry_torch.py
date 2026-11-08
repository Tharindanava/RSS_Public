"""Differentiable (PyTorch, float64) counterparts of the NumPy reference geometry in :mod:`rss_hpe.geometry`.

All functions are batched over a leading particle dimension ``P`` where it makes sense. Gradients are valid away from
the Euler gimbal singularity (``|pitch| = pi/2``) and away from ``|omega| = pi`` where rotation vectors alias;
``tests/hpe/test_hpe_geometry.py`` verifies them against finite differences.
"""

from __future__ import annotations

import math

import torch

ASIN_EPS = 1e-9


def skew_torch(w: torch.Tensor) -> torch.Tensor:
    """``[..., 3] -> [..., 3, 3]`` cross-product matrices."""

    x, y, z = w.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )


def exp_so3_torch(omega: torch.Tensor) -> torch.Tensor:
    """``Exp([omega]_x)`` for ``omega`` of shape ``[..., 3]`` using the stable series near ``alpha = 0``."""

    if omega.shape[-1] != 3:
        raise ValueError("omega must have a trailing dimension of 3.")
    k = skew_torch(omega)
    alpha2 = torch.sum(omega * omega, dim=-1)
    alpha = torch.sqrt(torch.clamp(alpha2, min=1e-300))
    small = alpha2 < 1e-8
    safe_alpha = torch.where(small, torch.ones_like(alpha), alpha)
    a = torch.where(small, 1.0 - alpha2 / 6.0 + alpha2 * alpha2 / 120.0, torch.sin(safe_alpha) / safe_alpha)
    b = torch.where(
        small,
        0.5 - alpha2 / 24.0 + alpha2 * alpha2 / 720.0,
        (1.0 - torch.cos(safe_alpha)) / (safe_alpha * safe_alpha),
    )
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def quat_to_angles_torch(q: torch.Tensor, asin_eps: float = ASIN_EPS) -> torch.Tensor:
    """Extrinsic ``xyz`` Euler angles of ``[..., 4]`` wxyz quaternions -> ``[..., 3]`` (invariant to ``q -> -q``)."""

    q = q / torch.clamp(torch.linalg.vector_norm(q, dim=-1, keepdim=True), min=1e-300)
    w, x, y, z = q.unbind(dim=-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), min=-1.0 + asin_eps, max=1.0 - asin_eps))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return torch.stack((roll, pitch, yaw), dim=-1)


def source_angles_torch(q_r: torch.Tensor, a: torch.Tensor, asin_eps: float = ASIN_EPS) -> torch.Tensor:
    """Source angles of candidate frames: ``theta_hat = E(w_R, A v_R)``.

    Args:
        q_r: observer quaternions ``[N, 4]`` (wxyz).
        a: candidate frames ``[P, 3, 3]`` or ``[3, 3]``.
    Returns:
        ``[P, 3, N]`` (or ``[3, N]``) angles in radians.
    """

    squeeze = a.ndim == 2
    frames = a.unsqueeze(0) if squeeze else a
    w = q_r[:, 0]
    v = q_r[:, 1:].transpose(0, 1)  # [3, N]
    vs = torch.einsum("pij,jn->pin", frames, v)  # v_s = A v_r
    q = torch.cat((w.reshape(1, 1, -1).expand(frames.shape[0], 1, -1), vs), dim=1)  # [P, 4, N]
    angles = quat_to_angles_torch(q.transpose(1, 2), asin_eps).transpose(1, 2)  # [P, 3, N]
    return angles[0] if squeeze else angles


def geodesic_distance_torch(a_hat: torch.Tensor, a_true: torch.Tensor) -> torch.Tensor:
    product = a_hat @ a_true.transpose(-1, -2)
    vee = torch.stack(
        (
            product[..., 2, 1] - product[..., 1, 2],
            product[..., 0, 2] - product[..., 2, 0],
            product[..., 1, 0] - product[..., 0, 1],
        ),
        dim=-1,
    )
    trace = product[..., 0, 0] + product[..., 1, 1] + product[..., 2, 2]
    return torch.atan2(0.5 * torch.linalg.vector_norm(vee, dim=-1), 0.5 * (trace - 1.0))


def haar_frames_torch(count: int, generator: torch.Generator, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """``[count, 3, 3]`` Haar-distributed rotation matrices from normalised Gaussian quaternions."""

    q = torch.randn((count, 4), generator=generator, dtype=dtype)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(dim=-1)
    rows = (
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), dim=-1),
        torch.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), dim=-1),
        torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), dim=-1),
    )
    return torch.stack(rows, dim=-2)


def matrix_to_rotvec_torch(a: torch.Tensor) -> torch.Tensor:
    """Principal rotation vectors of ``[..., 3, 3]`` proper rotations (used to seed rotation-vector solvers).

    Not differentiable through the ``|omega| = pi`` branch; intended for initialisation only.
    """

    trace = a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]
    cosine = torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0)
    angle = torch.acos(cosine)
    vee = torch.stack(
        (a[..., 2, 1] - a[..., 1, 2], a[..., 0, 2] - a[..., 2, 0], a[..., 1, 0] - a[..., 0, 1]), dim=-1
    )
    sin_angle = torch.sin(angle)
    scale = torch.where(
        sin_angle.abs() > 1e-6,
        angle / (2.0 * torch.where(sin_angle.abs() > 1e-6, sin_angle, torch.ones_like(sin_angle))),
        0.5 * torch.ones_like(angle),
    )
    omega = scale[..., None] * vee
    # Near pi the antisymmetric part vanishes; recover the axis from the symmetric part.
    near_pi = (math.pi - angle) < 1e-5
    if bool(near_pi.any()):
        sym = 0.5 * (a + a.transpose(-1, -2))
        eigenvalues, eigenvectors = torch.linalg.eigh(sym)
        axis = eigenvectors[..., :, -1]
        sign = torch.where((axis * vee).sum(-1, keepdim=True) < 0.0, -torch.ones_like(axis), torch.ones_like(axis))
        omega = torch.where(near_pi[..., None], angle[..., None] * axis * sign, omega)
    return omega
