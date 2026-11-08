"""Geometry conventions, SO(3) direction, sign handling and legacy equivalence of the HPE foundation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rss.model import compose_source_quaternions, quaternions_to_angles as legacy_quaternions_to_angles
from rss_hpe import geometry as geo
from rss_hpe import geometry_torch as gt
from rss_hpe.rng import derive_int_seed, generator, seed_sequence


def _scipy_wxyz(theta: np.ndarray) -> np.ndarray:
    return Rotation.from_euler("xyz", theta).as_quat()[:, [3, 0, 1, 2]]  # scipy is xyzw


def _same_rotation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.minimum(np.abs(a - b).max(axis=1), np.abs(a + b).max(axis=1))))


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(2024)


def test_composition_matches_independent_scipy_extrinsic_xyz(rng):
    theta = rng.uniform(-1.2, 1.2, (200, 3))
    theta[:, 1] = rng.uniform(-1.25, 1.25, 200)
    assert _same_rotation(geo.angles_to_quat(theta), _scipy_wxyz(theta)) < 1e-14


def test_quat_to_angles_roundtrip_nonsingular(rng):
    theta = rng.uniform(-2.5, 2.5, (500, 3))
    theta[:, 1] = rng.uniform(-1.25, 1.25, 500)
    back = geo.quat_to_angles(geo.angles_to_quat(theta))
    assert np.max(np.abs(geo.wrap_angle(back - theta))) < 1e-12


def test_unmixing_direction_and_row_array_convention(rng):
    theta = rng.uniform(-0.7, 0.7, (64, 3))
    a_true = geo.haar_so3(rng)
    q_s = geo.angles_to_quat(theta)
    q_r = geo.mix_source_quat(q_s, a_true)
    # column-vector statement of the contract: v_s = A_true v_r, v_r = A_true^T v_s
    np.testing.assert_allclose((a_true @ q_r[:, 1:].T).T, q_s[:, 1:] * np.sign(q_r[:, :1] * q_s[:, :1]), atol=1e-14)
    np.testing.assert_allclose(q_r[:, 1:], q_s[:, 1:] @ a_true, atol=1e-14)
    recovered = geo.recover_source_quat(q_r, a_true)
    assert _same_rotation(recovered, q_s) < 1e-14
    assert np.max(np.abs(geo.recover_source_angles(q_r, a_true) - theta)) < 1e-12
    # the transpose is a genuinely different (wrong) frame, so the direction test is not vacuous
    assert np.max(np.abs(geo.recover_source_angles(q_r, a_true.T) - theta)) > 1e-2


def test_a_true_is_proper_orthogonal(rng):
    for _ in range(50):
        a = geo.haar_so3(rng)
        np.testing.assert_allclose(a.T @ a, np.eye(3), atol=1e-14)
        assert abs(np.linalg.det(a) - 1.0) < 1e-14
    with pytest.raises(geo.GeometryError):
        geo.require_so3(np.diag([1.0, 1.0, -1.0]))


def test_exp_log_so3_identity_small_and_near_pi(rng):
    np.testing.assert_allclose(geo.exp_so3(np.zeros(3)), np.eye(3), atol=0)
    for scale in (1e-9, 1e-5, 1e-3, 0.5, 3.0, np.pi - 1e-7):
        axis = rng.standard_normal(3)
        axis /= np.linalg.norm(axis)
        omega = scale * axis
        a = geo.exp_so3(omega)
        np.testing.assert_allclose(a.T @ a, np.eye(3), atol=1e-13)
        np.testing.assert_allclose(a, Rotation.from_rotvec(omega).as_matrix(), atol=1e-12)
        np.testing.assert_allclose(geo.exp_so3(geo.log_so3(a)), a, atol=1e-9)
    a_pi = Rotation.from_rotvec(np.pi * np.array([0.0, 0.6, 0.8])).as_matrix()
    assert geo.geodesic_distance(geo.exp_so3(geo.log_so3(a_pi)), a_pi) < 1e-7
    assert abs(geo.geodesic_distance(np.eye(3), a_pi) - np.pi) < 1e-9


def test_geodesic_distance_is_rotation_angle(rng):
    for _ in range(20):
        rv = rng.standard_normal(3)
        rv *= rng.uniform(0.0, np.pi) / np.linalg.norm(rv)
        assert abs(geo.geodesic_distance(geo.exp_so3(rv), np.eye(3)) - np.linalg.norm(rv)) < 1e-12


def test_antipodal_signs_give_same_orientation_and_angles(rng):
    t = np.linspace(0.0, 4.0, 80)
    theta = np.stack((0.9 * np.sin(1.3 * t), 0.5 * np.sin(0.7 * t + 1.0), 0.8 * np.cos(0.9 * t)), axis=1)
    q = geo.angles_to_quat(theta)
    flipped = q.copy()
    flipped[::2] *= -1.0
    np.testing.assert_allclose(geo.quat_to_angles(flipped), geo.quat_to_angles(q), atol=1e-13)
    assert np.max(geo.quat_distance(q, flipped)) < 1e-12
    coherent = geo.coherent_signs(flipped)
    assert np.all(np.einsum("ij,ij->i", coherent[1:], coherent[:-1]) >= 0.0)
    # alternating signs must not create derivative noise once made coherent
    assert np.max(np.linalg.norm(np.diff(coherent, axis=0), axis=1)) < 0.5
    assert np.max(np.linalg.norm(np.diff(flipped, axis=0), axis=1)) > 1.5


def test_coherent_signs_vectorised_matches_sequential_rule(rng):
    q = rng.standard_normal((300, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sequential = q.copy()
    for n in range(1, len(sequential)):
        if np.dot(sequential[n], sequential[n - 1]) < 0.0:
            sequential[n] *= -1.0
    np.testing.assert_allclose(geo.coherent_signs(q), sequential, atol=0)


def test_quat_distance_small_errors_are_precise():
    q = geo.angles_to_quat(np.array([[0.3, -0.2, 0.9]]))
    for eps in (1e-12, 1e-9, 1e-6):
        perturbed = geo.tangent_corrupt(q, np.array([[eps, 0.0, 0.0]]))
        assert abs(geo.quat_distance(q, perturbed)[0] - eps) < 1e-3 * eps + 1e-15


def test_tangent_corruption_side_and_zero_noise_is_exact(rng):
    q = geo.angles_to_quat(rng.uniform(-0.5, 0.5, (40, 3)))
    np.testing.assert_allclose(geo.tangent_corrupt(q, np.zeros((40, 3))), q, atol=1e-14)
    tangent = 0.05 * rng.standard_normal((40, 3))
    left = geo.tangent_corrupt(q, tangent, "left")
    right = geo.tangent_corrupt(q, tangent, "right")
    assert np.allclose(np.linalg.norm(left, axis=1), 1.0, atol=1e-13)
    assert np.max(np.abs(left - right)) > 1e-4  # left (observer frame) and right (body frame) are different models


def test_signed_permutation_group_is_proper_and_closed():
    group = geo.signed_permutation_group()
    assert group.shape == (24, 3, 3)
    for matrix in group:
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=0)
        assert np.linalg.det(matrix) == pytest.approx(1.0)
    products = {tuple((g1 @ g2).ravel().astype(int)) for g1 in group for g2 in group}
    assert products == {tuple(g.ravel().astype(int)) for g in group}


def test_pitch_margin_and_singularity_diagnostic():
    near = geo.angles_to_quat(np.array([[0.1, np.pi / 2 - 1e-3, 0.2], [0.1, 0.0, 0.2]]))
    margin = geo.pitch_margin(near)
    assert margin[0] == pytest.approx(1e-3, rel=1e-3) and margin[1] == pytest.approx(np.pi / 2)


def test_legacy_geometry_is_identical_to_design_conventions(rng):
    theta = rng.uniform(-0.7, 0.7, (64, 3))
    a_true = geo.haar_so3(rng)
    q_design = geo.mix_source_quat(geo.angles_to_quat(theta), a_true)
    q_legacy = compose_source_quaternions(geo.angles_to_legacy(theta), a_true)
    assert _same_rotation(q_design, q_legacy) < 1e-13
    np.testing.assert_allclose(legacy_quaternions_to_angles(geo.angles_to_quat(theta)).T, theta, atol=1e-12)
    # legacy canonicalisation (w >= 0) changes only the quaternion sign, never the physical orientation
    canonical = geo.legacy_canonical_quaternions(q_design)
    assert np.all(canonical[:, 0] >= 0.0)
    assert np.max(geo.quat_distance(canonical, q_design)) < 1e-12
    np.testing.assert_allclose(geo.angles_from_legacy(geo.angles_to_legacy(theta)), theta, atol=0)


def test_torch_matches_numpy_and_scipy(rng):
    omega = rng.standard_normal((16, 3))
    a_np = np.stack([geo.exp_so3(w) for w in omega])
    a_t = gt.exp_so3_torch(torch.tensor(omega)).numpy()
    np.testing.assert_allclose(a_t, a_np, atol=1e-13)
    theta = rng.uniform(-0.8, 0.8, (50, 3))
    a_true = geo.haar_so3(rng)
    q_r = geo.mix_source_quat(geo.angles_to_quat(theta), a_true)
    got = gt.source_angles_torch(torch.tensor(q_r), torch.tensor(a_true)).numpy().T
    np.testing.assert_allclose(got, theta, atol=1e-10)
    batch = torch.tensor(np.stack([a_true, np.eye(3)]))
    assert gt.source_angles_torch(torch.tensor(q_r), batch).shape == (2, 3, 50)


def test_torch_exp_so3_gradient_matches_finite_differences(rng):
    omega = torch.tensor(rng.standard_normal(3) * 0.8, requires_grad=True)
    weights = torch.tensor(rng.standard_normal((3, 3)))

    def objective(w):
        return torch.sum(weights * gt.exp_so3_torch(w))

    objective(omega).backward()
    analytic = omega.grad.numpy()
    numeric = np.zeros(3)
    for i in range(3):
        step = np.zeros(3)
        step[i] = 1e-6
        plus = objective(torch.tensor(omega.detach().numpy() + step)).item()
        minus = objective(torch.tensor(omega.detach().numpy() - step)).item()
        numeric[i] = (plus - minus) / 2e-6
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)


def test_torch_source_angle_gradient_matches_finite_differences_away_from_singularity(rng):
    theta = rng.uniform(-0.6, 0.6, (60, 3))
    a_true = geo.haar_so3(rng)
    q_r = torch.tensor(geo.mix_source_quat(geo.angles_to_quat(theta), a_true))
    base = geo.log_so3(a_true) + np.array([0.05, -0.04, 0.03])
    weights = torch.tensor(rng.standard_normal((3, 60)))

    def objective(w):
        return torch.sum(weights * gt.source_angles_torch(q_r, gt.exp_so3_torch(w)))

    omega = torch.tensor(base, requires_grad=True)
    objective(omega).backward()
    numeric = np.zeros(3)
    for i in range(3):
        step = np.zeros(3)
        step[i] = 1e-6
        numeric[i] = (
            objective(torch.tensor(base + step)).item() - objective(torch.tensor(base - step)).item()
        ) / 2e-6
    np.testing.assert_allclose(omega.grad.numpy(), numeric, rtol=1e-5, atol=1e-6)


def test_matrix_to_rotvec_torch_roundtrip(rng):
    omega = torch.tensor(rng.standard_normal((20, 3)))
    a = gt.exp_so3_torch(omega)
    back = gt.exp_so3_torch(gt.matrix_to_rotvec_torch(a))
    np.testing.assert_allclose(back.numpy(), a.numpy(), atol=1e-10)


def test_haar_frames_are_proper_rotations():
    frames = gt.haar_frames_torch(100, torch.Generator().manual_seed(0))
    eye = torch.eye(3, dtype=frames.dtype)
    assert torch.allclose(frames @ frames.transpose(-1, -2), eye.expand_as(frames), atol=1e-12)
    assert torch.allclose(torch.linalg.det(frames), torch.ones(100, dtype=frames.dtype), atol=1e-12)


def test_rng_streams_are_independent_deterministic_and_hash_free():
    a = generator(42, 3, 0, "waveform").standard_normal(4)
    assert np.array_equal(a, generator(42, 3, 0, "waveform").standard_normal(4))
    assert not np.array_equal(a, generator(42, 3, 0, "frame").standard_normal(4))
    assert not np.array_equal(a, generator(42, 3, 1, "waveform").standard_normal(4))
    assert not np.array_equal(a, generator(43, 3, 0, "waveform").standard_normal(4))
    assert derive_int_seed(42, 1, 2) == derive_int_seed(42, 1, 2) != derive_int_seed(42, 1, 3)
    assert seed_sequence(1, 2, 3, "solver").entropy == [1, 2, 3, 3]
    with pytest.raises(ValueError):
        generator(1, 1, 1, "nonsense")
