"""Known-reference bias correction: recovery, offset preservation, no silent mean removal, drift and sign robustness."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rss_hpe import geometry as geo
from rss_hpe.preprocessing import (
    CalibrationUnavailable,
    PreprocessError,
    apply_known_reference_correction,
    estimate_rest_bias,
    naive_mean_subtraction,
    preprocess,
)
from rss_hpe.records import ObserverRecord, SSASpec

FS = 100.0
N_REST = 60
N_MOTION = 440


def _angle(q: np.ndarray) -> float:
    return float(2.0 * np.arctan2(np.linalg.norm(q[1:]), abs(q[0])))


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _rest_then_motion(q0: np.ndarray, offset: np.ndarray | None = None, amplitude: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Clean orientation ``q_delta(t) (x) q0``: exactly ``q0`` during rest, then a static offset ``m`` plus oscillation."""

    n = N_REST + N_MOTION
    t = np.arange(n) / FS
    ramp = _smoothstep((np.arange(n) - N_REST) / 50.0)
    m = np.zeros(3) if offset is None else np.asarray(offset, dtype=float)
    wiggle = amplitude * np.stack((np.sin(2 * np.pi * 1.3 * t), np.sin(2 * np.pi * 0.7 * t + 1.0), np.cos(2 * np.pi * 0.9 * t)), axis=1)
    rotvec = ramp[:, None] * (m[None, :] + wiggle)
    q_clean = geo.coherent_signs(geo.quat_multiply(geo.rotvec_to_quat(rotvec), q0))
    rest = np.zeros(n, dtype=bool)
    rest[:N_REST] = True
    return q_clean, rest


def _observer(q_obs: np.ndarray, rest: np.ndarray | None = None, q0: np.ndarray | None = None) -> ObserverRecord:
    n = q_obs.shape[0]
    return ObserverRecord("calibration-test", np.arange(n) / FS, q_obs, FS, rest_mask=rest, rest_reference=q0)


def _unit(vec: np.ndarray) -> np.ndarray:
    return np.asarray(vec, dtype=float) / np.linalg.norm(vec)


@pytest.mark.parametrize("q0_angles", [(0.0, 0.0, 0.0), (0.4, -0.3, 0.7)])
def test_known_rest_recovers_constant_left_bias_to_noise_level(q0_angles):
    rng = np.random.default_rng(11)
    q0 = geo.angles_to_quat(np.array([q0_angles]))[0]
    q_clean, rest = _rest_then_motion(q0, offset=np.array([0.2, -0.1, 0.15]))
    sigma = 0.004
    b0 = 0.25 * _unit(np.array([0.5, -1.0, 0.8]))
    q_obs = geo.tangent_corrupt(q_clean, b0 + sigma * rng.standard_normal((q_clean.shape[0], 3)))

    q_b, info = estimate_rest_bias(q_obs, rest, q0)
    assert geo.quat_distance(q_b[None], geo.rotvec_to_quat(b0)[None])[0] < 3e-3  # ~5 sigma / sqrt(n_rest)
    assert abs(info["bias_magnitude"] - 0.25) < 3e-3
    assert info["n_rest"] == N_REST
    assert 0.5 * sigma < info["spread"] < 4.0 * sigma  # rest spread reflects the tangent noise level

    corrected, info_apply = apply_known_reference_correction(_observer(q_obs, rest, q0))
    uncorrected_error = geo.quat_distance(q_obs, q_clean).mean()
    corrected_error = geo.quat_distance(corrected, q_clean).mean()
    assert uncorrected_error > 0.2
    assert corrected_error < 3.0 * sigma  # at the per-sample noise level (|eta| ~ 1.6 sigma)
    assert info_apply["rest_residual_after_correction"] < 3e-3
    assert np.all(np.einsum("ij,ij->i", corrected[1:], corrected[:-1]) >= 0.0)
    np.testing.assert_allclose(np.linalg.norm(corrected, axis=1), 1.0, atol=1e-12)


def test_noise_free_bias_is_removed_exactly_and_zero_bias_is_a_no_op():
    q0 = geo.angles_to_quat(np.array([[0.2, 0.5, -0.4]]))[0]
    q_clean, rest = _rest_then_motion(q0, offset=np.array([0.1, 0.2, 0.3]))
    b0 = np.array([0.1, -0.2, 0.05])
    corrected, _ = apply_known_reference_correction(_observer(geo.tangent_corrupt(q_clean, np.tile(b0, (len(q_clean), 1))), rest, q0))
    assert geo.quat_distance(corrected, q_clean).max() < 1e-12
    unbiased, info = apply_known_reference_correction(_observer(q_clean, rest, q0))
    assert geo.quat_distance(unbiased, q_clean).max() < 1e-12
    assert info["bias_magnitude"] < 1e-12


def test_genuine_source_offset_is_preserved_by_known_rest_but_destroyed_by_naive_mean_subtraction():
    rng = np.random.default_rng(5)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    offset = 0.4 * _unit(np.array([1.0, 0.5, -0.7]))  # genuine static source offset reached after the rest period
    q_clean, rest = _rest_then_motion(q0, offset=offset)
    b0 = 0.25 * _unit(np.array([-0.3, 0.8, 0.4]))
    q_obs = geo.tangent_corrupt(q_clean, b0 + 0.003 * rng.standard_normal((len(q_clean), 3)))
    motion = ~rest
    clean_mean_motion = geo.quaternion_mean(q_clean[motion])
    assert _angle(clean_mean_motion) > 0.3  # the offset really is there

    corrected, _ = apply_known_reference_correction(_observer(q_obs, rest, q0))
    known_error = geo.quat_distance(corrected, q_clean).mean()
    assert known_error < 0.01
    # the corrected signal keeps the genuine offset: its mean orientation matches the clean one
    assert geo.quat_distance(geo.quaternion_mean(corrected[motion])[None], clean_mean_motion[None])[0] < 0.01

    naive = naive_mean_subtraction(q_obs)
    naive_error = geo.quat_distance(naive, q_clean).mean()
    # naive subtraction removes the whole mean orientation of the clean signal (an angle ~ |m|), not just the sensor bias
    expected = _angle(geo.quaternion_mean(q_clean))
    assert abs(naive_error - expected) < 0.02
    assert naive_error > 0.75 * np.linalg.norm(offset)
    assert naive_error > 20.0 * known_error
    assert _angle(geo.quaternion_mean(naive)) < 1e-9  # identity mean orientation: the offset is erased


def test_unavailable_calibration_raises_and_nothing_is_guessed():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q_clean, rest = _rest_then_motion(q0)
    q_obs = geo.tangent_corrupt(q_clean, np.tile([0.2, 0.0, 0.1], (len(q_clean), 1)))
    for rest_mask, reference in ((None, None), (rest, None), (None, q0), (np.zeros_like(rest), q0)):
        with pytest.raises(CalibrationUnavailable) as excinfo:
            apply_known_reference_correction(_observer(q_obs, rest_mask, reference))
        assert excinfo.value.code == "calibration_unavailable"
        assert isinstance(excinfo.value, PreprocessError)
        with pytest.raises(CalibrationUnavailable):
            preprocess(_observer(q_obs, rest_mask, reference), SSASpec(), "known_rest")
    few = np.zeros_like(rest)
    few[:3] = True
    with pytest.raises(CalibrationUnavailable):
        estimate_rest_bias(q_obs, few, q0)
    few[3] = True  # exactly four rest samples is the minimum
    estimate_rest_bias(q_obs, few, q0)
    with pytest.raises(PreprocessError) as excinfo:
        estimate_rest_bias(q_obs, rest, 2.0 * q0)
    assert excinfo.value.code == "invalid_rest_reference"
    with pytest.raises(CalibrationUnavailable):  # a "rest" segment that is actually moving is not averaged over
        estimate_rest_bias(q_obs, np.ones_like(rest), q0, max_spread=0.05)


def test_bias_mode_none_never_removes_a_mean_or_an_unknown_bias():
    rng = np.random.default_rng(2)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q_clean, _ = _rest_then_motion(q0, offset=np.array([0.3, -0.2, 0.1]))
    bias = np.array([0.15, 0.2, -0.1])  # unknown bias: no rest information is public for this observer
    q_obs = geo.tangent_corrupt(q_clean, bias + 0.002 * rng.standard_normal((len(q_clean), 3)))
    observer = _observer(q_obs)
    result = preprocess(observer, SSASpec(), "none")
    np.testing.assert_array_equal(result.q, geo.coherent_signs(q_obs))
    assert geo.quat_distance(geo.quaternion_mean(result.q)[None], geo.quaternion_mean(q_obs)[None])[0] < 1e-12
    assert _angle(geo.quaternion_mean(result.q)) > 0.2  # the mean orientation (offset + bias) is untouched
    assert geo.quat_distance(result.q, q_clean).mean() > 0.2  # the unknown bias is NOT silently corrected
    assert result.info["bias"] is None
    with pytest.raises(CalibrationUnavailable):
        preprocess(observer, SSASpec(), "known_rest")
    with pytest.raises(PreprocessError) as excinfo:
        preprocess(observer, SSASpec(), "bogus")
    assert excinfo.value.code == "invalid_bias_mode"


def test_constant_correction_leaves_time_varying_bias_in_place():
    q0 = geo.angles_to_quat(np.array([[0.1, -0.2, 0.3]]))[0]
    q_clean, rest = _rest_then_motion(q0)
    n = len(q_clean)
    t = np.arange(n) / FS
    b0 = np.array([0.1, -0.05, 0.08])
    drift_rate = 0.06 * _unit(np.array([1.0, 1.0, -0.5]))  # rad / s of linear drift
    bias = b0[None, :] + t[:, None] * drift_rate[None, :]
    q_obs = geo.tangent_corrupt(q_clean, bias)
    corrected, _ = apply_known_reference_correction(_observer(q_obs, rest, q0))
    error = geo.quat_distance(corrected, q_clean)
    # the constant estimated from the rest window absorbs b(t_rest_mean); the rest of the drift stays
    t_rest_mean = t[rest].mean()
    expected_end = np.linalg.norm(drift_rate) * (t[-1] - t_rest_mean)
    assert abs(error[-1] - expected_end) < 0.03 * expected_end
    assert error[-1] > 10.0 * error[:N_REST].max() + 0.05
    assert np.all(np.diff(error[N_REST:]) > -1e-3)  # grows monotonically with the accumulated drift


def test_bias_estimate_is_robust_to_antipodal_signs():
    rng = np.random.default_rng(9)
    q0 = geo.angles_to_quat(np.array([[0.3, 0.2, -0.5]]))[0]
    q_clean, rest = _rest_then_motion(q0, offset=np.array([0.1, 0.1, 0.1]))
    q_obs = geo.tangent_corrupt(q_clean, np.array([0.2, -0.1, 0.1]) + 0.01 * rng.standard_normal((len(q_clean), 3)))
    q_b, _ = estimate_rest_bias(q_obs, rest, q0)
    flipped = q_obs.copy()
    flipped[rest & (rng.random(len(q_obs)) < 0.5)] *= -1.0
    assert np.any(np.einsum("ij,ij->i", flipped[rest], q_obs[rest]) < 0.0)
    q_b_flipped, _ = estimate_rest_bias(flipped, rest, q0)
    assert geo.quat_distance(q_b[None], q_b_flipped[None])[0] < 1e-12
    # flipping the sign of arbitrary samples anywhere in the record leaves the corrected orientations unchanged
    scrambled = q_obs * np.where(rng.random(len(q_obs)) < 0.5, -1.0, 1.0)[:, None]
    corrected, _ = apply_known_reference_correction(_observer(q_obs, rest, q0))
    corrected_scrambled, _ = apply_known_reference_correction(_observer(scrambled, rest, q0))
    assert geo.quat_distance(corrected, corrected_scrambled).max() < 1e-12
    assert np.all(np.einsum("ij,ij->i", corrected_scrambled[1:], corrected_scrambled[:-1]) >= 0.0)
