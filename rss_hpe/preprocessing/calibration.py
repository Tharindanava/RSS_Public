"""Known-reference bias correction for observer quaternions.

Sensor model (design 2.5 / 4.1, *left* corruption): ``q_obs(t) = q_b (x) q_clean(t)`` with a constant ``q_b = Q(b)``.
During samples known to sit at the reference rest pose ``q_clean = q0``, so ``mean(q_obs[rest]) = q_b (x) q0`` and
``q_b = mean(q_obs[rest]) (x) q0^{-1}``. The correction is ``q_corr = q_b^{-1} (x) q_obs``.

What this module deliberately does *not* do: it never subtracts a mean, never estimates drift and never guesses a bias
without a public rest reference. A constant correction cannot remove a time-varying bias.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rss_hpe import geometry as geo
from rss_hpe.records import ObserverRecord

MIN_REST_SAMPLES = 4


class PreprocessError(ValueError):
    """Any preprocessing failure. ``code`` is a stable machine-readable reason the runner maps to a failure status."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = str(code)
        super().__init__(f"[{self.code}] {message}" if message else self.code)


class CalibrationUnavailable(PreprocessError):
    """A calibration protocol was requested but the public calibration data it needs is missing (never guessed)."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__("calibration_unavailable", message)


def _angle(q: np.ndarray) -> float:
    """Rotation angle (radians, in [0, pi]) of one unit quaternion; sign-invariant."""

    return float(2.0 * np.arctan2(np.linalg.norm(q[1:]), abs(q[0])))


def estimate_rest_bias(
    q_obs: np.ndarray,
    rest_mask: np.ndarray | None,
    rest_reference: np.ndarray | None,
    *,
    max_spread: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Constant left bias ``q_b`` (``q_obs = q_b (x) q_clean``) from samples at the known rest pose ``rest_reference``.

    ``q_b = mean(q_obs[rest]) (x) q0^{-1}`` with the sign-invariant Markley mean, so antipodal representatives of the
    rest samples do not matter and ``q0 != identity`` is handled exactly. Returns ``(q_b[4], info)`` where ``info`` has
    ``n_rest``, ``spread`` (RMS geodesic distance of the rest samples to their mean, radians), ``bias_magnitude``
    (rotation angle of ``q_b``, radians) and ``bias_rotvec``. If ``max_spread`` is given and the spread exceeds it the
    rest segment is not stationary and the call raises :class:`CalibrationUnavailable` rather than average over motion.

    Raises :class:`CalibrationUnavailable` without a rest mask / reference or with fewer than 4 rest samples.
    """

    if rest_reference is None:
        raise CalibrationUnavailable("no known rest reference orientation (q0) is available")
    if rest_mask is None:
        raise CalibrationUnavailable("no rest mask is available")
    try:
        q = geo.unit_quaternions(q_obs)
    except geo.GeometryError as exc:
        raise PreprocessError("invalid_input", str(exc)) from exc
    mask = np.asarray(rest_mask, dtype=bool)
    if mask.shape != (q.shape[0],):
        raise PreprocessError("invalid_input", "rest_mask must have shape [N].")
    n_rest = int(np.count_nonzero(mask))
    if n_rest < MIN_REST_SAMPLES:
        raise CalibrationUnavailable(f"only {n_rest} rest samples; need at least {MIN_REST_SAMPLES}")
    q0 = np.asarray(rest_reference, dtype=np.float64)
    if q0.shape != (4,) or not np.isfinite(q0).all() or abs(float(np.linalg.norm(q0)) - 1.0) > 1e-6:
        raise PreprocessError("invalid_rest_reference", "rest_reference must be a unit quaternion [4].")
    q0 = q0 / np.linalg.norm(q0)

    rest = q[mask]
    rest_mean = geo.quaternion_mean(rest)
    spread = float(np.sqrt(np.mean(geo.quat_distance(np.broadcast_to(rest_mean, rest.shape), rest) ** 2)))
    if max_spread is not None and spread > float(max_spread):
        raise CalibrationUnavailable(f"rest segment is not stationary (spread {spread:.4g} rad > {max_spread:.4g})")
    q_b = geo.quat_multiply(rest_mean, geo.quat_conjugate(q0))
    q_b = q_b / np.linalg.norm(q_b)
    if q_b[0] < 0.0:
        q_b = -q_b
    info = {
        "n_rest": n_rest,
        "spread": spread,
        "bias_magnitude": _angle(q_b),
        "bias_rotvec": geo.quat_to_rotvec(q_b).tolist(),
    }
    return q_b, info


def apply_known_reference_correction(observer: ObserverRecord) -> tuple[np.ndarray, dict[str, Any]]:
    """``q_corr = q_b^{-1} (x) q_obs`` using only ``observer.q_r``, ``rest_mask`` and ``rest_reference``.

    The result is unit norm and sign-coherent. Raises :class:`CalibrationUnavailable` if the observer has no known rest
    reference. This is a *constant* correction: it never removes a mean, never estimates drift, and therefore leaves any
    time-varying bias (drift, random walk) in place; a true static source offset is preserved because only the
    rest-pose discrepancy is attributed to the sensor.
    """

    q_b, info = estimate_rest_bias(observer.q_r, observer.rest_mask, observer.rest_reference)
    q_corr = geo.coherent_signs(geo.quat_multiply(geo.quat_conjugate(q_b), geo.coherent_signs(observer.q_r)))
    rest = q_corr[np.asarray(observer.rest_mask, dtype=bool)]
    info = dict(info)
    info["protocol"] = "known_rest"
    info["rest_residual_after_correction"] = float(
        geo.quat_distance(geo.quaternion_mean(rest)[None, :], np.asarray(observer.rest_reference)[None, :])[0]
    )
    return q_corr, info


def naive_mean_subtraction(q_obs: np.ndarray) -> np.ndarray:
    """NEGATIVE CONTROL, harmful by construction: ``q_mean^{-1} (x) q_obs``.

    Treating the average orientation as sensor bias erases any genuine static source offset (the output always has
    identity mean orientation). It exists only for tests and diagnostics that demonstrate this failure; the
    preprocessing pipeline never calls it.
    """

    q = geo.coherent_signs(q_obs)
    return geo.coherent_signs(geo.quat_multiply(geo.quat_conjugate(geo.quaternion_mean(q)), q))
