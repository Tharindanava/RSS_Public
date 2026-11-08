"""Observer corruption models.

The reference model is design Eq. (2.10)/(2.11)::

    q_obs[n] = Q(b[n] + eta[n]) (x) q_clean[n]          (left multiplication: observer-frame tangent rotation vector)
    b[n]     = b0 + d t[n] + u[n],   u[n+1] = u[n] + sigma_b sqrt(dt) xi[n]

``Q(a)`` is the unit quaternion of the rotation vector ``a``, so every sample stays exactly unit norm. With no bias
and no noise ``q_obs == q_clean`` up to float roundoff. ``eta`` is white, AR(1)-coloured or (OOD only) Student-t
tangent noise rescaled so the *realised* RMS rotation angle ``sqrt(mean ||eta||^2)`` equals the target; outliers add
large tangent kicks to 0-1 % of the samples (their indices and severities are recorded).

Right multiplication (``model="tangent_right"``, body-frame noise) is a separate model. The other stress experiments
are selected explicitly and never silently combined with each other:

* ``model="additive_euler"`` - Gaussian noise added to the observer Euler angles, then recomposed;
* ``model="raw_quaternion"`` - Gaussian noise on the four quaternion components, then renormalised;
* ``violation`` in ``misalignment_drift`` (``A(t) = A_true R(t)`` with total drift 0.1-0.3 rad), ``non_orthogonal``
  (sensor-axis shear 0.02-0.1, rows renormalised), ``scale_error`` (per-axis gain error) and ``hysteresis``
  (backlash on the observer rotation-vector components). A violation is applied to the clean observer quaternion first
  and may be followed by the (explicitly recorded) tangent noise model; bias/outliers are only defined for the
  tangent models.

Violations are observer-side distortions of ``q_clean`` (``v_obs = v_clean @ R(t)`` etc.), so ``q_r_clean`` in the
truth file always satisfies the nominal static model ``q_r_clean = mix(angles_to_quat(theta_s), A_true)`` and the
violation shows up as an (irreducible) error against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import numpy as np
from scipy.signal import lfilter

from rss_hpe import geometry as geo

CORRUPTION_MODELS: tuple[str, ...] = ("tangent_left", "tangent_right", "additive_euler", "raw_quaternion")
NOISE_KINDS: tuple[str, ...] = ("none", "white", "ar1", "student_t")
VIOLATIONS: tuple[str, ...] = ("none", "misalignment_drift", "non_orthogonal", "scale_error", "hysteresis")
TANGENT_MODELS: tuple[str, ...] = ("tangent_left", "tangent_right")


@dataclass(frozen=True)
class CorruptionSpec:
    """A fully resolved corruption (all random parameters drawn); applying it needs only an RNG for the realisation."""

    model: str = "tangent_left"
    noise_kind: str = "none"
    noise_rms_rad: float = 0.0  # realised RMS rotation angle sqrt(mean ||eta||^2)
    ar_phi: float = 0.9
    student_df: float = 3.0
    bias0: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rad, observer-frame rotation vector
    bias_drift_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bias_walk_sigma: float = 0.0  # sigma_b, rad / sqrt(s)
    outlier_fraction: float = 0.0
    outlier_magnitude_range: tuple[float, float] = (0.15, 1.0)  # rad
    violation: str = "none"
    violation_params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model not in CORRUPTION_MODELS:
            raise ValueError(f"model must be one of {CORRUPTION_MODELS}.")
        if self.noise_kind not in NOISE_KINDS:
            raise ValueError(f"noise_kind must be one of {NOISE_KINDS}.")
        if self.violation not in VIOLATIONS:
            raise ValueError(f"violation must be one of {VIOLATIONS}.")
        if not (math.isfinite(self.noise_rms_rad) and self.noise_rms_rad >= 0.0):
            raise ValueError("noise_rms_rad must be finite and >= 0.")
        if not (0.0 <= self.outlier_fraction <= 0.2):
            raise ValueError("outlier_fraction must lie in [0, 0.2].")
        if not (0.0 <= self.ar_phi < 1.0):
            raise ValueError("ar_phi must lie in [0, 1).")
        if self.student_df <= 2.0:
            raise ValueError("student_df must exceed 2 (finite variance).")
        object.__setattr__(self, "bias0", tuple(float(v) for v in self.bias0))
        object.__setattr__(self, "bias_drift_rad_s", tuple(float(v) for v in self.bias_drift_rad_s))
        object.__setattr__(self, "outlier_magnitude_range", tuple(float(v) for v in self.outlier_magnitude_range))
        object.__setattr__(self, "violation_params", dict(self.violation_params))
        if self.model not in TANGENT_MODELS and (
            self.has_bias or self.outlier_fraction > 0.0 or self.noise_kind == "student_t"
        ):
            raise ValueError("Bias, outliers and Student-t noise are only defined for the tangent models.")
        if self.violation != "none" and self.violation_params and self.violation_params.get("kind") != self.violation:
            raise ValueError("violation_params['kind'] must match violation.")

    @property
    def has_bias(self) -> bool:
        return bool(
            any(v != 0.0 for v in self.bias0)
            or any(v != 0.0 for v in self.bias_drift_rad_s)
            or self.bias_walk_sigma != 0.0
        )

    @property
    def is_noise_free(self) -> bool:
        return (
            (self.noise_kind == "none" or self.noise_rms_rad == 0.0)
            and not self.has_bias
            and self.outlier_fraction == 0.0
            and self.violation == "none"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "noise_kind": self.noise_kind,
            "noise_rms_rad": float(self.noise_rms_rad),
            "ar_phi": float(self.ar_phi),
            "student_df": float(self.student_df),
            "bias0": list(self.bias0),
            "bias_drift_rad_s": list(self.bias_drift_rad_s),
            "bias_walk_sigma": float(self.bias_walk_sigma),
            "outlier_fraction": float(self.outlier_fraction),
            "outlier_magnitude_range": list(self.outlier_magnitude_range),
            "violation": self.violation,
            "violation_params": _plain(dict(self.violation_params)),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CorruptionSpec":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown CorruptionSpec keys: {sorted(unknown)}")
        return cls(**dict(data))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


# --------------------------------------------------------------------------------------------------------------------
# violations (observer-side distortions of the clean quaternion)
# --------------------------------------------------------------------------------------------------------------------
def draw_violation_params(rng: np.random.Generator, kind: str) -> dict[str, Any]:
    """Draw the parameters of one geometry violation (the design ranges)."""

    if kind == "misalignment_drift":
        axis = rng.standard_normal(3)
        axis /= np.linalg.norm(axis)
        return {"kind": kind, "axis": axis.tolist(), "total_angle_rad": float(rng.uniform(0.1, 0.3))}
    if kind == "non_orthogonal":
        shear = np.zeros((3, 3))
        off_diagonal = [(i, j) for i in range(3) for j in range(3) if i != j]
        chosen = rng.choice(len(off_diagonal), size=int(rng.integers(2, 4)), replace=False)
        for index in chosen:
            i, j = off_diagonal[int(index)]
            shear[i, j] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.02, 0.1))
        return {"kind": kind, "shear": shear.tolist()}
    if kind == "scale_error":
        eps = rng.choice([-1.0, 1.0], size=3) * rng.uniform(0.03, 0.15, size=3)
        return {"kind": kind, "scale_error": eps.tolist()}
    if kind == "hysteresis":
        return {"kind": kind, "half_width_rad": float(rng.uniform(0.02, 0.08))}
    raise ValueError(f"Unknown violation {kind!r}.")


def _play_operator(x: np.ndarray, half_width: float) -> np.ndarray:
    """Backlash / play operator ``y_n = min(x_n + h, max(x_n - h, y_{n-1}))`` started at rest (``y_{-1} = 0``)."""

    out = np.empty_like(x)
    state = 0.0
    for index, value in enumerate(x.tolist()):
        state = min(value + half_width, max(value - half_width, state))
        out[index] = state
    return out


def apply_violation(q_clean: np.ndarray, kind: str, params: Mapping[str, Any]) -> np.ndarray:
    """Distort the clean observer quaternions with exactly one geometry violation (unit norm and signs restored)."""

    q = geo.unit_quaternions(q_clean)
    n = q.shape[0]
    if kind == "none":
        return q
    w, v = q[:, :1], q[:, 1:]
    if kind == "misalignment_drift":
        axis = np.asarray(params["axis"], dtype=np.float64)
        phi = float(params["total_angle_rad"]) * np.linspace(0.0, 1.0, n)
        k = geo.skew(axis)
        # v_obs = v_clean @ R(t), R(t) = Exp(phi(t) [k]x)  (row-vector form of v_r = v_s @ A_true R(t))
        vk = v @ k
        v_obs = v + np.sin(phi)[:, None] * vk + (1.0 - np.cos(phi))[:, None] * (vk @ k)
        return geo.coherent_signs(np.concatenate((w, v_obs), axis=1))
    if kind == "non_orthogonal":
        gram = np.eye(3) + np.asarray(params["shear"], dtype=np.float64)
        axes = gram / np.linalg.norm(gram, axis=1, keepdims=True)  # sensor axes are unit vectors, no longer orthogonal
        return geo.coherent_signs(np.concatenate((w, v @ axes.T), axis=1))
    if kind == "scale_error":
        gain = 1.0 + np.asarray(params["scale_error"], dtype=np.float64)
        return geo.coherent_signs(np.concatenate((w, v * gain), axis=1))
    if kind == "hysteresis":
        rotvec = geo.quat_to_rotvec(q)
        half_width = float(params["half_width_rad"])
        distorted = np.stack([_play_operator(rotvec[:, axis], half_width) for axis in range(3)], axis=1)
        return geo.coherent_signs(geo.rotvec_to_quat(distorted))
    raise ValueError(f"Unknown violation {kind!r}.")


# --------------------------------------------------------------------------------------------------------------------
# noise
# --------------------------------------------------------------------------------------------------------------------
def tangent_noise(
    rng: np.random.Generator, n: int, kind: str, rms: float, *, ar_phi: float = 0.9, df: float = 3.0, dim: int = 3
) -> np.ndarray:
    """``[n, dim]`` noise whose realised ``sqrt(mean ||x||^2)`` equals ``rms`` exactly (zeros when ``rms == 0``)."""

    if kind == "none" or rms == 0.0:
        return np.zeros((n, dim))
    if kind == "white":
        raw = rng.standard_normal((n, dim))
    elif kind == "student_t":
        raw = rng.standard_t(df, size=(n, dim))
    elif kind == "ar1":
        burn = int(min(20000, math.ceil(10.0 / max(1.0 - ar_phi, 1e-3))))
        eps = rng.standard_normal((n + burn, dim))
        raw = lfilter([math.sqrt(1.0 - ar_phi * ar_phi)], [1.0, -ar_phi], eps, axis=0)[burn:]
    else:
        raise ValueError(f"Unknown noise kind {kind!r}.")
    scale = math.sqrt(float(np.mean(np.sum(raw * raw, axis=1))))
    return raw * (rms / max(scale, 1e-300))


def bias_process(rng: np.random.Generator, n: int, fs: float, spec: CorruptionSpec) -> np.ndarray:
    """``b[n] = b0 + d t[n] + u[n]`` as ``[n, 3]`` (design Eq. 2.11); ``u`` is a Brownian path started at 0."""

    t = np.arange(n) / fs
    b = np.asarray(spec.bias0)[None, :] + t[:, None] * np.asarray(spec.bias_drift_rad_s)[None, :]
    if spec.bias_walk_sigma > 0.0:
        steps = spec.bias_walk_sigma * math.sqrt(1.0 / fs) * rng.standard_normal((n, 3))
        u = np.concatenate((np.zeros((1, 3)), np.cumsum(steps, axis=0)[:-1]), axis=0)
        b = b + u
    return b


def geodesic_snr_db(q_clean: np.ndarray, q_obs: np.ndarray) -> float | None:
    """Design Sec. 3.3 orientation SNR: ``10 log10(P_s / P_e)`` with ``q_0`` the identity orientation."""

    identity = np.zeros_like(q_clean)
    identity[:, 0] = 1.0
    p_s = float(np.mean(geo.quat_distance(q_clean, identity) ** 2))
    p_e = float(np.mean(geo.quat_distance(q_obs, q_clean) ** 2))
    if p_e <= 0.0 or p_s <= 0.0:
        return None
    return float(10.0 * math.log10(p_s / p_e))


# --------------------------------------------------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------------------------------------------------
def corrupt_quaternions(
    q_clean: np.ndarray,
    fs: float,
    spec: CorruptionSpec,
    rng: np.random.Generator,
    *,
    protected: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply ``spec`` to clean observer quaternions. Returns ``(q_obs, record)`` (record is private metadata).

    ``protected`` marks samples (the known-rest segment) that never receive outliers: the rest protocol assumes a
    screened calibration segment.
    """

    q = geo.unit_quaternions(q_clean)
    n = q.shape[0]
    record: dict[str, Any] = {"spec": spec.to_dict(), "convention": _convention(spec)}
    base = apply_violation(q, spec.violation, spec.violation_params) if spec.violation != "none" else q

    if spec.model in TANGENT_MODELS:
        side = "left" if spec.model == "tangent_left" else "right"
        eta = tangent_noise(rng, n, spec.noise_kind, spec.noise_rms_rad, ar_phi=spec.ar_phi, df=spec.student_df)
        b = bias_process(rng, n, fs, spec) if spec.has_bias else np.zeros((n, 3))
        tangent = b + eta
        indices = np.zeros(0, dtype=np.int64)
        severity = np.zeros(0)
        if spec.outlier_fraction > 0.0:
            eligible = np.flatnonzero(~np.asarray(protected, dtype=bool)) if protected is not None else np.arange(n)
            count = int(min(eligible.size, max(1, round(spec.outlier_fraction * n))))
            indices = np.sort(rng.choice(eligible, size=count, replace=False))
            lo, hi = spec.outlier_magnitude_range
            severity = rng.uniform(lo, hi, size=count)
            direction = rng.standard_normal((count, 3))
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            tangent[indices] += severity[:, None] * direction
        q_obs = geo.tangent_corrupt(base, tangent, side=side) if np.any(tangent) else base.copy()
        record.update(
            noise_rms_realized_rad=float(math.sqrt(np.mean(np.sum(eta * eta, axis=1)))),
            bias_rms_rad=float(math.sqrt(np.mean(np.sum(b * b, axis=1)))),
            bias0_norm_rad=float(np.linalg.norm(spec.bias0)),
            outlier_indices=indices.tolist(),
            outlier_severity_rad=severity.tolist(),
            outlier_fraction_realized=float(indices.size / n),
        )
    elif spec.model == "additive_euler":
        noise = tangent_noise(rng, n, spec.noise_kind, spec.noise_rms_rad, ar_phi=spec.ar_phi, df=spec.student_df)
        q_obs = geo.angles_to_quat(geo.quat_to_angles(base) + noise) if np.any(noise) else base.copy()
        record["noise_rms_realized_rad"] = float(math.sqrt(np.mean(np.sum(noise * noise, axis=1))))
    else:  # raw_quaternion: component noise on all four entries (vector std ~ rms / (2 sqrt 3)), then renormalise
        noise = tangent_noise(
            rng, n, spec.noise_kind, 0.5 * spec.noise_rms_rad, ar_phi=spec.ar_phi, df=spec.student_df, dim=4
        )
        if np.any(noise):
            q_obs = geo.coherent_signs(base + noise)
        else:
            q_obs = base.copy()
        record["noise_rms_realized_rad"] = float(2.0 * math.sqrt(np.mean(np.sum(noise * noise, axis=1))))

    if np.array_equal(q_obs, q):
        record["geodesic_rms_error_rad"] = 0.0
        record["snr_db"] = None
    else:
        record["geodesic_rms_error_rad"] = float(math.sqrt(np.mean(geo.quat_distance(q_obs, q) ** 2)))
        record["snr_db"] = geodesic_snr_db(q, q_obs)
    return q_obs, record


def _convention(spec: CorruptionSpec) -> str:
    if spec.model == "tangent_left":
        return "q_obs = Q(b + eta) (x) q_clean (left multiplication, observer frame)"
    if spec.model == "tangent_right":
        return "q_obs = q_clean (x) Q(b + eta) (right multiplication, body frame)"
    if spec.model == "additive_euler":
        return "q_obs = angles_to_quat(quat_to_angles(q_clean) + noise) (observer Euler-angle noise)"
    return "q_obs = normalise(q_clean + noise) (raw quaternion-component noise)"
