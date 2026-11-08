"""Case and dataset generation for the three-source rotational simulator.

A *case* is generated, in this order, from three independent ``SeedSequence`` streams keyed by
``(master_seed, parent_id, variant_id)`` (see :mod:`rss_hpe.rng`):

1. ``waveform`` (always keyed by ``variant_id = 0``, so every variant of a parent shares the clean source angles):
   sampling rate, duration, axis-specific priors, waveform families, dependence mechanism, rest protocol;
2. ``frame``: a Haar-random proper rotation ``A_true``; the clean observer quaternion is
   ``q_R = mix(angles_to_quat(theta_s), A_true)`` (angles are never linearly mixed);
3. ``corruption``: noise/bias/outlier/violation parameters and their realisation (``corruption.py``).

The regime of a parent is drawn from the ``misc`` stream at ``variant_id = 0`` so that it is a pure function of
``(master_seed, parent_id)`` and the parent-level split can be assigned before any variant exists.

Resolutions of ambiguities in the specification (see also ``families.py``):

* ``hybrid_hard`` carries a bias only when it has the known-rest reference (probability 0.5): a bias with no
  reference would make a *supported* regime unidentifiable; the unanchored case is ``unanchored_bias``.
* Outliers are never placed inside the known-rest segment (a screened calibration segment is part of the protocol).
* ``exchangeable`` / ``symmetric_near_identical`` / ``singular_pitch`` do not apply the pitch compression (it would
  break exchangeability or defeat the purpose); the exchangeable and symmetric cases cap ``|offset| + amplitude`` at
  ``pitch_bound - 0.05`` identically on every axis, and the rotationally symmetric half caps the single rotation angle
  (the pitch of a rotation about any axis never exceeds the rotation angle), so their pitch stays below 1.25 rad.
* The paper-replication suite follows the legacy generator exactly (including its absence of a pitch bound, so axis 1
  may reach about 1.3 rad); it is composed through quaternions with a Haar frame instead of the legacy symmetric one.
* Dataset hashes are content hashes of decoded arrays (the zip container carries timestamps).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from rss_hpe import SCHEMA_VERSION, __version__ as HPE_VERSION
from rss_hpe import geometry as geo
from rss_hpe.records import CaseTruth, ObserverRecord, canonical_json, sha256_hex
from rss_hpe.rng import generator
from rss_hpe.simulator import dataset_io as dio
from rss_hpe.simulator import families as fam
from rss_hpe.simulator.corruption import CorruptionSpec, corrupt_quaternions, draw_violation_params
from rss_hpe.simulator.regimes import (
    CORE_REGIME_NAMES,
    DEFAULT_REGIME_WEIGHTS,
    SUITE_REGIMES,
    regime_spec,
    validate_regime_weights,
)
from rss_hpe.simulator.splits import DEFAULT_SPLIT_FRACTIONS, SPLIT_NAMES, assign_splits

SIMULATOR_VERSION = "rss_hpe_sim_v1"
SUITES: tuple[str, ...] = ("core", "replication", "ood")
SUITE_PARENT_OFFSET: dict[str, int] = {"core": 0, "replication": 1_000_000, "ood": 2_000_000}
REST_REFERENCE_CONVENTION = "q_obs = q_b (x) q_clean with q_clean = [1,0,0,0] on rest_mask (left multiplication)"
REPLICATION_FAMILIES: tuple[str, ...] = ("harmonic", "filtered_noise", "chirp_modulated", "piecewise_transient")
REPLICATION_LENGTHS: tuple[int, ...] = (720, 840, 960, 1080)
REPLICATION_TIERS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("low", (0.22, 0.50)),
    ("medium", (0.50, 0.90)),
    ("high", (0.90, 1.30)),
)
REPLICATION_FS = 100.0
REPLICATION_CORRELATION_LIMIT = 0.01
OOD_KINDS: tuple[str, ...] = ("heavy_tailed_noise", "outliers", "geometry_violation", "heavy_tailed_plus_outliers")


# --------------------------------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------------------------------
def _pair(value: Sequence[float], name: str) -> tuple[float, float]:
    out = tuple(float(v) for v in value)
    if len(out) != 2 or not (math.isfinite(out[0]) and math.isfinite(out[1])) or out[0] > out[1]:
        raise ValueError(f"{name} must be a finite (low, high) pair with low <= high.")
    return out  # type: ignore[return-value]


@dataclass(frozen=True)
class SimulatorConfig:
    """Resolved, validated simulator settings (unknown keys are rejected by :meth:`from_dict`)."""

    master_seed: int = 0
    fs_choices: tuple[float, ...] = (50.0, 100.0, 200.0)
    duration_range_s: tuple[float, float] = (6.0, 20.0)
    pitch_bound_rad: float = 1.25
    regime_weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_REGIME_WEIGHTS))
    noise_rms_range_rad: tuple[float, float] = (0.001, 0.10)  # tangent RMS rotation angle (log-uniform)
    bias_norm_range_rad: tuple[float, float] = (0.02, 0.25)  # ||b0||; "no bias" is a property of the regime
    outlier_fraction_range: tuple[float, float] = (0.001, 0.01)
    outlier_magnitude_range_rad: tuple[float, float] = (0.15, 1.0)
    rest_seconds: float = 1.0
    rest_ramp_seconds: float = 0.5
    split_fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS
    offsets_enabled: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "master_seed", int(self.master_seed))
        fs = tuple(float(v) for v in self.fs_choices)
        if not fs or any(not (math.isfinite(v) and v >= 20.0) for v in fs):
            raise ValueError("fs_choices must be a non-empty tuple of sampling rates >= 20 Hz.")
        object.__setattr__(self, "fs_choices", fs)
        duration = _pair(self.duration_range_s, "duration_range_s")
        object.__setattr__(self, "duration_range_s", duration)
        if duration[0] <= 0.0:
            raise ValueError("duration_range_s must be positive.")
        if not (0.0 < float(self.pitch_bound_rad) < math.pi / 2):
            raise ValueError("pitch_bound_rad must lie in (0, pi/2).")
        object.__setattr__(self, "pitch_bound_rad", float(self.pitch_bound_rad))
        object.__setattr__(self, "regime_weights", validate_regime_weights(self.regime_weights))
        for name in ("noise_rms_range_rad", "bias_norm_range_rad", "outlier_fraction_range", "outlier_magnitude_range_rad"):
            pair = _pair(getattr(self, name), name)
            object.__setattr__(self, name, pair)
            if pair[0] < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if self.noise_rms_range_rad[0] <= 0.0:
            raise ValueError("noise_rms_range_rad must be positive (zero noise is a regime property).")
        if self.outlier_fraction_range[1] > 0.2:
            raise ValueError("outlier_fraction_range must stay <= 0.2.")
        object.__setattr__(self, "rest_seconds", float(self.rest_seconds))
        object.__setattr__(self, "rest_ramp_seconds", float(self.rest_ramp_seconds))
        if self.rest_seconds < 0.0 or self.rest_ramp_seconds <= 0.0:
            raise ValueError("rest_seconds must be >= 0 and rest_ramp_seconds > 0.")
        if self.rest_seconds + self.rest_ramp_seconds + 1.0 > duration[0]:
            raise ValueError("The shortest duration must exceed rest_seconds + rest_ramp_seconds + 1 s.")
        fractions = tuple(float(v) for v in self.split_fractions)
        if len(fractions) != 3 or any(v < 0.0 for v in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
            raise ValueError("split_fractions must be three non-negative numbers summing to 1.")
        object.__setattr__(self, "split_fractions", fractions)
        object.__setattr__(self, "offsets_enabled", bool(self.offsets_enabled))

    def to_dict(self) -> dict[str, Any]:
        return {
            "master_seed": self.master_seed,
            "fs_choices": list(self.fs_choices),
            "duration_range_s": list(self.duration_range_s),
            "pitch_bound_rad": self.pitch_bound_rad,
            "regime_weights": dict(self.regime_weights),
            "noise_rms_range_rad": list(self.noise_rms_range_rad),
            "bias_norm_range_rad": list(self.bias_norm_range_rad),
            "outlier_fraction_range": list(self.outlier_fraction_range),
            "outlier_magnitude_range_rad": list(self.outlier_magnitude_range_rad),
            "rest_seconds": self.rest_seconds,
            "rest_ramp_seconds": self.rest_ramp_seconds,
            "split_fractions": list(self.split_fractions),
            "offsets_enabled": self.offsets_enabled,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SimulatorConfig":
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown SimulatorConfig keys: {sorted(unknown)}")
        return cls(**dict(data))

    def config_sha256(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))


def suite_offset(suite: str) -> int:
    if suite not in SUITE_PARENT_OFFSET:
        raise ValueError(f"suite must be one of {SUITES}.")
    return SUITE_PARENT_OFFSET[suite]


def case_id_of(parent_id: int, variant_id: int) -> str:
    return f"p{int(parent_id):06d}_v{int(variant_id):02d}"


def regime_for_parent(cfg: SimulatorConfig, parent_id: int, suite: str = "core") -> str:
    """Regime of a parent: a pure function of ``(master_seed, parent_id)`` (``misc`` stream, variant 0)."""

    if suite != "core":
        return SUITE_REGIMES[suite].name
    names = list(CORE_REGIME_NAMES)
    weights = np.asarray([cfg.regime_weights[name] for name in names], dtype=np.float64)
    rng = generator(cfg.master_seed, parent_id, 0, "misc")
    return str(names[int(rng.choice(len(names), p=weights / weights.sum()))])


# --------------------------------------------------------------------------------------------------------------------
# per-regime drawing
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CleanCase:
    """The clean part of a case (everything that does not depend on the corruption stream)."""

    regime: str
    plan: fam.SourcePlan
    sources: fam.SourceSet
    a_true: np.ndarray
    q_clean: np.ndarray
    fs: float
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.q_clean.shape[0])


def _draw_plan(cfg: SimulatorConfig, regime: str, rng: np.random.Generator, fs: float, n: int) -> fam.SourcePlan:
    use_rest = regime == "known_rest_bias" or (regime == "hybrid_hard" and rng.random() < 0.5)
    if regime in ("known_rest_bias", "true_offset_slow_motion"):
        offsets = cfg.offsets_enabled
    elif regime in ("hybrid_hard", "unanchored_bias"):
        offsets = cfg.offsets_enabled and rng.random() < 0.7
    else:
        offsets = cfg.offsets_enabled and rng.random() < 0.4
    mode, special, peak_cap, singular, slow = "axis_specific", "none", None, False, False
    pitch_bound: float | None = cfg.pitch_bound_rad
    if regime == "exchangeable":
        mode, peak_cap, pitch_bound = "exchangeable", cfg.pitch_bound_rad - 0.05, None
    elif regime == "symmetric_near_identical":
        mode, peak_cap, pitch_bound = "identical", cfg.pitch_bound_rad - 0.05, None
        special = "identical" if rng.random() < 0.5 else "rotational_symmetric"
    elif regime == "singular_pitch":
        singular, pitch_bound = True, None
    elif regime == "true_offset_slow_motion":
        slow = True
    axes, overlap = fam.draw_axis_plans(
        rng, fs=fs, mode=mode, offsets=offsets, peak_cap=peak_cap, singular_pitch=singular, slow_motion=slow
    )
    correlated = regime in ("correlated_clean", "correlated_noisy", "hybrid_hard")
    dependence = fam.draw_dependence_plan(rng, fam.draw_mechanism(rng) if correlated else "independent")
    return fam.SourcePlan(
        axes=axes,
        dependence=dependence,
        fs=fs,
        n_samples=n,
        rest_seconds=cfg.rest_seconds if use_rest else 0.0,
        ramp_seconds=cfg.rest_ramp_seconds,
        pitch_bound_rad=pitch_bound,
        special=special,
        prior_mode=mode if special != "rotational_symmetric" else "rotational_symmetric",
        overlap=overlap,
    )


def build_clean_case(
    cfg: SimulatorConfig, regime: str, parent_id: int, rng_waveform: np.random.Generator, rng_frame: np.random.Generator
) -> CleanCase:
    """Draw the clean sources (waveform stream) and the frame (frame stream) for a core regime."""

    regime_spec(regime)
    fs = float(rng_waveform.choice(cfg.fs_choices))
    duration = float(rng_waveform.uniform(*cfg.duration_range_s))
    n = int(round(duration * fs))
    plan = _draw_plan(cfg, regime, rng_waveform, fs, n)
    sources = fam.realize_sources(plan, rng_waveform)
    return _compose(regime, plan, sources, rng_frame, fs)


def _compose(regime: str, plan: fam.SourcePlan, sources: fam.SourceSet, rng_frame: np.random.Generator, fs: float, extra=None) -> CleanCase:
    a_true = geo.haar_so3(rng_frame)
    q_clean = geo.mix_source_quat(geo.angles_to_quat(sources.theta), a_true)
    return CleanCase(regime, plan, sources, a_true, q_clean, fs, extra or {})


def _draw_noise(rng, cfg: SimulatorConfig, p_zero: float, lo: float, hi: float) -> tuple[str, float, float]:
    if rng.random() < p_zero:
        return "none", 0.0, 0.9
    lo, hi = max(lo, cfg.noise_rms_range_rad[0]), min(hi, cfg.noise_rms_range_rad[1])
    rms = fam.log_uniform(rng, min(lo, hi), hi)
    kind = "ar1" if rng.random() < 0.4 else "white"
    return kind, rms, float(rng.uniform(0.5, 0.97))


def _draw_bias(rng, cfg: SimulatorConfig) -> tuple[float, float, float]:
    direction = rng.standard_normal(3)
    direction /= np.linalg.norm(direction)
    return tuple(float(v) for v in rng.uniform(*cfg.bias_norm_range_rad) * direction)  # type: ignore[return-value]


def _draw_outliers(rng, cfg: SimulatorConfig, probability: float, max_fraction: float | None = None) -> float:
    if rng.random() >= probability:
        return 0.0
    hi = cfg.outlier_fraction_range[1] if max_fraction is None else min(cfg.outlier_fraction_range[1], max_fraction)
    return float(rng.uniform(min(cfg.outlier_fraction_range[0], hi), hi))


def draw_corruption_spec(cfg: SimulatorConfig, regime: str, rng: np.random.Generator, *, has_rest: bool = False) -> CorruptionSpec:
    """Draw the resolved :class:`CorruptionSpec` of a core regime from the corruption stream."""

    magnitude = cfg.outlier_magnitude_range_rad
    kwargs: dict[str, Any] = {"outlier_magnitude_range": magnitude}
    if regime in ("clean_independent", "correlated_clean"):
        kind, rms, phi = _draw_noise(rng, cfg, 0.7, 0.001, 0.01)  # exact zero noise with probability 0.7
    elif regime in ("noisy_independent", "correlated_noisy"):
        kind, rms, phi = _draw_noise(rng, cfg, 0.0, 0.001, 0.10)
        kwargs["outlier_fraction"] = _draw_outliers(rng, cfg, 0.3)
    elif regime == "known_rest_bias":
        kind, rms, phi = _draw_noise(rng, cfg, 0.3, 0.001, 0.03)
        kwargs["bias0"] = _draw_bias(rng, cfg)
        kwargs["outlier_fraction"] = _draw_outliers(rng, cfg, 0.2, 0.005)
    elif regime == "true_offset_slow_motion":
        kind, rms, phi = _draw_noise(rng, cfg, 0.3, 0.001, 0.01)
    elif regime == "hybrid_hard":
        kind, rms, phi = _draw_noise(rng, cfg, 0.0, 0.005, 0.10)
        kwargs["outlier_fraction"] = _draw_outliers(rng, cfg, 0.8)
        if has_rest:
            kwargs["bias0"] = _draw_bias(rng, cfg)
        if rng.random() < 0.3:
            kwargs["bias_walk_sigma"] = float(rng.uniform(0.002, 0.01))
    elif regime in ("exchangeable", "symmetric_near_identical", "singular_pitch"):
        kind, rms, phi = _draw_noise(rng, cfg, 0.5, 0.001, 0.02)
    elif regime == "unanchored_bias":
        kind, rms, phi = _draw_noise(rng, cfg, 0.0, 0.001, 0.05)
        kwargs["bias0"] = _draw_bias(rng, cfg)
        kwargs["outlier_fraction"] = _draw_outliers(rng, cfg, 0.1)
    elif regime == "geometry_violation":
        kind, rms, phi = _draw_noise(rng, cfg, 0.5, 0.001, 0.01)
        violation = str(fam_choice(rng, ("misalignment_drift", "non_orthogonal", "scale_error", "hysteresis")))
        kwargs["violation"] = violation
        kwargs["violation_params"] = draw_violation_params(rng, violation)
    else:
        raise ValueError(f"No corruption profile for regime {regime!r}.")
    return CorruptionSpec(model="tangent_left", noise_kind=kind, noise_rms_rad=rms, ar_phi=phi, **kwargs)


def fam_choice(rng: np.random.Generator, options: Sequence[str]) -> str:
    return str(options[int(rng.integers(len(options)))])


def draw_ood_corruption_spec(cfg: SimulatorConfig, rng: np.random.Generator) -> tuple[CorruptionSpec, str]:
    """Held-out stress: heavy-tailed noise up to 0.2 rad RMS, outliers up to 2 %, or one geometry violation."""

    kind = fam_choice(rng, OOD_KINDS)
    magnitude = (0.15, 1.5)
    if kind == "heavy_tailed_noise":
        spec = CorruptionSpec(
            noise_kind="student_t", noise_rms_rad=float(rng.uniform(0.05, 0.2)), student_df=float(rng.uniform(2.5, 4.0)),
            outlier_magnitude_range=magnitude,
        )
    elif kind == "outliers":
        spec = CorruptionSpec(
            noise_kind="white", noise_rms_rad=fam.log_uniform(rng, 0.001, 0.05),
            outlier_fraction=float(rng.uniform(0.01, 0.02)), outlier_magnitude_range=magnitude,
        )
    elif kind == "heavy_tailed_plus_outliers":
        spec = CorruptionSpec(
            noise_kind="student_t", noise_rms_rad=float(rng.uniform(0.05, 0.2)), student_df=float(rng.uniform(2.5, 4.0)),
            outlier_fraction=float(rng.uniform(0.01, 0.02)), outlier_magnitude_range=magnitude,
        )
    else:
        violation = fam_choice(rng, ("misalignment_drift", "non_orthogonal", "scale_error", "hysteresis"))
        spec = CorruptionSpec(
            noise_kind="white" if rng.random() < 0.5 else "none",
            noise_rms_rad=fam.log_uniform(rng, 0.001, 0.01) if rng.random() < 0.5 else 0.0,
            violation=violation, violation_params=draw_violation_params(rng, violation),
        )
        if spec.noise_rms_rad == 0.0:
            spec = replace(spec, noise_kind="none")
    return spec, kind


# --------------------------------------------------------------------------------------------------------------------
# observation + assembly
# --------------------------------------------------------------------------------------------------------------------
def _public_metadata(fs: float, n: int, known_rest: bool) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "sampling_hz": float(fs),
        "n_samples": int(n),
        "duration_s": float(n / fs),
        "bias_protocol": "known_rest" if known_rest else "none",
        "has_rest_reference": bool(known_rest),
        "quaternion_order": "wxyz",
        "units": "radians",
        "calibration_version": "synthetic_v1",
    }
    if known_rest:
        meta["rest_reference_convention"] = REST_REFERENCE_CONVENTION
    return meta


def _observe(
    case_id: str, q_clean: np.ndarray, fs: float, spec: CorruptionSpec, rng: np.random.Generator, rest_samples: int
) -> tuple[ObserverRecord, dict[str, Any]]:
    n = q_clean.shape[0]
    known_rest = rest_samples > 0
    mask = (np.arange(n) < rest_samples) if known_rest else None
    q_obs, record = corrupt_quaternions(q_clean, fs, spec, rng, protected=mask)
    observer = ObserverRecord(
        case_id=case_id,
        t=np.arange(n, dtype=np.float64) / fs,
        q_r=q_obs,
        fs=fs,
        public_metadata=_public_metadata(fs, n, known_rest),
        rest_mask=mask,
        rest_reference=np.array([1.0, 0.0, 0.0, 0.0]) if known_rest else None,
    )
    return observer, record


def apply_corruption_variant(
    truth: CaseTruth,
    spec: CorruptionSpec,
    rng: np.random.Generator,
    *,
    case_id: str = "recorrupted",
) -> tuple[ObserverRecord, dict[str, Any]]:
    """Re-corrupt a clean :class:`CaseTruth` with ``spec`` (e.g. for stress experiments or noise-level sweeps).

    Returns the new public observer record and the private corruption record. The known-rest segment (if the truth
    has one) is carried over and protected from outliers.
    """

    meta = truth.private_metadata
    fs = float(meta["fs"])
    rest_samples = int(meta.get("rest_samples", 0))
    return _observe(case_id, truth.q_r_clean, fs, spec, rng, rest_samples)


def _assemble(
    cfg: SimulatorConfig,
    *,
    parent_id: int,
    variant_id: int,
    suite: str,
    clean: CleanCase,
    spec: CorruptionSpec,
    rng_corruption: np.random.Generator,
    frame_variant: int,
    corruption_variant: int,
    extra_meta: Mapping[str, Any] | None = None,
) -> tuple[ObserverRecord, CaseTruth]:
    case_id = case_id_of(parent_id, variant_id)
    rest_samples = clean.plan.rest_samples
    observer, record = _observe(case_id, clean.q_clean, clean.fs, spec, rng_corruption, rest_samples)
    regime = clean.regime
    meta: dict[str, Any] = {
        "case_id": case_id,
        "parent_id": int(parent_id),
        "variant_id": int(variant_id),
        "suite": suite,
        "regime": regime,
        "support": regime_spec(regime).support,
        "generator_version": SIMULATOR_VERSION,
        "config_sha256": cfg.config_sha256(),
        "master_seed": cfg.master_seed,
        "fs": float(clean.fs),
        "n_samples": clean.n_samples,
        "duration_s": clean.n_samples / clean.fs,
        "bias_protocol": observer.bias_protocol,
        "has_rest_reference": rest_samples > 0,
        "rest_samples": int(rest_samples),
        "rest_seconds": float(clean.plan.rest_seconds),
        "rest_ramp_seconds": float(clean.plan.ramp_seconds) if rest_samples else 0.0,
        "rng_streams": {"waveform_variant": 0, "frame_variant": int(frame_variant), "corruption_variant": int(corruption_variant)},
        "sources": clean.sources.info,
        "plan": _plan_dict(clean.plan),
        "a_true_rotvec": geo.log_so3(clean.a_true).tolist(),
        "corruption": record,
        "labeling_mechanism": clean.sources.info.get("label_mechanism"),
    }
    if extra_meta:
        meta.update(extra_meta)
    if clean.extra:
        meta.update(clean.extra)
    truth = CaseTruth(clean.sources.theta, clean.a_true, clean.q_clean, dio.jsonable(meta))
    return observer, truth


def _plan_dict(plan: fam.SourcePlan) -> dict[str, Any]:
    return dio.jsonable(asdict(plan))


def generate_case(
    cfg: SimulatorConfig,
    parent_id: int,
    variant_id: int = 0,
    regime: str | None = None,
    *,
    suite: str = "core",
    frame_variant: int | None = None,
    corruption_variant: int | None = None,
) -> tuple[ObserverRecord, CaseTruth]:
    """Generate one case deterministically from ``(master_seed, parent_id, variant_id)``.

    ``frame_variant`` / ``corruption_variant`` default to ``variant_id`` and exist so the independence of the streams can be
    tested (changing one leaves the other, and the waveform, untouched). ``regime`` overrides the parent's regime (core
    suite only).
    """

    frame_v = int(variant_id if frame_variant is None else frame_variant)
    corr_v = int(variant_id if corruption_variant is None else corruption_variant)
    if suite == "replication":
        return _generate_replication(cfg, parent_id, variant_id, frame_v, corr_v)
    if suite == "ood":
        return _generate_ood(cfg, parent_id, variant_id, frame_v, corr_v)
    if suite != "core":
        raise ValueError(f"suite must be one of {SUITES}.")
    regime = regime or regime_for_parent(cfg, parent_id)
    if regime not in CORE_REGIME_NAMES:
        raise ValueError(f"Unknown core regime {regime!r}.")
    rng_w = generator(cfg.master_seed, parent_id, 0, "waveform")
    rng_f = generator(cfg.master_seed, parent_id, frame_v, "frame")
    rng_c = generator(cfg.master_seed, parent_id, corr_v, "corruption")
    clean = build_clean_case(cfg, regime, parent_id, rng_w, rng_f)
    spec = draw_corruption_spec(cfg, regime, rng_c, has_rest=clean.plan.rest_seconds > 0.0)
    return _assemble(
        cfg, parent_id=parent_id, variant_id=variant_id, suite="core", clean=clean, spec=spec,
        rng_corruption=rng_c, frame_variant=frame_v, corruption_variant=corr_v,
    )


def _generate_replication(cfg, parent_id, variant_id, frame_v, corr_v):
    """Paper-style decorrelated legacy subset (clean, symmetric whitening, |rho| < 0.01), composed via quaternions."""

    from rss.simulation import _center_source_angles, _decorrelate_source_angles, _family_sources  # lazy: pulls in torch

    index = int(parent_id) - suite_offset("replication")
    family = REPLICATION_FAMILIES[index % 4]
    j = index // 4
    n = REPLICATION_LENGTHS[j % 4]  # lengths and tiers cycle with coprime periods: all 12 combinations in 12 cases
    tier, (low, high) = REPLICATION_TIERS[j % 3]
    rng_w = generator(cfg.master_seed, parent_id, 0, "waveform")
    rng_f = generator(cfg.master_seed, parent_id, frame_v, "frame")
    rng_c = generator(cfg.master_seed, parent_id, corr_v, "corruption")
    fs = REPLICATION_FS
    time = np.arange(n, dtype=np.float64) / fs
    amplitudes = rng_w.uniform(low, high, size=3)
    sources = _family_sources(family, time, rng_w, amplitudes)
    sources = _decorrelate_source_angles(sources, cross_correlation_limit=REPLICATION_CORRELATION_LIMIT)
    sources = _center_source_angles(sources, ("dense", "dense", "dense"))
    theta = np.ascontiguousarray(sources.T)
    info = fam.describe_sources(theta, fs)
    info.update(
        family_labels=[family] * 3,
        amplitudes_rad=[float(v) for v in amplitudes],
        label_mechanism="legacy_replication",
        dominant_freq_hz=[fam.dominant_frequency(theta[:, i], fs) for i in range(3)],
        max_abs_pitch_rad=float(np.max(np.abs(theta[:, fam.PITCH_AXIS]))),
        dependence={"mechanism": "symmetric_whitening", "limit": REPLICATION_CORRELATION_LIMIT},
    )
    plan = fam.SourcePlan(
        axes=tuple(fam.AxisPlan(i, "legacy", (family,), (1.0,), float(amplitudes[i]), 0.0, 0.0) for i in range(3)),  # type: ignore[arg-type]
        dependence=fam.DependencePlan(), fs=fs, n_samples=n, pitch_bound_rad=None, prior_mode="legacy",
    )
    clean = _compose("paper_replication", plan, fam.SourceSet(theta, None, info), rng_f, fs, {"replication": {"family": family, "tier": tier, "legacy_index": index}})
    return _assemble(
        cfg, parent_id=parent_id, variant_id=variant_id, suite="replication", clean=clean, spec=CorruptionSpec(),
        rng_corruption=rng_c, frame_variant=frame_v, corruption_variant=corr_v,
    )


def _generate_ood(cfg, parent_id, variant_id, frame_v, corr_v):
    """Held-out mechanisms: sawtooth/square harmonics with chirp AM, plus heavy-tailed/outlier/violation stress."""

    rng_w = generator(cfg.master_seed, parent_id, 0, "waveform")
    rng_f = generator(cfg.master_seed, parent_id, frame_v, "frame")
    rng_c = generator(cfg.master_seed, parent_id, corr_v, "corruption")
    fs = float(rng_w.choice(cfg.fs_choices))
    n = int(round(float(rng_w.uniform(*cfg.duration_range_s)) * fs))
    axes, overlap = fam.draw_axis_plans(rng_w, fs=fs, offsets=cfg.offsets_enabled and rng_w.random() < 0.4)
    held_out = tuple(fam.OOD_COMPONENTS)
    axes = tuple(
        replace(a, group="ood_held_out", components=(fam_choice(rng_w, held_out),), weights=(1.0,)) for a in axes
    )
    mechanism = "shared_latent" if rng_w.random() < 0.5 else "independent"
    plan = fam.SourcePlan(
        axes=axes, dependence=fam.draw_dependence_plan(rng_w, mechanism), fs=fs, n_samples=n,  # type: ignore[arg-type]
        pitch_bound_rad=cfg.pitch_bound_rad, overlap=overlap,
    )
    sources = fam.realize_sources(plan, rng_w)
    spec, kind = draw_ood_corruption_spec(cfg, rng_c)
    clean = _compose("ood_stress", plan, sources, rng_f, fs, {"ood_kind": kind})
    return _assemble(
        cfg, parent_id=parent_id, variant_id=variant_id, suite="ood", clean=clean, spec=spec,
        rng_corruption=rng_c, frame_variant=frame_v, corruption_variant=corr_v,
    )


# --------------------------------------------------------------------------------------------------------------------
# dataset generation
# --------------------------------------------------------------------------------------------------------------------
_CFG_CACHE: dict[str, SimulatorConfig] = {}


def _cfg_from_json(text: str) -> SimulatorConfig:
    cfg = _CFG_CACHE.get(text)
    if cfg is None:
        cfg = SimulatorConfig.from_dict(json.loads(text))
        if len(_CFG_CACHE) > 8:
            _CFG_CACHE.clear()
        _CFG_CACHE[text] = cfg
    return cfg


def _manifest_row(observer: ObserverRecord, meta: Mapping[str, Any], hashes: Mapping[str, str]) -> dict[str, Any]:
    return {
        "case_id": observer.case_id,
        "parent_id": int(meta["parent_id"]),
        "variant_id": int(meta["variant_id"]),
        "split": "",  # filled from the split plan at finalisation
        "suite": str(meta["suite"]),
        "regime": str(meta["regime"]),
        "support": str(meta["support"]),
        "fs": float(observer.fs),
        "n_samples": int(observer.n_samples),
        "bias_protocol": observer.bias_protocol,
        "observer_sha256": hashes["observer_sha256"],
        "truth_sha256": hashes["truth_sha256"],
    }


def _run_task(task: tuple) -> tuple[dict[str, Any], bool]:
    """Worker: generate (or verify and skip) one case. Returns ``(manifest_row, generated)``."""

    cfg_json, root, parent_id, variant_id, suite, resume, expected = task
    cfg = _cfg_from_json(cfg_json)
    case_id = case_id_of(parent_id, variant_id)
    if resume and dio.observer_path(root, case_id).is_file() and dio.truth_path(root, case_id).is_file():
        try:
            observer = dio.read_observer(root, case_id)
            truth = dio.read_truth(root, case_id)
            hashes = dio.case_file_hashes(root, case_id)
            meta = truth.private_metadata
            fresh = (
                meta.get("config_sha256") == cfg.config_sha256()
                and meta.get("suite") == suite
                and int(meta.get("parent_id", -1)) == parent_id
                and int(meta.get("variant_id", -1)) == variant_id
                and (expected is None or (hashes["observer_sha256"], hashes["truth_sha256"]) == tuple(expected))
            )
            if fresh:
                return _manifest_row(observer, meta, hashes), False
        except Exception:  # noqa: BLE001 - an unreadable/stale pair is simply regenerated
            pass
    observer, truth = generate_case(cfg, parent_id, variant_id, suite=suite)
    hashes = dio.write_case(root, observer, truth)
    return _manifest_row(observer, truth.private_metadata, hashes), True


def _package_versions() -> dict[str, str]:
    import scipy

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "rss_hpe": HPE_VERSION,
        "schema": SCHEMA_VERSION,
        "simulator": SIMULATOR_VERSION,
    }


def plan_splits(cfg: SimulatorConfig, n_parents: int, suite: str = "core") -> tuple[list[int], dict[int, str]]:
    """Parent ids of a suite and their split assignment (stratified by regime for the core suite)."""

    offset = suite_offset(suite)
    parents = [offset + i for i in range(n_parents)]
    if suite != "core":
        return parents, {p: suite for p in parents}
    regimes = [regime_for_parent(cfg, p) for p in parents]
    return parents, assign_splits(parents, regimes, cfg.split_fractions, master_seed=cfg.master_seed)


def generate_dataset(
    cfg: SimulatorConfig,
    out_dir: str | Path,
    n_parents: int,
    variants_per_parent: int = 1,
    workers: int = 1,
    suite: str = "core",
    resume: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Generate ``n_parents * variants_per_parent`` cases of ``suite`` under ``out_dir`` and (re)write the manifest.

    Resumable: completed rows are appended to ``manifest.partial.jsonl`` as cases finish; with ``resume=True`` a case
    whose observer and truth files exist, load, carry the same config/ids and match any recorded hash is skipped and
    everything else is regenerated. The final ``manifest.json``/``manifest.csv`` are written atomically (other suites
    already in the manifest are preserved) and the partial file is removed. ``workers > 1`` uses a ``spawn`` pool.
    Returns ``{"n_cases", "generated", "skipped", "manifest", "dataset_id"}``.
    """

    if n_parents < 1 or variants_per_parent < 1:
        raise ValueError("n_parents and variants_per_parent must be >= 1.")
    suite_offset(suite)
    root = Path(out_dir)
    (root / "observer").mkdir(parents=True, exist_ok=True)
    (root / "truth").mkdir(parents=True, exist_ok=True)
    cfg_dict = cfg.to_dict()
    cfg_json = canonical_json(cfg_dict)
    manifest_path, partial_path = root / "manifest.json", root / "manifest.partial.jsonl"

    previous: dict[str, Any] | None = None
    if manifest_path.is_file():
        previous = dio.read_manifest(root)
        if canonical_json(previous["config"]) != cfg_json:
            raise ValueError("The existing manifest was generated with a different SimulatorConfig; use a new directory.")
    expected: dict[str, tuple[str, str]] = {}
    if previous is not None and resume:
        for row in previous["cases"]:
            expected[row["case_id"]] = (row["observer_sha256"], row["truth_sha256"])
    if partial_path.is_file():
        lines = [json.loads(line) for line in partial_path.read_text().splitlines() if line.strip()]
        header = lines[0] if lines and lines[0].get("type") == "header" else None
        if header is None or canonical_json(header["config"]) != cfg_json:
            raise ValueError("manifest.partial.jsonl was written with a different SimulatorConfig; remove it or use resume=False.")
        if resume:
            for line in lines[1:]:
                if line.get("type") == "row":
                    expected[line["case_id"]] = (line["observer_sha256"], line["truth_sha256"])
        else:
            partial_path.unlink()
    if not partial_path.is_file():
        dio.atomic_write_text(partial_path, json.dumps({"type": "header", "config": cfg_dict}, sort_keys=True) + "\n")

    parents, split_of = plan_splits(cfg, n_parents, suite)
    tasks = [
        (cfg_json, str(root), p, v, suite, bool(resume), expected.get(case_id_of(p, v)))
        for p in parents
        for v in range(variants_per_parent)
    ]
    total = len(tasks)
    rows: dict[str, dict[str, Any]] = {}
    generated = 0

    def consume(result: tuple[dict[str, Any], bool], done: int, handle) -> None:
        nonlocal generated
        row, was_generated = result
        rows[row["case_id"]] = row
        generated += int(was_generated)
        handle.write(json.dumps({"type": "row", **row}, sort_keys=True) + "\n")
        handle.flush()
        if progress is not None:
            progress(done, total)

    with open(partial_path, "a", encoding="utf-8") as handle:
        if workers is None or workers <= 1:
            for done, task in enumerate(tasks, start=1):
                consume(_run_task(task), done, handle)
        else:
            context = mp.get_context("spawn")
            chunk = max(1, min(32, total // (workers * 4) or 1))
            with context.Pool(processes=int(workers)) as pool:
                for done, result in enumerate(pool.imap_unordered(_run_task, tasks, chunksize=chunk), start=1):
                    consume(result, done, handle)

    for case_id, row in rows.items():
        row["split"] = split_of[int(row["parent_id"])]
    other_rows = [r for r in (previous["cases"] if previous else []) if r["suite"] != suite]
    all_rows = sorted(other_rows + list(rows.values()), key=lambda r: (SUITES.index(r["suite"]), r["parent_id"], r["variant_id"]))

    suites_info: dict[str, Any] = dict(previous["suites"]) if previous else {}
    suites_info[suite] = {
        "n_parents": int(n_parents),
        "variants_per_parent": int(variants_per_parent),
        "n_cases": total,
        "parent_id_offset": suite_offset(suite),
    }
    splits: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    for name in SUITES[1:]:
        splits[name] = []
    for row in all_rows:
        bucket = splits[str(row["split"])]
        if int(row["parent_id"]) not in bucket:
            bucket.append(int(row["parent_id"]))
    splits = {name: sorted(ids) for name, ids in splits.items() if ids or name in SPLIT_NAMES}

    dataset_id = sha256_hex(canonical_json({"config": cfg_dict, "suites": suites_info, "generator_version": SIMULATOR_VERSION}))
    manifest = {
        "dataset_id": dataset_id,
        "generator_version": SIMULATOR_VERSION,
        "schema_version": SCHEMA_VERSION,
        "master_seed": cfg.master_seed,
        "config": cfg_dict,
        "suites": suites_info,
        "counts": {"cases": len(all_rows), "parents": sum(len(v) for v in splits.values())},
        "package_versions": _package_versions(),
        "labeling_mechanism": "axis_specific_prior",
        "cases": all_rows,
        "splits": splits,
    }
    dio.write_manifest(root, manifest)
    if partial_path.is_file():
        partial_path.unlink()
    return {
        "n_cases": total,
        "generated": generated,
        "skipped": total - generated,
        "manifest": str(manifest_path),
        "dataset_id": dataset_id,
    }
