"""Simulation regimes: what each synthetic case is *for* and how far the declared RSS model supports it.

``support`` is evaluator/sampler metadata (it lives in the manifest and the private truth metadata, never in an
observer file):

* ``supported``  - the forward model, the bias protocol and the axis-specific labeling mechanism all hold, so
  recovery of the strict physical source labels is a meaningful target;
* ``ambiguous``  - the physical labels or the frame are not identifiable even in principle (negative controls);
* ``unsupported`` - the data violate a stated modelling assumption (unanchored bias, geometry violations, gimbal
  proximity, held-out mechanisms); failure rates are reported, not tuned away.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

SUPPORT_LEVELS: tuple[str, ...] = ("supported", "ambiguous", "unsupported")


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    support: str
    description: str
    suite: str = "core"

    def __post_init__(self) -> None:
        if self.support not in SUPPORT_LEVELS:
            raise ValueError(f"support must be one of {SUPPORT_LEVELS}, got {self.support!r}.")


_CORE = (
    RegimeSpec(
        "clean_independent",
        "supported",
        "Independent axis-specific sources; observer noise exactly zero with probability 0.7, otherwise very small.",
    ),
    RegimeSpec(
        "noisy_independent",
        "supported",
        "Independent axis-specific sources with white or AR(1) tangent noise (0.001-0.10 rad) and occasional outliers.",
    ),
    RegimeSpec(
        "correlated_clean",
        "supported",
        "Dependent sources (shared/lagged latent, correlated-innovation state space, nonlinear, phase-locked); "
        "mostly noise-free. Not whitened.",
    ),
    RegimeSpec(
        "correlated_noisy",
        "supported",
        "Dependent sources as above with tangent noise and occasional outliers.",
    ),
    RegimeSpec(
        "known_rest_bias",
        "supported",
        "Constant reference bias b0 with a known rest segment (clean orientation exactly identity) at the start; "
        "genuine offsets appear only after the rest segment.",
    ),
    RegimeSpec(
        "true_offset_slow_motion",
        "supported",
        "Non-zero static source offsets plus genuine slow motion (0.02-0.08 Hz) that mimics drift or bias; low noise, "
        "no bias.",
    ),
    RegimeSpec(
        "hybrid_hard",
        "supported",
        "Correlated sources with noise, outliers and, when a rest reference exists (probability 0.5), a constant bias.",
    ),
    RegimeSpec(
        "exchangeable",
        "ambiguous",
        "All three axes iid from axis 0's prior: labels cannot be inferred from the observation.",
    ),
    RegimeSpec(
        "symmetric_near_identical",
        "ambiguous",
        "Half: theta_1 = theta_2 = theta_3 plus 1% noise. Half: rotationally symmetric quaternion-vector distribution "
        "(single rotation about a uniformly random axis), for which the frame is unidentifiable.",
    ),
    RegimeSpec(
        "unanchored_bias",
        "unsupported",
        "Non-zero constant bias b0 with no rest reference; public metadata still says bias_protocol 'none'.",
    ),
    RegimeSpec(
        "geometry_violation",
        "unsupported",
        "Exactly one geometry violation: A(t) drift, non-orthogonal axes, per-axis scale error, or hysteresis.",
    ),
    RegimeSpec(
        "singular_pitch",
        "unsupported",
        "Axis-1 (pitch-like) excursions up to 1.5 rad, near the Euler gimbal singularity.",
    ),
)

REGIMES: dict[str, RegimeSpec] = {spec.name: spec for spec in _CORE}

# Suite regimes are not sampled from the core regime weights.
SUITE_REGIMES: dict[str, RegimeSpec] = {
    "replication": RegimeSpec(
        "paper_replication",
        "supported",
        "Paper-style decorrelated legacy sources (4 families, symmetric whitening, |rho| < 0.01), clean observations.",
        suite="replication",
    ),
    "ood": RegimeSpec(
        "ood_stress",
        "unsupported",
        "Held-out waveform mechanisms (sawtooth/square harmonics with chirp AM) with heavier-tailed noise up to 0.2 "
        "rad, outliers up to 2% or deliberate geometry violations.",
        suite="ood",
    ),
}
for _spec in SUITE_REGIMES.values():
    REGIMES[_spec.name] = _spec

CORE_REGIME_NAMES: tuple[str, ...] = tuple(spec.name for spec in _CORE)

DEFAULT_REGIME_WEIGHTS: Mapping[str, float] = {
    "clean_independent": 0.12,
    "noisy_independent": 0.18,
    "correlated_clean": 0.10,
    "correlated_noisy": 0.14,
    "known_rest_bias": 0.12,
    "true_offset_slow_motion": 0.08,
    "hybrid_hard": 0.06,
    "exchangeable": 0.05,
    "symmetric_near_identical": 0.04,
    "unanchored_bias": 0.05,
    "geometry_violation": 0.05,
    "singular_pitch": 0.01,
}
assert tuple(DEFAULT_REGIME_WEIGHTS) == CORE_REGIME_NAMES
assert abs(sum(DEFAULT_REGIME_WEIGHTS.values()) - 1.0) < 1e-12


def regime_spec(name: str) -> RegimeSpec:
    try:
        return REGIMES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown regime {name!r}; expected one of {sorted(REGIMES)}.") from exc


def support_of(name: str) -> str:
    return regime_spec(name).support


def validate_regime_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Return ``weights`` as a dict over the core regimes (missing regimes get weight 0); reject unknown/negative."""

    unknown = set(weights) - set(CORE_REGIME_NAMES)
    if unknown:
        raise ValueError(f"Unknown regime weights for {sorted(unknown)}; core regimes are {CORE_REGIME_NAMES}.")
    cleaned = {name: float(weights.get(name, 0.0)) for name in CORE_REGIME_NAMES}
    if any(value < 0.0 or value != value for value in cleaned.values()) or sum(cleaned.values()) <= 0.0:
        raise ValueError("Regime weights must be non-negative with a positive sum.")
    return cleaned
