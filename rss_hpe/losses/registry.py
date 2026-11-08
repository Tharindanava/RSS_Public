"""Machine-readable loss-term metadata, the recipe bank and the term dispatcher.

``TERMS`` records, for every term, its version, units, differentiability, prior/calibration requirements, subsampling
policy, scale identity and assumptions (design Sec. 15.4). ``RECIPES`` is the initial recipe bank of design Sec. 8.9.
:func:`recipe_available` applies the validity/compatibility masks BEFORE any configuration exists.
:func:`evaluate_term` maps a term name to its statistic; it is the single place where terms are evaluated, shared by the
objective and the loss-scale fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping

import torch

from rss_hpe.losses import statistics as st


# --------------------------------------------------------------------------------------------------------------------
# term metadata
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LossTerm:
    name: str
    version: str
    units: str
    differentiable: bool
    requires_prior: bool
    requires_calibration: bool
    subsampling: str | None
    scale_id: str  # key of the fixed training-derived scale (name@version); scales are fitted per scale_id
    assumptions: str
    diagnostic_only: bool


def _term(
    name: str,
    units: str,
    assumptions: str,
    *,
    version: str = "1",
    differentiable: bool = True,
    requires_prior: bool = False,
    requires_calibration: bool = False,
    subsampling: str | None = None,
    diagnostic_only: bool = False,
) -> LossTerm:
    return LossTerm(
        name=name,
        version=version,
        units=units,
        differentiable=differentiable,
        requires_prior=requires_prior,
        requires_calibration=requires_calibration,
        subsampling=subsampling,
        scale_id=f"{name}@{version}",
        assumptions=assumptions,
        diagnostic_only=diagnostic_only,
    )


_TERM_LIST: tuple[LossTerm, ...] = (
    _term(
        "corr_zero",
        "dimensionless (legacy ||offdiag(R)||_F^2/3 = 2/3 sum_{i<j} rho_ij^2)",
        "True sources are uncorrelated at zero lag. False for genuinely correlated sources: minimising it then "
        "decorrelates them and returns a wrong frame (design 9.6 negative control). Legacy manuscript normalisation "
        "(twice design Eq. 8.2). Collapsed sources are flagged invalid, not scored.",
    ),
    _term(
        "lagged_corr",
        "dimensionless (mean over lags {0, 0.1, 0.25} s of directed ||offdiag(R(tau))||_F^2/3)",
        "True sources have small cross-correlation at lags 0, 0.1 s and 0.25 s (physical seconds, converted with "
        "round(tau*fs)). Fails for coupled sources. Largest lag must leave >= 16 overlapping samples.",
    ),
    _term(
        "hsic",
        "dimensionless in [0, 1] (normalised HSIC, a kernel dependence statistic; NOT mutual information)",
        "Independent sources. RBF kernel with fixed bandwidth sigma=1.0 on standardised signals (no median heuristic); "
        "centred Gram matrices on a fixed evenly spaced subsample of at most 128 time indices (the statistic's default is 256; 128 in recipes for runtime); mean over 3 pairs.",
        subsampling="evenly spaced time indices, m = min(N, 128) in recipes",
    ),
    _term(
        "psd_overlap",
        "dimensionless Bhattacharyya overlap in [0, 1] of per-source normalised Welch PSDs",
        "True sources are spectrally distinguishable. Two legitimate sources can share frequencies or phase-lock. "
        "Segments of 256 samples (50 % overlap), linear detrend, Hann window, DC bin dropped.",
    ),
    _term(
        "kurtosis_ng",
        "dimensionless (-(1/3) sum_i excess_kurtosis_i^2; negative contrast)",
        "Useful non-Gaussian independent structure. Can reward noise/outliers; does not remove the correlated-source "
        "ambiguity. Wrapped Euler angles are used as given.",
    ),
    _term(
        "kurtosis_prior",
        "dimensionless ((1/3) sum_i (kappa_i - target_i)^2)",
        "Requires axis-specific target excess kurtosis estimated on TRAINING sources (an applicable labelled prior).",
        requires_prior=True,
    ),
    _term(
        "smoothness",
        "rad^2 / s^2 (mean squared velocity of unwrapped angles; order 1)",
        "Motion prior only: can favour flattened or branch-distorted trajectories (near-constant sources score near "
        "zero). Unwrapping is by cumulative atan2(sin d, cos d) of increments. Collapsed sources are flagged invalid.",
    ),
    _term(
        "mi_ksg",
        "nats (mean pairwise KSG-1 estimate; raw, may be negative)",
        "Independent sources. Nearest-neighbour estimator: NON-differentiable, detached, global/derivative-free solvers "
        "only. k=4, standardised, fixed_random subsample (seed 0, at most 512 samples). Negative raw estimates are "
        "estimation error and are not clipped.",
        differentiable=False,
        subsampling="fixed_random seed 0, at most 512 samples",
    ),
    _term(
        "action_legacy",
        "uncalibrated (mean torsional action density with unit inertias and stiffnesses)",
        "Requires a validated inertia/stiffness calibration; with unit values it is only a placeholder. Not part of "
        "any available recipe.",
        requires_calibration=True,
    ),
    _term(
        "isotropic_vector_action",
        "rad^2/s^2-like (mean ||A dv_R||^2 / dt^2 of the observer vector part)",
        "DIAGNOSTIC: exactly invariant to every proper rotation A, hence carries no frame information.",
        diagnostic_only=True,
    ),
    _term(
        "observer_self_fit",
        "rad (RMS quaternion distance between q_R and the recomposition of the decoded angles)",
        "DIAGNOSTIC: ~0 for every A away from the Euler singularity (data consistency is necessary, not sufficient).",
        diagnostic_only=True,
    ),
    _term(
        "joint_prior",
        "nats per sample, up to the constant 1.5 log(2 pi) (joint AR Gaussian NLL, may be negative)",
        "Frozen joint autoregressive Gaussian prior with full 3x3 innovation covariance trained on clean TRAINING "
        "sources; needs axis-specific structure to identify labels. Euclidean Gaussian on wrapped Euler angles. "
        "Context is (log fs, log duration) only. Never refit per candidate.",
        requires_prior=True,
        subsampling="evenly spaced autoregressive steps, at most 384 per evaluation",
    ),
)

TERMS: dict[str, LossTerm] = {term.name: term for term in _TERM_LIST}

KNOWN_UNAVAILABLE_APP_SPECIFIC = "no validated application-specific calibration/dynamics objective is available"


# --------------------------------------------------------------------------------------------------------------------
# recipes
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Recipe:
    name: str
    terms: tuple[tuple[str, float], ...]  # (term, base weight); weights positive, sum to 1
    description: str
    requires_prior: bool
    requires_calibration: bool
    differentiable: bool  # all terms differentiable
    unavailable_reason: str | None = None  # set -> masked for every context

    @property
    def term_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.terms)


def _recipe(
    name: str, terms: tuple[tuple[str, float], ...], description: str, *, unavailable_reason: str | None = None
) -> Recipe:
    unknown = [term for term, _ in terms if term not in TERMS]
    if unknown:
        raise ValueError(f"Recipe {name!r} references unregistered terms {unknown}.")
    weights = [weight for _, weight in terms]
    if not terms or any(not (math.isfinite(w) and w > 0.0) for w in weights) or abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError(f"Recipe {name!r} weights must be positive and sum to 1.")
    if len({term for term, _ in terms}) != len(terms):
        raise ValueError(f"Recipe {name!r} repeats a term.")
    if all(TERMS[term].diagnostic_only for term, _ in terms):
        raise ValueError(f"Recipe {name!r} has no informative (non diagnostic-only) term.")
    return Recipe(
        name=name,
        terms=tuple((str(term), float(weight)) for term, weight in terms),
        description=description,
        requires_prior=any(TERMS[term].requires_prior for term, _ in terms),
        requires_calibration=any(TERMS[term].requires_calibration for term, _ in terms),
        differentiable=all(TERMS[term].differentiable for term, _ in terms),
        unavailable_reason=unavailable_reason,
    )


_RECIPE_LIST: tuple[Recipe, ...] = (
    _recipe("legacy_corr", (("corr_zero", 1.0),), "Manuscript zero-lag decorrelation (legacy normalisation)."),
    _recipe(
        "lagged_corr",
        (("lagged_corr", 1.0),),
        "Decorrelation at lags {0, 0.1, 0.25} s (physical seconds).",
    ),
    _recipe(
        "ng_corr",
        (("kurtosis_ng", 0.5), ("corr_zero", 0.5)),
        "Non-Gaussianity contrast plus zero-lag decorrelation.",
    ),
    _recipe("psd_prior", (("psd_overlap", 1.0),), "Spectral-overlap prior for spectrally distinct sources."),
    _recipe("hsic", (("hsic", 1.0),), "Normalised HSIC kernel dependence (independence-oriented prior)."),
    _recipe("joint_prior", (("joint_prior", 1.0),), "Frozen joint autoregressive source prior (NLL)."),
    _recipe(
        "joint_prior_smooth",
        (("joint_prior", 0.9), ("smoothness", 0.1)),
        "Joint source prior plus a small velocity smoothness motion prior.",
    ),
    _recipe(
        "app_specific",
        (("action_legacy", 1.0),),
        "Application-specific calibration/dynamics objective (declared, never available).",
        unavailable_reason=KNOWN_UNAVAILABLE_APP_SPECIFIC,
    ),
    _recipe("mi_ksg", (("mi_ksg", 1.0),), "KSG mutual information (non-differentiable; global solvers only)."),
)

RECIPES: dict[str, Recipe] = {recipe.name: recipe for recipe in _RECIPE_LIST}


def recipe_available(
    name: str,
    *,
    prior_loaded: bool,
    calibration_available: bool,
    n_samples: int | None = None,
    fs: float | None = None,
) -> tuple[bool, str]:
    """``(ok, reason)``: is the recipe usable in this context? Called before configurations are decoded (masks).

    ``n_samples``/``fs`` (optional) additionally check that the recipe's lags and minimum sample counts fit the record.
    """

    recipe = RECIPES.get(name)
    if recipe is None:
        return False, f"unknown recipe {name!r}"
    if recipe.unavailable_reason is not None:
        return False, recipe.unavailable_reason
    if recipe.requires_prior and not prior_loaded:
        return False, f"recipe {name!r} requires a frozen source-prior checkpoint, none is loaded"
    if recipe.requires_calibration and not calibration_available:
        return False, f"recipe {name!r} requires a calibration that is not available"
    if n_samples is not None:
        if int(n_samples) < st.MIN_SAMPLES:
            return False, f"recipe {name!r} needs at least {st.MIN_SAMPLES} samples, got {int(n_samples)}"
        if "lagged_corr" in recipe.term_names:
            if fs is None:
                return False, "lag conversion needs fs"
            lags = st.lags_to_samples(st.LAG_SECONDS, fs)
            if max(lags) > int(n_samples) - st.MIN_SAMPLES:
                return False, f"recipe {name!r}: lag of {max(lags)} samples leaves fewer than {st.MIN_SAMPLES} samples"
    return True, "ok"


# --------------------------------------------------------------------------------------------------------------------
# term dispatch
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class TermInputs:
    """Everything a term may read. ``S = E(w_R, A v_R)`` is the decode of ``q_r`` under the candidate frames ``A``."""

    q_r: torch.Tensor  # [N, 4] preprocessed observer quaternions (float64)
    fs: float
    A: torch.Tensor  # [P, 3, 3]
    S: torch.Tensor  # [P, 3, N]
    prior: Any | None = None  # frozen source prior exposing nll(S, fs) -> (value, valid)
    options: Mapping[str, Any] = field(default_factory=dict)


def _lagged(inputs: TermInputs) -> tuple[torch.Tensor, torch.Tensor]:
    return st.lagged_corr(inputs.S, st.lags_to_samples(st.LAG_SECONDS, inputs.fs))


# Measured-runtime adjustments (docs/hpe/PROGRESS.md): m = 256 cost ~23 s per 4000-unit run and the full-record prior NLL
# scales with N, so the recipes use a smaller fixed subsample. The statistics keep their full-size defaults for validation.
HSIC_RECIPE_M_MAX = 128
PRIOR_MAX_STEPS = 384


def _joint_prior(inputs: TermInputs) -> tuple[torch.Tensor, torch.Tensor]:
    if inputs.prior is None:
        raise ValueError("The joint_prior term requires a source prior.")
    return inputs.prior.nll(inputs.S, inputs.fs, max_steps=PRIOR_MAX_STEPS)


def _kurtosis_prior(inputs: TermInputs) -> tuple[torch.Tensor, torch.Tensor]:
    if "target_kappa" not in inputs.options:
        raise ValueError("The kurtosis_prior term requires options['target_kappa'] (training-derived targets).")
    return st.kurtosis_prior(inputs.S, inputs.options["target_kappa"])


# (callable, uses_S): terms that read the decoded angles S also inherit the Euler-singularity (gimbal) validity check.
_EVALUATORS: dict[str, tuple[Callable[[TermInputs], tuple[torch.Tensor, torch.Tensor]], bool]] = {
    "corr_zero": (lambda i: st.corr_zero(i.S), True),
    "lagged_corr": (_lagged, True),
    "hsic": (lambda i: st.hsic(i.S, i.fs, m_max=HSIC_RECIPE_M_MAX), True),
    "psd_overlap": (lambda i: st.psd_overlap(i.S, i.fs), True),
    "kurtosis_ng": (lambda i: st.kurtosis_ng(i.S), True),
    "kurtosis_prior": (_kurtosis_prior, True),
    "smoothness": (lambda i: st.smoothness(i.S, i.fs, order=1), True),
    "mi_ksg": (lambda i: st.mi_ksg(i.S, i.fs), True),
    "action_legacy": (lambda i: st.action_legacy(i.S, i.fs), True),
    "isotropic_vector_action": (lambda i: st.isotropic_vector_action(i.q_r, i.A, i.fs), False),
    "observer_self_fit": (lambda i: st.observer_self_fit(i.q_r, i.A, i.S), True),
    "joint_prior": (_joint_prior, True),
}


def evaluate_term(name: str, inputs: TermInputs) -> tuple[torch.Tensor, torch.Tensor]:
    """``(value[P], valid[P])`` of a registered term; ``value`` is NaN where invalid (never a perfect zero)."""

    if name not in TERMS:
        raise ValueError(f"Unregistered loss term {name!r}.")
    fn, uses_s = _EVALUATORS[name]
    value, valid = fn(inputs)
    if uses_s:
        valid = valid & st.gimbal_valid(inputs.S)
        value = torch.where(valid, value, torch.full_like(value, float("nan")))
    return value, valid


def _check_registry() -> None:
    if set(_EVALUATORS) != set(TERMS):
        raise RuntimeError("Every registered term needs exactly one evaluator.")
    sole_diagnostic = [r.name for r in RECIPES.values() if all(TERMS[t].diagnostic_only for t, _ in r.terms)]
    if sole_diagnostic:
        raise RuntimeError(f"Diagnostic-only terms are the only terms of recipes {sole_diagnostic}.")


_check_registry()
