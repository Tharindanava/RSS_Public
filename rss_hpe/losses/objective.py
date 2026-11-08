"""The RSS objective: recipe terms on the decoded candidate source angles, scaled and weighted (design Sec. 8.1).

``L_h(A) = sum_k lambda_k l_k(E(w_R, A v_R)) / s_k`` with fixed training-derived scales ``s_k``. Candidates whose
statistics are invalid (collapsed/constant source, non-finite value, Euler singularity, ...) receive the documented
finite penalty ``invalid_penalty`` (a constant, hence zero gradient) and are counted; they are NEVER scored as a perfect
zero. The geometry is done by ``geometry_torch.source_angles_torch`` in float64, so gradients flow to ``A`` (and, via
``exp_so3_torch``, to a rotation vector) when every active term is differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Mapping

import numpy as np
import torch

from rss_hpe import geometry as geo
from rss_hpe.geometry_torch import exp_so3_torch, source_angles_torch
from rss_hpe.losses.registry import RECIPES, TERMS, TermInputs, evaluate_term, recipe_available
from rss_hpe.losses.scales import LossScales

if TYPE_CHECKING:  # pragma: no cover
    from rss_hpe.losses.source_prior import JointARPrior

WEIGHT_TOLERANCE = 1e-6


def resolve_weights(recipe: str, weights: Mapping[str, float] | None) -> dict[str, float]:
    """Active-term weights of a recipe: its base weights, or validated simplex weights over (a subset of) its terms.

    Weights must be finite and positive and sum to 1; terms absent from ``weights`` are inactive and contribute exactly
    nothing (they are not even evaluated).
    """

    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}; expected one of {sorted(RECIPES)}.")
    spec = RECIPES[recipe]
    if weights is None:
        return dict(spec.terms)
    resolved = {str(key): float(value) for key, value in weights.items()}
    unknown = sorted(set(resolved) - set(spec.term_names))
    if not resolved or unknown:
        raise ValueError(f"Weights must be a non-empty subset of the terms of {recipe!r}; unexpected: {unknown}.")
    if any(not (math.isfinite(value) and value > 0.0) for value in resolved.values()):
        raise ValueError("Active loss weights must be finite and > 0 (omit inactive terms).")
    if abs(sum(resolved.values()) - 1.0) > WEIGHT_TOLERANCE:
        raise ValueError("Loss weights must lie on the simplex (sum to 1).")
    return {name: resolved[name] for name in spec.term_names if name in resolved}


@dataclass(frozen=True)
class ObjectiveSpec:
    recipe: str
    weights: dict[str, float] | None  # simplex weights over the recipe's terms (continuous mode) else None = base weights
    scales: LossScales
    prior: "JointARPrior | None"
    invalid_penalty: float = 10.0

    def __post_init__(self) -> None:
        resolve_weights(self.recipe, self.weights)
        if not (math.isfinite(float(self.invalid_penalty)) and float(self.invalid_penalty) > 0.0):
            raise ValueError("invalid_penalty must be finite and > 0.")


class RSSObjective:
    """Callable ``A [P,3,3] or [3,3] -> loss [P] or scalar`` (float64) for a fixed preprocessed observer ``q_r``."""

    def __init__(
        self,
        q_r: np.ndarray | torch.Tensor,
        fs: float,
        spec: ObjectiveSpec,
        *,
        device: str | torch.device = "cpu",
        calibration_available: bool = False,
    ) -> None:
        array = q_r.detach().cpu().numpy() if isinstance(q_r, torch.Tensor) else np.asarray(q_r)
        array = np.asarray(array, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all():
            raise ValueError("q_r must be finite with shape [N, 4].")
        norms = np.linalg.norm(array, axis=1)
        if np.any(norms < 1e-9) or not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError("q_r must be unit quaternions (preprocessed observer).")
        if not (math.isfinite(float(fs)) and float(fs) > 0.0):
            raise ValueError("fs must be finite and > 0.")
        ok, reason = recipe_available(
            spec.recipe,
            prior_loaded=spec.prior is not None,
            calibration_available=calibration_available,
            n_samples=array.shape[0],
            fs=float(fs),
        )
        if not ok:
            raise ValueError(f"Recipe {spec.recipe!r} is unavailable: {reason}.")
        if spec.prior is not None and not bool(getattr(spec.prior, "frozen", False)):
            raise ValueError("The source prior must be frozen (prior.freeze()) before it is used in an objective.")
        weights = resolve_weights(spec.recipe, spec.weights)
        missing = [name for name in weights if name not in spec.scales]
        if missing:
            raise ValueError(f"LossScales lack the active terms {missing}.")
        self.spec = spec
        self.fs = float(fs)
        self.device = torch.device(device)
        self.weights = weights
        self.active_terms: tuple[str, ...] = tuple(weights)
        self.differentiable: bool = all(TERMS[name].differentiable for name in self.active_terms)
        self.q_r = torch.as_tensor(geo.coherent_signs(array), dtype=torch.float64, device=self.device)
        self._penalty = float(spec.invalid_penalty)
        self._n_invalid = 0
        self._n_evaluated = 0

    # ------------------------------------------------------------------------------------------------------------
    def _frames(self, A: torch.Tensor) -> tuple[torch.Tensor, bool]:
        frames = torch.as_tensor(A, dtype=torch.float64, device=self.device) if not isinstance(A, torch.Tensor) else (
            A.to(device=self.device, dtype=torch.float64)
        )
        if frames.ndim == 2 and tuple(frames.shape) == (3, 3):
            return frames.unsqueeze(0), True
        if frames.ndim == 3 and tuple(frames.shape[1:]) == (3, 3):
            return frames, False
        raise ValueError("A must have shape [P, 3, 3] or [3, 3].")

    def evaluate(self, A: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        """``(loss, scaled terms, valid)``; does not touch the invalid counters. Invalid entries of ``terms`` are NaN."""

        frames, squeeze = self._frames(A)
        angles = source_angles_torch(self.q_r, frames)
        inputs = TermInputs(self.q_r, self.fs, frames, angles, self.spec.prior)
        total: torch.Tensor | None = None
        valid_all = torch.ones(frames.shape[0], dtype=torch.bool, device=self.device)
        scaled: dict[str, torch.Tensor] = {}
        for name, weight in self.weights.items():
            value, valid = evaluate_term(name, inputs)
            term = self.spec.scales.apply(name, value.to(torch.float64))
            scaled[name] = term
            valid_all = valid_all & valid & torch.isfinite(term)
            total = weight * term if total is None else total + weight * term
        assert total is not None
        loss = torch.where(valid_all, total, torch.full_like(total, self._penalty))
        if squeeze:
            return loss[0], {k: v[0] for k, v in scaled.items()}, valid_all[0]
        return loss, scaled, valid_all

    def __call__(self, A: torch.Tensor) -> torch.Tensor:
        loss, _, valid = self.evaluate(A)
        self._n_evaluated += int(valid.numel())
        self._n_invalid += int((~valid).sum())
        return loss

    def terms(self, A: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-term SCALED values (NaN where invalid), for diagnostics. Does not touch the counters."""

        return self.evaluate(A)[1]

    def from_rotvec(self, omega: torch.Tensor) -> torch.Tensor:
        """``loss(Exp([omega]_x))`` for rotation vectors ``[P, 3]`` or ``[3]`` (the solver parameterisation)."""

        return self(exp_so3_torch(torch.as_tensor(omega, dtype=torch.float64, device=self.device)))

    def n_invalid(self) -> int:
        """Running count of candidates that were replaced by the invalid-candidate penalty."""

        return self._n_invalid

    def n_evaluated(self) -> int:
        return self._n_evaluated
