"""Optional restricted nuisance (bias) estimator: a polynomial tangent model trained on labelled synthetic cases.

Off by default and never called by :func:`rss_hpe.preprocessing.pipeline.preprocess` (design 4.1 option 3 / 13.3).
"""

from __future__ import annotations

import json
import os
from typing import Any, Sequence

import numpy as np

from rss_hpe import geometry as geo
from rss_hpe.preprocessing.calibration import PreprocessError
from rss_hpe.records import ObserverRecord

NUISANCE_VERSION = "rss_hpe.nuisance/1"
FEATURE_DEGREE = 3  # highest Chebyshev order of the rotation-vector view used as a feature
SUPPORTED_DEGREES = (0, 1)


def chebyshev_basis(n_samples: int, degree: int) -> np.ndarray:
    """``T_k(u_n)``, ``u`` uniform on ``[-1, 1]`` over the record; shape ``[N, degree + 1]``."""

    return np.polynomial.chebyshev.chebvander(np.linspace(-1.0, 1.0, int(n_samples)), int(degree))


def evaluate_bias(beta: np.ndarray, n_samples: int) -> np.ndarray:
    """``b(t_n) = sum_k beta_k T_k(u_n)`` as ``[N, 3]`` tangent (rotation-vector) values; ``beta`` is ``[3, degree+1]``."""

    beta = np.asarray(beta, dtype=np.float64)
    return chebyshev_basis(n_samples, beta.shape[1] - 1) @ beta.T


def observer_features(observer: ObserverRecord) -> np.ndarray:
    """Observer-only features: mean tangent offset from the identity plus low-order Chebyshev rotation-vector fits.

    ``[rotvec(quaternion_mean(q)) (3), LS Chebyshev coefficients 0..FEATURE_DEGREE of the rotation-vector trajectory (3 x 4)]``.
    No rest segment, no truth. The mean offset is measured against the identity, so it carries bias information only
    because the training prior centres genuine source orientation near the identity.
    """

    q = geo.coherent_signs(observer.q_r)
    mean = geo.quaternion_mean(q)
    aligned = q * np.where(q @ mean < 0.0, -1.0, 1.0)[:, None]  # one hemisphere around the mean: continuous rotvec
    rotvec = geo.quat_to_rotvec(aligned)
    coefficients, *_ = np.linalg.lstsq(chebyshev_basis(q.shape[0], FEATURE_DEGREE), rotvec, rcond=None)
    return np.concatenate((geo.quat_to_rotvec(mean), coefficients.T.ravel()))


class PolynomialBiasEstimator:
    """Ridge-regression estimate of a degree-0/1 left-corruption bias ``b(t) = sum_k beta_k T_k(u(t))`` per record.

    Model: ``q_obs = Q(b(t)) (x) q_clean`` with ``b(t)`` a Chebyshev polynomial of degree 0 or 1 in the tangent space
    (rotation vectors, radians). ``beta`` has shape ``[3, degree + 1]``; :meth:`apply` returns ``Q(b_hat)^{-1} (x) q_obs``.

    **PRIOR-DEPENDENT.** Without a rest anchor a bias and a genuine static source offset (or slow motion) produce the
    same observation, so this estimator is identifiable *only* because the synthetic training prior separates them
    (e.g. genuine orientations are centred near the identity, genuine motion is oscillatory while bias is constant or
    linear). It is a linear Gaussian posterior-mean estimate: out-of-prior static offsets and slow motion are partly
    absorbed as bias, in proportion to the prior bias variance versus the prior variance of that content. It cannot
    remove time-varying genuine motion and must be validated for offset preservation on held-out data
    (no-bias records with static offsets and slow motion) before use. Train on TRAINING synthetic cases only.
    """

    def __init__(self) -> None:
        self.degree: int | None = None
        self.ridge: float | None = None
        self.feature_mean: np.ndarray | None = None
        self.feature_scale: np.ndarray | None = None
        self.weights: np.ndarray | None = None  # [F, 3 (degree + 1)]
        self.intercept: np.ndarray | None = None  # [3 (degree + 1)]
        self.summary: dict[str, Any] = {}

    @property
    def fitted(self) -> bool:
        return self.weights is not None

    def fit(
        self, cases: Sequence[tuple[ObserverRecord, np.ndarray]], degree: int = 0, ridge: float = 1.0
    ) -> "PolynomialBiasEstimator":
        """Fit on ``(observer, beta_true[3, degree + 1])`` pairs; ``ridge`` is the penalty on standardised features."""

        if int(degree) not in SUPPORTED_DEGREES:
            raise ValueError(f"degree must be one of {SUPPORTED_DEGREES}.")
        if float(ridge) < 0.0:
            raise ValueError("ridge must be >= 0.")
        if len(cases) < 2:
            raise ValueError("Need at least two labelled cases.")
        degree = int(degree)
        features = np.stack([observer_features(observer) for observer, _ in cases])
        targets = []
        for _, beta in cases:
            beta = np.asarray(beta, dtype=np.float64)
            if beta.shape != (3, degree + 1) or not np.isfinite(beta).all():
                raise ValueError(f"beta targets must be finite with shape (3, {degree + 1}).")
            targets.append(beta.ravel())
        targets = np.stack(targets)
        mean = features.mean(axis=0)
        scale = np.where(features.std(axis=0) > 1e-12, features.std(axis=0), 1.0)
        standardised = (features - mean) / scale
        intercept = targets.mean(axis=0)
        gram = standardised.T @ standardised + float(ridge) * np.eye(standardised.shape[1])
        weights = np.linalg.solve(gram, standardised.T @ (targets - intercept))
        self.degree, self.ridge = degree, float(ridge)
        self.feature_mean, self.feature_scale, self.weights, self.intercept = mean, scale, weights, intercept
        fitted = standardised @ weights + intercept
        self.summary = {
            "n_train": len(cases),
            "train_rmse": float(np.sqrt(np.mean((fitted - targets) ** 2))),
            "zero_predictor_rmse": float(np.sqrt(np.mean(targets**2))),
            "version": NUISANCE_VERSION,
        }
        return self

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise PreprocessError("nuisance_not_fitted", "PolynomialBiasEstimator.fit must be called first")

    def predict(self, observer: ObserverRecord) -> np.ndarray:
        """``beta_hat[3, degree + 1]`` for one observer record."""

        self._require_fitted()
        z = (observer_features(observer) - self.feature_mean) / self.feature_scale
        return (z @ self.weights + self.intercept).reshape(3, int(self.degree) + 1)

    def apply(self, observer: ObserverRecord) -> np.ndarray:
        """``Q(b_hat(t))^{-1} (x) q_obs`` (sign-coherent, unit norm)."""

        beta = self.predict(observer)
        return geo.tangent_corrupt(observer.q_r, -evaluate_bias(beta, observer.n_samples), side="left")

    def save(self, path: str | os.PathLike[str]) -> None:
        self._require_fitted()
        meta = json.dumps({"degree": self.degree, "ridge": self.ridge, "summary": self.summary, "version": NUISANCE_VERSION})
        with open(path, "wb") as handle:
            np.savez(
                handle,
                feature_mean=self.feature_mean,
                feature_scale=self.feature_scale,
                weights=self.weights,
                intercept=self.intercept,
                meta=np.array(meta),
            )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "PolynomialBiasEstimator":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("version") != NUISANCE_VERSION:
                raise PreprocessError("nuisance_version_mismatch", f"stored {meta.get('version')!r} != {NUISANCE_VERSION!r}")
            estimator = cls()
            estimator.degree, estimator.ridge, estimator.summary = int(meta["degree"]), float(meta["ridge"]), meta["summary"]
            estimator.feature_mean = np.array(data["feature_mean"])
            estimator.feature_scale = np.array(data["feature_scale"])
            estimator.weights = np.array(data["weights"])
            estimator.intercept = np.array(data["intercept"])
        return estimator
