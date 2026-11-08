"""Observer-only feature bank for the RSS hyperparameter estimator.

Groups: ``geometry`` (raw/shape/geometry), ``fourier``, ``cross_spectral`` (signed, phase-preserving), ``chebyshev``
(least squares), ``wavelet``, ``covariance``, optional ``edmd`` and ``metadata``. Every group reads only the public
fields of an ``ObserverRecord``; availability is carried by a boolean mask next to the values and the schema is a
function of ``FeatureConfig`` alone. Dataset-level scaling and PCA live in ``FittedFeatureStats`` (train-only).
"""

from __future__ import annotations

from .bank import (
    FEATURE_BANK_VERSION,
    GROUP_ORDER,
    FeatureBank,
    FeatureConfig,
    FeatureSchema,
    FittedFeatureStats,
    RawFeatures,
    build_schema,
)

__all__ = [
    "FEATURE_BANK_VERSION",
    "GROUP_ORDER",
    "FeatureBank",
    "FeatureConfig",
    "FeatureSchema",
    "FittedFeatureStats",
    "RawFeatures",
    "build_schema",
]
