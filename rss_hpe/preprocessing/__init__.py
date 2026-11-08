"""Observer preprocessing stack: known-reference bias correction, SSA options, caching and an optional nuisance model.

``PreprocessError`` (with a machine-readable ``code``) is the single base class of every preprocessing failure;
``CalibrationUnavailable`` subclasses it. The optional :mod:`~rss_hpe.preprocessing.nuisance` estimator is never used by
:func:`preprocess`.
"""

from __future__ import annotations

from rss_hpe.preprocessing.cache import PREPROCESS_VERSION, CachedPreprocess, CacheOutcome, PreprocessCache
from rss_hpe.preprocessing.calibration import (
    CalibrationUnavailable,
    PreprocessError,
    apply_known_reference_correction,
    estimate_rest_bias,
    naive_mean_subtraction,
)
from rss_hpe.preprocessing.nuisance import PolynomialBiasEstimator
from rss_hpe.preprocessing.pipeline import PreprocessResult, preprocess
from rss_hpe.preprocessing.ssa import legacy_ssa_adapter, quaternion_mssa, rank_menu, window_menu

__all__ = [
    "PREPROCESS_VERSION",
    "CachedPreprocess",
    "CacheOutcome",
    "CalibrationUnavailable",
    "PolynomialBiasEstimator",
    "PreprocessCache",
    "PreprocessError",
    "PreprocessResult",
    "apply_known_reference_correction",
    "estimate_rest_bias",
    "legacy_ssa_adapter",
    "naive_mean_subtraction",
    "preprocess",
    "quaternion_mssa",
    "rank_menu",
    "window_menu",
]
