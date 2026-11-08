"""Loss registry, RSS objective builder, loss-scale fitting and the frozen joint autoregressive source prior."""

from __future__ import annotations

from rss_hpe.losses.statistics import (
    corr_zero,
    hsic,
    kurtosis_ng,
    kurtosis_prior,
    lagged_corr,
    lags_to_samples,
    mi_ksg,
    psd_overlap,
    smoothness,
    action_legacy,
    isotropic_vector_action,
    observer_self_fit,
)
from rss_hpe.losses.registry import RECIPES, TERMS, LossTerm, Recipe, TermInputs, evaluate_term, recipe_available
from rss_hpe.losses.scales import LossScales, fit_loss_scales
from rss_hpe.losses.objective import ObjectiveSpec, RSSObjective, resolve_weights
from rss_hpe.losses.source_prior import (
    AxisSymmetricPrior,
    JointARPrior,
    PriorConfig,
    axis_symmetric_control,
    fit_axis_symmetric_prior,
    load_prior,
    prior_identity,
    save_prior,
    train_source_prior,
    validate_frame_ranking,
)

__all__ = [
    "AxisSymmetricPrior",
    "JointARPrior",
    "LossScales",
    "LossTerm",
    "ObjectiveSpec",
    "PriorConfig",
    "RECIPES",
    "RSSObjective",
    "Recipe",
    "TERMS",
    "TermInputs",
    "action_legacy",
    "axis_symmetric_control",
    "corr_zero",
    "evaluate_term",
    "fit_axis_symmetric_prior",
    "fit_loss_scales",
    "hsic",
    "isotropic_vector_action",
    "kurtosis_ng",
    "kurtosis_prior",
    "lagged_corr",
    "lags_to_samples",
    "load_prior",
    "mi_ksg",
    "observer_self_fit",
    "prior_identity",
    "psd_overlap",
    "recipe_available",
    "resolve_weights",
    "save_prior",
    "smoothness",
    "train_source_prior",
    "validate_frame_ranking",
]
