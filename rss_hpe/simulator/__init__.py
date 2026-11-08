"""Synthetic three-source rotational simulator and dataset I/O for the RSS hyperparameter estimator."""

from __future__ import annotations

from rss_hpe.simulator.corruption import CorruptionSpec, corrupt_quaternions
from rss_hpe.simulator.dataset_io import (
    check_dataset,
    raise_on_failure,
    read_manifest,
    read_observer,
    read_truth,
    write_case,
)
from rss_hpe.simulator.families import AXIS_PRIORS
from rss_hpe.simulator.generation import (
    SIMULATOR_VERSION,
    SimulatorConfig,
    apply_corruption_variant,
    case_id_of,
    generate_case,
    generate_dataset,
    regime_for_parent,
)
from rss_hpe.simulator.regimes import DEFAULT_REGIME_WEIGHTS, REGIMES, RegimeSpec
from rss_hpe.simulator.splits import assign_splits

__all__ = [
    "AXIS_PRIORS",
    "CorruptionSpec",
    "DEFAULT_REGIME_WEIGHTS",
    "REGIMES",
    "RegimeSpec",
    "SIMULATOR_VERSION",
    "SimulatorConfig",
    "apply_corruption_variant",
    "assign_splits",
    "case_id_of",
    "check_dataset",
    "corrupt_quaternions",
    "generate_case",
    "generate_dataset",
    "raise_on_failure",
    "read_manifest",
    "read_observer",
    "read_truth",
    "regime_for_parent",
    "write_case",
]
