"""Deterministic regression fixture for the *legacy* RSS implementation.

The fixture is generated from the unmodified ``rss`` package before any HPE behaviour is added, stored in
``tests/fixtures/hpe/legacy_regression.json`` and compared by ``tests/hpe/test_hpe_legacy_regression.py``. It protects
the legacy defaults, the legacy SSA rule and the legacy optimisers from accidental change.

Regenerate only when the legacy code is changed on purpose::

    python -m rss_hpe audit --write-fixture tests/fixtures/hpe/legacy_regression.json
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

import rss
from rss.evaluation import run_validation_for_scenario
from rss.simulation import SimulationConfig, generate_validation_scenario
from rss.solver import RSSConfig
from rss.ssa_preprocessing import apply_ssa_preprocessing

FIXTURE_VERSION = 1


def _git(*args: str) -> str | None:
    try:
        root = Path(rss.__file__).resolve().parents[1]
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=20
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance is best effort
        return None


def _summary(values: np.ndarray) -> dict[str, object]:
    array = np.asarray(values, dtype=float)
    flat = array.reshape(-1)
    return {
        "shape": list(array.shape),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "abs_sum": float(np.sum(np.abs(flat))),
        "head": [float(v) for v in flat[:6]],
        "tail": [float(v) for v in flat[-6:]],
    }


def _validation_case(sim: SimulationConfig, config: RSSConfig) -> dict[str, object]:
    scenario = generate_validation_scenario(sim)
    result = run_validation_for_scenario(scenario, config)
    fit = result.rss_result
    metrics = result.metrics
    return {
        "simulation": {
            "seed": sim.seed,
            "T": sim.T,
            "duration_seconds": sim.duration_seconds,
            "observation_model": sim.observation_model,
        },
        "mixing_matrix": np.asarray(scenario.mixing_matrix).tolist(),
        "recovery_matrix": np.asarray(fit.recovery_matrix).tolist(),
        "optimized_parameters": np.asarray(fit.optimized_parameters).tolist(),
        "initial_loss": float(fit.initial_loss),
        "best_loss": float(fit.best_loss),
        "best_epoch": int(fit.best_epoch),
        "mean_source_rmse": float(metrics["mean_source_rmse"]),
        "mean_abs_source_correlation": float(metrics["mean_abs_source_correlation"]),
        "recovery_matrix_rmse": float(metrics["recovery_matrix_rmse"]),
        "source_angles": _summary(fit.source_angles),
        "observations": _summary(scenario.observations),
    }


def _ssa_signal() -> np.ndarray:
    t = np.arange(300) / 50.0
    rng = np.random.default_rng(7)
    return (
        0.4
        + 0.05 * t
        + 0.6 * np.sin(2.0 * np.pi * 0.7 * t)
        + 0.2 * np.sin(2.0 * np.pi * 2.3 * t + 0.4)
        + 0.03 * rng.standard_normal(t.size)
    )


def _ssa_case(window: int | None, components: int | None) -> dict[str, object]:
    result = apply_ssa_preprocessing(
        _ssa_signal(),
        sample_rate_hz=50.0,
        requested_window_length=window,
        requested_reconstruction_components=components,
    )
    return {
        "requested_window_length": window,
        "requested_reconstruction_components": components,
        "window_length": int(result.window_length),
        "cleaned": _summary(result.cleaned_signal),
        "removed_drift": _summary(result.removed_drift_signal),
        "classification": [s.classification for s in result.component_summaries[:12]],
        "kept": [bool(s.kept_in_reconstruction) for s in result.component_summaries[:12]],
        "zero_crossings": [int(s.zero_crossings) for s in result.component_summaries[:12]],
        "turning_points": [int(s.turning_points) for s in result.component_summaries[:12]],
    }


def _manuscript_pso_config() -> RSSConfig:
    """The manuscript's PSO row: 80 particles, 1000 iterations, w=0.9, c1=c2=1.5, seed 0, identity start.

    The manuscript does not state a position-step scale; the legacy solver multiplies every PSO position step by
    ``learning_rate`` (default 0.1 decaying to 1e-5), so ``learning_rate = learning_rate_end = 1`` is the textbook
    PSO position update that the manuscript text implies. This is an inference, recorded as such.
    """

    return RSSConfig(
        optimizer="pso",
        epochs=1000,
        pso_swarm_size=80,
        pso_inertia=0.9,
        pso_cognitive=1.5,
        pso_social=1.5,
        pso_seed=0,
        learning_rate=1.0,
        learning_rate_end=1.0,
    )


def generate_legacy_fixture() -> dict[str, object]:
    """Run the cheap deterministic legacy cases and return a JSON-serialisable fixture."""

    torch.set_num_threads(1)
    default = RSSConfig()
    manuscript = _manuscript_pso_config()
    cases = {
        "adam_body_fixed_gyro": _validation_case(
            SimulationConfig(seed=0, T=400, duration_seconds=4.0, observation_model="body_fixed_gyro"),
            RSSConfig(
                optimizer="adam",
                epochs=60,
                learning_rate=1e-1,
                learning_rate_end=1e-3,
                observer_signal_model="integrated_body_rotation",
            ),
        ),
        "pso_legacy_vector_mixing": _validation_case(
            SimulationConfig(seed=3, T=300, duration_seconds=3.0, observation_model="legacy_vector_mixing"),
            RSSConfig(
                optimizer="pso",
                epochs=30,
                pso_swarm_size=8,
                pso_seed=0,
                observer_signal_model="euler",
            ),
        ),
    }
    return {
        "fixture_version": FIXTURE_VERSION,
        "provenance": {
            "git_head": _git("rev-parse", "HEAD"),
            "git_dirty_rss_files": _git("status", "--porcelain", "--", "rss") or "",
            "numpy": np.__version__,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "note": "Generated from the unmodified legacy rss package before any HPE code was added.",
        },
        "default_config": {
            "optimizer": default.optimizer,
            "epochs": default.epochs,
            "learning_rate": default.learning_rate,
            "learning_rate_end": default.learning_rate_end,
            "pso_swarm_size": default.pso_swarm_size,
            "pso_inertia": default.pso_inertia,
            "pso_cognitive": default.pso_cognitive,
            "pso_social": default.pso_social,
            "pso_seed": default.pso_seed,
            "pso_bounds": list(default.resolved_pso_bounds),
            "loss_type": default.loss_type,
            "lags": list(default.lags),
            "matrix_parameterization": default.matrix_parameterization,
            "observer_signal_model": default.observer_signal_model,
            "initial_rotation_vector": list(default.initial_rotation_vector),
            "initial_matrix": default.resolved_initial_matrix.tolist(),
        },
        "manuscript_pso_config": {
            "optimizer": manuscript.optimizer,
            "epochs": manuscript.epochs,
            "pso_swarm_size": manuscript.pso_swarm_size,
            "pso_inertia": manuscript.pso_inertia,
            "pso_cognitive": manuscript.pso_cognitive,
            "pso_social": manuscript.pso_social,
            "pso_seed": manuscript.pso_seed,
            "learning_rate": manuscript.learning_rate,
            "learning_rate_end": manuscript.learning_rate_end,
            "pso_bounds": list(manuscript.resolved_pso_bounds),
            "initial_matrix": manuscript.resolved_initial_matrix.tolist(),
            "evaluations": manuscript.pso_swarm_size * manuscript.epochs,
        },
        "ssa_scalar": [
            _ssa_case(None, None),
            _ssa_case(50, None),
            _ssa_case(50, 2),
            _ssa_case(40, 4),
        ],
        "cases": cases,
    }


def write_legacy_fixture(path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(generate_legacy_fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination
