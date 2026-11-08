"""RSS runner adapter: ``run(observer, config, solver_seed) -> HPEResult``.

The runner is the boundary between the learned configuration policy and the RSS algorithm. Its signature has NO truth
argument; it reads only the public :class:`~rss_hpe.records.ObserverRecord` and the decoded
:class:`~rss_hpe.records.HPEConfig`. Two backends share the same geometry conventions:

* ``hpe`` (default for ``backend="auto"``): quaternion-input objective from the loss registry, solvers in
  :mod:`rss_hpe.solvers` (PSO, DE, Adam, L-BFGS) with explicit work-unit accounting;
* ``legacy``: the unmodified ``rss.fit_rss`` (Adam / PSO, legacy correlation losses) behind a thin conversion layer, used
  for the "existing defaults" and "manuscript replication" rows and for the legacy-equivalence tests.

Failures never become a silent zero: they return ``status in {"invalid", "timeout", "numerical_failure"}`` with a reason,
and the outer environment assigns the documented failure reward.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch

from rss_hpe import geometry as geo
from rss_hpe.geometry_torch import exp_so3_torch
from rss_hpe.preprocessing import PreprocessCache, PreprocessError, preprocess
from rss_hpe.records import HPEConfig, HPEResult, ObserverRecord
from rss_hpe.solvers import (
    Budget,
    BudgetExceeded,
    SolveOutcome,
    SolverNumericalFailure,
    SolverTimeout,
    solve_adam,
    solve_de,
    solve_lbfgs,
    solve_pso,
)

OPTIMIZER_PARAM_KEYS: dict[str, frozenset[str]] = {
    "pso": frozenset({"particles", "inertia", "c1", "c2", "epochs", "lr", "lr_end", "init_scheme", "local_fraction"}),
    "de": frozenset({"popsize", "F", "CR", "generations"}),
    "adam": frozenset({"lr", "lr_end", "epochs"}),
    "lbfgs": frozenset({"lr", "history", "max_closures"}),
}
LEGACY_RECIPES = ("legacy_corr", "lagged_corr")
LAGGED_CORR_SECONDS = (0.0, 0.1, 0.25)


@dataclass(frozen=True)
class RunnerConfig:
    device: str = "cpu"
    max_seconds: float | None = 120.0  # wall-clock limit per run; hitting it is a "timeout" failure
    max_objective_calls: int | None = 200_000  # hard cap on batched objective calls regardless of work units
    torch_threads: int = 1
    pso_init_scheme: str = "local_global"
    pso_local_fraction: float = 0.25
    pso_local_sigma: float = 0.35
    adam_lr_end_ratio: float = 1e-3
    legacy_pitch_margin: float = 0.05  # legacy backend: refuse observers whose Euler view is this close to the gimbal
    invalid_penalty: float = 10.0

    def __post_init__(self) -> None:
        if self.pso_init_scheme not in ("local_global", "legacy_cube"):
            raise ValueError("pso_init_scheme must be 'local_global' or 'legacy_cube'.")
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be > 0.")


def legacy_work_units(optimizer: str, params: dict[str, Any], restarts: int | None = None) -> int:
    """Logical cost of an explicit legacy-style schedule (used to set ``work_units`` for baseline rows)."""

    if optimizer == "adam":
        epochs = int(params["epochs"])
        return (epochs + 1) + 2 * epochs
    if optimizer == "pso":
        return int(params["particles"]) * int(params["epochs"]) + 1
    raise ValueError("legacy cost is defined for adam and pso only")


def validate_config(config: HPEConfig) -> None:
    """Raise ``ValueError`` for unknown/invalid parameters instead of silently falling back."""

    if config.optimizer not in OPTIMIZER_PARAM_KEYS:
        raise ValueError(f"Unknown optimizer {config.optimizer!r}.")
    unknown = set(config.optimizer_params) - OPTIMIZER_PARAM_KEYS[config.optimizer]
    if unknown:
        raise ValueError(f"Unknown {config.optimizer} parameters: {sorted(unknown)}")
    required = {
        "pso": {"particles", "inertia", "c1", "c2"},
        "de": {"popsize", "F", "CR"},
        "adam": {"lr"},
        "lbfgs": {"lr", "history"},
    }[config.optimizer]
    missing = required - set(config.optimizer_params)
    if missing:
        raise ValueError(f"Missing {config.optimizer} parameters: {sorted(missing)}")
    if config.optimizer in ("pso", "de") and config.restarts is not None:
        raise ValueError("Population solvers carry no 'restarts' (inactive branch).")


class RSSRunner:
    """Runs one RSS configuration on one observer recording. Holds only observer-independent frozen state."""

    def __init__(
        self,
        config: RunnerConfig | None = None,
        *,
        loss_scales: Any | None = None,
        prior: Any | None = None,
        cache: PreprocessCache | None = None,
    ) -> None:
        self.config = config or RunnerConfig()
        if loss_scales is None:  # unit scales: only valid for tests and legacy-equivalence checks
            from rss_hpe.losses.registry import TERMS
            from rss_hpe.losses.scales import LossScales

            loss_scales = LossScales.unit(tuple(TERMS))
        self.loss_scales = loss_scales
        self.prior = prior
        self.cache = cache
        torch.set_num_threads(max(1, int(self.config.torch_threads)))

    # ---- public API ------------------------------------------------------------------------------------------------
    def run(self, observer: ObserverRecord, config: HPEConfig, solver_seed: int) -> HPEResult:
        started = time.perf_counter()
        cost: dict[str, float] = {"time_preprocess": 0.0, "time_solver": 0.0}
        try:
            validate_config(config)
        except ValueError as exc:
            return self._failure("invalid", f"config:{exc}", started, cost)
        try:
            pre = preprocess(observer, config.ssa, config.bias_mode, self.cache)
        except PreprocessError as exc:
            cost["time_preprocess"] = time.perf_counter() - started
            return self._failure("invalid", f"preprocess:{exc.code}", started, cost)
        cost["time_preprocess"] = float(pre.cost.get("seconds_total", 0.0))
        cost["logical_time_preprocess"] = float(pre.cost.get("logical_seconds_total", cost["time_preprocess"]))
        cost["preprocess_cache_hit"] = float(bool(pre.cost.get("cache_hit", False)))
        q = np.asarray(pre.q, dtype=np.float64)

        backend = "legacy" if config.backend == "legacy" else "hpe"
        solver_started = time.perf_counter()
        try:
            if backend == "legacy":
                outcome, counts, a_hat, theta_hat, extra = self._solve_legacy(q, observer.fs, config, solver_seed)
            else:
                outcome, counts, a_hat, theta_hat, extra = self._solve_hpe(q, observer.fs, config, solver_seed, started)
        except SolverTimeout:
            cost["time_solver"] = time.perf_counter() - solver_started
            return self._failure("timeout", "solver_wall_clock", started, cost)
        except (SolverNumericalFailure, FloatingPointError) as exc:
            cost["time_solver"] = time.perf_counter() - solver_started
            return self._failure("numerical_failure", f"solver:{exc}", started, cost)
        except BudgetExceeded as exc:
            cost["time_solver"] = time.perf_counter() - solver_started
            return self._failure("numerical_failure", f"budget:{exc}", started, cost)
        except ValueError as exc:
            cost["time_solver"] = time.perf_counter() - solver_started
            return self._failure("invalid", f"config:{exc}", started, cost)
        cost["time_solver"] = time.perf_counter() - solver_started
        cost.update(counts)
        cost["time_total"] = time.perf_counter() - started
        diagnostics = {
            "backend": backend,
            "omega_hat": [float(v) for v in outcome.omega],
            "objective_value": float(outcome.loss),
            "iterations": int(outcome.iterations),
            "preprocess": {k: v for k, v in pre.info.items() if isinstance(v, (int, float, str, bool))},
            **extra,
        }
        if not (np.isfinite(theta_hat).all() and np.isfinite(a_hat).all()):
            return self._failure("numerical_failure", "non_finite_output", started, cost)
        return HPEResult(theta_hat, a_hat, q, diagnostics, cost, "success", None)

    # ---- HPE backend -----------------------------------------------------------------------------------------------
    def _solve_hpe(
        self, q: np.ndarray, fs: float, config: HPEConfig, seed: int, started: float
    ) -> tuple[SolveOutcome, dict[str, float], np.ndarray, np.ndarray, dict[str, Any]]:
        from rss_hpe.losses.objective import ObjectiveSpec, RSSObjective
        from rss_hpe.losses.registry import RECIPES

        recipe = RECIPES.get(config.loss_recipe)
        if recipe is None:
            raise ValueError(f"Unknown loss recipe {config.loss_recipe!r}.")
        spec = ObjectiveSpec(
            recipe=config.loss_recipe,
            weights=None if config.loss_weights is None else dict(config.loss_weights),
            scales=self.loss_scales,
            prior=self.prior,
            invalid_penalty=self.config.invalid_penalty,
        )
        objective = RSSObjective(q, fs, spec, device=self.config.device)
        optimizer = config.optimizer
        if optimizer in ("adam", "lbfgs") and not objective.differentiable:
            raise ValueError(f"Gradient optimizer {optimizer!r} requires a differentiable objective ({config.loss_recipe!r} is not).")
        params = dict(config.optimizer_params)
        work_units = int(config.work_units)
        deadline = None if self.config.max_seconds is None else started + float(self.config.max_seconds)
        budget = Budget(work_units, self.config.max_objective_calls, deadline)
        omega0 = np.asarray(config.omega0, dtype=np.float64)

        if optimizer == "pso":
            outcome = solve_pso(
                objective, omega0, budget, seed,
                particles=int(params["particles"]), inertia=float(params["inertia"]),
                c1=float(params["c1"]), c2=float(params["c2"]),
                iterations=int(params["epochs"]) if "epochs" in params else None,
                step_scale=float(params.get("lr", 1.0)),
                init_scheme=str(params.get("init_scheme", self.config.pso_init_scheme)),
                local_fraction=float(params.get("local_fraction", self.config.pso_local_fraction)),
                local_sigma=self.config.pso_local_sigma,
            )
        elif optimizer == "de":
            outcome = solve_de(
                objective, omega0, budget, seed,
                popsize=int(params["popsize"]), F=float(params["F"]), CR=float(params["CR"]),
                generations=int(params["generations"]) if "generations" in params else None,
                local_fraction=self.config.pso_local_fraction, local_sigma=self.config.pso_local_sigma,
            )
        elif optimizer == "adam":
            outcome = solve_adam(
                objective, omega0, budget, seed,
                lr=float(params["lr"]), restarts=int(config.restarts or 1),
                epochs=int(params["epochs"]) if "epochs" in params else None,
                lr_end_ratio=(float(params["lr_end"]) / float(params["lr"])) if "lr_end" in params else self.config.adam_lr_end_ratio,
            )
        else:
            outcome = solve_lbfgs(
                objective, omega0, budget, seed,
                lr=float(params["lr"]), history=int(params["history"]), restarts=int(config.restarts or 1),
                max_closures=int(params["max_closures"]) if "max_closures" in params else None,
            )
        a_hat = geo.exp_so3(outcome.omega)
        theta_hat = geo.recover_source_angles(q, a_hat)
        counts = budget.counts()
        extra = {"n_invalid_candidates": int(objective.n_invalid()), "differentiable": bool(objective.differentiable)}
        return outcome, counts, a_hat, theta_hat, extra

    # ---- legacy backend (unmodified rss.fit_rss) ---------------------------------------------------------------------
    def _legacy_config(self, config: HPEConfig, fs: float, seed: int):
        from rss.solver import RSSConfig

        if config.loss_recipe not in LEGACY_RECIPES:
            raise ValueError(f"Legacy backend supports recipes {LEGACY_RECIPES}, not {config.loss_recipe!r}.")
        if config.loss_weights is not None:
            raise ValueError("Legacy backend has no continuous loss weights.")
        params = dict(config.optimizer_params)
        lags = (0,) if config.loss_recipe == "legacy_corr" else tuple(
            sorted({int(round(s * fs)) for s in LAGGED_CORR_SECONDS})
        )
        common = dict(
            loss_type="lagged_cross_correlation",
            lags=lags,
            observer_signal_model="euler",
            matrix_parameterization="so3",
            initial_rotation_vector=tuple(float(v) for v in config.omega0),
            device="cpu",
        )
        if config.optimizer == "adam":
            epochs = int(params.get("epochs", max(1, (int(config.work_units) - 1) // 3)))
            return RSSConfig(
                optimizer="adam", epochs=epochs, learning_rate=float(params["lr"]),
                learning_rate_end=float(params.get("lr_end", float(params["lr"]) * self.config.adam_lr_end_ratio)),
                **common,
            ), epochs
        if config.optimizer == "pso":
            particles = int(params["particles"])
            epochs = int(params.get("epochs", max(1, (int(config.work_units) - 1) // particles)))
            lr = float(params.get("lr", 1.0))
            return RSSConfig(
                optimizer="pso", epochs=epochs, pso_swarm_size=particles, pso_inertia=float(params["inertia"]),
                pso_cognitive=float(params["c1"]), pso_social=float(params["c2"]), pso_seed=int(seed),
                learning_rate=lr, learning_rate_end=float(params.get("lr_end", lr)), **common,
            ), epochs
        raise ValueError("Legacy backend supports the pso and adam optimizers only.")

    def _solve_legacy(
        self, q: np.ndarray, fs: float, config: HPEConfig, seed: int
    ) -> tuple[SolveOutcome, dict[str, float], np.ndarray, np.ndarray, dict[str, Any]]:
        from rss.solver import fit_rss

        margin = float(np.min(geo.pitch_margin(geo.coherent_signs(q))))
        if margin < self.config.legacy_pitch_margin:
            raise ValueError("legacy backend needs observer Euler angles (pitch within gimbal margin)")
        rss_config, epochs = self._legacy_config(config, fs, seed)
        angles = geo.angles_to_legacy(geo.quat_to_angles(q))
        result = fit_rss(angles, rss_config, sample_interval_seconds=1.0 / fs)
        a_hat = np.asarray(result.recovery_matrix, dtype=np.float64)
        theta_hat = geo.angles_from_legacy(result.source_angles)
        if config.optimizer == "adam":
            forward, backward, closures = epochs + 1, epochs, 0
        else:
            forward, backward, closures = 1 + int(config.optimizer_params["particles"]) * epochs, 0, 0
        counts = {
            "forward_evals": float(forward), "backward_evals": float(backward), "closure_calls": float(closures),
            "objective_calls": float(forward), "restarts": 1.0, "work_units": float(forward + 2 * backward),
            "work_unit_budget": float(config.work_units),
        }
        omega = np.asarray(result.optimized_parameters, dtype=np.float64)
        outcome = SolveOutcome(omega, float(result.best_loss), epochs, {"best_epoch": int(result.best_epoch)})
        return outcome, counts, a_hat, theta_hat, {"legacy_best_epoch": int(result.best_epoch)}

    # ---- helpers -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _failure(status: str, reason: str, started: float, cost: dict[str, float]) -> HPEResult:
        cost = dict(cost)
        cost["time_total"] = time.perf_counter() - started
        return HPEResult(None, None, None, {"stage": reason.split(":")[0]}, cost, status, reason)
