"""Inner RSS solvers over the rotation vector ``omega`` with explicit work-unit accounting.

The inner problem estimates the SO(3) unmixing frame ``A(omega) = Exp([omega]_x)`` by minimising an observer-only
objective. It is completely separate from the outer policy optimisation (PPO / supervised warm start), which never
backpropagates through these loops.

Work units (design 11.4): a forward objective evaluation of one candidate costs 1, a backward pass costs 2
(``C_solver = n_f + 2 n_g``). PSO/DE evaluate populations (forward only); Adam and L-BFGS pay ``1 + 2`` per
epoch/closure. Every restart draws from the SAME case budget (``work_units`` is divided across restarts) and the
:class:`Budget` object raises :class:`BudgetExceeded` if a solver ever tries to exceed it, so a bug cannot silently
spend more compute than the comparison allows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable

import numpy as np
import torch

from rss_hpe.geometry_torch import exp_so3_torch, haar_frames_torch, matrix_to_rotvec_torch

Objective = Callable[[torch.Tensor], torch.Tensor]

FORWARD_COST = 1
BACKWARD_COST = 2
CLOSURE_COST = FORWARD_COST + BACKWARD_COST


class BudgetExceeded(RuntimeError):
    """A solver attempted to spend more than its work-unit budget."""


class SolverTimeout(RuntimeError):
    """The wall-clock limit of a single RSS run was hit."""


class SolverNumericalFailure(RuntimeError):
    """No finite candidate was found."""


@dataclass
class Budget:
    """Counts every objective evaluation. ``work_units = forward + 2 * backward``."""

    work_units: int
    max_objective_calls: int | None = None
    deadline: float | None = None  # perf_counter timestamp
    forward: int = 0
    backward: int = 0
    closures: int = 0
    objective_calls: int = 0
    restarts: int = 0

    @property
    def used(self) -> int:
        return self.forward * FORWARD_COST + self.backward * BACKWARD_COST

    def check_time(self) -> None:
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise SolverTimeout("wall-clock limit reached")

    def charge_forward(self, n: int = 1) -> None:
        if self.used + n * FORWARD_COST > self.work_units:
            raise BudgetExceeded(f"forward charge of {n} exceeds budget {self.work_units} (used {self.used})")
        self.forward += int(n)
        self.objective_calls += 1
        if self.max_objective_calls is not None and self.objective_calls > self.max_objective_calls:
            raise BudgetExceeded("max_objective_calls exceeded")
        self.check_time()

    def charge_backward(self, n: int = 1) -> None:
        if self.used + n * BACKWARD_COST > self.work_units:
            raise BudgetExceeded(f"backward charge exceeds budget {self.work_units} (used {self.used})")
        self.backward += int(n)

    def counts(self) -> dict[str, float]:
        return {
            "forward_evals": float(self.forward),
            "backward_evals": float(self.backward),
            "closure_calls": float(self.closures),
            "objective_calls": float(self.objective_calls),
            "restarts": float(self.restarts),
            "work_units": float(self.used),
            "work_unit_budget": float(self.work_units),
        }


@dataclass
class SolveOutcome:
    omega: np.ndarray  # [3] best rotation vector
    loss: float
    iterations: int = 0
    info: dict[str, float | int | str] = field(default_factory=dict)


class _Tracker:
    """Best finite candidate seen by a solver."""

    def __init__(self) -> None:
        self.loss = math.inf
        self.omega: np.ndarray | None = None
        self.nonfinite = 0

    def update_batch(self, omegas: np.ndarray, losses: np.ndarray) -> None:
        finite = np.isfinite(losses)
        self.nonfinite += int((~finite).sum())
        if finite.any():
            i = int(np.argmin(np.where(finite, losses, np.inf)))
            if float(losses[i]) < self.loss:
                self.loss = float(losses[i])
                self.omega = np.array(omegas[i], dtype=np.float64)

    def update(self, omega: np.ndarray, loss: float) -> None:
        self.update_batch(np.asarray(omega, dtype=np.float64)[None, :], np.asarray([loss], dtype=np.float64))

    def result(self, iterations: int, **info: float | int | str) -> SolveOutcome:
        if self.omega is None:
            raise SolverNumericalFailure("no finite objective value was found")
        return SolveOutcome(self.omega.copy(), self.loss, iterations, {"nonfinite_evals": self.nonfinite, **info})


def _eval_population(objective: Objective, omegas: torch.Tensor, budget: Budget) -> torch.Tensor:
    budget.charge_forward(int(omegas.shape[0]))
    with torch.no_grad():
        return objective(exp_so3_torch(omegas)).detach()


def _initial_population(
    count: int,
    omega0: np.ndarray,
    generator: torch.Generator,
    *,
    scheme: str,
    local_fraction: float,
    local_sigma: float,
    bound: float,
) -> torch.Tensor:
    """Population of rotation vectors. Particle 0 is the predicted frame ``omega0``.

    ``scheme='local_global'``: a ``local_fraction`` of the remaining particles are small random rotations composed
    with ``A(omega0)`` (std ``local_sigma`` rad); the rest are Haar-random global frames.
    ``scheme='legacy_cube'``: reproduces the legacy solver exactly (uniform in ``[-bound, bound]^3``, particle 0 = omega0).
    """

    start = torch.as_tensor(omega0, dtype=torch.float64)
    if scheme == "legacy_cube":
        positions = -bound + 2.0 * bound * torch.rand((count, 3), dtype=torch.float64, generator=generator)
        positions[0] = start
        return positions
    if scheme != "local_global":
        raise ValueError("init scheme must be 'local_global' or 'legacy_cube'.")
    positions = torch.zeros((count, 3), dtype=torch.float64)
    positions[0] = start
    remaining = count - 1
    n_local = int(round(local_fraction * remaining))
    n_global = remaining - n_local
    if n_local > 0:
        delta = local_sigma * torch.randn((n_local, 3), dtype=torch.float64, generator=generator)
        base = exp_so3_torch(start)
        positions[1 : 1 + n_local] = matrix_to_rotvec_torch(exp_so3_torch(delta) @ base)
    if n_global > 0:
        positions[1 + n_local :] = matrix_to_rotvec_torch(haar_frames_torch(n_global, generator))
    return positions.clamp(-bound, bound)


# --------------------------------------------------------------------------------------------------------------------
# particle swarm (same velocity/position equations as the legacy solver)
# --------------------------------------------------------------------------------------------------------------------
def solve_pso(
    objective: Objective,
    omega0: np.ndarray,
    budget: Budget,
    seed: int,
    *,
    particles: int,
    inertia: float,
    c1: float,
    c2: float,
    iterations: int | None = None,
    bound: float = math.pi,
    step_scale: float = 1.0,
    init_scheme: str = "local_global",
    local_fraction: float = 0.25,
    local_sigma: float = 0.35,
) -> SolveOutcome:
    """Global-best PSO. ``iterations`` defaults to ``floor(work_units / particles)`` (every evaluation is forward-only)."""

    particles = int(particles)
    if particles < 2:
        raise ValueError("PSO needs at least 2 particles.")
    steps = int(iterations) if iterations is not None else max(1, (budget.work_units - budget.used) // particles)
    generator = torch.Generator().manual_seed(int(seed))
    positions = _initial_population(
        particles, omega0, generator, scheme=init_scheme, local_fraction=local_fraction, local_sigma=local_sigma, bound=bound
    )
    velocities = torch.zeros_like(positions)
    personal_best_pos = positions.clone()
    personal_best_loss = torch.full((particles,), math.inf, dtype=torch.float64)
    global_best = positions[0].clone()
    tracker = _Tracker()
    for iteration in range(steps):
        losses = _eval_population(objective, positions, budget)
        tracker.update_batch(positions.numpy(), losses.numpy())
        losses = torch.where(torch.isfinite(losses), losses, torch.full_like(losses, math.inf))
        improved = losses < personal_best_loss
        personal_best_loss = torch.where(improved, losses, personal_best_loss)
        personal_best_pos = torch.where(improved[:, None], positions, personal_best_pos)
        if tracker.omega is not None:
            global_best = torch.as_tensor(tracker.omega)
        if iteration == steps - 1:
            break
        r1 = torch.rand(positions.shape, dtype=torch.float64, generator=generator)
        r2 = torch.rand(positions.shape, dtype=torch.float64, generator=generator)
        velocities = (
            inertia * velocities
            + c1 * r1 * (personal_best_pos - positions)
            + c2 * r2 * (global_best.unsqueeze(0) - positions)
        )
        proposed = positions + step_scale * velocities
        positions = proposed.clamp(-bound, bound)
        velocities = torch.where(positions != proposed, torch.zeros_like(velocities), velocities)
    return tracker.result(steps, population=particles, init_scheme=init_scheme)


# --------------------------------------------------------------------------------------------------------------------
# differential evolution (SciPy, vectorised, deferred updating so evaluations are countable and batched)
# --------------------------------------------------------------------------------------------------------------------
def solve_de(
    objective: Objective,
    omega0: np.ndarray,
    budget: Budget,
    seed: int,
    *,
    popsize: int,
    F: float,
    CR: float,
    generations: int | None = None,
    bound: float = math.pi,
    local_fraction: float = 0.25,
    local_sigma: float = 0.35,
) -> SolveOutcome:
    from scipy.optimize import differential_evolution

    popsize = int(popsize)
    if popsize < 5:
        raise ValueError("DE needs a population of at least 5.")
    if generations is None:
        generations = max(0, (budget.work_units - budget.used) // popsize - 1)
    generator = torch.Generator().manual_seed(int(seed))
    init = _initial_population(
        popsize, omega0, generator, scheme="local_global", local_fraction=local_fraction, local_sigma=local_sigma, bound=bound
    ).numpy()
    tracker = _Tracker()

    def func(x: np.ndarray) -> np.ndarray:
        omegas = np.atleast_2d(x.T) if x.ndim == 2 else x[None, :]
        values = _eval_population(objective, torch.as_tensor(omegas, dtype=torch.float64), budget).numpy()
        tracker.update_batch(omegas, values)
        return np.where(np.isfinite(values), values, 1e300)

    kwargs = dict(
        bounds=[(-bound, bound)] * 3,
        strategy="rand1bin",
        maxiter=int(generations),
        popsize=popsize,
        tol=0.0,
        atol=0.0,
        mutation=float(F),
        recombination=float(CR),
        init=init,
        polish=False,
        updating="deferred",
        vectorized=True,
    )
    try:
        differential_evolution(func, rng=int(seed) % (2**32), **kwargs)  # SciPy >= 1.15
    except TypeError:
        differential_evolution(func, seed=int(seed) % (2**32), **kwargs)
    return tracker.result(int(generations), population=popsize)


# --------------------------------------------------------------------------------------------------------------------
# gradient solvers
# --------------------------------------------------------------------------------------------------------------------
def _restart_starts(omega0: np.ndarray, restarts: int, generator: torch.Generator) -> list[np.ndarray]:
    starts = [np.asarray(omega0, dtype=np.float64)]
    if restarts > 1:
        extra = matrix_to_rotvec_torch(haar_frames_torch(restarts - 1, generator)).numpy()
        starts.extend(row for row in extra)
    return starts


def solve_adam(
    objective: Objective,
    omega0: np.ndarray,
    budget: Budget,
    seed: int,
    *,
    lr: float,
    restarts: int = 1,
    epochs: int | None = None,
    lr_end_ratio: float = 1e-3,
) -> SolveOutcome:
    """Adam on ``omega``. Per restart: ``epochs = (units//R - 1)//3`` (one forward + one backward = 3 units per epoch)."""

    restarts = max(1, int(restarts))
    generator = torch.Generator().manual_seed(int(seed))
    starts = _restart_starts(omega0, restarts, generator)
    tracker = _Tracker()
    per_restart = (budget.work_units - budget.used) // restarts
    total_epochs = 0
    for start in starts:
        budget.restarts += 1
        n_epochs = int(epochs) if epochs is not None else max(1, (per_restart - FORWARD_COST) // CLOSURE_COST)
        omega = torch.tensor(start, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([omega], lr=float(lr))
        ratio = float(lr_end_ratio) ** (1.0 / max(n_epochs - 1, 1))
        for epoch in range(n_epochs + 1):
            budget.charge_forward(1)
            loss = objective(exp_so3_torch(omega))
            value = float(loss.detach())
            tracker.update(omega.detach().numpy(), value)
            if not math.isfinite(value) or epoch == n_epochs:
                break
            for group in optimizer.param_groups:
                group["lr"] = float(lr) * ratio**epoch
            optimizer.zero_grad()
            loss.backward()
            budget.charge_backward(1)
            if omega.grad is None or not bool(torch.isfinite(omega.grad).all()):
                break
            optimizer.step()
            total_epochs += 1
    return tracker.result(total_epochs, restarts=restarts)


def solve_lbfgs(
    objective: Objective,
    omega0: np.ndarray,
    budget: Budget,
    seed: int,
    *,
    lr: float,
    history: int,
    restarts: int = 1,
    max_closures: int | None = None,
) -> SolveOutcome:
    """L-BFGS (strong-Wolfe) on ``omega``; EVERY closure call (line-search evaluations included) is counted."""

    restarts = max(1, int(restarts))
    generator = torch.Generator().manual_seed(int(seed))
    starts = _restart_starts(omega0, restarts, generator)
    tracker = _Tracker()
    per_restart = (budget.work_units - budget.used) // restarts
    iterations = 0
    for start in starts:
        budget.restarts += 1
        limit = int(max_closures) if max_closures is not None else max(1, per_restart // CLOSURE_COST)
        omega = torch.tensor(start, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [omega],
            lr=float(lr),
            max_iter=limit,
            max_eval=limit,
            history_size=int(history),
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
            line_search_fn="strong_wolfe",
        )
        local_closures = 0

        def closure() -> torch.Tensor:
            nonlocal local_closures
            if local_closures >= limit:
                raise BudgetExceeded("L-BFGS closure limit reached")
            budget.charge_forward(1)
            optimizer.zero_grad()
            loss = objective(exp_so3_torch(omega))
            value = float(loss.detach())
            tracker.update(omega.detach().numpy(), value)
            local_closures += 1
            budget.closures += 1
            if not math.isfinite(value):
                return torch.as_tensor(1e300, dtype=torch.float64)
            budget.charge_backward(1)
            loss.backward()
            if omega.grad is None or not bool(torch.isfinite(omega.grad).all()):
                omega.grad = torch.zeros_like(omega)
            return loss

        try:
            optimizer.step(closure)
        except BudgetExceeded:
            pass  # clean stop at the per-restart cap; the best finite candidate is already tracked
        iterations += local_closures
    return tracker.result(iterations, restarts=restarts)
