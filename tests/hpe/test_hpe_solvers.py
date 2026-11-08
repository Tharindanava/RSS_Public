"""Inner solvers: budget accounting, restarts, legacy equivalence, failure semantics (design Secs. 7.3, 11.4, 16)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from hpe_testutils import decorrelated_sources, make_case
from rss_hpe import geometry as geo
from rss_hpe.geometry_torch import exp_so3_torch
from rss_hpe.losses.objective import ObjectiveSpec, RSSObjective
from rss_hpe.losses.registry import TERMS
from rss_hpe.losses.scales import LossScales
from rss_hpe.solvers import (
    Budget,
    BudgetExceeded,
    SolverNumericalFailure,
    SolverTimeout,
    solve_adam,
    solve_de,
    solve_lbfgs,
    solve_pso,
)

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def problem():
    observer, truth = make_case(seed=3, n=500, fs=100.0, theta=decorrelated_sources(500, 100.0, 3))
    objective = RSSObjective(observer.q_r, observer.fs, ObjectiveSpec("legacy_corr", None, LossScales.unit(tuple(TERMS)), None))
    return observer, truth, objective


def frame_error_deg(omega: np.ndarray, truth) -> float:
    return math.degrees(geo.geodesic_distance(geo.exp_so3(omega), truth.a_true))


def test_pso_budget_counts_every_evaluation(problem):
    _, _, objective = problem
    budget = Budget(work_units=2000)
    out = solve_pso(objective, np.zeros(3), budget, 1, particles=32, inertia=0.7, c1=1.5, c2=1.5)
    assert budget.forward == 32 * (2000 // 32)  # population evals, forward only
    assert budget.backward == 0 and budget.used <= 2000
    assert out.iterations == 2000 // 32


def test_adam_budget_one_forward_two_backward_per_epoch(problem):
    _, _, objective = problem
    budget = Budget(work_units=1000)
    solve_adam(objective, np.zeros(3), budget, 1, lr=0.05, restarts=1)
    epochs = (1000 - 1) // 3
    assert budget.forward == epochs + 1 and budget.backward == epochs
    assert budget.used == 3 * epochs + 1 <= 1000


def test_lbfgs_counts_all_closures_and_never_exceeds_budget(problem):
    _, _, objective = problem
    budget = Budget(work_units=600)
    solve_lbfgs(objective, np.array([0.2, 0.1, -0.1]), budget, 1, lr=1.0, history=10, restarts=1)
    assert budget.closures >= 1 and budget.used <= 600
    assert budget.forward == budget.closures  # every closure is one forward evaluation (+ one backward)
    assert budget.backward <= budget.closures


def test_de_budget_population_times_generations(problem):
    _, _, objective = problem
    budget = Budget(work_units=1600)
    solve_de(objective, np.zeros(3), budget, 4, popsize=32, F=0.6, CR=0.7)
    assert budget.forward == 32 * (1600 // 32)  # initial population + generations
    assert budget.used <= 1600


def test_restarts_share_one_budget(problem):
    _, _, objective = problem
    one = Budget(work_units=1200)
    four = Budget(work_units=1200)
    solve_adam(objective, np.zeros(3), one, 2, lr=0.05, restarts=1)
    solve_adam(objective, np.zeros(3), four, 2, lr=0.05, restarts=4)
    assert four.restarts == 4 and one.restarts == 1
    assert four.used <= 1200 and one.used <= 1200
    assert abs(four.used - one.used) < 40  # same case budget, divided


def test_budget_object_refuses_overspend():
    budget = Budget(work_units=10)
    budget.charge_forward(10)
    with pytest.raises(BudgetExceeded):
        budget.charge_forward(1)
    capped = Budget(work_units=100, max_objective_calls=2)
    capped.charge_forward(1)
    capped.charge_forward(1)
    with pytest.raises(BudgetExceeded):
        capped.charge_forward(1)


def test_timeout_raises_solver_timeout(problem):
    _, _, objective = problem
    budget = Budget(work_units=100000, deadline=time.perf_counter() - 1.0)
    with pytest.raises(SolverTimeout):
        solve_pso(objective, np.zeros(3), budget, 0, particles=16, inertia=0.7, c1=1.5, c2=1.5)


def test_all_nonfinite_objective_is_a_numerical_failure():
    bad = lambda frames: torch.full((frames.shape[0],), float("nan"), dtype=torch.float64)  # noqa: E731
    with pytest.raises(SolverNumericalFailure):
        solve_pso(bad, np.zeros(3), Budget(500), 0, particles=16, inertia=0.7, c1=1.5, c2=1.5)


def test_solvers_optimise_the_objective_and_local_solvers_recover_the_frame(problem):
    """Global solvers must reach an objective no worse than the truth's. They need NOT return the true frame: with three
    rotation parameters and three pairwise correlations, exact decorrelation generically has several isolated solutions
    (see ``test_zero_lag_decorrelation_has_spurious_exact_solutions``). Local solvers started near the truth recover it."""

    _, truth, objective = problem
    loss_true = float(objective(torch.tensor(truth.a_true)))
    assert loss_true < 1e-3  # whitened sources: the truth is (numerically) a decorrelating frame
    pso = solve_pso(objective, np.zeros(3), Budget(4000), 11, particles=32, inertia=0.7298, c1=1.49618, c2=1.49618)
    de = solve_de(objective, np.zeros(3), Budget(4000), 5, popsize=32, F=0.6, CR=0.7)
    loss_start = float(objective(torch.eye(3, dtype=torch.float64)))
    assert pso.loss <= loss_true + 1e-9  # PSO reaches the global optimum value
    assert de.loss < 0.05 * loss_start  # DE at this small budget improves greatly on the start
    omega_near = geo.log_so3(truth.a_true) + np.array([0.15, -0.1, 0.12])
    adam = solve_adam(objective, omega_near, Budget(2000), 0, lr=0.02)
    lbfgs = solve_lbfgs(objective, omega_near, Budget(1200), 0, lr=1.0, history=20)
    assert frame_error_deg(adam.omega, truth) < 1.0
    assert frame_error_deg(lbfgs.omega, truth) < 1.0


def test_zero_lag_decorrelation_has_spurious_exact_solutions(problem):
    """Documented identifiability limit: several frames (not only the true one) drive the zero-lag correlation loss to ~0."""

    _, truth, objective = problem
    found = []
    for seed in range(6):
        out = solve_pso(objective, np.zeros(3), Budget(4000), seed, particles=32, inertia=0.7298, c1=1.49618, c2=1.49618)
        if out.loss < 1e-8:
            found.append(frame_error_deg(out.omega, truth))
    assert len(found) >= 3  # the objective is minimised to ~0 repeatedly ...
    assert max(found) > 5.0  # ... yet not always at the true frame (strict-label recovery is not guaranteed)


def test_solver_seed_is_reproducible_and_changes_the_search(problem):
    _, _, objective = problem
    a = solve_pso(objective, np.zeros(3), Budget(1500), 7, particles=16, inertia=0.7, c1=1.5, c2=1.5)
    b = solve_pso(objective, np.zeros(3), Budget(1500), 7, particles=16, inertia=0.7, c1=1.5, c2=1.5)
    c = solve_pso(objective, np.zeros(3), Budget(1500), 8, particles=16, inertia=0.7, c1=1.5, c2=1.5)
    np.testing.assert_array_equal(a.omega, b.omega)
    assert not np.array_equal(a.omega, c.omega) or a.loss != c.loss


def test_predicted_frame_is_particle_zero_and_population_scheme_is_declared():
    from rss_hpe.solvers import _initial_population

    g = torch.Generator().manual_seed(0)
    omega0 = np.array([0.4, -0.3, 0.2])
    pop = _initial_population(20, omega0, g, scheme="local_global", local_fraction=0.25, local_sigma=0.3, bound=math.pi)
    np.testing.assert_allclose(pop[0].numpy(), omega0)
    assert pop.shape == (20, 3) and float(pop.abs().max()) <= math.pi + 1e-12
    local = pop[1:6]  # round(0.25 * 19) = 5 local particles stay near omega0 (composition of a small rotation)
    d = [geo.geodesic_distance(geo.exp_so3(w.numpy()), geo.exp_so3(omega0)) for w in local]
    assert max(d) < 1.5
    cube = _initial_population(20, omega0, torch.Generator().manual_seed(0), scheme="legacy_cube", local_fraction=0, local_sigma=0, bound=math.pi)
    np.testing.assert_allclose(cube[0].numpy(), omega0)


def test_hpe_pso_reproduces_the_legacy_pso_exactly(problem):
    """Same RNG stream, equations and loss => identical trajectory to ``rss.fit_rss`` (legacy cube init, step scale 1)."""

    from rss.solver import RSSConfig, fit_rss

    observer, _, objective = problem
    angles = geo.angles_to_legacy(geo.quat_to_angles(observer.q_r))
    epochs, particles = 25, 12
    legacy = fit_rss(
        angles,
        RSSConfig(
            optimizer="pso", epochs=epochs, pso_swarm_size=particles, pso_inertia=0.9, pso_cognitive=1.5, pso_social=1.5,
            pso_seed=5, learning_rate=1.0, learning_rate_end=1.0, observer_signal_model="euler", device="cpu",
        ),
    )
    ours = solve_pso(
        objective, np.zeros(3), Budget(particles * epochs), 5, particles=particles, inertia=0.9, c1=1.5, c2=1.5,
        iterations=epochs, step_scale=1.0, init_scheme="legacy_cube",
    )
    assert ours.loss == pytest.approx(float(legacy.best_loss), rel=1e-9, abs=1e-12)
    np.testing.assert_allclose(ours.omega, np.asarray(legacy.optimized_parameters), atol=1e-8)


def test_hpe_adam_agrees_with_the_legacy_adam(problem):
    from rss.solver import RSSConfig, fit_rss

    observer, _, objective = problem
    angles = geo.angles_to_legacy(geo.quat_to_angles(observer.q_r))
    epochs = 80
    legacy = fit_rss(
        angles,
        RSSConfig(optimizer="adam", epochs=epochs, learning_rate=0.05, learning_rate_end=5e-5, observer_signal_model="euler", device="cpu"),
    )
    ours = solve_adam(objective, np.zeros(3), Budget(3 * epochs + 1), 0, lr=0.05, restarts=1, epochs=epochs, lr_end_ratio=1e-3)
    assert ours.loss == pytest.approx(float(legacy.best_loss), rel=1e-4, abs=1e-8)
    np.testing.assert_allclose(ours.omega, np.asarray(legacy.optimized_parameters), atol=1e-4)
