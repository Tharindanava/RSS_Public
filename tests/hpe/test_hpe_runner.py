"""RSS runner adapter: statuses, budget/cost accounting, truth isolation, backend equivalence, timing separation."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
import torch

from hpe_testutils import decorrelated_sources, make_case
from rss_hpe import geometry as geo
from rss_hpe.preprocessing import PreprocessCache
from rss_hpe.records import HPEConfig, SSASpec
from rss_hpe.runner import RSSRunner, RunnerConfig, legacy_work_units, validate_config

torch.set_num_threads(1)
PSO = {"particles": 16, "inertia": 0.7298, "c1": 1.49618, "c2": 1.49618}


@pytest.fixture(scope="module")
def case():
    return make_case(seed=3, n=500, fs=100.0, theta=decorrelated_sources(500, 100.0, 3))


def config(**kw) -> HPEConfig:
    base = dict(
        ssa=SSASpec(False), omega0=(0.0, 0.0, 0.0), optimizer="pso", optimizer_params=dict(PSO),
        loss_recipe="legacy_corr", work_units=1600,
    )
    base.update(kw)
    return HPEConfig(**base)


def test_runner_interface_has_no_truth_argument():
    params = list(inspect.signature(RSSRunner.run).parameters)
    assert params == ["self", "observer", "config", "solver_seed"]


def test_successful_run_shapes_cost_and_separated_timing(case):
    observer, _ = case
    runner = RSSRunner()
    result = runner.run(observer, config(), 1)
    assert result.ok and result.status == "success"
    assert result.theta_hat.shape == (500, 3) and result.a_hat.shape == (3, 3)
    assert result.q_r_preprocessed.shape == (500, 4)
    geo.require_so3(result.a_hat, atol=1e-9)
    cost = result.cost
    assert cost["forward_evals"] == 16 * (1600 // 16) and cost["backward_evals"] == 0
    assert cost["work_units"] == cost["forward_evals"] <= cost["work_unit_budget"] == 1600
    for key in ("time_preprocess", "time_solver", "time_total"):
        assert cost[key] >= 0.0
    assert cost["time_total"] >= cost["time_solver"]


def test_gradient_solver_costs_and_restarts_are_counted(case):
    observer, _ = case
    runner = RSSRunner()
    adam = runner.run(observer, config(optimizer="adam", optimizer_params={"lr": 0.05}, restarts=4, work_units=1000), 1)
    assert adam.ok and adam.cost["restarts"] == 4 and adam.cost["work_units"] <= 1000
    assert adam.cost["backward_evals"] > 0 and adam.cost["work_units"] == adam.cost["forward_evals"] + 2 * adam.cost["backward_evals"]
    lbfgs = runner.run(observer, config(optimizer="lbfgs", optimizer_params={"lr": 1.0, "history": 10}, restarts=2, work_units=900), 1)
    assert lbfgs.ok and lbfgs.cost["closure_calls"] >= 1 and lbfgs.cost["work_units"] <= 900
    de = runner.run(observer, config(optimizer="de", optimizer_params={"popsize": 16, "F": 0.6, "CR": 0.7}), 1)
    assert de.ok and de.cost["forward_evals"] == 16 * (1600 // 16) and de.cost["work_units"] <= 1600


def test_invalid_configurations_return_structured_failures_not_exceptions(case):
    observer, _ = case
    runner = RSSRunner()
    cases = {
        "config": config(optimizer_params={**PSO, "bogus": 1}),  # unknown field is rejected, never ignored
        "config2": config(optimizer="adam", optimizer_params={"lr": 0.1}, loss_recipe="mi_ksg", restarts=1),  # gradient solver + KNN MI
        "config3": config(loss_recipe="joint_prior"),  # prior recipe without a frozen prior
        "config4": config(loss_recipe="app_specific"),  # unavailable recipe
        "preprocess": config(bias_mode="known_rest"),  # no public rest reference on this observer
        "preprocess2": config(ssa=SSASpec(True, "quaternion_mssa", 40, 1000)),  # rank above min(4L, K)
    }
    for name, cfg in cases.items():
        result = runner.run(observer, cfg, 0)
        assert result.status == "invalid", name
        assert not result.ok and result.theta_hat is None and result.failure_reason
        assert result.failure_reason.split(":")[0] in {"config", "preprocess"}, (name, result.failure_reason)
    with pytest.raises(ValueError):
        validate_config(config(optimizer="pso", optimizer_params={}))
    with pytest.raises(ValueError):
        validate_config(config(optimizer_params=dict(PSO), restarts=2))  # restarts belong to gradient solvers only


def test_timeout_and_call_cap_are_failures_with_reasons(case):
    observer, _ = case
    timed_out = RSSRunner(RunnerConfig(max_seconds=1e-6)).run(observer, config(work_units=200000), 0)
    assert timed_out.status == "timeout" and timed_out.theta_hat is None
    capped = RSSRunner(RunnerConfig(max_objective_calls=3)).run(observer, config(work_units=200000), 0)
    assert capped.status == "numerical_failure" and "budget" in capped.failure_reason


def test_ssa_paths_run_and_preprocessing_cost_is_logged_separately(case):
    observer, _ = case
    cache = PreprocessCache()
    runner = RSSRunner(cache=cache)
    mssa = config(ssa=SSASpec(True, "quaternion_mssa", 50, 8))
    first = runner.run(observer, mssa, 0)
    again = runner.run(observer, mssa, 1)  # new solver seed, same preprocessing -> cache hit
    assert first.ok and again.ok
    assert first.cost["preprocess_cache_hit"] == 0.0 and again.cost["preprocess_cache_hit"] == 1.0
    assert again.cost["logical_time_preprocess"] >= again.cost["time_preprocess"]  # no free preprocessing in scientific costs
    legacy_ssa = runner.run(observer, config(ssa=SSASpec(True, "legacy", 50, None)), 0)
    assert legacy_ssa.ok and legacy_ssa.q_r_preprocessed.shape == (500, 4)


def test_known_rest_bias_correction_is_applied_through_the_runner():
    bias = np.array([0.12, -0.08, 0.05])
    observer, truth = make_case(seed=5, n=600, fs=100.0, bias=bias, rest_seconds=1.0, theta=decorrelated_sources(600, 100.0, 5))
    runner = RSSRunner()
    raw = runner.run(observer, config(bias_mode="none"), 0)
    fixed = runner.run(observer, config(bias_mode="known_rest"), 0)
    assert raw.ok and fixed.ok
    err_raw = geo.quat_distance(raw.q_r_preprocessed, truth.q_r_clean).mean()
    err_fixed = geo.quat_distance(fixed.q_r_preprocessed, truth.q_r_clean).mean()
    assert err_fixed < 0.05 * err_raw  # the known-reference protocol removes the constant offset


def test_hpe_backend_and_unmodified_legacy_backend_agree(case):
    """Same algorithm, stream and loss => the HPE PSO and the untouched ``rss.fit_rss`` return the same frame; the legacy
    backend's logical cost (``1 + P*epochs``) is verified against the number of objective evaluations it truly performs."""

    import rss.solver as legacy_solver

    observer, _ = case
    params = {**PSO, "particles": 12, "epochs": 20, "init_scheme": "legacy_cube"}
    cfg_hpe = config(optimizer_params=params, work_units=12 * 20)
    legacy_params = {k: v for k, v in params.items() if k != "init_scheme"}
    cfg_legacy = config(optimizer_params=legacy_params, work_units=legacy_work_units("pso", legacy_params), backend="legacy")
    counter = {"particles": 0, "single": 0}
    original_batch, original_single = legacy_solver._compute_rss_loss_batch, legacy_solver._evaluate_single_candidate

    def counting_batch(source_angles, *a, **k):
        counter["particles"] += int(source_angles.shape[0])
        return original_batch(source_angles, *a, **k)

    def counting_single(*a, **k):
        counter["single"] += 1
        return original_single(*a, **k)

    legacy_solver._compute_rss_loss_batch, legacy_solver._evaluate_single_candidate = counting_batch, counting_single
    try:
        runner = RSSRunner()
        a = runner.run(observer, cfg_hpe, 5)
        b = runner.run(observer, cfg_legacy, 5)
    finally:
        legacy_solver._compute_rss_loss_batch, legacy_solver._evaluate_single_candidate = original_batch, original_single
    assert a.ok and b.ok
    assert a.diagnostics["backend"] == "hpe" and b.diagnostics["backend"] == "legacy"
    np.testing.assert_allclose(a.a_hat, b.a_hat, atol=1e-7)
    assert counter["particles"] + counter["single"] == int(b.cost["forward_evals"]) == 1 + 12 * 20
    assert a.cost["forward_evals"] == 12 * 20


def test_legacy_backend_refuses_unsupported_recipes_and_optimizers(case):
    observer, _ = case
    runner = RSSRunner()
    assert runner.run(observer, config(loss_recipe="hsic", backend="legacy"), 0).status == "invalid"
    de = config(optimizer="de", optimizer_params={"popsize": 16, "F": 0.6, "CR": 0.7}, backend="legacy")
    assert runner.run(observer, de, 0).status == "invalid"


def test_same_seed_is_reproducible_and_seed_changes_only_the_solver(case):
    observer, _ = case
    runner = RSSRunner()
    a, b, c = (runner.run(observer, config(), s) for s in (4, 4, 5))
    np.testing.assert_array_equal(a.a_hat, b.a_hat)
    np.testing.assert_array_equal(a.q_r_preprocessed, c.q_r_preprocessed)  # preprocessing is seed-independent
