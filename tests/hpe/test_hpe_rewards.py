"""Private evaluator and reward (design Sec. 9): strict labels, no hidden alignment, failure reward, equivalence track."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hpe_testutils import decorrelated_sources, make_case
from rss_hpe import geometry as geo
from rss_hpe.records import HPEResult
from rss_hpe.rewards import RewardConfig, evaluate_result, source_error_terms, true_frame_result


@pytest.fixture(scope="module")
def case():
    return make_case(seed=2, n=600, fs=100.0, theta=decorrelated_sources(600, 100.0, 2))


def result_for(truth, theta_hat=None, a_hat=None, q=None, status="success", cost=None):
    return HPEResult(
        truth.theta_s if theta_hat is None else theta_hat,
        truth.a_true if a_hat is None else a_hat,
        truth.q_r_clean if q is None else q,
        {}, {"work_units": 1000.0, **(cost or {})}, status, None if status == "success" else status,
    )


def test_true_frame_on_clean_data_is_an_exact_geometry_round_trip(case):
    observer, truth = case
    res = true_frame_result(truth.q_r_clean, truth, {"work_units": 0.0})
    assert np.max(np.abs(geo.wrap_angle(res.theta_hat - truth.theta_s))) < 1e-10
    rec = evaluate_result(res, truth)
    assert rec.status == "success" and rec.e_total < 1e-18
    assert rec.reward == pytest.approx(6.0)  # clip(-log10(1e-6 + e), -4, 6) saturates at the machine-precision cap
    assert rec.metrics["success"] == 1.0 and rec.metrics["frame_geodesic_deg"] < 1e-8


def test_reward_formula_and_weights(case):
    _, truth = case
    cfg = RewardConfig()
    theta_hat = truth.theta_s + np.array([0.02, 0.0, 0.0])
    scale = np.maximum(truth.theta_s.std(axis=0), 0.05)
    e_theta, rmse, _ = source_error_terms(theta_hat, truth.theta_s, 0.05)
    assert e_theta == pytest.approx(np.mean([(0.02 / scale[0]) ** 2, 0.0, 0.0]), rel=1e-9)
    a_hat = geo.exp_so3(geo.log_so3(truth.a_true) + np.array([0.05, 0.0, 0.0]))
    q_noisy = geo.tangent_corrupt(truth.q_r_clean, np.tile([0.01, 0.0, 0.0], (600, 1)))
    rec = evaluate_result(result_for(truth, theta_hat, a_hat, q_noisy), truth, cfg)
    d_a = geo.geodesic_distance(a_hat, truth.a_true)
    e = e_theta + 0.1 * (d_a / math.pi) ** 2 + 0.1 * 0.01**2
    assert rec.e_total == pytest.approx(e, rel=1e-6)
    assert rec.reward == pytest.approx(float(np.clip(-math.log10(1e-6 + e), -4, 6)), abs=1e-6)
    assert rec.metrics["frame_geodesic_rad"] == pytest.approx(d_a)
    assert rec.metrics["denoise_geodesic_rms_rad"] == pytest.approx(0.01, rel=1e-3)


def test_primary_metric_has_no_hidden_affine_offset_sign_permutation_or_time_alignment(case):
    _, truth = case
    base = evaluate_result(result_for(truth), truth).reward
    theta = truth.theta_s
    variants = {
        "offset": theta + 0.05,
        "scale": theta * 1.05,
        "sign": theta * np.array([-1.0, 1.0, 1.0]),
        "permutation": theta[:, [1, 0, 2]],
        "time_shift": np.roll(theta, 3, axis=0),
    }
    for name, hat in variants.items():
        rec = evaluate_result(result_for(truth, theta_hat=hat), truth)
        assert rec.reward < base - 0.5, name  # each corruption is penalised; nothing is fitted away
    assert evaluate_result(result_for(truth, theta_hat=theta + 2 * np.pi), truth).e_theta < 1e-20  # wrapped difference


def test_source_scale_floor_prevents_pathological_weighting(case):
    _, truth = case
    flat = truth.theta_s.copy()
    flat[:, 2] = 0.3  # a constant source: std = 0 -> scale floors at 0.05 rad
    e_theta, rmse, scale = source_error_terms(flat + np.array([0, 0, 0.01]), flat, 0.05)
    assert scale[2] == pytest.approx(0.05) and e_theta == pytest.approx((0.01 / 0.05) ** 2 / 3, rel=1e-6)


def test_failures_get_the_documented_reward_with_reason_and_cost_term_is_applied_when_enabled(case):
    _, truth = case
    for status in ("invalid", "timeout", "numerical_failure"):
        rec = evaluate_result(HPEResult(None, None, None, {}, {"work_units": 10.0}, status, f"{status}:x"), truth)
        assert rec.reward == -6.0 and rec.status == status and rec.failure_reason == f"{status}:x"
    ok = result_for(truth, cost={"work_units": 8000.0})
    free = evaluate_result(ok, truth, RewardConfig(cost_weight=0.0)).reward
    priced = evaluate_result(ok, truth, RewardConfig(cost_weight=0.05, cost_ref=4000.0)).reward
    assert free - priced == pytest.approx(0.05 * 2.0)
    capped = evaluate_result(result_for(truth, cost={"work_units": 1e9}), truth, RewardConfig(cost_weight=0.05)).reward
    assert free - capped == pytest.approx(0.05 * 10.0)  # min(C / C_ref, 10)


def test_equivalence_track_credits_a_signed_permutation_but_the_primary_reward_does_not(case):
    _, truth = case
    group = geo.signed_permutation_group()
    g = next(m for m in group if not np.allclose(m, np.eye(3)))
    q_s = geo.angles_to_quat(truth.theta_s)
    q_g = q_s.copy()
    q_g[:, 1:] = q_s[:, 1:] @ g.T
    theta_g = geo.quat_to_angles(q_g)  # what a correct solver would output if it found the relabeled frame G A*
    rec = evaluate_result(result_for(truth, theta_hat=theta_g, a_hat=g @ truth.a_true), truth)
    assert rec.metrics["eq_rmse_mean"] < 1e-9 and rec.metrics["eq_frame_deg"] < 1e-6
    assert rec.metrics["success"] == 0.0 and rec.metrics["frame_geodesic_deg"] > 10.0  # strict labels still fail
    assert rec.reward < 0.0  # measured -0.25 ... -0.75 for every relabeled solution, versus +6 for the exact frame


def test_metric_table_contains_the_documented_reports(case):
    _, truth = case
    rec = evaluate_result(result_for(truth, theta_hat=truth.theta_s + 0.01), truth)
    for key in (
        "rmse_mean", "rmse_axis0", "rmse_unwrapped_mean", "nrmse_range_mean", "nrmse_range_valid_axes",
        "abs_corr_strict_mean", "abs_corr_matched_mean", "frame_geodesic_deg", "denoise_geodesic_mean_rad",
        "cost_units", "success", "eq_rmse_mean",
    ):
        assert key in rec.metrics, key
    assert rec.metrics["nrmse_range_valid_axes"] == 3.0
