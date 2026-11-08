"""Private ground-truth evaluator and reward (design Sec. 9).

This module is the ONLY place where reconstructions are compared with ground truth. It receives a finished
:class:`HPEResult` and a :class:`CaseTruth`; neither the policy nor the runner can import a truth handle through it.

Primary error terms use strict physical source labels and NO target affine rescaling, offset fitting, arbitrary
sign/permutation matching, or per-case time alignment::

    E_theta = mean_{n,i} wrap(theta_hat - theta)^2 / s_i^2,   s_i = max(std_n(theta_i), 0.05 rad)
    E_A     = (d_A(A_hat, A*) / pi)^2
    E_q     = mean_n [d_q(q_bar_R, q_R_clean) / 1 rad]^2
    e       = E_theta + 0.1 E_A + 0.1 E_q
    reward  = clip(-log10(1e-6 + e), -4, 6) - lambda_C * min(C / C_ref, 10)

Failures (invalid / timeout / numerical) receive ``invalid_reward = -6`` with the failure reason retained. The
equivalence-aware track (best of the 24 proper signed permutations ``G``, with the truth regenerated as
``theta^G = E(w_S, G v_S)`` for the SAME ``G``) is reported separately and is never the primary reward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Any

import numpy as np

from rss_hpe import geometry as geo
from rss_hpe.records import CaseTruth, HPEResult

_GROUP = geo.signed_permutation_group()
_PERMUTATIONS = tuple(itertools.permutations(range(3)))


@dataclass(frozen=True)
class RewardConfig:
    source_scale_floor_rad: float = 0.05
    frame_weight: float = 0.1
    clean_observer_weight: float = 0.1
    log_floor: float = 1e-6
    reward_min: float = -4.0
    reward_max: float = 6.0
    cost_weight: float = 0.0
    cost_ref: float = 4000.0
    cost_cap: float = 10.0
    invalid_reward: float = -6.0
    rms_success_rad: float = 0.01
    frame_success_deg: float = 1.0
    range_floor_rad: float = 0.01  # range-NRMSE is undefined (NaN, counted) when a true source's range is below this
    track: str = "strict"  # which reward is returned as ``reward``: "strict" (physical labels) or "equivalence" (best signed permutation)

    def __post_init__(self) -> None:
        if self.track not in ("strict", "equivalence"):
            raise ValueError("reward.track must be 'strict' or 'equivalence'.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewardConfig":
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown reward keys: {sorted(unknown)}")
        return cls(**data)


@dataclass
class EvalRecord:
    reward: float  # the reward of ``RewardConfig.track``; both tracks are always stored below
    e_total: float
    e_theta: float
    e_frame: float
    e_clean_observer: float
    status: str
    failure_reason: str | None
    metrics: dict[str, float] = field(default_factory=dict)
    reward_strict: float = float("nan")
    reward_eq: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward, "reward_strict": self.reward_strict, "reward_eq": self.reward_eq, "e_total": self.e_total, "e_theta": self.e_theta, "e_frame": self.e_frame,
            "e_clean_observer": self.e_clean_observer, "status": self.status, "failure_reason": self.failure_reason,
            **{f"m_{k}": v for k, v in self.metrics.items()},
        }


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom < 1e-12 else float(abs(a @ b) / denom)


def _unwrapped_rmse(theta_hat: np.ndarray, theta: np.ndarray) -> np.ndarray:
    out = np.empty(3)
    for i in range(3):
        unwrapped = np.unwrap(theta_hat[:, i])
        shift = 2.0 * math.pi * round((theta[0, i] - unwrapped[0]) / (2.0 * math.pi))
        out[i] = float(np.sqrt(np.mean((unwrapped + shift - theta[:, i]) ** 2)))
    return out


def source_error_terms(theta_hat: np.ndarray, theta: np.ndarray, floor: float) -> tuple[float, np.ndarray, np.ndarray]:
    """``(E_theta, per-axis wrapped RMSE, per-axis scale s_i)`` with strict labels."""

    delta = geo.wrap_angle(theta_hat - theta)
    scale = np.maximum(np.std(theta, axis=0), floor)
    e_theta = float(np.mean(delta**2 / scale**2))
    return e_theta, np.sqrt(np.mean(delta**2, axis=0)), scale


def equivalence_aware(result: HPEResult, truth: CaseTruth, floor: float) -> dict[str, float]:
    """Best signed-permutation ``G`` of the 24-element group, scored with truth regenerated for the SAME ``G``."""

    q_s = geo.angles_to_quat(truth.theta_s)
    best = (math.inf, 0, math.inf, math.inf, math.inf, math.inf, math.inf)
    for index, g in enumerate(_GROUP):
        q_g = q_s.copy()
        q_g[:, 1:] = q_s[:, 1:] @ g.T  # v_s' = G v_s (row arrays)
        theta_g = geo.quat_to_angles(q_g)
        e_theta, rmse, _ = source_error_terms(result.theta_hat, theta_g, floor)
        d_a = geo.geodesic_distance(result.a_hat, g @ truth.a_true)
        score = e_theta + 0.1 * (d_a / math.pi) ** 2
        if score < best[0]:
            best = (score, index, float(rmse.mean()), d_a, e_theta, (d_a / math.pi) ** 2, float(rmse.max()))
    return {
        "eq_best_g_index": float(best[1]),
        "eq_rmse_mean": best[2],
        "eq_frame_deg": math.degrees(best[3]),
        "eq_e_theta_plus_frame": best[0],
        "eq_e_theta": best[4],
        "eq_e_frame": best[5],
        "eq_rmse_max": best[6],
    }


def evaluate_result(
    result: HPEResult,
    truth: CaseTruth,
    config: RewardConfig | None = None,
    *,
    with_equivalence: bool = True,
) -> EvalRecord:
    cfg = config or RewardConfig()
    cost_units = float(result.cost.get("work_units", 0.0))
    if not result.ok:
        return EvalRecord(
            cfg.invalid_reward, math.inf, math.inf, math.inf, math.inf, result.status, result.failure_reason,
            {"cost_units": cost_units, **{f"cost_{k}": float(v) for k, v in result.cost.items() if k.startswith("time_")}},
            reward_strict=cfg.invalid_reward, reward_eq=cfg.invalid_reward,
        )
    theta, theta_hat = truth.theta_s, result.theta_hat
    e_theta, rmse, scale = source_error_terms(theta_hat, theta, cfg.source_scale_floor_rad)
    d_a = geo.geodesic_distance(result.a_hat, truth.a_true)
    e_frame = (d_a / math.pi) ** 2
    d_q = geo.quat_distance(result.q_r_preprocessed, truth.q_r_clean)
    e_clean = float(np.mean(d_q**2))
    e_total = e_theta + cfg.frame_weight * e_frame + cfg.clean_observer_weight * e_clean
    reward = float(np.clip(-math.log10(cfg.log_floor + e_total), cfg.reward_min, cfg.reward_max))
    reward -= cfg.cost_weight * min(cost_units / cfg.cost_ref, cfg.cost_cap)

    span = np.ptp(theta, axis=0)
    valid_range = span >= cfg.range_floor_rad
    nrmse = np.where(valid_range, rmse / np.maximum(span, 1e-300), np.nan)
    corr = np.array([_abs_corr(theta_hat[:, i], theta[:, i]) for i in range(3)])
    corr_matrix = np.array([[_abs_corr(theta_hat[:, i], theta[:, j]) for j in range(3)] for i in range(3)])
    matched_corr = max(sum(corr_matrix[i, p[i]] for i in range(3)) for p in _PERMUTATIONS) / 3.0
    unwrapped = _unwrapped_rmse(theta_hat, theta)
    frame_deg = math.degrees(d_a)
    metrics: dict[str, float] = {
        "rmse_mean": float(rmse.mean()),
        **{f"rmse_axis{i}": float(rmse[i]) for i in range(3)},
        "rmse_unwrapped_mean": float(unwrapped.mean()),
        "nrmse_range_mean": float(np.nanmean(nrmse)) if valid_range.any() else float("nan"),
        "nrmse_range_valid_axes": float(valid_range.sum()),
        "abs_corr_strict_mean": float(corr.mean()),
        "abs_corr_matched_mean": float(matched_corr),
        "frame_geodesic_rad": float(d_a),
        "frame_geodesic_deg": frame_deg,
        "denoise_geodesic_mean_rad": float(d_q.mean()),
        "denoise_geodesic_rms_rad": float(np.sqrt(np.mean(d_q**2))),
        "cost_units": cost_units,
        "success": float(bool(rmse.max() <= cfg.rms_success_rad and frame_deg <= cfg.frame_success_deg)),
        "min_source_scale": float(scale.min()),
        **{f"cost_{k}": float(v) for k, v in result.cost.items() if k.startswith("time_")},
    }
    reward_eq = float("nan")
    if with_equivalence or cfg.track == "equivalence":
        eq = equivalence_aware(result, truth, cfg.source_scale_floor_rad)
        metrics.update(eq)
        e_eq = eq["eq_e_theta"] + cfg.frame_weight * eq["eq_e_frame"] + cfg.clean_observer_weight * e_clean
        reward_eq = float(np.clip(-math.log10(cfg.log_floor + e_eq), cfg.reward_min, cfg.reward_max))
        reward_eq -= cfg.cost_weight * min(cost_units / cfg.cost_ref, cfg.cost_cap)
        metrics["success_eq"] = float(bool(eq["eq_rmse_max"] <= cfg.rms_success_rad and eq["eq_frame_deg"] <= cfg.frame_success_deg))
    primary = reward if cfg.track == "strict" else reward_eq
    return EvalRecord(primary, e_total, e_theta, e_frame, e_clean, "success", None, metrics, reward_strict=reward, reward_eq=reward_eq)


def true_frame_result(q: np.ndarray, truth: CaseTruth, cost: dict[str, float] | None = None) -> HPEResult:
    """Oracle diagnostic: apply the TRUE frame to a quaternion sequence (clean => geometry check; noisy => corruption floor)."""

    theta_hat = geo.recover_source_angles(q, truth.a_true)
    return HPEResult(theta_hat, truth.a_true.copy(), np.asarray(q, dtype=np.float64), {"oracle": True}, dict(cost or {}), "success")
