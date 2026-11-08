"""Baselines, paired comparisons, parent-group bootstrap and reports (design Sec. 14).

Every method is reduced to one number per case and metric (averaged over the SAME predetermined solver seeds) so methods
are paired. Portfolio-based methods are scored by LOOKUP in the bank archive (every valid portfolio entry evaluated on
every case with identical seeds); methods outside the bank (legacy defaults, manuscript PSO, hybrid policy) are evaluated
with new, equally seeded runs. Uncertainty is a bootstrap over PARENT groups, never over noise/frame variants of one
parent. A truth-assisted oracle is always labelled as an oracle, never as a deployable comparator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from rss_hpe.archive import Archive
from rss_hpe.portfolio import PortfolioEntry
from rss_hpe.records import HPEConfig, SSASpec

METRICS = ("reward", "reward_strict", "reward_eq", "rmse", "success", "success_eq", "frame_deg", "fail", "work", "seconds", "corr_strict", "eq_rmse", "eq_frame_deg")
_ROW_KEYS = {
    "reward": "reward", "rmse": "m_rmse_mean", "success": "m_success", "frame_deg": "m_frame_geodesic_deg", "work": "c_work_units",
    "corr_strict": "m_abs_corr_strict_mean", "eq_rmse": "m_eq_rmse_mean", "eq_frame_deg": "m_eq_frame_deg",
}
FAILURE_REWARD = -6.0


def _clip_reward(e: float) -> float:
    return float(np.clip(-math.log10(1e-6 + e), -4.0, 6.0))


def reward_tracks(row: Mapping[str, Any]) -> tuple[float, float]:
    """``(strict, equivalence)`` rewards of a row. Rows written before the dual-track change hold only the strict reward as
    ``reward``; their equivalence reward is derived from the stored best-signed-permutation error ``eq_e_theta_plus_frame``
    (= E_theta^G + 0.1 E_A^G) and the clean-observer error, with exactly the formula of ``rewards.evaluate_result``."""

    if row.get("status", "success") != "success":
        return FAILURE_REWARD, FAILURE_REWARD
    strict = float(row.get("reward_strict", row["reward"]))
    eq = row.get("reward_eq")
    if eq is None or not np.isfinite(float(eq)):
        base, clean = row.get("m_eq_e_theta_plus_frame"), row.get("e_clean_observer")
        eq = _clip_reward(float(base) + 0.1 * float(clean)) if base is not None and clean is not None else float("nan")
    return strict, float(eq)


def row_metrics(row: Mapping[str, Any], track: str = "strict") -> dict[str, float]:
    ok = row.get("status", "success") == "success"
    out = {name: float(row.get(key, np.nan)) if ok else np.nan for name, key in _ROW_KEYS.items()}
    strict, eq = reward_tracks(row)
    out["reward_strict"], out["reward_eq"] = strict, eq
    out["reward"] = strict if track == "strict" else eq
    out["fail"] = 0.0 if ok else 1.0
    out["work"] = float(row.get("c_work_units", 0.0) or 0.0)
    out["seconds"] = float(row.get("c_time_solver", 0.0) or 0.0) + float(row.get("c_time_preprocess", 0.0) or 0.0)
    out["success_eq"] = float("nan")
    if ok:
        se = row.get("m_success_eq")
        out["success_eq"] = float(se) if se is not None else float(bool(row.get("m_eq_rmse_mean", np.inf) <= 0.01 and row.get("m_eq_frame_deg", np.inf) <= 1.0))
    return out


@dataclass
class PerCase:
    """One value per case and metric for one method (NaN where a metric is undefined, e.g. RMSE of a failed run)."""

    case_ids: list[str]
    values: dict[str, np.ndarray]

    @classmethod
    def empty(cls, case_ids: Sequence[str]) -> "PerCase":
        return cls(list(case_ids), {m: np.full(len(case_ids), np.nan) for m in METRICS})


def per_case_from_rows(rows: Sequence[Mapping[str, Any]], case_ids: Sequence[str], track: str = "strict") -> PerCase:
    index = {c: i for i, c in enumerate(case_ids)}
    acc: dict[int, list[dict[str, float]]] = {}
    for row in rows:
        i = index.get(row["case_id"])
        if i is not None:
            acc.setdefault(i, []).append(row_metrics(row, track))
    out = PerCase.empty(case_ids)
    for i, items in acc.items():
        for m in METRICS:
            vals = np.asarray([it[m] for it in items], dtype=float)
            out.values[m][i] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        out.values["fail"][i] = float(np.mean([it["fail"] for it in items]))
    return out


# --------------------------------------------------------------------------------------------------------------------
# bank: every portfolio entry on every case (paired seeds)
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class BankTable:
    case_ids: list[str]
    entries: list[str]
    metrics: dict[str, np.ndarray]  # each [C, K], NaN where the entry is invalid for the case / not evaluated
    n_runs: np.ndarray  # [C, K]

    @property
    def reward(self) -> np.ndarray:
        return self.metrics["reward"]

    def valid(self) -> np.ndarray:
        return np.isfinite(self.reward)

    def gather(self, choice: np.ndarray) -> PerCase:
        """Metrics of the entry chosen for each case (choice < 0 or invalid => failure reward)."""

        c = np.arange(len(self.case_ids))
        out = PerCase.empty(self.case_ids)
        ok = (choice >= 0) & self.valid()[c, np.clip(choice, 0, None)]
        for m in METRICS:
            vals = self.metrics[m][c, np.clip(choice, 0, None)]
            out.values[m] = np.where(ok, vals, np.nan)
        for m in ("reward", "reward_strict", "reward_eq"):
            out.values[m] = np.where(ok, out.values[m], FAILURE_REWARD)
        out.values["fail"] = np.where(ok, out.values["fail"], 1.0)
        return out


def build_bank(archive: Archive, case_ids: Sequence[str], entries: Sequence[PortfolioEntry], *, tag: str, seed_slots: Sequence[int] | None = None, track: str = "strict") -> BankTable:
    index = {c: i for i, c in enumerate(case_ids)}
    ename = {e.name: j for j, e in enumerate(entries)}
    acc: dict[tuple[int, int], list[dict[str, float]]] = {}
    for row in archive.rows():
        if row.get("tag") != tag:
            continue
        i, j = index.get(row["case_id"]), ename.get(row.get("entry"))
        if i is None or j is None:
            continue
        if seed_slots is not None and row.get("seed_slot") not in seed_slots:
            continue
        acc.setdefault((i, j), []).append(row_metrics(row, track))
    shape = (len(case_ids), len(entries))
    metrics = {m: np.full(shape, np.nan) for m in METRICS}
    runs = np.zeros(shape, dtype=int)
    for (i, j), items in acc.items():
        runs[i, j] = len(items)
        for m in METRICS:
            vals = np.asarray([it[m] for it in items], dtype=float)
            metrics[m][i, j] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        metrics["fail"][i, j] = float(np.mean([it["fail"] for it in items]))
    return BankTable([*case_ids], [e.name for e in entries], metrics, runs)


def tuned_fixed_choice(train_bank: BankTable, mask: np.ndarray) -> tuple[int, np.ndarray]:
    """The single globally best portfolio entry on TRAINING cases (invalid entries count as failures, -6)."""

    reward = np.where(np.isfinite(train_bank.reward), train_bank.reward, FAILURE_REWARD)[mask]
    scores = reward.mean(axis=0)
    return int(np.argmax(scores)), scores


def oracle_choice(bank: BankTable) -> np.ndarray:
    """Truth-assisted finite-bank oracle: the entry with the best mean reward per case (ORACLE, not deployable)."""

    r = np.where(bank.valid(), bank.reward, -np.inf)
    return np.argmax(r, axis=1)


# --------------------------------------------------------------------------------------------------------------------
# uncertainty
# --------------------------------------------------------------------------------------------------------------------
def bootstrap_groups(values: np.ndarray, groups: np.ndarray, *, n: int = 2000, seed: int = 0, stat: Callable[[np.ndarray], float] = np.nanmean) -> tuple[float, float, float]:
    """Point estimate and 95 % CI of ``stat`` with PARENT groups resampled (variants of one parent move together)."""

    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    point = float(stat(values)) if np.isfinite(values).any() else float("nan")
    draws = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        v = values[idx]
        draws[b] = float(stat(v)) if np.isfinite(v).any() else np.nan
    lo, hi = np.nanpercentile(draws, [2.5, 97.5]) if np.isfinite(draws).any() else (np.nan, np.nan)
    return point, float(lo), float(hi)


def summarize(pc: PerCase, mask: np.ndarray, groups: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {"n_cases": int(mask.sum())}
    if not mask.any():
        return out
    g = groups[mask]
    for m in ("reward", "reward_strict", "reward_eq", "success", "success_eq", "fail", "frame_deg", "eq_frame_deg", "rmse", "work", "seconds", "corr_strict"):
        v = pc.values[m][mask]
        mean, lo, hi = bootstrap_groups(v, g, n=n_boot, seed=seed)
        out[m] = mean
        out[f"{m}_ci"] = [lo, hi]
    out["rmse_median"] = float(np.nanmedian(pc.values["rmse"][mask])) if np.isfinite(pc.values["rmse"][mask]).any() else float("nan")
    out["reward_median"] = float(np.nanmedian(pc.values["reward"][mask]))
    out["reward_p10"] = float(np.nanpercentile(pc.values["reward"][mask], 10))
    out["eq_rmse_median"] = float(np.nanmedian(pc.values["eq_rmse"][mask])) if np.isfinite(pc.values["eq_rmse"][mask]).any() else float("nan")
    out["eq_frame_deg_median"] = float(np.nanmedian(pc.values["eq_frame_deg"][mask])) if np.isfinite(pc.values["eq_frame_deg"][mask]).any() else float("nan")
    return out


def paired_difference(a: PerCase, b: PerCase, mask: np.ndarray, groups: np.ndarray, *, metric: str = "reward", n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """``a - b`` per case over ``mask`` with a parent-group bootstrap CI and the fraction of cases where ``a`` wins."""

    d = (a.values[metric] - b.values[metric])[mask]
    mean, lo, hi = bootstrap_groups(d, groups[mask], n=n_boot, seed=seed)
    return {"mean_diff": mean, "ci_low": lo, "ci_high": hi, "win_rate": float(np.nanmean(d > 0)), "tie_rate": float(np.nanmean(d == 0)), "n": int(mask.sum())}


# --------------------------------------------------------------------------------------------------------------------
# non-bank methods: configurations to run on every case
# --------------------------------------------------------------------------------------------------------------------
def legacy_default_config(epochs: int = 200) -> HPEConfig:
    """The repository's existing defaults through the legacy backend: Adam, 200 epochs, lr 0.1 -> 1e-5, identity start, no SSA.

    ``epochs`` stretches the SAME schedule to a larger budget (``(3 epochs + 1)`` work units) for equal-budget comparisons."""

    from rss_hpe.runner import legacy_work_units

    params = {"lr": 0.1, "lr_end": 1e-5, "epochs": int(epochs)}
    return HPEConfig(SSASpec(False), (0.0, 0.0, 0.0), "adam", params, "legacy_corr", legacy_work_units("adam", params), backend="legacy", restarts=1)


def manuscript_pso_config() -> HPEConfig:
    """The manuscript's PSO row: 80 particles, 1000 iterations, w=0.9, c1=c2=1.5, identity A0, seed from the harness.

    The position-step scale (1.0) is an inference (see docs/hpe/CONVENTIONS.md): the legacy solver damps steps by 0.1 -> 1e-5.
    """

    from rss_hpe.runner import legacy_work_units

    params = {"particles": 80, "inertia": 0.9, "c1": 1.5, "c2": 1.5, "epochs": 1000, "lr": 1.0, "lr_end": 1.0}
    return HPEConfig(SSASpec(False), (0.0, 0.0, 0.0), "pso", params, "legacy_corr", legacy_work_units("pso", params), backend="legacy")


def reference_methods_table(per_method: Mapping[str, PerCase], mask: np.ndarray, groups: np.ndarray, *, n_boot: int, baseline: str | None) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for name, pc in per_method.items():
        table[name] = summarize(pc, mask, groups, n_boot=n_boot)
        if baseline is not None and name != baseline and baseline in per_method:
            table[name]["vs_" + baseline] = paired_difference(pc, per_method[baseline], mask, groups, n_boot=n_boot)
    return table
