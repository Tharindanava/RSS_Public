"""RSS fitting (existing implementation, unchanged) and the RSS-to-mounting adapter (protocol page 6).

Input to RSS: the SSA-filtered calibration bout in NOMINAL-BODY coordinates, eq. (2):
    Delta R_nom = C_nom Delta R_S C_nom^T   <=>   channels  C_nom c_ssa(t)
(a proper basis change commutes with the right-multiplied exponential integration used by the
'integrated_body_rotation' observer model, so feeding C_nom c(t) is exactly q(Delta R_nom)).
RSS returns ``recovery_matrix`` A with source coefficients = A v (v = vector part of q(Delta R_nom)); its rows are the
source axes in nominal-body coordinates, i.e. A maps nominal-body coordinates to source coordinates U as defined in
the protocol (verified numerically in checks/adapter_checks.json -- no transpose needed).
Mounting estimate:  C_hat = P A C_nom   (P = R_BU, a proper signed permutation chosen by assign.py).
"""

from __future__ import annotations

import time

import numpy as np

from . import rot


def rss_config(settings: dict, init_rotvec=(0.0, 0.0, 0.0)):
    from rss.solver import RSSConfig

    return RSSConfig(
        loss_type=settings["loss_type"],
        lags=tuple(settings["lags"]),
        epochs=int(settings["epochs"]),
        optimizer=settings["optimizer"],
        learning_rate=float(settings["learning_rate"]),
        learning_rate_end=float(settings["learning_rate_end"]),
        matrix_parameterization=settings["matrix_parameterization"],
        observer_signal_model=settings["observer_signal_model"],
        initial_rotation_vector=tuple(float(x) for x in init_rotvec),
        device="cpu",
    )


def restart_inits(n: int, seed: int) -> list[np.ndarray]:
    """Restart 0 = identity (the existing default initialisation); restarts k >= 1 = Haar-random rotation seeded
    with seed + k (deterministic seed offsets)."""

    out = [np.zeros(3)]
    for k in range(1, n):
        out.append(rot.R_to_rotvec(rot.random_rotation(seed + k)))
    return out


def fit_restarts(channels_nom: np.ndarray, settings: dict, n_restarts: int, seed: int) -> list[dict]:
    from rss.solver import fit_rss

    rows = []
    for k, rv in enumerate(restart_inits(n_restarts, seed)):
        t0 = time.perf_counter()
        res = fit_rss(channels_nom, rss_config(settings, rv), sample_interval_seconds=1.0 / 100.0)
        dt = time.perf_counter() - t0
        A = np.asarray(res.recovery_matrix, float)
        proper, orth, det = rot.is_proper_rotation(A, 1e-6)
        hist = res.loss_history
        last = [h.get("total_loss", h.get("loss")) for h in hist[-20:]] if hist else []
        last = [float(x) for x in last if x is not None]
        conv = bool(last) and (max(last) - min(last)) <= 1e-4 * max(abs(np.mean(last)), 1e-12)
        rows.append({"restart": k, "seed": int(seed + k) if k else None, "init_rotvec": rv.tolist(),
                     "A": A.tolist(), "best_loss": float(res.best_loss), "initial_loss": float(res.initial_loss),
                     "terminal_loss": float(res.terminal_loss), "best_epoch": int(res.best_epoch),
                     "stop_reason": str(res.stop_reason), "converged_flag": conv, "runtime_s": dt,
                     "proper": proper, "orthogonality_error": orth, "det": det,
                     "source_angles": np.asarray(res.source_angles, float)})
    return rows


def select(rows: list[dict]) -> int:
    """Restart with the minimum RSS objective (ties -> lowest restart index)."""

    losses = np.array([r["best_loss"] for r in rows])
    return int(np.flatnonzero(losses <= losses.min() + 1e-15)[0])


def spread_deg(rows: list[dict], best: int) -> list[float]:
    """Geodesic distance of every restart's A to the selected A, minimised over the 24 signed permutations
    (the correlation objective is invariant to source order/sign)."""

    Ab = np.asarray(rows[best]["A"])
    perms = rot.proper_signed_permutations()
    out = []
    for r in rows:
        A = np.asarray(r["A"])
        out.append(float(min(rot.geodesic_deg(P @ A, Ab) for P in perms)))
    return out


def c_hat(P: np.ndarray, A: np.ndarray, C_nom: np.ndarray) -> np.ndarray:
    return P @ A @ C_nom
