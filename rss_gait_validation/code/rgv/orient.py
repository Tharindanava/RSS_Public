"""Common orientation stage: gyro integration (P1), orientation-domain SSA (P2/P3) and the existing SSA (P2g/P3g).

Both reuse the repository implementation unchanged:
  * ``rss.realdata_pipeline._integrate_gyro``: deg/s -> rad/s, non-finite repair by linear interpolation,
    componentwise cumulative integral c(t) = sum(omega) dt  ("integrated raw IMU signal" of the plan)
  * ``rss.ssa_preprocessing.apply_ssa_preprocessing``: per-channel SSA on c(t), window L = 2 fs, drift
    components (< 2 zero crossings or < 2 turning points) removed, no rank truncation (repo defaults)
  * ``rss.model.integrated_body_angles_to_quaternions``: orientation from the (filtered) channel increments by
    right-multiplied quaternion exponentials, q_k = q_{k-1} (x) exp(dc_k / 2)   (protocol eq. 4)

The existing SSA acts on the componentwise integrated body-rate channels, which are NOT an orientation: under
coning they trend even when the orientation is bounded, and removing that trend injects drift on re-integration
(found in the pilot: thigh 3.2 bounded within 36 deg raw, up to 164 deg after the existing SSA).  The protocol's
manifold-aware fallback is therefore the PRIMARY SSA (P2/P3) and the existing SSA is retained as the separately
labelled sensitivity branch (P2g/P3g):
  orientation-domain SSA: q0 = Karcher mean of the bout's integrated orientation; r(t) = Log(q0^-1 q(t)) (full
  rotation vectors); multichannel SSA (vertically stacked trajectory matrices, window L = 2 fs = repository default);
  each eigentriple classified with the repository drift rule (< 2 zero crossings or < 2 turning points of its
  dominant-channel reconstruction, repository tolerances); drift eigentriples removed, all others kept (no rank
  truncation, as the repository default); q~(t) = q0 Exp(r~(t)).  Single chart; guard: max |r| <= 160 deg.
All orientations are finally re-referenced to the bout start, Delta R_S(t) = q(t0)^-1 q(t).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import rot
from .io_inhouse import FS, sensor_arrays
from .register import ACCEL_SIGN


@dataclass
class SensorStreams:
    sid: str
    c_raw: np.ndarray        # (3, T) cumulative body-rate integral, rad (RSS input, no SSA)
    c_ssa: np.ndarray        # (3, T) integrated body angles of q_ssa (RSS input, orientation-domain SSA)
    c_gssa: np.ndarray       # (3, T) existing SSA drift-corrected channels (RSS input, sensitivity)
    q_p1: np.ndarray         # (T, 4) Delta R_S, no SSA
    q_ssa: np.ndarray        # (T, 4) Delta R_S, orientation-domain SSA (primary)
    q_gssa: np.ndarray       # (T, 4) Delta R_S, existing gyro-integral-domain SSA (sensitivity)
    acc: np.ndarray          # (T, 3) raw accelerometer, m/s^2
    gyro_dps: np.ndarray     # (T, 3) raw gyro (repaired), deg/s
    repaired_rows: int
    ssa_diag: dict


def integrate(df: pd.DataFrame, device: str) -> tuple[np.ndarray, int]:
    from rss.realdata_pipeline import _integrate_gyro

    c, repaired = _integrate_gyro(df, device, sample_rate_hz=FS, csv_path="<bout>")
    return np.asarray(c, float), len(repaired)


def quats_from_channels(c: np.ndarray) -> np.ndarray:
    from rss.model import integrated_body_angles_to_quaternions

    return rot.qcontinuous(integrated_body_angles_to_quaternions(c))


def ssa_filter(c: np.ndarray, settings: dict) -> tuple[np.ndarray, dict]:
    from rss.ssa_preprocessing import apply_ssa_preprocessing

    out = np.zeros_like(c)
    diag = {"window_length": None, "drift_components": [], "removed_drift_range_deg": [], "removed_drift_rms_deg": []}
    for k in range(3):
        r = apply_ssa_preprocessing(
            c[k], sample_rate_hz=FS,
            requested_window_length=settings.get("window_length"),
            requested_reconstruction_components=settings.get("reconstruction_components"),
            drift_zero_crossing_limit=int(settings.get("drift_zero_crossing_limit", 2)),
            drift_turning_point_limit=int(settings.get("drift_turning_point_limit", 2)),
        )
        out[k] = r.cleaned_signal
        diag["window_length"] = r.window_length
        diag["drift_components"].append(int(sum(1 for s in r.component_summaries if s.classification == "drift")))
        rd = np.degrees(r.removed_drift_signal)
        diag["removed_drift_range_deg"].append(float(np.ptp(rd)))
        diag["removed_drift_rms_deg"].append(float(np.sqrt(np.mean(rd ** 2))))
    return out, diag


def karcher_mean(q: np.ndarray, iters: int = 50) -> np.ndarray:
    q0 = rot.qnormalize(q[len(q) // 2])
    for _ in range(iters):
        v = rot.log_map_series(rot.qmul(rot.qconj(q0)[None, :], q)).mean(axis=0)
        q0 = rot.qnormalize(rot.qmul(q0, rot.R_to_q(rot.rotvec_to_R(v))))
        if np.linalg.norm(v) < 1e-10:
            break
    return q0


def mssa_drift_removal(r: np.ndarray, L: int, zc_limit: int, tp_limit: int, eps: float = 1e-12) -> tuple[np.ndarray, dict]:
    """Multichannel SSA of (T, 3) rotation vectors; removes eigentriples classified as drift by the repository rule."""

    from scipy.signal import fftconvolve
    from rss.ssa_preprocessing import _count_turning_points, _count_zero_crossings, _is_drift_component, _scale_tolerance

    T = len(r)
    L = int(min(max(2, L), T // 2))
    K = T - L + 1
    X = np.vstack([np.lib.stride_tricks.sliding_window_view(r[:, k], L).T for k in range(3)])  # (3L, K)
    w, U = np.linalg.eigh(X @ X.T)
    order = np.argsort(w)[::-1]
    w, U = np.clip(w[order], 0, None), U[:, order]
    counts = np.convolve(np.ones(L), np.ones(K))
    total = max(float(w.sum()), eps)
    drift = np.zeros_like(r)
    n_drift, shares = 0, []
    for i in range(len(w)):
        if w[i] <= eps or w[i] / total < 1e-10:
            break  # remaining eigentriples are numerically null (noise; kept)
        u = U[:, i]
        v = (X.T @ u) / np.sqrt(w[i])
        comp = np.stack([np.sqrt(w[i]) * fftconvolve(u[k * L:(k + 1) * L], v) / counts for k in range(3)], axis=1)
        k_dom = int(np.argmax(np.sum(comp ** 2, axis=0)))
        x = comp[:, k_dom]
        zc = _count_zero_crossings(x, tolerance=_scale_tolerance(x, eps))
        tp = _count_turning_points(x, tolerance=_scale_tolerance(np.diff(x), eps))
        if _is_drift_component(zero_crossings=zc, turning_points=tp, zero_crossing_limit=zc_limit, turning_point_limit=tp_limit):
            drift += comp
            n_drift += 1
            shares.append(100 * w[i] / total)
    return r - drift, {"window_length": L, "n_drift_eigentriples": n_drift, "drift_variance_share_pct": float(sum(shares)),
                       "removed_drift_range_deg": np.degrees(np.ptp(drift, axis=0)).tolist()}


def orientation_ssa(q: np.ndarray, settings: dict) -> tuple[np.ndarray, dict]:
    q0 = karcher_mean(q)
    r = rot.log_map_series(rot.qmul(rot.qconj(q0)[None, :], q))
    rmax = float(np.degrees(np.max(np.linalg.norm(r, axis=1))))
    L = settings.get("window_length") or int(round(2.0 * FS))
    r_f, d = mssa_drift_removal(r, L, int(settings.get("drift_zero_crossing_limit", 2)),
                                int(settings.get("drift_turning_point_limit", 2)))
    d["chart_max_angle_deg"] = rmax
    d["chart_guard_ok"] = rmax <= float(settings.get("chart_guard_deg", 160.0))
    qf = rot.qmul(q0[None, :], rot.R_to_q(rot.rotvec_to_R(r_f)))
    qf = rot.qmul(rot.qconj(qf[0])[None, :], qf)  # re-reference to the bout start
    return rot.qcontinuous(rot.qnormalize(qf)), d


def process_sensor(df: pd.DataFrame, sid: str, device: str, ssa_settings: dict) -> SensorStreams:
    from rss.model import quaternions_to_integrated_body_angles

    acc, gyr = sensor_arrays(df, device)
    c, nrep = integrate(df, device)
    q1 = quats_from_channels(c)
    q2, d_o = orientation_ssa(q1, ssa_settings)
    c2 = quaternions_to_integrated_body_angles(q2)
    c_g, d_g = ssa_filter(c, ssa_settings)
    qg = quats_from_channels(c_g)
    qg = rot.qcontinuous(rot.qmul(rot.qconj(qg[0])[None, :], qg))
    diag = {"orientation_ssa": d_o, "existing_ssa": d_g}
    for name, qq in (("ssa", q2), ("gssa", qg)):
        ang = rot.q_angle_deg(q1, qq)
        diag[f"p1_vs_{name}_orientation_deg_median"] = float(np.median(ang))
        diag[f"p1_vs_{name}_orientation_deg_max"] = float(np.max(ang))
        exc = np.degrees(np.linalg.norm(rot.log_map_series(qq), axis=1))
        diag[f"{name}_angle_from_start_p95_deg"] = float(np.percentile(exc, 95))
    diag["p1_angle_from_start_p95_deg"] = float(np.percentile(np.degrees(np.linalg.norm(rot.log_map_series(q1), axis=1)), 95))
    # cadence preservation: dominant frequency of the body-rate magnitude before/after each SSA
    for name, cc in (("raw", c), ("ssa", c2), ("gssa", c_g)):
        diag[f"dominant_freq_{name}_hz"] = _dominant_freq(np.linalg.norm(np.diff(cc, axis=1), axis=0) * FS)
    g = np.nan_to_num(gyr)
    return SensorStreams(sid, c, c2, c_g, q1, q2, qg, np.nan_to_num(acc), g, nrep, diag)


def _dominant_freq(x: np.ndarray) -> float:
    x = np.asarray(x, float) - np.mean(x)
    if len(x) < 64:
        return float("nan")
    f = np.fft.rfftfreq(len(x), 1 / FS)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    band = (f >= 0.3) & (f <= 5.0)
    return float(f[band][np.argmax(p[band])])


def up_vector_at_start(q_rel: np.ndarray, acc: np.ndarray, window_s: float) -> np.ndarray:
    """Gravity 'up' direction expressed in the sensor frame at the bout start (t0).

    up_S(t0) ~ mean_t Delta R_S(t) (ACCEL_SIGN * a_S(t)) over [t0, t0 + window]; linear accelerations average out
    over whole gait cycles.  Uses the branch's own Delta R_S (same procedure in every branch)."""

    n = int(min(len(acc), max(10, round(window_s * FS))))
    R = rot.q_to_R(q_rel[:n])
    v = np.einsum("tij,tj->ti", R, ACCEL_SIGN * acc[:n]).mean(axis=0)
    return v / np.linalg.norm(v)


def walking_mean_up(acc: np.ndarray) -> np.ndarray:
    m = ACCEL_SIGN * np.nanmean(acc, axis=0)
    return m / np.linalg.norm(m)


def stance_up(acc: np.ndarray, gyro_dps: np.ndarray, max_rate_dps: float = 30.0, acc_tol: float = 1.5) -> tuple[np.ndarray | None, int]:
    """Up direction from quiet samples (low rate, |a| ~ g), e.g. flat-foot stance."""

    sel = (np.linalg.norm(gyro_dps, axis=1) < max_rate_dps) & (np.abs(np.linalg.norm(acc, axis=1) - 9.80665) < acc_tol)
    if sel.sum() < 20:
        return None, int(sel.sum())
    m = ACCEL_SIGN * np.median(acc[sel], axis=0)
    return m / np.linalg.norm(m), int(sel.sum())


def swing_sign(gyro_dps: np.ndarray, axis: int = 2, top_pct: float = 95.0) -> float:
    g = gyro_dps[:, axis]
    thr = np.nanpercentile(np.abs(g), top_pct)
    return float(np.sign(np.nanmedian(g[np.abs(g) >= thr])))


def rotvec_excitation(q_rel: np.ndarray, C: np.ndarray) -> list[float]:
    """Eigenvalues (deg^2) of the covariance of rotation vectors of C Delta R_S C^T (diagnostic only)."""

    v = rot.log_map_series(q_rel) @ C.T
    v = np.degrees(v - v.mean(axis=0))
    return sorted(np.linalg.eigvalsh(np.cov(v.T)).tolist(), reverse=True)
