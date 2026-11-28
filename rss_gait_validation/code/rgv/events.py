"""Gait events from the shank gyroscope (branch independent, detected once per bout on raw gyro).

The repository's existing segmentation (gait_analysis.segmentation) defines valley-to-valley cycles on RSS proxy
angles, not heel strikes, so it cannot provide the heel-strike-to-heel-strike interval of the optical template.
Declared detector (frozen before scoring; standard shank-gyro rule, Aminian 2002 / Salarian 2004 type):
  omega_sag = (C_nom omega_S) . e_Z_body  (deg/s; forward swing positive), zero-phase 2nd-order Butterworth 10 Hz
  mid-swing peaks: height >= max(min_peak_dps, peak_fraction * P99), distance >= min_stride_s
  heel strike (HS): first local minimum after the peak within hs_window_s that is < 0 (else window minimum)
  toe off (TO): minimum within to_window_s before the peak
  stride = HS_k -> HS_k+1 (ipsilateral), accepted if within [min_stride_s, max_stride_s], within +-25 % of the bout
  median stride and not within edge_s of either bout end.
Offline, non-causal filtering.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .io_inhouse import FS
from .register import c_nom


def sagittal_rate(gyro_dps: np.ndarray, sid: str) -> np.ndarray:
    w_body = gyro_dps @ c_nom(sid).T
    b, a = butter(2, 10.0 / (FS / 2))
    return filtfilt(b, a, w_body[:, 2])


def detect(gyro_dps: np.ndarray, sid: str, cfg: dict) -> dict:
    w = sagittal_rate(gyro_dps, sid)
    n = len(w)
    p99 = float(np.percentile(w, 99))
    height = max(float(cfg["min_peak_dps"]), float(cfg["peak_fraction"]) * p99)
    peaks, _ = find_peaks(w, height=height, distance=int(cfg["min_stride_s"] * FS))
    hs, to = [], []
    hw, tw = int(cfg["hs_window_s"] * FS), int(cfg["to_window_s"] * FS)
    for p in peaks:
        seg = w[p:min(n, p + hw)]
        if len(seg) < 3:
            continue
        mins = [i for i in range(1, len(seg) - 1) if seg[i] <= seg[i - 1] and seg[i] < seg[i + 1] and seg[i] < 0]
        h = p + (mins[0] if mins else int(np.argmin(seg)))
        if h >= n - 1:
            continue
        hs.append(h)
        s0 = max(0, p - tw)
        to.append(s0 + int(np.argmin(w[s0:p + 1])))
    return {"omega_sag": w, "peaks": np.asarray(peaks, int), "hs": np.asarray(hs, int), "to": np.asarray(to, int),
            "peak_height_threshold": height}


def strides(hs: np.ndarray, to: np.ndarray, n: int, cfg: dict) -> list[dict]:
    out = []
    edge = int(cfg["edge_s"] * FS)
    durs = np.diff(hs) / FS
    med = float(np.median(durs)) if len(durs) else float("nan")
    for k in range(len(hs) - 1):
        a, b = int(hs[k]), int(hs[k + 1])
        d = (b - a) / FS
        reasons = []
        if not (cfg["min_stride_s"] <= d <= cfg["max_stride_s"]):
            reasons.append("duration_out_of_range")
        if np.isfinite(med) and abs(d - med) > cfg["median_tolerance"] * med:
            reasons.append("duration_vs_median")
        if a < edge or b > n - 1 - edge:
            reasons.append("edge_zone")
        tos = [int(t) for t in to if a < t < b]
        to_frac = (tos[0] - a) / (b - a) if tos else float("nan")
        out.append({"hs_start": a, "hs_end": b, "duration_s": d, "toe_off": tos[0] if tos else -1,
                    "stance_fraction": to_frac, "accepted": not reasons, "reasons": ";".join(reasons)})
    return out
