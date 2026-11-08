"""Least-squares Chebyshev features of the four quaternion channels (design Sec. 5.3).

Sample times are mapped affinely to ``u in [-1, 1]`` and ``y(u) ~ sum_k c_k T_k(u)`` is fitted by linear least squares
(``chebvander`` + ``lstsq``) at the *actual* observation times. Uniform samples are not Chebyshev nodes, so a DCT of
the samples is not this fit. Fitting the mean-centred view only changes ``c_0`` (a constant lies in the basis), which
is why ``c_0`` here is the centred value and the original mean is kept in the geometry group. A fitted trend is a
descriptor of low-order shape; it must not be read as sensor bias.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as cheb

N_SIGNED = 8
LOG_EPS = 1e-12  # floor inside log10|c_k|
ENERGY_EPS = 1e-24
ENERGY_FLOOR = 1e-20  # total (centred) variance below which R^2 / ratios are undefined

CHANNEL_FEATURES: tuple[str, ...] = (
    *(f"c{k}" for k in range(N_SIGNED)),
    "decay_slope",  # slope of log10|c_k| over k = 1..degree (decades per degree)
    "even_odd_log10",  # log10 of even-degree (k >= 2) over odd-degree coefficient energy
    "resid_log10",  # log10 mean squared fit residual
    "r2",  # coefficient of determination of the fit
)


def chebyshev_feature_names() -> tuple[str, ...]:
    return tuple(f"chebyshev/q{c}/{name}" for c in range(4) for name in CHANNEL_FEATURES)


def unit_interval(t: np.ndarray) -> np.ndarray:
    """Affine map of sample times onto ``[-1, 1]``."""

    t = np.asarray(t, dtype=np.float64)
    span = float(t[-1] - t[0])
    return 2.0 * (t - t[0]) / span - 1.0


def effective_degree(n_samples: int, degree: int) -> int:
    """Largest degree the record supports: at least two samples per coefficient."""

    return int(max(1, min(degree, n_samples // 2 - 1)))


def chebyshev_fit(t: np.ndarray, y: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares Chebyshev coefficients ``[degree + 1, C]`` and residuals ``[N, C]`` of ``y [N, C]``."""

    u = unit_interval(t)
    design = cheb.chebvander(u, degree)
    y2 = np.asarray(y, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(design, y2.reshape(y2.shape[0], -1), rcond=None)
    residual = y2.reshape(y2.shape[0], -1) - design @ coef
    return coef.reshape((degree + 1,) + y2.shape[1:]), residual.reshape(y2.shape)


def chebyshev_features(t: np.ndarray, qc: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel Chebyshev descriptors of the centred channels ``qc [N, 4]``."""

    n = qc.shape[0]
    n_feat = len(CHANNEL_FEATURES)
    vals = np.zeros((4, n_feat))
    avail = np.zeros((4, n_feat), dtype=bool)
    d = effective_degree(n, degree)
    coef, residual = chebyshev_fit(t, qc, d)  # [d + 1, 4]
    k_signed = min(N_SIGNED, d + 1)
    vals[:, :k_signed] = coef[:k_signed].T
    avail[:, :k_signed] = True
    sstot = np.sum(qc**2, axis=0)
    ssres = np.sum(residual**2, axis=0)
    loud = sstot / n > ENERGY_FLOOR
    if d >= 3:
        k = np.arange(1, d + 1, dtype=np.float64)
        logs = np.log10(np.abs(coef[1:]) + LOG_EPS)  # [d, 4]
        kc = k - k.mean()
        slope = (kc[:, None] * (logs - logs.mean(axis=0))).sum(axis=0) / np.sum(kc**2)
        vals[:, N_SIGNED] = np.where(loud, slope, 0.0)
        avail[:, N_SIGNED] = loud
    even = np.sum(coef[2::2] ** 2, axis=0) if d >= 2 else np.zeros(4)
    odd = np.sum(coef[1::2] ** 2, axis=0)
    ratio_ok = loud & ((even + odd) > ENERGY_FLOOR)
    vals[:, N_SIGNED + 1] = np.where(ratio_ok, np.log10((even + ENERGY_EPS) / (odd + ENERGY_EPS)), 0.0)
    avail[:, N_SIGNED + 1] = ratio_ok
    vals[:, N_SIGNED + 2] = np.log10(ssres / n + ENERGY_EPS)
    avail[:, N_SIGNED + 2] = True
    vals[:, N_SIGNED + 3] = np.where(loud, 1.0 - ssres / np.where(loud, sstot, 1.0), 0.0)
    avail[:, N_SIGNED + 3] = loud
    return vals.reshape(-1), avail.reshape(-1)

