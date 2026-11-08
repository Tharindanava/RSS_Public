"""Discrete-wavelet features of the four quaternion channels (design Sec. 5.4).

A documented DWT (default ``db4``, boundary mode ``symmetric``) of the mean-centred analysis view. The decomposition
depth is ``min(pywt.dwt_max_level(N, filter_len), 6)``; levels that the record is too short for are flagged
*unavailable* (value 0, mask False) rather than returned as NaN. Boundary extension only affects analysis
coefficients: no signal is reconstructed from them, so source time alignment is never touched.

Level ``j = 1`` is the finest scale (detail band ``[fs/4, fs/2]``), level ``j = 6`` the coarsest detail band. Per level
and channel: log10 mean detail energy per coefficient, sparsity (fraction of ``|d| < 0.05 max|d|``), maximum localised
energy ``max d^2 / sum d^2`` and ``log1p`` of the transient count (``|d| > 5 MAD``). Per channel: coarse log10 energy,
four signed coarse coefficients (rescaled by ``2^{-L/2}`` so they read in signal units) and the normalised entropy of
the energy distribution across levels.
"""

from __future__ import annotations

import numpy as np
import pywt

MAX_LEVEL = 6
N_COARSE_SIGNED = 4
SPARSITY_FRACTION = 0.05
TRANSIENT_MADS = 5.0
ENERGY_EPS = 1e-24
ENERGY_FLOOR = 1e-24  # detail energy per coefficient below which shape statistics are undefined

LEVEL_FEATURES: tuple[str, ...] = ("log_energy", "sparsity", "max_local_energy", "transients_log1p")
CHANNEL_FEATURES: tuple[str, ...] = (
    *(f"L{j}/{name}" for j in range(1, MAX_LEVEL + 1) for name in LEVEL_FEATURES),
    "coarse_log_energy",
    *(f"coarse_c{i}" for i in range(N_COARSE_SIGNED)),
    "level_entropy",
)


def wavelet_feature_names() -> tuple[str, ...]:
    return tuple(f"wavelet/q{c}/{name}" for c in range(4) for name in CHANNEL_FEATURES)


def valid_levels(n_samples: int, wavelet_name: str) -> int:
    """Number of decomposition levels the record supports (0 if the filter is longer than the record)."""

    filter_len = pywt.Wavelet(wavelet_name).dec_len
    return int(max(0, min(pywt.dwt_max_level(n_samples, filter_len), MAX_LEVEL)))


def wavelet_features(qc: np.ndarray, wavelet_name: str, boundary: str) -> tuple[np.ndarray, np.ndarray]:
    """Wavelet descriptors of the centred channels ``qc [N, 4]``; invalid levels are unavailable zeros."""

    n_feat = len(CHANNEL_FEATURES)
    vals = np.zeros((4, n_feat))
    avail = np.zeros((4, n_feat), dtype=bool)
    level = valid_levels(qc.shape[0], wavelet_name)
    if level < 1:
        return vals.reshape(-1), avail.reshape(-1)
    coeffs = pywt.wavedec(qc, wavelet_name, mode=boundary, level=level, axis=0)  # [cA_L, cD_L, ..., cD_1]
    n_level = len(LEVEL_FEATURES)
    energies = []
    for j in range(1, level + 1):
        d = coeffs[level - j + 1]  # [n_j, 4]
        sq = d * d
        total = sq.sum(axis=0)
        energies.append(total)
        mean_energy = total / d.shape[0]
        loud = mean_energy > ENERGY_FLOOR
        magnitude = np.abs(d)
        peak = magnitude.max(axis=0)
        sparsity = (magnitude < SPARSITY_FRACTION * peak).mean(axis=0)
        localised = sq.max(axis=0) / np.where(loud, total, 1.0)
        mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0)
        transients = np.log1p((magnitude > TRANSIENT_MADS * mad).sum(axis=0))
        base = (j - 1) * n_level
        vals[:, base] = np.log10(mean_energy + ENERGY_EPS)
        avail[:, base] = True
        vals[:, base + 1] = np.where(loud, sparsity, 0.0)
        vals[:, base + 2] = np.where(loud, localised, 0.0)
        vals[:, base + 3] = np.where(loud, transients, 0.0)
        avail[:, base + 1 : base + 4] = loud[:, None]
    coarse = coeffs[0]  # [n_c, 4]
    base = MAX_LEVEL * n_level
    energies.append((coarse * coarse).sum(axis=0))
    vals[:, base] = np.log10((coarse * coarse).mean(axis=0) + ENERGY_EPS)
    avail[:, base] = True
    if coarse.shape[0] >= N_COARSE_SIGNED:
        positions = np.floor(np.linspace(0, coarse.shape[0] - 1, N_COARSE_SIGNED) + 0.5).astype(int)
        vals[:, base + 1 : base + 1 + N_COARSE_SIGNED] = coarse[positions].T * 2.0 ** (-0.5 * level)
        avail[:, base + 1 : base + 1 + N_COARSE_SIGNED] = True
    e = np.stack(energies, axis=0)  # [L + 1, 4]
    e_total = e.sum(axis=0)
    loud = e_total > ENERGY_FLOOR
    p = e / np.where(loud, e_total, 1.0)
    entropy = -(p * np.log(p + ENERGY_EPS)).sum(axis=0) / np.log(level + 1)
    vals[:, base + 1 + N_COARSE_SIGNED] = np.where(loud, entropy, 0.0)
    avail[:, base + 1 + N_COARSE_SIGNED] = loud
    return vals.reshape(-1), avail.reshape(-1)
