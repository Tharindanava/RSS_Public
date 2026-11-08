"""Delay-coordinate Koopman / EDMD descriptors of the vector part (design Sec. 5.6; optional, default OFF).

State ``z_n = [v_n, v_{n-d}, v_{n-2d}]`` (``v`` = vector part of the sign-coherent quaternion, mean/scale normalised
from the fit window only) with the delay ``d = max(1, floor(delay_s * fs + 0.5))`` fixed by a *declared duration*. Rows
``Psi_X = psi(z_n)`` and ``Psi_Y = psi(z_{n+1})`` of adjacent samples inside ONE record give the ridge EDMD matrix

    K = (Psi_X^T Psi_X + gamma D)^{-1} Psi_X^T Psi_Y        (a linear solve; row-vector convention psi(z_{n+1}) ~ psi(z_n) K)

with ``gamma = ridge * trace(Psi_X^T Psi_X) / m`` and ``D`` the identity that leaves a constant dictionary term
unpenalised. ``K`` is fitted on the first ~70 % of the valid transitions and scored on the last ~30 % after a buffer of
``2d + 1`` transitions, so no held-out state shares a sample with any fit transition. ``delay_transition_indices``
refuses to build a transition across a record boundary.

The 9-D linear delay dictionary is a finite projected approximation: ``z_{n+1}`` contains ``v_{n+1-d}`` which is not a
component of ``z_n``, so the fit is a least-squares interpolation (accurate for oversampled smooth motion). For noisy,
nonautonomous or poorly observed motion the estimated spectrum is a descriptor, not an identified dynamical system.
Short or silent records return a safe finite descriptor with every entry flagged unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

N_LAGS = 2  # delay horizon is N_LAGS * d samples
FIT_FRACTION = 0.7
SIGNIFICANT_MODULUS = 0.5  # eigenvalues below this are not counted as oscillatory modes
UNIT_TOL = 1e-3  # |lambda| within 1 +/- UNIT_TOL is "marginal"
RATE_EDGES_HZ: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0)  # 5 bins: [0,.3) [.3,1) [1,3) [3,10) [10,nyq]
N_MODULI = 9
N_SVALS = 4
N_DOMINANT = 3
MIN_FIT_FACTOR = 4  # need at least MIN_FIT_FACTOR * dictionary-dim fit transitions
MIN_HELDOUT = 10
SIGNAL_FLOOR = 1e-12  # RMS of the delayed vector part below which the record is silent
COND_CAP_LOG10 = 16.0

DICTIONARIES: tuple[str, ...] = ("linear_delay", "quadratic_delay")

EDMD_FEATURES: tuple[str, ...] = (
    *(f"modulus{i + 1}" for i in range(N_MODULI)),
    "n_stable",
    "n_marginal",
    "n_unstable",
    *(f"mode{i + 1}_hz" for i in range(N_DOMINANT)),  # top modes by modulus, listed in ascending frequency
    *(f"mode{i + 1}_modulus" for i in range(N_DOMINANT)),
    "n_oscillatory",
    *(f"rate_hist{b}" for b in range(len(RATE_EDGES_HZ) + 1)),
    *(f"k_sv{i + 1}" for i in range(N_SVALS)),
    "log10_cond",
    "eff_rank",
    "heldout_rel_resid",
    "heldout_rel_resid_v",
    "persistence_ratio",
)


def edmd_feature_names() -> tuple[str, ...]:
    return tuple(f"edmd/{name}" for name in EDMD_FEATURES)


def delay_samples(fs: float, delay_s: float) -> int:
    return int(max(1, np.floor(delay_s * fs + 0.5)))


def delay_transition_indices(n: int, d: int, boundaries: Sequence[int] = ()) -> np.ndarray:
    """Sample indices ``m`` of current states whose transition ``m -> m + 1`` lies inside a single record.

    ``boundaries`` are the start indices of every record after the first in a concatenated array (record ``k`` spans
    ``[b_k, b_{k+1})``). A transition needs ``m - N_LAGS d >= start`` and ``m + 1 < stop`` of the same record, so no
    pair, and no delay window, ever straddles a seam.
    """

    starts = [0, *[int(b) for b in boundaries]]
    stops = [*starts[1:], int(n)]
    parts = [np.arange(s + N_LAGS * d, e - 1) for s, e in zip(starts, stops) if e - 1 > s + N_LAGS * d]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def delay_states(v: np.ndarray, idx: np.ndarray, d: int) -> np.ndarray:
    """``z_m = [v_m, v_{m-d}, v_{m-2d}]`` as rows ``[len(idx), 3 * dim(v)]``."""

    return np.concatenate([v[idx - lag * d] for lag in range(N_LAGS + 1)], axis=1)


def dictionary_dim(kind: str, state_dim: int = 9) -> int:
    if kind == "linear_delay":
        return state_dim
    if kind == "quadratic_delay":
        return 1 + state_dim + state_dim * (state_dim + 1) // 2
    raise ValueError(f"Unknown EDMD dictionary {kind!r}; expected one of {DICTIONARIES}.")


def build_dictionary(z: np.ndarray, kind: str) -> np.ndarray:
    """``psi(z)`` rows: the state itself, or ``[1, z, z_i z_j (i <= j)]`` (55 terms for a 9-D state)."""

    if kind == "linear_delay":
        return z
    if kind == "quadratic_delay":
        iu = np.triu_indices(z.shape[1])
        quad = z[:, iu[0]] * z[:, iu[1]]
        return np.concatenate((np.ones((z.shape[0], 1)), z, quad), axis=1)
    raise ValueError(f"Unknown EDMD dictionary {kind!r}; expected one of {DICTIONARIES}.")


def fit_koopman(psi_x: np.ndarray, psi_y: np.ndarray, ridge: float, *, constant_first: bool = False) -> np.ndarray:
    """Ridge EDMD matrix by a linear solve; the constant dictionary term (if first) is not penalised."""

    gram = psi_x.T @ psi_x
    m = gram.shape[0]
    gamma = ridge * float(np.trace(gram)) / m
    penalty = np.ones(m)
    if constant_first:
        penalty[0] = 0.0
    return np.linalg.solve(gram + gamma * np.diag(penalty), psi_x.T @ psi_y)


@dataclass(frozen=True)
class EDMDResult:
    available: bool
    delay: int
    n_fit: int
    n_heldout: int
    koopman: np.ndarray | None = None
    eigenvalues: np.ndarray | None = None
    k_singular_values: np.ndarray | None = None
    log10_cond: float = 0.0
    eff_rank: float = 0.0
    heldout_rel_resid: float = 0.0
    heldout_rel_resid_v: float = 0.0
    persistence_ratio: float = 0.0


def edmd_descriptor(
    v: np.ndarray, fs: float, *, delay_s: float = 0.05, dictionary: str = "linear_delay", ridge: float = 1e-6
) -> EDMDResult:
    """Fit EDMD on the first ~70 % of valid transitions of one record and score the buffered last ~30 %."""

    n = v.shape[0]
    d = delay_samples(fs, delay_s)
    kind = dictionary
    m = dictionary_dim(kind)
    idx = delay_transition_indices(n, d)
    n_trans = idx.size
    n_fit = int(np.ceil(FIT_FRACTION * n_trans))
    held_start = n_fit + N_LAGS * d + 1  # no sample shared between a fit transition and a held-out state
    n_held = n_trans - held_start
    if n_fit < MIN_FIT_FACTOR * m or n_held < MIN_HELDOUT:
        return EDMDResult(False, d, max(n_fit, 0), max(n_held, 0))
    fit_idx, held_idx = idx[:n_fit], idx[held_start:]
    fit_samples = v[: fit_idx[-1] + 2]
    mean = fit_samples.mean(axis=0)
    centred = v - mean
    scale = float(np.sqrt(np.mean(delay_states(centred, fit_idx, d) ** 2)))
    if scale <= SIGNAL_FLOOR:
        return EDMDResult(False, d, n_fit, n_held)
    centred = centred / scale
    psi_x = build_dictionary(delay_states(centred, fit_idx, d), kind)
    psi_y = build_dictionary(delay_states(centred, fit_idx + 1, d), kind)
    try:
        koopman = fit_koopman(psi_x, psi_y, ridge, constant_first=(kind == "quadratic_delay"))
        eigenvalues = np.linalg.eigvals(koopman)
        k_sv = np.linalg.svd(koopman, compute_uv=False)
        x_sv = np.linalg.svd(psi_x, compute_uv=False)
    except np.linalg.LinAlgError:
        return EDMDResult(False, d, n_fit, n_held)
    hx = build_dictionary(delay_states(centred, held_idx, d), kind)
    hy = build_dictionary(delay_states(centred, held_idx + 1, d), kind)
    v_cols = slice(0, 3) if kind == "linear_delay" else slice(1, 4)
    pred = hx @ koopman
    denom = float(np.linalg.norm(hy))
    denom_v = float(np.linalg.norm(hy[:, v_cols]))
    if denom <= 0.0 or denom_v <= 0.0 or not (np.isfinite(koopman).all() and np.isfinite(eigenvalues).all()):
        return EDMDResult(False, d, n_fit, n_held)
    rel = float(np.linalg.norm(hy - pred)) / denom
    rel_v = float(np.linalg.norm(hy[:, v_cols] - pred[:, v_cols])) / denom_v
    rel_persist = float(np.linalg.norm(hy[:, v_cols] - hx[:, v_cols])) / denom_v
    persistence = rel_v / rel_persist if rel_persist > 1e-12 else 0.0
    s_min = max(float(x_sv[-1]), 1e-16 * float(x_sv[0]))
    return EDMDResult(
        True,
        d,
        n_fit,
        n_held,
        koopman=koopman,
        eigenvalues=eigenvalues,
        k_singular_values=k_sv,
        log10_cond=min(float(np.log10(x_sv[0] / s_min)), COND_CAP_LOG10),
        eff_rank=float(np.count_nonzero(x_sv > 1e-6 * x_sv[0])),
        heldout_rel_resid=rel,
        heldout_rel_resid_v=rel_v,
        persistence_ratio=persistence,
    )


def mode_frequencies_hz(eigenvalues: np.ndarray, fs: float) -> np.ndarray:
    """Oscillation rates of the per-sample step map: ``arg(lambda) fs / 2 pi`` in Hz (signed; conjugates mirror)."""

    return np.angle(eigenvalues) * fs / (2.0 * np.pi)


def edmd_features(
    v: np.ndarray, fs: float, *, delay_s: float = 0.05, dictionary: str = "linear_delay", ridge: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """EDMD descriptor vector and availability (all unavailable and zero for short or silent records)."""

    vals = np.zeros(len(EDMD_FEATURES))
    avail = np.zeros(len(EDMD_FEATURES), dtype=bool)
    result = edmd_descriptor(v, fs, delay_s=delay_s, dictionary=dictionary, ridge=ridge)
    if not result.available:
        return vals, avail
    lam = result.eigenvalues
    modulus = np.abs(lam)
    order = np.argsort(-modulus, kind="stable")
    top = np.zeros(N_MODULI)
    k = min(N_MODULI, lam.size)
    top[:k] = modulus[order[:k]]
    vals[:N_MODULI] = top
    avail[:k] = True
    o = N_MODULI
    vals[o] = np.count_nonzero(modulus < 1.0 - UNIT_TOL)
    vals[o + 1] = np.count_nonzero(np.abs(modulus - 1.0) <= UNIT_TOL)
    vals[o + 2] = np.count_nonzero(modulus > 1.0 + UNIT_TOL)
    avail[o : o + 3] = True
    o += 3
    freq = mode_frequencies_hz(lam, fs)
    oscillatory = (modulus >= SIGNIFICANT_MODULUS) & (lam.imag > 1e-9 * np.maximum(modulus, 1e-300))
    f_osc, m_osc = freq[oscillatory], modulus[oscillatory]
    pick = np.argsort(-m_osc, kind="stable")[:N_DOMINANT]
    by_freq = pick[np.argsort(f_osc[pick], kind="stable")]  # dominant modes, listed by ascending frequency
    n_pick = by_freq.size
    vals[o : o + n_pick] = f_osc[by_freq]
    avail[o : o + n_pick] = True
    vals[o + N_DOMINANT : o + N_DOMINANT + n_pick] = m_osc[by_freq]
    avail[o + N_DOMINANT : o + N_DOMINANT + n_pick] = True
    o += 2 * N_DOMINANT
    vals[o] = f_osc.size
    avail[o] = True
    o += 1
    nyquist_edges = np.asarray([e for e in RATE_EDGES_HZ if e < 0.5 * fs])
    bins = np.searchsorted(nyquist_edges, f_osc, side="right")
    hist = np.bincount(bins, minlength=len(RATE_EDGES_HZ) + 1)[: len(RATE_EDGES_HZ) + 1]
    vals[o : o + hist.size] = hist
    avail[o : o + hist.size] = True
    o += len(RATE_EDGES_HZ) + 1
    sv = result.k_singular_values
    n_sv = min(N_SVALS, sv.size)
    vals[o : o + n_sv] = sv[:n_sv]
    avail[o : o + n_sv] = True
    o += N_SVALS
    vals[o], vals[o + 1] = result.log10_cond, result.eff_rank
    vals[o + 2], vals[o + 3], vals[o + 4] = result.heldout_rel_resid, result.heldout_rel_resid_v, result.persistence_ratio
    avail[o : o + 5] = True
    return vals, avail
