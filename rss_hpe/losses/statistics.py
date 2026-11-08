"""Loss statistics of candidate source angles for the RSS objective.

Every statistic takes candidate source angles ``S`` of shape ``[P, 3, N]`` (``P`` candidate frames; ``[3, N]`` is also
accepted and returns 0-d results) and returns ``(value, valid)``. ``valid`` is ``False`` for an invalid statistic:
non-finite angles, fewer than :data:`MIN_SAMPLES` samples, or a *collapsed* source whose standard deviation is below
``rel_floor * scale`` radians (:data:`REL_STD_FLOOR` of the stated :data:`ANGLE_SCALE_RAD`). ``value`` is ``NaN`` wherever
``valid`` is ``False``: an invalid or constant signal never receives a misleading perfect ``0``. Callers (the objective,
the loss-scale fit) must consume ``valid``.

All statistics operate on the angles as given, i.e. on *wrapped* Euler angles; only :func:`smoothness` unwraps (it must,
because a derivative of wrapped angles is dominated by ``2 pi`` jumps). Statistics are differentiable w.r.t. ``S`` except
:func:`mi_ksg`. Candidates near the Euler gimbal singularity are flagged by :func:`gimbal_valid`, which the objective
applies because it knows that ``S[:, 1]`` is the pitch.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

from rss.mutual_information import estimate_pairwise_ksg_mutual_information, select_ksg_subsample_indices
from rss.solver import lagged_cross_correlation_loss, rotational_action_loss

MIN_SAMPLES = 16
ANGLE_SCALE_RAD = 1.0
REL_STD_FLOOR = 1e-6  # std floor = REL_STD_FLOOR * ANGLE_SCALE_RAD radians; equals the legacy variance clamp 1e-12
PITCH_MARGIN_RAD = 1e-3  # |pitch| may not come closer than this to pi/2 (roll/yaw are ill-conditioned there)
LAG_SECONDS: tuple[float, ...] = (0.0, 0.1, 0.25)  # lag set of the ``lagged_corr`` recipe, in physical seconds
HSIC_SIGMA = 1.0  # RBF bandwidth on standardised signals (fixed rule; no median heuristic)
HSIC_EPS = 1e-12
PSD_NPERSEG = 256
KSG_MAX_SAMPLES = 512
KSG_K = 4
KSG_SEED = 0


# --------------------------------------------------------------------------------------------------------------------
# shape / validity helpers
# --------------------------------------------------------------------------------------------------------------------
def _as_batch(S: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if not isinstance(S, torch.Tensor):
        raise TypeError("S must be a torch.Tensor.")
    if S.ndim == 2 and S.shape[0] == 3:
        return S.unsqueeze(0), True
    if S.ndim == 3 and S.shape[1] == 3:
        return S, False
    raise ValueError("S must have shape [P, 3, N] or [3, N].")


def _finish(value: torch.Tensor, valid: torch.Tensor, squeeze: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-mask invalid entries (their gradient is exactly zero) and drop the batch axis for ``[3, N]`` input."""

    value = torch.where(valid, value, torch.full_like(value, float("nan")))
    return (value[0], valid[0]) if squeeze else (value, valid)


def signal_validity(
    S: torch.Tensor,
    *,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> torch.Tensor:
    """``[P]`` bool: finite, enough samples and every source's std above ``rel_floor * scale`` radians."""

    S3, _ = _as_batch(S)
    with torch.no_grad():
        if S3.shape[-1] < int(min_samples):
            return torch.zeros(S3.shape[0], dtype=torch.bool, device=S3.device)
        finite = torch.isfinite(S3).all(dim=(-2, -1))
        std = torch.std(S3, dim=-1, unbiased=False)
        return finite & (std > float(rel_floor) * float(scale)).all(dim=-1)


def gimbal_valid(S: torch.Tensor, margin: float = PITCH_MARGIN_RAD) -> torch.Tensor:
    """``[P]`` bool: every sample of the pitch row ``S[:, 1]`` is at least ``margin`` radians from ``+-pi/2``."""

    S3, _ = _as_batch(S)
    with torch.no_grad():
        return (0.5 * math.pi - S3[:, 1, :].abs()).min(dim=-1).values >= float(margin)


def _floor(rel_floor: float, scale: float) -> float:
    return float(rel_floor) * float(scale)


def _standardise(S3: torch.Tensor, floor: float) -> torch.Tensor:
    centred = S3 - S3.mean(dim=-1, keepdim=True)
    variance = (centred * centred).mean(dim=-1, keepdim=True)
    return centred * torch.rsqrt(torch.clamp(variance, min=floor * floor))


def lags_to_samples(seconds: Sequence[float], fs: float) -> tuple[int, ...]:
    """Physical lags (seconds) to a sorted, de-duplicated tuple of non-negative sample lags (``round(s * fs)``)."""

    if not (math.isfinite(float(fs)) and float(fs) > 0.0):
        raise ValueError("fs must be finite and > 0.")
    values = []
    for second in seconds:
        if not (math.isfinite(float(second)) and float(second) >= 0.0):
            raise ValueError("lags in seconds must be finite and >= 0.")
        values.append(int(round(float(second) * float(fs))))
    return tuple(sorted(set(values)))


# --------------------------------------------------------------------------------------------------------------------
# correlation family
# --------------------------------------------------------------------------------------------------------------------
def lagged_corr(
    S: torch.Tensor,
    lags_samples: Sequence[int] = (0,),
    *,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean over lags of the legacy directed off-diagonal correlation energy (``||offdiag(R(tau))||_F^2 / 3``).

    Delegates to ``rss.solver.lagged_cross_correlation_loss``; the legacy variance clamp equals the validity floor, so
    valid candidates are untouched by the clamp and collapsed ones are flagged instead of getting a near-zero value.
    The largest lag must leave at least ``min_samples`` overlapping samples (a configuration error, ``ValueError``);
    a record shorter than ``min_samples`` is simply invalid.
    """

    S3, squeeze = _as_batch(S)
    lags = tuple(int(lag) for lag in lags_samples)
    if not lags:
        raise ValueError("lags_samples must not be empty.")
    valid = signal_validity(S3, min_samples=min_samples, rel_floor=rel_floor, scale=scale)
    if S3.shape[-1] < int(min_samples):  # too short a record is an invalid statistic, not an error
        return _finish(torch.zeros(S3.shape[0], dtype=S3.dtype, device=S3.device), valid, squeeze)
    if max(lags) > S3.shape[-1] - int(min_samples):
        raise ValueError("The largest lag leaves fewer than min_samples overlapping samples.")
    eps = _floor(rel_floor, scale) ** 2
    value = lagged_cross_correlation_loss(S3, lags, eps=eps)
    return _finish(value, valid, squeeze)


def corr_zero(S: torch.Tensor, **kwargs: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-lag legacy correlation loss ``||offdiag(R)||_F^2 / 3`` (manuscript normalisation = ``2 x`` Eq. 8.2)."""

    return lagged_corr(S, (0,), **kwargs)


# --------------------------------------------------------------------------------------------------------------------
# kernel dependence, spectra, higher moments
# --------------------------------------------------------------------------------------------------------------------
def _even_indices(n: int, m: int, device: torch.device) -> torch.Tensor:
    if m >= n:
        return torch.arange(n, device=device)
    return torch.round(torch.linspace(0, n - 1, m, dtype=torch.float64)).to(device=device, dtype=torch.long)


def hsic(
    S: torch.Tensor,
    fs: float | None = None,
    m_max: int = 256,
    *,
    sigma: float = HSIC_SIGMA,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised HSIC (a kernel *dependence* statistic, not an MI estimate), averaged over the three source pairs.

    ``tr(K_i H K_j H) / sqrt(tr(K_i H K_i H) tr(K_j H K_j H) + eps)`` with RBF Gram matrices ``exp(-d^2 / 2 sigma^2)`` on
    a FIXED deterministic subsample of ``m = min(N, m_max)`` evenly spaced time indices. Signals are standardised
    differentiably on the full record; the bandwidth is the fixed rule ``sigma = 1`` on standardised signals (no data
    dependent median heuristic). Memory is ``O(P * 3 * m^2)``. ``fs`` is unused (uniform statistic signature).
    """

    del fs
    S3, squeeze = _as_batch(S)
    n = S3.shape[-1]
    m = min(n, int(m_max))
    valid = signal_validity(S3, min_samples=min_samples, rel_floor=rel_floor, scale=scale)
    if m < 8:
        valid = torch.zeros_like(valid)
    z = _standardise(S3, _floor(rel_floor, scale))[..., _even_indices(n, m, S3.device)]  # [P, 3, m]
    kernel = torch.exp(-((z.unsqueeze(-1) - z.unsqueeze(-2)) ** 2) / (2.0 * float(sigma) ** 2))  # [P, 3, m, m]
    # tr(K_i H K_j H) = sum(K_i * K_j) - (2/m) r_i.r_j + s_i s_j / m^2 with r = K 1 and s = 1^T K 1 (K, H symmetric):
    # the centred Gram matrices are never formed (about 35 % cheaper than centring, agreement ~1e-14).
    flat = kernel.reshape(kernel.shape[0], 3, m * m)
    rows = kernel.sum(dim=-1)  # [P, 3, m]
    total = rows.sum(dim=-1)  # [P, 3]
    gram = (
        torch.einsum("pim,pjm->pij", flat, flat)
        - (2.0 / m) * torch.einsum("pia,pja->pij", rows, rows)
        + torch.einsum("pi,pj->pij", total, total) / float(m * m)
    )
    diag = torch.diagonal(gram, dim1=-2, dim2=-1)
    pair_values = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        pair_values.append(gram[:, i, j] / torch.sqrt(diag[:, i] * diag[:, j] + HSIC_EPS))
    value = torch.stack(pair_values, dim=-1).mean(dim=-1)
    return _finish(value, valid, squeeze)


def _detrend_matrix(length: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Symmetric ``[L, L]`` projector removing the mean and the linear trend of a segment."""

    t = torch.linspace(-1.0, 1.0, length, dtype=dtype, device=device)
    basis = torch.stack((torch.ones_like(t), t), dim=1)
    return torch.eye(length, dtype=dtype, device=device) - basis @ torch.linalg.solve(basis.T @ basis, basis.T)


def psd_overlap(
    S: torch.Tensor,
    fs: float,
    *,
    nperseg: int = PSD_NPERSEG,
    band_hz: tuple[float, float] | None = None,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bhattacharyya overlap ``(1/3) sum_{i<j} sum_f sqrt(p_i(f) p_j(f))`` of normalised per-source Welch PSDs.

    Segments (length ``min(nperseg, N)``, 50 % overlap) are detrended (mean + linear), Hann-windowed and passed through
    ``rfft``; the DC bin is dropped and each PSD is normalised to sum to one on the common frequency grid (optionally
    restricted to ``band_hz``). Everything is differentiable; denominators carry floors. The contrast favours separate
    spectral content, which is valid only if the true sources are spectrally disjoint.
    """

    if not (math.isfinite(float(fs)) and float(fs) > 0.0):
        raise ValueError("fs must be finite and > 0.")
    S3, squeeze = _as_batch(S)
    n = S3.shape[-1]
    valid = signal_validity(S3, min_samples=min_samples, rel_floor=rel_floor, scale=scale)
    length = min(int(nperseg), n)
    if length < int(min_samples):
        return _finish(torch.zeros(S3.shape[0], dtype=S3.dtype, device=S3.device), torch.zeros_like(valid), squeeze)
    hop = max(length // 2, 1)
    frames = S3.unfold(-1, length, hop)  # [P, 3, F, L]
    frames = frames @ _detrend_matrix(length, S3.dtype, S3.device)
    window = torch.hann_window(length, periodic=True, dtype=S3.dtype, device=S3.device)
    spectrum = torch.fft.rfft(frames * window, dim=-1)
    psd = (spectrum.real**2 + spectrum.imag**2).mean(dim=-2)[..., 1:]  # [P, 3, bins] without DC
    freqs = torch.fft.rfftfreq(length, d=1.0 / float(fs)).to(device=S3.device, dtype=S3.dtype)[1:]
    if band_hz is not None:
        keep = (freqs >= float(band_hz[0])) & (freqs <= float(band_hz[1]))
        if int(keep.sum()) < 2:
            raise ValueError("band_hz contains fewer than two frequency bins.")
        psd = psd[..., keep]
    with torch.no_grad():
        detrended_std = torch.sqrt((frames * frames).mean(dim=(-2, -1)).amin(dim=-1))
        valid = valid & (detrended_std > _floor(rel_floor, scale))
    total = psd.sum(dim=-1, keepdim=True)
    p = psd / torch.clamp(total, min=torch.finfo(S3.dtype).tiny)
    pair_values = [torch.sqrt(p[:, i] * p[:, j] + 1e-30).sum(dim=-1) for i, j in ((0, 1), (0, 2), (1, 2))]
    value = torch.stack(pair_values, dim=-1).mean(dim=-1)
    return _finish(value, valid, squeeze)


def _excess_kurtosis(S3: torch.Tensor, floor: float) -> torch.Tensor:
    z = _standardise(S3, floor)
    return (z**4).mean(dim=-1) - 3.0  # [P, 3]


def kurtosis_ng(
    S: torch.Tensor,
    *,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ICA-style non-Gaussianity contrast ``-(1/3) sum_i kappa_i^2`` of the per-source excess kurtosis (negative).

    ``kappa_i = E[(s - mu)^4] / sigma^4 - 3``. It assumes useful non-Gaussian independent structure and can reward
    noise/outliers (a single spike raises ``kappa``); it does not remove correlated-source ambiguity.
    """

    S3, squeeze = _as_batch(S)
    valid = signal_validity(S3, min_samples=min_samples, rel_floor=rel_floor, scale=scale)
    kappa = _excess_kurtosis(S3, _floor(rel_floor, scale))
    return _finish(-(kappa**2).mean(dim=-1), valid, squeeze)


def kurtosis_prior(
    S: torch.Tensor,
    target_kappa: Sequence[float] | torch.Tensor,
    *,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared deviation ``(1/3) sum_i (kappa_i - kappa_i^*)^2`` from axis-specific training-derived targets.

    Assumes an applicable labelled prior (target kurtosis per source axis estimated on training sources only).
    """

    S3, squeeze = _as_batch(S)
    target = torch.as_tensor(target_kappa, dtype=S3.dtype, device=S3.device).reshape(3)
    valid = signal_validity(S3, min_samples=min_samples, rel_floor=rel_floor, scale=scale)
    kappa = _excess_kurtosis(S3, _floor(rel_floor, scale))
    return _finish(((kappa - target) ** 2).mean(dim=-1), valid, squeeze)


# --------------------------------------------------------------------------------------------------------------------
# motion priors
# --------------------------------------------------------------------------------------------------------------------
def unwrap_angles(S: torch.Tensor) -> torch.Tensor:
    """Differentiable unwrap along time: ``S_0 + cumsum(atan2(sin d, cos d))`` of the increments ``d``."""

    if S.shape[-1] < 2:
        return S
    d = S[..., 1:] - S[..., :-1]
    wrapped = torch.atan2(torch.sin(d), torch.cos(d))
    return torch.cat((S[..., :1], S[..., :1] + torch.cumsum(wrapped, dim=-1)), dim=-1)


def smoothness(
    S: torch.Tensor,
    fs: float,
    order: int = 1,
    *,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean squared angular velocity (``order=1``) or acceleration (``order=2``) of the unwrapped angles, rad^2/s^(2k).

    This is a MOTION PRIOR, not a separation principle: it favours flattened or branch-distorted trajectories (a
    near-constant source scores near zero). Exactly constant/collapsed sources are flagged invalid rather than scored.
    """

    if int(order) not in (1, 2):
        raise ValueError("order must be 1 or 2.")
    if not (math.isfinite(float(fs)) and float(fs) > 0.0):
        raise ValueError("fs must be finite and > 0.")
    S3, squeeze = _as_batch(S)
    valid = signal_validity(S3, min_samples=min_samples, rel_floor=rel_floor, scale=scale)
    derivative = torch.diff(unwrap_angles(S3), n=int(order), dim=-1) * float(fs) ** int(order)
    return _finish((derivative * derivative).mean(dim=(-2, -1)), valid, squeeze)


def action_legacy(
    S: torch.Tensor,
    fs: float,
    *,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrapper of ``rss.solver.rotational_action_loss`` (mean torsional action-density magnitude).

    Unit inertias and stiffnesses are UNCALIBRATED, so this is not a validated physical action; it is registered as
    requiring calibration and is not part of any available recipe.
    """

    S3, squeeze = _as_batch(S)
    valid = signal_validity(S3, min_samples=min_samples, rel_floor=rel_floor, scale=scale)
    value = rotational_action_loss(S3, sample_interval_seconds=1.0 / float(fs))
    return _finish(value, valid, squeeze)


# --------------------------------------------------------------------------------------------------------------------
# non-differentiable MI
# --------------------------------------------------------------------------------------------------------------------
def mi_ksg(
    S: torch.Tensor,
    fs: float | None = None,
    *,
    k: int = KSG_K,
    max_samples: int | None = KSG_MAX_SAMPLES,
    seed: int = KSG_SEED,
    min_samples: int = MIN_SAMPLES,
    rel_floor: float = REL_STD_FLOOR,
    scale: float = ANGLE_SCALE_RAD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean pairwise KSG-1 mutual information (nats) via the legacy estimator on a fixed subsample.

    NON-differentiable (the returned values are detached and computed in NumPy). The subsample is the legacy
    ``fixed_random`` selection with ``seed`` and ``max_samples``, identical for every candidate. The raw estimate is
    returned unclipped: small negative values are estimation error and are NOT silently set to zero. A failed estimator
    (for example degenerate tie radii) or a collapsed source gives ``valid=False``.
    """

    del fs
    S3, squeeze = _as_batch(S)
    valid = signal_validity(S3, min_samples=max(int(min_samples), int(k) + 2), rel_floor=rel_floor, scale=scale)
    n = S3.shape[-1]
    indices = select_ksg_subsample_indices(n, max_samples=max_samples, mode="fixed_random", seed=int(seed))
    values = np.full(S3.shape[0], np.nan)
    ok = valid.detach().cpu().numpy().copy()
    data = S3.detach().cpu().numpy()[:, :, indices]
    for index in range(S3.shape[0]):
        if not ok[index]:
            continue
        try:
            estimates = estimate_pairwise_ksg_mutual_information(
                tuple(data[index, axis] for axis in range(3)), ((0, 1), (0, 2), (1, 2)), k=int(k), standardize=True
            )
            values[index] = float(np.mean(estimates))
        except (FloatingPointError, ValueError):
            ok[index] = False
    valid = torch.as_tensor(ok & np.isfinite(values), device=S3.device)
    value = torch.as_tensor(values, dtype=S3.dtype, device=S3.device)
    return _finish(value, valid, squeeze)


# --------------------------------------------------------------------------------------------------------------------
# frame-invariant diagnostics (never a sole separation criterion)
# --------------------------------------------------------------------------------------------------------------------
def _frames(A: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if A.ndim == 2 and A.shape == (3, 3):
        return A.unsqueeze(0), True
    if A.ndim == 3 and A.shape[1:] == (3, 3):
        return A, False
    raise ValueError("A must have shape [P, 3, 3] or [3, 3].")


def isotropic_vector_action(q_r: torch.Tensor, A: torch.Tensor, fs: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagnostic: ``mean_n ||A dv_R,n||^2 / dt^2`` with ``dv`` the first difference of the observer vector part.

    Exactly invariant to every proper rotation ``A`` (``||A x|| = ||x||``), so it cannot identify the source frame.
    """

    frames, squeeze = _frames(A)
    dv = (q_r[1:, 1:] - q_r[:-1, 1:]).transpose(0, 1)  # [3, N-1]
    rotated = torch.einsum("pij,jn->pin", frames.to(q_r.dtype), dv)
    value = (rotated * rotated).sum(dim=1).mean(dim=-1) * float(fs) ** 2
    valid = torch.isfinite(value)
    return _finish(value, valid, squeeze)


def angles_to_quat_torch(theta: torch.Tensor) -> torch.Tensor:
    """``q_z(theta_3) (x) q_y(theta_2) (x) q_x(theta_1)`` for ``theta`` ``[..., 3]`` (wxyz; sign not canonicalised)."""

    c1, c2, c3 = (torch.cos(0.5 * theta[..., i]) for i in range(3))
    s1, s2, s3 = (torch.sin(0.5 * theta[..., i]) for i in range(3))
    return torch.stack(
        (
            c3 * c2 * c1 + s3 * s2 * s1,
            c3 * c2 * s1 - s3 * s2 * c1,
            c3 * s2 * c1 + s3 * c2 * s1,
            s3 * c2 * c1 - c3 * s2 * s1,
        ),
        dim=-1,
    )


def quat_distance_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Sign-invariant geodesic distance ``2 atan2(|v|, |w|)`` of ``conj(q1) (x) q2`` (stable for tiny errors)."""

    w = (q1 * q2).sum(dim=-1)
    v = q1[..., :1] * q2[..., 1:] - q2[..., :1] * q1[..., 1:] - torch.cross(q1[..., 1:], q2[..., 1:], dim=-1)
    return 2.0 * torch.atan2(torch.sqrt((v * v).sum(dim=-1) + 1e-300), w.abs())


def observer_self_fit(q_r: torch.Tensor, A: torch.Tensor, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagnostic: RMS quaternion distance (rad) between ``q_r`` and the recomposition ``(w_S, A^T v_S)`` of ``S``.

    When ``S`` is the exact decode of ``A v_R`` this is ~0 for EVERY ``A`` away from the Euler singularity: data
    consistency is necessary but cannot identify the frame. The recomposition uses the composition ``z y x``.
    """

    frames, squeeze = _frames(A)
    S3, _ = _as_batch(S)
    q_s = angles_to_quat_torch(S3.transpose(1, 2))  # [P, N, 4]
    v_r = torch.einsum("pji,pnj->pni", frames.to(q_s.dtype), q_s[..., 1:])  # A^T v_s
    rebuilt = torch.cat((q_s[..., :1], v_r), dim=-1)
    distance = quat_distance_torch(q_r.to(q_s.dtype).unsqueeze(0).expand_as(rebuilt), rebuilt)
    value = torch.sqrt((distance * distance).mean(dim=-1))
    return _finish(value, torch.isfinite(value), squeeze)
