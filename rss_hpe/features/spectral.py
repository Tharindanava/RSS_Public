"""Fourier and signed cross-spectral features of the four quaternion channels (design Sec. 5.2).

The analysis view is the mean-centred, sign-coherent record; the original means live in the geometry group. Spectra use a
periodic Hann taper and either one FFT over the record or Welch averaging (``welch=True``). Frequencies are physical:
``f_k = k fs / L`` with ``L`` the transform length, so the resolution ``fs / L`` is explicit. All amplitudes are
squared-amplitude spectra ``A2_k = 4 <|X_k|^2> / (sum w)^2`` in quaternion units squared (a sinusoid of amplitude ``a``
gives ``A2 = a^2`` at its bin), which makes absolute floors meaningful.

Cross-spectral summaries keep phase: for a band ``B`` and a channel pair ``(i, j)``
``C_ij(B) = sum_{k in B} <X_i conj(X_j)> / sqrt(sum_B A2_i * sum_B A2_j)`` (complex, ``|C| <= 1``). Its real and imaginary
parts are both stored, so a +90 degree lag of channel ``j`` behind ``i`` gives ``Im C_ij = +1`` and a lead gives ``-1``.
Magnitude-squared coherence would discard exactly this sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal.windows import hann

PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# Fixed physical bands (Hz). ``None`` as the upper edge means the Nyquist frequency.
BANDS_HZ: tuple[tuple[float, float | None], ...] = (
    (0.0, 0.1),
    (0.1, 0.3),
    (0.3, 1.0),
    (1.0, 3.0),
    (3.0, 10.0),
    (10.0, None),
)
BAND_LABELS: tuple[str, ...] = ("0-0.1Hz", "0.1-0.3Hz", "0.3-1Hz", "1-3Hz", "3-10Hz", "10-nyqHz")
HIGH_BAND_HZ = 3.0  # "high-band energy" is the absolute spectral energy at or above this frequency
N_PEAKS = 3
PEAK_FLOOR_REL = 1e-4  # secondary peaks more than 40 dB below the strongest peak are flagged unavailable
BAND_FLOOR_REL = 1e-9  # cross-spectral bands carrying < 1e-9 of a channel's power are phase noise -> unavailable
POWER_FLOOR = 1e-20  # absolute floor of total squared amplitude (amplitude 1e-10) below which a channel is "silent"
EPS = 1e-30
LOG_FLOOR = 1e-16  # floor inside log10 of absolute energies (noise-free records collapse to a constant)
ROLLOFF = 0.85

FOURIER_CHANNEL_FEATURES: tuple[str, ...] = (
    "peak1_hz",
    "peak2_hz",
    "peak3_hz",
    "peak1_amp",
    "peak2_amp",
    "peak3_amp",
    "centroid_hz",
    "bandwidth_hz",
    *(f"band_{label}" for label in BAND_LABELS),
    "rolloff85_hz",
    "entropy",
    "hf_energy_log10",
    "noise_floor_log10",
)


def fourier_feature_names() -> tuple[str, ...]:
    return tuple(f"fourier/q{c}/{name}" for c in range(4) for name in FOURIER_CHANNEL_FEATURES)


def cross_spectral_feature_names() -> tuple[str, ...]:
    return tuple(
        f"cross_spectral/q{i}q{j}/{label}/{part}"
        for i, j in PAIRS
        for label in BAND_LABELS
        for part in ("re", "im")
    )


@dataclass(frozen=True)
class Spectra:
    """One-sided squared-amplitude spectra and complex cross spectra on a physical frequency axis."""

    freqs: np.ndarray  # [F] Hz
    auto: np.ndarray  # [4, F] A2
    cross: np.ndarray  # [6, F] complex, ordered as PAIRS
    fs: float
    n_fft: int  # transform length L (segment length for Welch)
    n_segments: int

    @property
    def resolution_hz(self) -> float:
        return self.fs / self.n_fft

    @property
    def nyquist(self) -> float:
        return 0.5 * self.fs


@lru_cache(maxsize=64)
def _window(length: int) -> tuple[np.ndarray, float]:
    w = hann(length, sym=False)
    return w, float(w.sum())


def compute_spectra(
    qc: np.ndarray, fs: float, *, welch: bool = False, segment_s: float = 4.0, overlap: float = 0.5
) -> Spectra:
    """Windowed spectra of the centred channels ``qc [N, 4]`` (single FFT, or Welch if ``welch``)."""

    n = qc.shape[0]
    if welch:
        length = min(n, max(8, int(round(segment_s * fs))))
        step = max(1, length - int(round(overlap * length)))
    else:
        length, step = n, n
    window, wsum = _window(length)
    if length == n:
        segments = qc.T[None]  # [1, 4, L]
    else:
        segments = sliding_window_view(qc, length, axis=0)[::step]  # [K, 4, L]
    segments = segments - segments.mean(axis=-1, keepdims=True)
    spectrum = np.fft.rfft(segments * window, axis=-1)  # [K, 4, F]
    scale = 4.0 / (wsum * wsum)
    auto = (spectrum.real**2 + spectrum.imag**2).mean(axis=0) * scale
    left = spectrum[:, [i for i, _ in PAIRS], :]
    right = spectrum[:, [j for _, j in PAIRS], :]
    cross = (left * np.conj(right)).mean(axis=0) * scale
    freqs = np.arange(auto.shape[1]) * (fs / length)
    return Spectra(freqs=freqs, auto=auto, cross=cross, fs=float(fs), n_fft=int(length), n_segments=int(spectrum.shape[0]))


def band_masks(freqs: np.ndarray, nyquist: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean bin masks ``[6, F]`` (DC excluded) and per-band availability.

    A band is unavailable when it lies entirely at or above the Nyquist frequency or holds no non-DC bin at the
    record's frequency resolution. A band straddling Nyquist is truncated at Nyquist.
    """

    masks = np.zeros((len(BANDS_HZ), freqs.size), dtype=bool)
    for b, (lo, hi) in enumerate(BANDS_HZ):
        if lo >= nyquist:
            continue
        upper = np.inf if hi is None else hi
        mask = (freqs >= lo) & (freqs < upper)
        mask[0] = False
        masks[b] = mask
    return masks, masks.any(axis=1)


def _peaks(power: np.ndarray, df: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top ``N_PEAKS`` spectral peaks (Hz, amplitude, available) with parabolic interpolation on the log spectrum."""

    freq = np.zeros(N_PEAKS)
    amp = np.zeros(N_PEAKS)
    ok = np.zeros(N_PEAKS, dtype=bool)
    if power.size < 4:
        return freq, amp, ok
    candidates = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    if candidates.size == 0:
        return freq, amp, ok
    log_p = np.log(np.maximum(power, 1e-60))
    a, b, c = log_p[candidates - 1], log_p[candidates], log_p[candidates + 1]
    curvature = a - 2.0 * b + c
    delta = np.where(curvature < 0.0, 0.5 * (a - c) / np.where(curvature < 0.0, curvature, -1.0), 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    peak_log = b - 0.25 * (a - c) * delta
    order = np.argsort(-peak_log, kind="stable")[:N_PEAKS]
    k = order.size
    freq[:k] = (candidates[order] + delta[order]) * df
    amp[:k] = np.exp(0.5 * peak_log[order])
    ok[:k] = peak_log[order] >= peak_log[order[0]] + np.log(PEAK_FLOOR_REL)
    freq[~ok] = 0.0
    amp[~ok] = 0.0
    return freq, amp, ok


def fourier_features(spec: Spectra) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel spectral summaries, ``[4 * len(FOURIER_CHANNEL_FEATURES)]`` values and availability."""

    n_feat = len(FOURIER_CHANNEL_FEATURES)
    vals = np.zeros((4, n_feat))
    avail = np.zeros((4, n_feat), dtype=bool)
    freqs = spec.freqs
    if freqs.size < 4:
        return vals.reshape(-1), avail.reshape(-1)
    df = spec.resolution_hz
    power = spec.auto[:, 1:]  # DC excluded from every summary
    f = freqs[1:]
    total = power.sum(axis=1)
    loud = total > POWER_FLOOR
    p = power / (total[:, None] + EPS)
    centroid = (p * f).sum(axis=1)
    bandwidth = np.sqrt(np.maximum((p * (f - centroid[:, None]) ** 2).sum(axis=1), 0.0))
    cumulative = np.cumsum(p, axis=1)
    rolloff = f[(cumulative >= ROLLOFF * cumulative[:, -1:]).argmax(axis=1)]
    entropy = -(p * np.log(p + EPS)).sum(axis=1)
    masks, band_ok = band_masks(freqs, spec.nyquist)
    band_power = spec.auto @ masks.T.astype(float)  # [4, 6]
    band_fraction = band_power / (total[:, None] + EPS)
    high = f >= HIGH_BAND_HZ
    hf_ok = bool(high.any())
    hf_energy = np.log10(LOG_FLOOR + power[:, high].sum(axis=1)) if hf_ok else np.zeros(4)
    upper = f >= 0.75 * spec.nyquist
    floor_ok = bool(upper.any())
    noise_floor = np.log10(LOG_FLOOR + np.median(power[:, upper], axis=1)) if floor_ok else np.zeros(4)
    for c in range(4):
        if not loud[c]:
            continue
        pf, pa, pk = _peaks(spec.auto[c], df)
        vals[c, 0:3], vals[c, 3:6] = pf, pa
        avail[c, 0:3] = avail[c, 3:6] = pk
        vals[c, 6], vals[c, 7] = centroid[c], bandwidth[c]
        avail[c, 6:8] = True
        vals[c, 8:14] = np.where(band_ok, band_fraction[c], 0.0)
        avail[c, 8:14] = band_ok
        vals[c, 14], avail[c, 14] = rolloff[c], True
        vals[c, 15], avail[c, 15] = entropy[c], True
        vals[c, 16], avail[c, 16] = hf_energy[c], hf_ok
        vals[c, 17], avail[c, 17] = noise_floor[c], floor_ok
    return vals.reshape(-1), avail.reshape(-1)


def cross_spectral_features(spec: Spectra) -> tuple[np.ndarray, np.ndarray]:
    """Signed real/imaginary band-normalised cross spectra, ordered pair, band, (re, im)."""

    n_pairs, n_bands = len(PAIRS), len(BANDS_HZ)
    vals = np.zeros((n_pairs, n_bands, 2))
    avail = np.zeros((n_pairs, n_bands, 2), dtype=bool)
    if spec.freqs.size < 4:
        return vals.reshape(-1), avail.reshape(-1)
    masks, band_ok = band_masks(spec.freqs, spec.nyquist)
    m = masks.T.astype(float)  # [F, 6]
    band_power = spec.auto @ m  # [4, 6]
    total = spec.auto[:, 1:].sum(axis=1)
    floor = np.maximum(POWER_FLOOR * 1e-4, BAND_FLOOR_REL * total)  # [4]
    strong = band_power > floor[:, None]  # [4, 6]
    cross_band = spec.cross @ m  # [6 pairs, 6 bands] complex
    ii = [i for i, _ in PAIRS]
    jj = [j for _, j in PAIRS]
    denom = np.sqrt(band_power[ii] * band_power[jj])
    ok = band_ok[None, :] & strong[ii] & strong[jj]
    c = np.where(ok, cross_band / np.where(ok, denom, 1.0), 0.0)
    vals[..., 0], vals[..., 1] = c.real, c.imag
    avail[..., 0] = avail[..., 1] = ok
    return vals.reshape(-1), avail.reshape(-1)
