"""Waveform registry, axis-specific priors and dependence mechanisms for the three clean source angles.

Labeling / identifiability mechanism: ``axis_specific_prior``
-------------------------------------------------------------
Supported regimes draw each axis from a *fixed slot -> distribution* map (labels are not exchangeable)::

    AXIS_PRIORS[0]  amplitude U[0.30, 1.30] rad   dominant frequency log-U[0.05, 0.8] Hz   offset U[-0.4, 0.4]
    AXIS_PRIORS[1]  amplitude U[0.10, 0.90] rad   dominant frequency log-U[0.2, 2.5]  Hz   offset U[-0.3, 0.3]
                    (pitch-like: |theta_2| <= 1.25 rad including the offset, by smooth compression, not clipping)
    AXIS_PRIORS[2]  amplitude U[0.05, 0.70] rad   dominant frequency log-U[0.5, 6.0]  Hz   offset U[-0.4, 0.4]

With probability ``OVERLAP_PROBABILITY = 0.25`` the three frequency bands are forced to overlap (all three drawn from
[0.2, 2.5] Hz) so equal/overlapping bands occur; amplitude and offset priors remain axis-specific. The waveform family
distribution is the same for every axis. This makes the labels *statistically* distinguishable (a slow, large axis 0, a
mid-band pitch-like axis 1, a faster, smaller axis 2); it does **not** make them identifiable per record: any single
record whose three bands overlap (or whose axes happen to look alike) remains ambiguous, and the dedicated
``exchangeable`` / ``symmetric_near_identical`` regimes are the explicit negative controls.

Band limits (anti-aliasing)
---------------------------
Sources are generated *directly at the sample times* as analytic sums of tones/chirps with every instantaneous frequency
at most ``0.9 * 0.4 fs`` or as finite-support/recursive processes that are then low-passed with a zero-phase DCT
filter (cosine roll-off between ``0.34 fs`` and ``0.4 fs``). No signal is ever decimated from a faster internal rate, so
nothing can alias, and every source has (numerically) no content above ``0.4 fs``. The DCT (even-extension) filter
avoids the wrap-around ringing of an FFT filter on non-periodic records.

Normalisation: each raw source ``g`` is mapped to ``N[g] = (g - mean) / max|g - mean|`` and then
``theta_i = m_i + a_i N[g_i]`` (``a_i`` is the exact peak excursion about the static offset ``m_i``).

Dependence is *controlled, not whitened*; the realised finite-record Pearson matrix, the largest lagged correlation
over |lag| <= 1 s and the correlation of squares are stored with every case. ``u_i`` is orthogonalised against the
latent over the finite record so that the stated ``rho_i`` is the realised correlation with the latent.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy import fft as sfft
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter

from rss_hpe import geometry as geo

FMAX_FRACTION = 0.4  # sources are band-limited below FMAX_FRACTION * fs
PITCH_AXIS = 1
PITCH_KNEE_FRACTION = 0.8  # soft compression starts at this fraction of the pitch bound
OVERLAP_PROBABILITY = 0.25
OVERLAP_BAND_HZ = (0.2, 2.5)
SLOW_MOTION_FREQUENCY_HZ = (0.02, 0.08)
SLOW_MOTION_AMPLITUDE_RAD = (0.15, 0.5)
MAX_LAG_S = 1.0


@dataclass(frozen=True)
class AxisPrior:
    amplitude_rad: tuple[float, float]
    frequency_hz: tuple[float, float]
    offset_half_range_rad: float


AXIS_PRIORS: tuple[AxisPrior, AxisPrior, AxisPrior] = (
    AxisPrior((0.30, 1.30), (0.05, 0.8), 0.4),
    AxisPrior((0.10, 0.90), (0.2, 2.5), 0.3),
    AxisPrior((0.05, 0.70), (0.5, 6.0), 0.4),
)


# --------------------------------------------------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------------------------------------------------
def log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def standardize(x: np.ndarray) -> np.ndarray:
    centered = x - float(np.mean(x))
    std = float(np.std(centered))
    return centered / std if std > 1e-12 else np.zeros_like(centered)


def peak_normalize(x: np.ndarray) -> np.ndarray:
    """``N[g] = (g - mean) / max|g - mean|`` (zeros for a constant signal)."""

    centered = x - float(np.mean(x))
    peak = float(np.max(np.abs(centered)))
    return centered / peak if peak > 1e-12 else np.zeros_like(centered)


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def bandlimit(x: np.ndarray, fs: float, lo: float = 0.34, hi: float = FMAX_FRACTION) -> np.ndarray:
    """Zero-phase DCT low-pass: unity below ``lo * fs``, cosine roll-off to zero at ``hi * fs``."""

    n = x.size
    coefficients = sfft.dct(x, type=2, norm="ortho")
    freq = np.arange(n) * fs / (2.0 * n)
    f_lo, f_hi = lo * fs, hi * fs
    weight = np.ones(n)
    mid = (freq > f_lo) & (freq < f_hi)
    weight[mid] = 0.5 * (1.0 + np.cos(math.pi * (freq[mid] - f_lo) / (f_hi - f_lo)))
    weight[freq >= f_hi] = 0.0
    return sfft.idct(coefficients * weight, type=2, norm="ortho")


def soft_bound(x: np.ndarray, bound: float, knee_fraction: float = PITCH_KNEE_FRACTION) -> np.ndarray:
    """Identity for ``|x| <= knee``; above it a C^1 tanh compression that never exceeds ``bound`` (not clipping)."""

    knee = knee_fraction * bound
    span = bound - knee
    magnitude = np.abs(x)
    compressed = knee + span * np.tanh((magnitude - knee) / span)
    return np.where(magnitude <= knee, x, np.sign(x) * compressed)


def dominant_frequency(x: np.ndarray, fs: float) -> float:
    centered = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    if centered.size < 4 or float(np.max(np.abs(centered))) < 1e-12:
        return 0.0
    nfft = sfft.next_fast_len(4 * centered.size)
    power = np.abs(np.fft.rfft(centered * np.hanning(centered.size), nfft)) ** 2
    power[0] = 0.0
    return float(np.fft.rfftfreq(nfft, 1.0 / fs)[int(np.argmax(power))])


def spectral_centroid(x: np.ndarray, fs: float) -> float:
    centered = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    if centered.size < 4 or float(np.max(np.abs(centered))) < 1e-12:
        return 0.0
    nfft = sfft.next_fast_len(4 * centered.size)
    power = np.abs(np.fft.rfft(centered * np.hanning(centered.size), nfft)) ** 2
    power[0] = 0.0
    total = float(power.sum())
    return float(np.sum(np.fft.rfftfreq(nfft, 1.0 / fs) * power) / total) if total > 0.0 else 0.0


def _fcap(fs: float) -> float:
    return 0.9 * FMAX_FRACTION * fs


# --------------------------------------------------------------------------------------------------------------------
# component generators: fn(rng, t, f0, fs) -> raw (un-normalised) signal with dominant/characteristic frequency ~ f0
# --------------------------------------------------------------------------------------------------------------------
def _tones(local: np.ndarray, freqs: Sequence[float], amps: Sequence[float], rng: np.random.Generator) -> np.ndarray:
    y = np.zeros_like(local)
    for f, a in zip(freqs, amps):
        y += a * np.sin(2.0 * np.pi * f * local + rng.uniform(0.0, 2.0 * np.pi))
    return y


def comp_harmonic(rng, t, f0, fs):
    cap = _fcap(fs)
    f0 = min(f0, cap)
    local = t - t[0]
    n_h = int(rng.integers(1, 4))
    depth = float(rng.uniform(0.0, 0.6))
    fm = f0 * float(rng.uniform(0.1, 0.5))
    while n_h > 1 and n_h * f0 + fm > cap:
        n_h -= 1
    if f0 + fm > cap:
        depth = 0.0
    freqs = [k * f0 for k in range(1, n_h + 1)]
    amps = [1.0] + [float(rng.uniform(0.2, 0.8)) / k ** float(rng.uniform(0.0, 1.0)) for k in range(2, n_h + 1)]
    carrier = _tones(local, freqs, amps, rng)
    return (1.0 + depth * np.sin(2.0 * np.pi * fm * local + rng.uniform(0.0, 2.0 * np.pi))) * carrier


def comp_quasiperiodic(rng, t, f0, fs):
    cap = _fcap(fs)
    local = t - t[0]
    freqs = [min(f0, cap)] + [f0 * float(rng.uniform(1.17, 2.9)) for _ in range(int(rng.integers(1, 3)))]
    freqs = [f for f in freqs if f <= cap]
    return _tones(local, freqs, [1.0] + [float(rng.uniform(0.3, 1.0)) for _ in freqs[1:]], rng)


def comp_close_peaks(rng, t, f0, fs):
    cap = _fcap(fs)
    local = t - t[0]
    delta = float(rng.uniform(0.03, 0.15))
    freqs = [min(f0, cap), min(f0 * (1.0 + delta), cap)]
    if rng.random() < 0.5:
        freqs.append(f0 * (1.0 - delta * float(rng.uniform(0.5, 1.5))))
    return _tones(local, freqs, [1.0, float(rng.uniform(0.6, 1.0))] + [0.7] * (len(freqs) - 2), rng)


def _chirp_endpoints(rng, f0, fs):
    cap = _fcap(fs)
    fa, fb = min(f0 * float(rng.uniform(0.4, 0.9)), cap), min(f0 * float(rng.uniform(1.1, 1.8)), cap)
    return (fb, fa) if rng.random() < 0.5 else (fa, fb)


def _sweep(local: np.ndarray, fa: float, fb: float, duration: float, log: bool) -> np.ndarray:
    ratio = fb / fa
    if log and abs(math.log(ratio)) > 1e-6:
        return 2.0 * np.pi * fa * duration / math.log(ratio) * (ratio ** (local / duration) - 1.0)
    return 2.0 * np.pi * (fa * local + 0.5 * (fb - fa) * local * local / duration)


def _chirp_envelope(rng, local):
    return 0.7 + 0.3 * np.sin(2.0 * np.pi * float(rng.uniform(0.05, 0.3)) * local + rng.uniform(0.0, 2.0 * np.pi))


def comp_chirp_linear(rng, t, f0, fs):
    local = t - t[0]
    fa, fb = _chirp_endpoints(rng, f0, fs)
    duration = max(float(local[-1]), 1e-9)
    return _chirp_envelope(rng, local) * np.sin(_sweep(local, fa, fb, duration, False) + rng.uniform(0.0, 2.0 * np.pi))


def comp_chirp_log(rng, t, f0, fs):
    local = t - t[0]
    fa, fb = _chirp_endpoints(rng, f0, fs)
    duration = max(float(local[-1]), 1e-9)
    return _chirp_envelope(rng, local) * np.sin(_sweep(local, fa, fb, duration, True) + rng.uniform(0.0, 2.0 * np.pi))


def comp_chirp_crossing(rng, t, f0, fs):
    local = t - t[0]
    fa, fb = _chirp_endpoints(rng, f0, fs)
    duration = max(float(local[-1]), 1e-9)
    up = np.sin(_sweep(local, fa, fb, duration, False) + rng.uniform(0.0, 2.0 * np.pi))
    down = np.sin(_sweep(local, fb, fa, duration, False) + rng.uniform(0.0, 2.0 * np.pi))
    return _chirp_envelope(rng, local) * (up + float(rng.uniform(0.6, 1.0)) * down)


def comp_chirp_intermittent(rng, t, f0, fs):
    local = t - t[0]
    duration = max(float(local[-1]), 1e-9)
    fa, fb = _chirp_endpoints(rng, f0, fs)
    gate = np.zeros_like(local)
    for _ in range(int(rng.integers(2, 5))):
        start = float(rng.uniform(0.0, 0.8 * duration))
        length = float(rng.uniform(0.15, 0.4)) * duration
        edge = max(0.15, 0.2 * length)
        gate = np.maximum(gate, smoothstep((local - start) / edge) * smoothstep((start + length - local) / edge))
    if float(gate.max()) < 1e-6:
        gate = np.ones_like(local)
    return gate * np.sin(_sweep(local, fa, fb, duration, rng.random() < 0.5) + rng.uniform(0.0, 2.0 * np.pi))


def _innovations(rng, n: int, kind: str | None = None) -> np.ndarray:
    kind = kind or str(rng.choice(["gaussian", "gaussian", "laplace", "student", "sparse"]))
    if kind == "gaussian":
        return rng.standard_normal(n)
    if kind == "laplace":
        return rng.laplace(0.0, 1.0 / math.sqrt(2.0), n)
    if kind == "student":
        return rng.standard_t(3.0, n) / math.sqrt(3.0)
    p = 0.03
    return (rng.random(n) < p) * rng.standard_normal(n) / math.sqrt(p)


def _stationary(a: Sequence[float], radius: float, rng, n: int, innovation: str | None = None) -> np.ndarray:
    burn = int(min(30000, math.ceil(8.0 / max(1.0 - radius, 2e-4))))
    return lfilter([1.0], list(a), _innovations(rng, n + burn, innovation))[burn:]


def comp_ar1(rng, t, f0, fs):
    phi = math.exp(-2.0 * math.pi * f0 / fs)
    return _stationary([1.0, -phi], phi, rng, t.size)


def comp_ou(rng, t, f0, fs):
    phi = math.exp(-2.0 * math.pi * f0 * float(rng.uniform(0.5, 2.0)) / fs)
    return _stationary([1.0, -phi], phi, rng, t.size, str(rng.choice(["gaussian", "laplace", "sparse"])))


def _ar2(rng, t, f0, fs, q):
    r = min(math.exp(-math.pi * f0 / (q * fs)), 0.9995)
    omega = 2.0 * math.pi * f0 / fs * math.sqrt(max(1.0 - 1.0 / (4.0 * q * q), 0.05))
    return _stationary([1.0, -2.0 * r * math.cos(omega), r * r], r, rng, t.size)


def comp_ar2(rng, t, f0, fs):
    return _ar2(rng, t, f0, fs, float(rng.uniform(1.0, 4.0)))


def comp_damped_oscillator(rng, t, f0, fs):
    return _ar2(rng, t, f0, fs, float(rng.uniform(5.0, 20.0)))


def comp_smooth_noise(rng, t, f0, fs):
    n = t.size
    fc = f0 * float(rng.uniform(0.6, 1.5))
    nfft = sfft.next_fast_len(int(min(2**18, max(2 * n, 6.0 * fs / fc))))
    spectrum = np.fft.rfft(rng.standard_normal(nfft))
    freq = np.fft.rfftfreq(nfft, 1.0 / fs)
    return np.fft.irfft(spectrum * np.exp(-0.5 * (freq / fc) ** 2), nfft)[:n]


def comp_gaussian_pulses(rng, t, f0, fs):
    duration = float(t[-1] - t[0])
    k = int(rng.integers(2, 7))
    sigma = np.clip(rng.uniform(0.25, 0.6, k) / max(f0, 1e-3), 0.7 / _fcap(fs), 0.3 * duration)
    centers = rng.uniform(t[0], t[-1], k)
    height = rng.choice([-1.0, 1.0], k) * rng.uniform(0.4, 1.0, k)
    return np.sum(height[:, None] * np.exp(-0.5 * ((t[None, :] - centers[:, None]) / sigma[:, None]) ** 2), axis=0)


def comp_smooth_steps(rng, t, f0, fs):
    k = int(rng.integers(2, 7))
    width = np.maximum(rng.uniform(0.5, 2.0, k) / (2.0 * math.pi * max(f0, 1e-3)), 1.0 / _fcap(fs))
    centers = rng.uniform(t[0], t[-1], k)
    height = rng.uniform(-1.0, 1.0, k)
    return np.sum(height[:, None] * np.tanh((t[None, :] - centers[:, None]) / width[:, None]), axis=0)


def comp_wavelet_bursts(rng, t, f0, fs):
    k = int(rng.integers(1, 5))
    f0 = min(f0, _fcap(fs))
    sigma = rng.uniform(1.0, 3.0, k) / max(f0, 1e-3)
    centers = rng.uniform(t[0], t[-1], k)
    height = rng.choice([-1.0, 1.0], k) * rng.uniform(0.4, 1.0, k)
    phase = rng.uniform(0.0, 2.0 * np.pi, k)
    dt = t[None, :] - centers[:, None]
    return np.sum(height[:, None] * np.cos(2.0 * np.pi * f0 * dt + phase[:, None]) * np.exp(-0.5 * (dt / sigma[:, None]) ** 2), axis=0)


def comp_transient_train(rng, t, f0, fs):
    duration = float(t[-1] - t[0])
    k = int(min(200, max(2, rng.poisson(f0 * float(rng.uniform(0.3, 1.0)) * duration))))
    centers = rng.uniform(t[0], t[-1], k)
    tau = max(float(rng.uniform(0.5, 1.5)) / (2.0 * math.pi * max(f0, 1e-3)), 2.0 / fs)
    height = rng.choice([-1.0, 1.0], k) * rng.uniform(0.4, 1.0, k)
    s = np.maximum(t[None, :] - centers[:, None], 0.0) / tau
    return np.sum(height[:, None] * s * np.exp(1.0 - s) * (t[None, :] >= centers[:, None]), axis=0)


def comp_spline_knots(rng, t, f0, fs):
    spacing = max(float(rng.uniform(0.7, 1.4)) / (2.0 * max(f0, 1e-3)), 2.5 / fs)
    knots = np.arange(t[0] - spacing, t[-1] + 2.0 * spacing, spacing)
    return CubicSpline(knots, rng.uniform(-1.0, 1.0, knots.size))(t)


def comp_min_jerk(rng, t, f0, fs):
    """Dwell/move cycles: minimum-jerk transitions between random targets with random dwell times and reversals."""

    duration = float(t[-1] - t[0])
    starts, lengths, jumps = [], [], []
    cursor, level = float(t[0]) - float(rng.uniform(0.0, 0.5)) / max(f0, 1e-3), 0.0
    while cursor < t[-1] and len(starts) < 400:
        move = min(max(float(rng.uniform(0.6, 1.6)) / (2.0 * max(f0, 1e-3)), 3.0 / fs), duration)
        target = float(rng.uniform(-1.0, 1.0))
        starts.append(cursor)
        lengths.append(move)
        jumps.append(target - level)
        level = target
        cursor += move + float(rng.uniform(0.0, 2.0)) * move
    s = np.clip((t[None, :] - np.asarray(starts)[:, None]) / np.asarray(lengths)[:, None], 0.0, 1.0)
    profile = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    return np.sum(np.asarray(jumps)[:, None] * profile, axis=0)


_SWITCH_BASES = ("harmonic", "ar2", "quasiperiodic", "chirp_linear", "damped_oscillator")


def comp_regime_switch(rng, t, f0, fs):
    """Piecewise bandwidth/amplitude regimes blended with smooth (>= 0.3 s) transitions."""

    duration = float(t[-1] - t[0])
    segments = int(rng.integers(2, 4))
    bounds = np.sort(rng.uniform(0.2, 0.8, segments - 1)) * duration + t[0]
    width = float(rng.uniform(0.3, 1.0))
    steps = [0.5 * (1.0 + np.tanh((t - b) / (0.25 * width))) for b in bounds]
    weights = [1.0 - steps[0]] + [steps[i - 1] - steps[i] for i in range(1, segments - 1)] + [steps[-1]]
    y = np.zeros_like(t)
    for w in weights:
        f_seg = min(f0 * 2.0 ** float(rng.uniform(-1.0, 1.0)), _fcap(fs))
        name = str(rng.choice(_SWITCH_BASES))
        y += w * float(rng.uniform(0.3, 1.0)) * peak_normalize(make_component(name, rng, t, f_seg, fs))
    return y


COMPONENTS: dict[str, Callable[..., np.ndarray]] = {
    "harmonic": comp_harmonic,
    "quasiperiodic": comp_quasiperiodic,
    "close_peaks": comp_close_peaks,
    "chirp_linear": comp_chirp_linear,
    "chirp_log": comp_chirp_log,
    "chirp_crossing": comp_chirp_crossing,
    "chirp_intermittent": comp_chirp_intermittent,
    "ar1": comp_ar1,
    "ar2": comp_ar2,
    "damped_oscillator": comp_damped_oscillator,
    "ou": comp_ou,
    "smooth_noise": comp_smooth_noise,
    "gaussian_pulses": comp_gaussian_pulses,
    "smooth_steps": comp_smooth_steps,
    "wavelet_bursts": comp_wavelet_bursts,
    "transient_train": comp_transient_train,
    "spline_knots": comp_spline_knots,
    "min_jerk": comp_min_jerk,
    "regime_switch": comp_regime_switch,
}

GROUPS: dict[str, tuple[str, ...]] = {
    "harmonic": ("harmonic", "quasiperiodic", "close_peaks"),
    "chirp": ("chirp_linear", "chirp_log", "chirp_crossing", "chirp_intermittent"),
    "colored": ("ar1", "ar2", "damped_oscillator", "ou", "smooth_noise"),
    "burst": ("gaussian_pulses", "smooth_steps", "wavelet_bursts", "transient_train"),
    "spline": ("spline_knots", "min_jerk"),
    "regime_switch": ("regime_switch",),
}
GROUP_WEIGHTS: dict[str, float] = {
    "harmonic": 0.22,
    "chirp": 0.12,
    "colored": 0.20,
    "burst": 0.10,
    "spline": 0.12,
    "regime_switch": 0.06,
    "hybrid": 0.18,  # a mixture of components from different groups inside one source
}
assert set(GROUP_WEIGHTS) == set(GROUPS) | {"hybrid"} and abs(sum(GROUP_WEIGHTS.values()) - 1.0) < 1e-12

# Analytic tone/chirp sums already have all frequencies below the cap; everything else is low-passed.
_ANALYTIC = frozenset({"harmonic", "quasiperiodic", "close_peaks", "chirp_linear", "chirp_log", "chirp_crossing"})


# Held-out mechanisms for the OOD suite: deliberately absent from COMPONENTS / GROUPS.
def _ood_harmonics(rng, t, f0, fs, odd_only: bool):
    cap = _fcap(fs)
    local = t - t[0]
    duration = max(float(local[-1]), 1e-9)
    fm_hi = float(rng.uniform(0.3, 1.0))
    k_max = max(1, int((cap - fm_hi) // max(f0, 1e-3)))
    k_max = min(k_max, 40)
    y = np.zeros_like(local)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    for k in range(1, k_max + 1):
        if odd_only and k % 2 == 0:
            continue
        sign = 1.0 if odd_only else (-1.0) ** (k + 1)
        y += sign * np.sin(2.0 * np.pi * k * f0 * local + k * phase) / k
    chirp_am = np.sin(_sweep(local, float(rng.uniform(0.05, 0.2)), fm_hi, duration, False) + rng.uniform(0.0, 2.0 * np.pi))
    return (1.0 + float(rng.uniform(0.3, 0.7)) * chirp_am) * y


def ood_sawtooth_chirp_am(rng, t, f0, fs):
    return _ood_harmonics(rng, t, f0, fs, odd_only=False)


def ood_square_chirp_am(rng, t, f0, fs):
    return _ood_harmonics(rng, t, f0, fs, odd_only=True)


OOD_COMPONENTS: dict[str, Callable[..., np.ndarray]] = {
    "sawtooth_chirp_am": ood_sawtooth_chirp_am,
    "square_chirp_am": ood_square_chirp_am,
}


def make_component(name: str, rng: np.random.Generator, t: np.ndarray, f0: float, fs: float) -> np.ndarray:
    """Evaluate component ``name`` at the sample times ``t`` and band-limit it below ``0.4 fs``."""

    fn = COMPONENTS.get(name) or OOD_COMPONENTS.get(name)
    if fn is None:
        raise ValueError(f"Unknown waveform component {name!r}.")
    y = np.asarray(fn(rng, t, min(f0, _fcap(fs)), fs), dtype=np.float64)
    if name not in _ANALYTIC and name not in OOD_COMPONENTS:
        y = bandlimit(y, fs)
    return y


# --------------------------------------------------------------------------------------------------------------------
# plans (discrete choices + scalar parameters) and their realisation
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AxisPlan:
    axis: int
    group: str  # a GROUPS key, "hybrid" or an OOD label
    components: tuple[str, ...]
    weights: tuple[float, ...]
    amplitude_rad: float  # peak excursion a_i of the (fast) motion about the offset
    offset_rad: float  # static true offset m_i
    f0_hz: float  # target dominant/characteristic frequency
    slow_amplitude_rad: float = 0.0  # genuine slow motion (true_offset_slow_motion)
    slow_f0_hz: float = 0.0

    @property
    def label(self) -> str:
        return self.components[0] if self.group != "hybrid" else "hybrid:" + "+".join(self.components)


@dataclass(frozen=True)
class DependencePlan:
    mechanism: str = "independent"
    rho: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lag_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    latent_component: str = "smooth_noise"
    latent_f0_hz: float = 1.0
    kappa: float = 0.0
    nonlinear_g: str = "tanh"
    nonlinear_pair: tuple[int, int] = (0, 1)  # theta_j += kappa g(theta_i) with (i, j)
    own_weight: float = 1.0  # weight of the target's own motion in the nonlinear mechanism
    coupling_switch: bool = False


@dataclass(frozen=True)
class SourcePlan:
    axes: tuple[AxisPlan, AxisPlan, AxisPlan]
    dependence: DependencePlan
    fs: float
    n_samples: int
    rest_seconds: float = 0.0  # > 0: known-rest protocol (angles exactly 0, then a cosine ramp)
    ramp_seconds: float = 0.5
    pitch_bound_rad: float | None = 1.25
    special: str = "none"  # "none" | "identical" | "rotational_symmetric"
    prior_mode: str = "axis_specific"
    overlap: bool = False

    @property
    def rest_samples(self) -> int:
        return int(round(self.rest_seconds * self.fs)) if self.rest_seconds > 0.0 else 0


@dataclass(frozen=True)
class SourceSet:
    theta: np.ndarray  # [N, 3] clean source angles
    latent: np.ndarray | None  # [N, 3] standardised per-axis latent actually mixed in (shared/lagged mechanisms)
    info: dict[str, Any]  # private metadata


CORRELATED_MECHANISMS: tuple[str, ...] = (
    "shared_latent",
    "lagged_latent",
    "state_space",
    "nonlinear",
    "phase_locked",
    "shared_oscillators",
)
MECHANISM_WEIGHTS: tuple[float, ...] = (0.30, 0.20, 0.18, 0.12, 0.10, 0.10)
ALL_MECHANISMS: tuple[str, ...] = ("independent",) + CORRELATED_MECHANISMS
NONLINEAR_FUNCTIONS: tuple[str, ...] = ("tanh", "square", "sin")


def rest_ramp(n: int, fs: float, rest_seconds: float, ramp_seconds: float) -> np.ndarray:
    """0 on the rest samples (and exactly 0 at the first motion sample), cosine rise over ``ramp_seconds``, then 1."""

    rest_n = int(round(rest_seconds * fs))
    ramp_n = max(1, int(round(ramp_seconds * fs)))
    idx = np.arange(n)
    ramp = np.ones(n)
    ramp[idx <= rest_n] = 0.0
    rising = (idx > rest_n) & (idx < rest_n + ramp_n)
    ramp[rising] = 0.5 * (1.0 - np.cos(np.pi * (idx[rising] - rest_n) / ramp_n))
    return ramp


def draw_axis_plans(
    rng: np.random.Generator,
    *,
    fs: float,
    mode: str = "axis_specific",
    offsets: bool = True,
    overlap: bool | None = None,
    peak_cap: float | None = None,
    singular_pitch: bool = False,
    slow_motion: bool = False,
    components: Sequence[str] | None = None,
    group: str | None = None,
) -> tuple[tuple[AxisPlan, AxisPlan, AxisPlan], bool]:
    """Draw the three :class:`AxisPlan`; returns ``(plans, overlap_used)``.

    ``mode``: ``axis_specific`` (the declared mechanism), ``exchangeable`` (all axes iid from axis 0's prior, the same
    peak cap for every axis so the joint law stays exchangeable) or ``identical`` (one plan repeated).
    """

    if mode not in ("axis_specific", "exchangeable", "identical"):
        raise ValueError(f"Unknown prior mode {mode!r}.")
    if overlap is None:
        overlap = bool(mode == "axis_specific" and rng.random() < OVERLAP_PROBABILITY)
    cap = _fcap(fs)
    plans: list[AxisPlan] = []
    shared: AxisPlan | None = None
    for axis in range(3):
        if mode == "identical" and shared is not None:
            plans.append(replace(shared, axis=axis))
            continue
        prior = AXIS_PRIORS[0 if mode != "axis_specific" else axis]
        band = OVERLAP_BAND_HZ if overlap else prior.frequency_hz
        f0 = min(log_uniform(rng, *band), cap)
        for _ in range(100):
            amplitude = float(rng.uniform(*prior.amplitude_rad))
            offset = float(rng.uniform(-prior.offset_half_range_rad, prior.offset_half_range_rad)) if offsets else 0.0
            if peak_cap is None or amplitude + abs(offset) <= peak_cap:
                break
        else:  # pragma: no cover - the prior always admits a feasible draw
            amplitude, offset = min(amplitude, peak_cap - abs(offset)), offset
        slow_amp = slow_f0 = 0.0
        if singular_pitch and axis == PITCH_AXIS:
            amplitude, offset = float(rng.uniform(1.25, 1.5)), 0.0
        if slow_motion:
            amplitude *= float(rng.uniform(0.3, 0.8))
            slow_amp = float(rng.uniform(*SLOW_MOTION_AMPLITUDE_RAD))
            slow_f0 = log_uniform(rng, *SLOW_MOTION_FREQUENCY_HZ)
        chosen_group, chosen = _draw_components(rng, components, group)
        weights = tuple(float(w) for w in rng.uniform(0.4, 1.0, len(chosen))) if len(chosen) > 1 else (1.0,)
        plan = AxisPlan(axis, chosen_group, tuple(chosen), weights, amplitude, offset, f0, slow_amp, slow_f0)
        plans.append(plan)
        if mode == "identical":
            shared = plan
    return (plans[0], plans[1], plans[2]), bool(overlap)


def _draw_components(rng, components: Sequence[str] | None, group: str | None) -> tuple[str, list[str]]:
    if components is not None:
        return ("hybrid" if len(components) > 1 else "custom"), list(components)
    names = list(GROUP_WEIGHTS)
    chosen_group = group or str(rng.choice(names, p=np.asarray([GROUP_WEIGHTS[g] for g in names])))
    if chosen_group != "hybrid":
        members = GROUPS[chosen_group]
        return chosen_group, [str(members[int(rng.integers(len(members)))])]
    group_names = list(GROUPS)
    picks = rng.choice(len(group_names), size=int(rng.integers(2, 4)), replace=False)
    return "hybrid", [str(GROUPS[group_names[int(i)]][int(rng.integers(len(GROUPS[group_names[int(i)]])))]) for i in picks]


def draw_dependence_plan(rng: np.random.Generator, mechanism: str) -> DependencePlan:
    """Draw the parameters of a dependence mechanism (signed couplings, lags in +-[0.05, 1.0] s, ...)."""

    if mechanism not in ALL_MECHANISMS:
        raise ValueError(f"Unknown dependence mechanism {mechanism!r}.")
    if mechanism == "independent":
        return DependencePlan()
    rho = tuple(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 0.95)) for _ in range(3))
    lag = tuple(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, MAX_LAG_S)) for _ in range(3))
    pool = ("smooth_noise", "ar2", "spline_knots", "harmonic", "quasiperiodic", "damped_oscillator")
    pair = rng.permutation(3)[:2]
    return DependencePlan(
        mechanism=mechanism,
        rho=rho,
        lag_s=lag if mechanism == "lagged_latent" else (0.0, 0.0, 0.0),
        latent_component=str(pool[int(rng.integers(len(pool)))]),
        latent_f0_hz=log_uniform(rng, 0.2, 2.5),
        kappa=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 2.0)),
        nonlinear_g=str(NONLINEAR_FUNCTIONS[int(rng.integers(len(NONLINEAR_FUNCTIONS)))]),
        nonlinear_pair=(int(pair[0]), int(pair[1])),
        coupling_switch=bool(mechanism == "shared_latent" and rng.random() < 0.15),
    )


def draw_mechanism(rng: np.random.Generator) -> str:
    return str(rng.choice(CORRELATED_MECHANISMS, p=np.asarray(MECHANISM_WEIGHTS)))


# --------------------------------------------------------------------------------------------------------------------
# realisation
# --------------------------------------------------------------------------------------------------------------------
def axis_signal(rng: np.random.Generator, plan: AxisPlan, t: np.ndarray, fs: float) -> np.ndarray:
    """Standardised (zero mean, unit std) source from the plan's component mixture (the ``g_ik`` of Eq. 3.1)."""

    total = np.zeros_like(t)
    for name, weight in zip(plan.components, plan.weights):
        part = peak_normalize(make_component(name, rng, t, plan.f0_hz, fs))
        total += weight * part
    out = standardize(total)
    if not np.any(out):  # degenerate draw (e.g. a pulse outside the record): fall back to a tone at f0
        out = standardize(np.sin(2.0 * np.pi * plan.f0_hz * t + rng.uniform(0.0, 2.0 * np.pi)))
    return out


def _orthogonalize(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    return standardize(x - (float(x @ c) / max(float(c @ c), 1e-300)) * c)


def _latents(rng, dep: DependencePlan, n: int, fs: float) -> tuple[np.ndarray, list[int]]:
    """Per-axis latent ``c_i(t) = c(t - tau_i)`` as a standardised ``[n, 3]`` array plus the integer lags (samples)."""

    if dep.mechanism == "shared_oscillators":
        t = np.arange(n) / fs
        fa = log_uniform(rng, 0.2, 2.5)
        fb = log_uniform(rng, 0.2, 2.5)
        c1 = np.sin(2.0 * np.pi * fa * t + rng.uniform(0.0, 2.0 * np.pi)) * (1.0 + 0.3 * np.sin(2.0 * np.pi * 0.1 * t))
        c2 = np.sin(2.0 * np.pi * fb * t + rng.uniform(0.0, 2.0 * np.pi)) + 0.4 * np.sin(
            2.0 * np.pi * min(2.0 * fb, _fcap(fs)) * t + rng.uniform(0.0, 2.0 * np.pi)
        )
        alpha = rng.uniform(0.0, np.pi, 3)
        c = np.stack([standardize(math.cos(a) * standardize(c1) + math.sin(a) * standardize(c2)) for a in alpha], axis=1)
        return c, [0, 0, 0]
    shifts = [int(round(lag * fs)) for lag in dep.lag_s] if dep.mechanism == "lagged_latent" else [0, 0, 0]
    pad = max(abs(s) for s in shifts) + 2
    tt = np.arange(-pad, n + pad) / fs
    c_ext = standardize(make_component(dep.latent_component, rng, tt, dep.latent_f0_hz, fs))
    columns = [standardize(c_ext[pad - s : pad - s + n]) for s in shifts]
    return np.stack(columns, axis=1), shifts


def _nonlinear_h(u: np.ndarray, name: str, fs: float) -> np.ndarray:
    """Standardised ``g(u)``, band-limited again because a nonlinearity widens the spectrum (``u^2`` doubles it)."""

    if name == "tanh":
        raw = np.tanh(1.5 * u)
    elif name == "square":
        raw = u * u
    elif name == "sin":
        raw = np.sin(1.5 * u)
    else:
        raise ValueError(f"Unknown nonlinear function {name!r}.")
    return standardize(bandlimit(raw, fs))


def _state_space(rng, f_hz: Sequence[float], n: int, fs: float) -> tuple[np.ndarray, dict[str, Any]]:
    """``z_{n+1} = M z_n + L eps_n`` with three damped-oscillator blocks, weak cross-coupling and correlated innovations."""

    f = np.asarray(f_hz, dtype=np.float64)
    q = rng.uniform(2.0, 10.0, 3)
    radius = np.minimum(np.exp(-np.pi * f / (q * fs)), 0.998)
    omega = 2.0 * np.pi * f / fs
    base = np.zeros((6, 6))
    for i in range(3):
        c, s = math.cos(omega[i]), math.sin(omega[i])
        base[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = radius[i] * np.array([[c, -s], [s, c]])
    coupling = rng.standard_normal((6, 6))
    for i in range(3):
        coupling[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = 0.0
    coupling *= float(rng.uniform(0.02, 0.12))
    transition = base + coupling
    while float(np.max(np.abs(np.linalg.eigvals(transition)))) > 0.9985 and np.any(coupling):
        coupling *= 0.5
        transition = base + coupling
    eigenvalues, vectors = np.linalg.eig(transition)
    spectral_radius = float(np.max(np.abs(eigenvalues)))
    # correlated innovations: unit rows r_i = normalise(s_i e + 0.5 xi_i) give a valid correlation matrix C = R R^T
    common = rng.standard_normal(3)
    common /= np.linalg.norm(common)
    sign = rng.choice([-1.0, 1.0], 3)
    rows = sign[:, None] * common[None, :] + 0.5 * rng.standard_normal((3, 3))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    corr = rows @ rows.T
    chol = np.linalg.cholesky(corr + 1e-12 * np.eye(3))
    selector = np.zeros((6, 3))
    selector[0, 0] = selector[2, 1] = selector[4, 2] = 1.0
    burn = int(min(20000, math.ceil(10.0 / max(1.0 - spectral_radius, 1e-3))))
    xi3 = rng.standard_normal((n + burn, 3))
    xi6 = rng.standard_normal((n + burn, 6))
    innovation = (xi3 @ chol.T) @ selector.T + 0.05 * xi6  # innovation covariance G C G^T + 0.05^2 I is positive definite
    modal = innovation @ np.linalg.inv(vectors).T
    states = np.empty_like(modal)
    for k in range(6):
        states[:, k] = lfilter([1.0], [1.0, -eigenvalues[k]], modal[:, k])
    z = (states @ vectors.T).real[burn:]
    info = {
        "spectral_radius": spectral_radius,
        "innovation_corr": corr.tolist(),
        "damping_radius": radius.tolist(),
        "coupling_scale": float(np.max(np.abs(coupling))),
    }
    # resonances of the coupled blocks are not hard band-limited: low-pass them like every other source
    columns = [standardize(bandlimit(z[:, k], fs)) for k in (0, 2, 4)]
    return np.stack(columns, axis=1), info


def _phase_locked(rng, f_hz: Sequence[float], n: int, fs: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Common phase psi(t); axis i oscillates at p_i * psi with fixed phase offsets (positive/negative locking)."""

    t = np.arange(n) / fs
    cap = _fcap(fs)
    carrier = float(f_hz[0])
    ratios = [1] + [int(np.clip(round(float(f) / carrier), 1, 8)) for f in f_hz[1:]]
    ratios = [r if r * carrier <= 0.8 * cap else max(1, int(0.8 * cap // carrier)) for r in ratios]
    sigma = float(rng.uniform(0.02, 0.12))
    wander = np.concatenate(([0.0], np.cumsum(sigma * math.sqrt(1.0 / fs) * rng.standard_normal(n - 1))))
    psi = 2.0 * np.pi * carrier * t + rng.uniform(0.0, 2.0 * np.pi) + wander
    delta = rng.uniform(0.0, 2.0 * np.pi, 3) + np.where(rng.random(3) < 0.5, np.pi, 0.0)
    columns = []
    for i in range(3):
        y = np.sin(ratios[i] * psi + delta[i])
        if 2 * ratios[i] * carrier <= 0.9 * cap:
            y = y + float(rng.uniform(0.0, 0.4)) * np.sin(2.0 * ratios[i] * psi + float(rng.uniform(0.0, 2.0 * np.pi)))
        columns.append(standardize(bandlimit(y, fs)))  # phase wander widens the harmonics' sidebands
    return np.stack(columns, axis=1), {"carrier_hz": carrier, "locking_ratios": ratios, "phase_offsets": delta.tolist()}


def _slow_motion(rng, t: np.ndarray, f_slow: float, fs: float) -> np.ndarray:
    drift = standardize(comp_ar2(rng, t, f_slow, fs)) if f_slow * (t[-1] - t[0]) > 0.5 else 0.0
    return peak_normalize(np.sin(2.0 * np.pi * f_slow * t + rng.uniform(0.0, 2.0 * np.pi)) + 0.3 * drift)


def realize_sources(plan: SourcePlan, rng: np.random.Generator) -> SourceSet:
    """Generate ``theta_s`` ``[N, 3]`` (and private metadata) for ``plan`` from the waveform stream ``rng``."""

    n, fs = int(plan.n_samples), float(plan.fs)
    t = np.arange(n) / fs
    dep = plan.dependence
    axes = plan.axes
    latent: np.ndarray | None = None
    mech_info: dict[str, Any] = {"mechanism": dep.mechanism}

    if plan.special == "rotational_symmetric":
        return _realize_rotational_symmetric(plan, rng, t)

    if dep.mechanism == "state_space":
        z, extra = _state_space(rng, [a.f0_hz for a in axes], n, fs)
        mech_info.update(extra)
    elif dep.mechanism == "phase_locked":
        z, extra = _phase_locked(rng, [a.f0_hz for a in axes], n, fs)
        mech_info.update(extra)
    else:
        if plan.special == "identical":
            base = axis_signal(rng, axes[0], t, fs)
            u = np.stack([base, base, base], axis=1)
        else:
            u = np.stack([axis_signal(rng, a, t, fs) for a in axes], axis=1)
        z = u.copy()
        if dep.mechanism in ("shared_latent", "lagged_latent", "shared_oscillators"):
            latent, shifts = _latents(rng, dep, n, fs)
            rho = np.asarray(dep.rho)
            if dep.coupling_switch:
                switch = smoothstep((t - float(rng.uniform(0.3, 0.7)) * t[-1]) / float(rng.uniform(0.3, 1.0)))
                rho_alt = np.asarray([float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 0.95)) for _ in range(3)])
            for i in range(3):
                own = _orthogonalize(u[:, i], latent[:, i])
                if dep.coupling_switch:
                    r_t = (1.0 - switch) * rho[i] + switch * rho_alt[i]
                    z[:, i] = np.sqrt(1.0 - r_t * r_t) * own + r_t * latent[:, i]
                else:
                    z[:, i] = math.sqrt(1.0 - rho[i] ** 2) * own + rho[i] * latent[:, i]
            mech_info.update(
                rho=list(map(float, rho)),
                lag_samples=shifts,
                lag_s=[s / fs for s in shifts],
                latent_corr_realized=[float(np.corrcoef(z[:, i], latent[:, i])[0, 1]) for i in range(3)],
                latent_component=dep.latent_component if dep.mechanism != "shared_oscillators" else "two_tones",
                coupling_switch=bool(dep.coupling_switch),
            )
        elif dep.mechanism == "nonlinear":
            i, j = dep.nonlinear_pair
            z[:, j] = standardize(dep.own_weight * u[:, j] + dep.kappa * _nonlinear_h(u[:, i], dep.nonlinear_g, fs))
            mech_info.update(kappa=dep.kappa, g=dep.nonlinear_g, pair=[int(i), int(j)], own_weight=dep.own_weight)
        elif dep.mechanism != "independent":
            raise ValueError(f"Unknown dependence mechanism {dep.mechanism!r}.")

    amplitude = np.asarray([a.amplitude_rad for a in axes])
    offset = np.asarray([a.offset_rad for a in axes])
    normalized = np.stack([peak_normalize(z[:, i]) for i in range(3)], axis=1)
    theta = offset[None, :] + amplitude[None, :] * normalized
    if plan.special == "identical":
        theta = theta + 0.01 * amplitude[None, :] * rng.standard_normal((n, 3))  # "1 % noise"
    if any(a.slow_amplitude_rad > 0.0 for a in axes):
        slow = np.stack([_slow_motion(rng, t, max(a.slow_f0_hz, 1e-3), fs) for a in axes], axis=1)
        theta = theta + np.asarray([a.slow_amplitude_rad for a in axes])[None, :] * slow
    if plan.rest_seconds > 0.0:
        theta = theta * rest_ramp(n, fs, plan.rest_seconds, plan.ramp_seconds)[:, None]
    if plan.pitch_bound_rad is not None:
        theta[:, PITCH_AXIS] = soft_bound(theta[:, PITCH_AXIS], plan.pitch_bound_rad)
    info = describe_sources(theta, fs)
    info.update(_axis_info(plan, theta, fs))
    info["dependence"] = mech_info
    return SourceSet(theta=theta, latent=latent, info=info)


def _realize_rotational_symmetric(plan: SourcePlan, rng, t: np.ndarray) -> SourceSet:
    """Single rotation phi(t) about a uniformly random unit axis n: ``v_S = n sin(phi/2)``, ``theta = E(q_S)``."""

    fs = plan.fs
    ax = plan.axes[0]
    phi = ax.offset_rad + ax.amplitude_rad * peak_normalize(axis_signal(rng, ax, t, fs))
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    q = np.concatenate((np.cos(0.5 * phi)[:, None], np.sin(0.5 * phi)[:, None] * axis[None, :]), axis=1)
    theta = geo.quat_to_angles(q)
    info = describe_sources(theta, fs)
    info.update(_axis_info(plan, theta, fs))
    info["dependence"] = {
        "mechanism": "rotational_symmetric",
        "rotation_axis_source": axis.tolist(),
        "phi_peak_rad": float(np.max(np.abs(phi))),
    }
    return SourceSet(theta=theta, latent=None, info=info)


# --------------------------------------------------------------------------------------------------------------------
# realised finite-record statistics (private metadata)
# --------------------------------------------------------------------------------------------------------------------
def pearson_matrix(theta: np.ndarray) -> np.ndarray:
    centered = theta - theta.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    safe = np.where(norms > 1e-12, norms, np.inf)
    corr = (centered.T @ centered) / (safe[:, None] * safe[None, :])
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def lagged_correlation(theta: np.ndarray, fs: float, max_lag_s: float = MAX_LAG_S) -> tuple[np.ndarray, np.ndarray]:
    """Per pair ``(i, j)``: max |corr| over |lag| <= ``max_lag_s`` and the signed lag (s) where it occurs.

    ``lag > 0`` means ``x_i(t) ~ x_j(t - lag)`` (``x_i`` is the delayed copy).
    """

    n = theta.shape[0]
    centered = theta - theta.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    safe = np.where(norms > 1e-12, norms, np.inf)
    nfft = sfft.next_fast_len(2 * n)
    spec = np.fft.rfft(centered, nfft, axis=0)
    max_lag = int(min(round(max_lag_s * fs), n - 1))
    lags = np.arange(-max_lag, max_lag + 1)
    best = np.zeros((3, 3))
    best_lag = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            cc = np.fft.irfft(spec[:, i] * np.conj(spec[:, j]), nfft)[lags % nfft] / (safe[i] * safe[j])
            k = int(np.argmax(np.abs(cc)))
            best[i, j] = min(abs(float(cc[k])), 1.0)
            best_lag[i, j] = lags[k] / fs
    return best, best_lag


def describe_sources(theta: np.ndarray, fs: float) -> dict[str, Any]:
    lagged, lag_at = lagged_correlation(theta, fs)
    centered = theta - theta.mean(axis=0, keepdims=True)
    squares = pearson_matrix(centered * centered)
    off = ~np.eye(3, dtype=bool)
    return {
        "pearson_corr": pearson_matrix(theta).tolist(),
        "max_abs_pearson_offdiag": float(np.max(np.abs(pearson_matrix(theta))[off])),
        "lagged_corr_max_abs": lagged.tolist(),
        "lagged_corr_lag_s": lag_at.tolist(),
        "max_abs_lagged_corr_1s": float(np.max(lagged[off])),
        "corr_of_squares": squares.tolist(),
        "max_abs_corr_of_squares": float(np.max(np.abs(squares)[off])),
    }


def _axis_info(plan: SourcePlan, theta: np.ndarray, fs: float) -> dict[str, Any]:
    peak = np.max(np.abs(theta - np.median(theta, axis=0, keepdims=True)), axis=0)
    return {
        "prior_mode": plan.prior_mode,
        "label_mechanism": "axis_specific_prior" if plan.prior_mode == "axis_specific" else plan.prior_mode,
        "frequency_bands_overlap": bool(plan.overlap),
        "special": plan.special,
        "family_labels": [a.label for a in plan.axes],
        "family_groups": [a.group for a in plan.axes],
        "amplitudes_rad": [float(a.amplitude_rad) for a in plan.axes],
        "slow_amplitudes_rad": [float(a.slow_amplitude_rad) for a in plan.axes],
        "offsets_rad": [float(a.offset_rad) for a in plan.axes],
        "f0_target_hz": [float(a.f0_hz) for a in plan.axes],
        "dominant_freq_hz": [dominant_frequency(theta[:, i], fs) for i in range(3)],
        "spectral_centroid_hz": [spectral_centroid(theta[:, i], fs) for i in range(3)],
        "peak_abs_deviation_rad": [float(v) for v in peak],
        "max_abs_theta_rad": [float(v) for v in np.max(np.abs(theta), axis=0)],
        "max_abs_pitch_rad": float(np.max(np.abs(theta[:, PITCH_AXIS]))),
        "rest_seconds": float(plan.rest_seconds),
    }
