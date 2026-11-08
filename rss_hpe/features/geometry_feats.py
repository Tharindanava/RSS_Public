"""Record preparation plus geometry, raw-shape and metadata features (design Sec. 5.1, 5.7).

Everything here reads only the public fields of an :class:`ObserverRecord` (``t``, ``q_r``, ``fs``, the public
metadata keys, ``rest_mask`` and ``rest_reference``); ``case_id`` is never touched.

``prepare_record`` is the single entry point that fixes quaternion signs: raw dot-product sign flips are counted first,
then the record is made temporally coherent and globally canonical (the first non-negligible component of the first
sample, ``w`` in practice, is made non-negative). Features are therefore identical for ``q`` and ``-q`` of the whole
record. The analysis view is the mean-centred record; the original (signed) means stay available as features.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord

from rss_hpe import geometry as geo
from rss_hpe.records import BIAS_MODES, ObserverRecord

STEP_STATS: tuple[str, ...] = ("mean", "std", "max", "q25", "q50", "q75", "q95")
CHANNEL_STATS: tuple[str, ...] = ("mean", "std", "min", "max", "q05", "q25", "q50", "q75", "q95", "skew", "kurt")
_STEP_QUANTILES = (0.25, 0.5, 0.75, 0.95)
_CHANNEL_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
GIMBAL_NEAR_RAD = 0.1
MOMENT_FLOOR = 1e-20
NORM_LOG_FLOOR = 1e-16
MIN_REST_SAMPLES = 4
SIGN_TOL = 1e-12


@dataclass(frozen=True)
class PreparedRecord:
    """Sign-coherent, canonical view of one observer record shared by all feature groups."""

    t: np.ndarray  # [N]
    fs: float
    q: np.ndarray  # [N, 4] unit, temporally coherent, globally canonical
    mean: np.ndarray  # [4] signed channel means of q
    qc: np.ndarray  # [N, 4] mean-centred analysis view
    n_flips: int  # raw consecutive dot products < 0 BEFORE coherence
    norm_residual: np.ndarray  # [N] |q_raw| - 1

    @property
    def n(self) -> int:
        return int(self.q.shape[0])


def _lead_sign(first: np.ndarray) -> float:
    for c in first:
        if abs(c) > SIGN_TOL:
            return 1.0 if c > 0.0 else -1.0
    return 1.0


def prepare_record(observer: ObserverRecord) -> PreparedRecord:
    raw = observer.q_r
    n_flips = int(np.count_nonzero(np.einsum("ij,ij->i", raw[1:], raw[:-1]) < 0.0))
    q = geo.coherent_signs(raw)
    if _lead_sign(q[0]) < 0.0:
        q = -q
    mean = q.mean(axis=0)
    return PreparedRecord(
        t=observer.t,
        fs=observer.fs,
        q=q,
        mean=mean,
        qc=q - mean,
        n_flips=n_flips,
        norm_residual=np.linalg.norm(raw, axis=1) - 1.0,
    )


# --------------------------------------------------------------------------------------------------------------------
# geometry / raw shape
# --------------------------------------------------------------------------------------------------------------------
def geometry_feature_names(n_raw_points: int) -> tuple[str, ...]:
    return (
        "geometry/norm_res_log10_mean_abs",
        "geometry/norm_res_log10_max_abs",
        "geometry/sign_flips_log1p",
        "geometry/sign_flip_frac",
        *(f"geometry/step_rad_{s}" for s in STEP_STATS),
        *(f"geometry/step_rad_per_s_{s}" for s in STEP_STATS),
        "geometry/pitch_margin_min",
        "geometry/pitch_frac_near_gimbal",
        *(f"geometry/markley_{c}" for c in "wxyz"),
        "geometry/markley_angle",
        "geometry/geodesic_spread_mean",
        *(f"geometry/q{c}/{s}" for c in range(4) for s in CHANNEL_STATS),
        *(f"geometry/raw_q{c}_{j:02d}" for c in range(4) for j in range(n_raw_points)),
    )


def coarse_resample(q: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """``m`` bin-averaged quaternions ``[m, 4]`` (box low-pass, then renormalised) and their availability.

    Records shorter than ``m`` samples are linearly interpolated at the bin centres instead. Component averaging is
    valid because the signs are temporally coherent.
    """

    n = q.shape[0]
    if n >= m:
        edges = np.floor(np.linspace(0.0, float(n), m + 1) + 0.5).astype(np.int64)
        out = np.add.reduceat(q, edges[:-1], axis=0) / np.diff(edges)[:, None]
    else:
        centres = (np.arange(m) + 0.5) * n / m - 0.5
        out = np.stack([np.interp(centres, np.arange(n), q[:, c]) for c in range(4)], axis=1)
    norm = np.linalg.norm(out, axis=1)
    return out / np.maximum(norm, 1e-8)[:, None], norm > 1e-8


def geometry_features(prep: PreparedRecord, n_raw_points: int) -> tuple[np.ndarray, np.ndarray]:
    q, fs, n = prep.q, prep.fs, prep.n
    parts: list[np.ndarray] = []
    flags: list[np.ndarray] = []

    def add(values: np.ndarray, ok: np.ndarray | bool = True) -> None:
        values = np.asarray(values, dtype=np.float64)
        parts.append(values.reshape(-1))
        flags.append(np.broadcast_to(np.asarray(ok, dtype=bool), values.shape).reshape(-1))

    abs_res = np.abs(prep.norm_residual)
    add([np.log10(abs_res.mean() + NORM_LOG_FLOOR), np.log10(abs_res.max() + NORM_LOG_FLOOR)])
    add([np.log1p(prep.n_flips), prep.n_flips / max(n - 1, 1)])
    step = geo.quat_distance(q[1:], q[:-1])  # geodesic increment per sample, rad
    for scale in (1.0, fs):
        s = step * scale
        add([s.mean(), s.std(), s.max(), *np.quantile(s, _STEP_QUANTILES)])
    margin = geo.pitch_margin(q)
    add([margin.min(), np.mean(margin < GIMBAL_NEAR_RAD)])
    markley = geo.quaternion_mean(q)
    add(markley)
    add([2.0 * math.atan2(float(np.linalg.norm(markley[1:])), float(markley[0]))])
    add([geo.quat_distance(q, markley[None, :]).mean()])
    centred = prep.qc
    m2 = np.mean(centred**2, axis=0)
    m3 = np.mean(centred**3, axis=0)
    m4 = np.mean(centred**4, axis=0)
    loud = m2 > MOMENT_FLOOR
    safe = np.where(loud, m2, 1.0)
    quant = np.quantile(q, _CHANNEL_QUANTILES, axis=0)  # [5, 4]
    stats = np.stack(
        [
            prep.mean,
            np.sqrt(m2),
            q.min(axis=0),
            q.max(axis=0),
            *quant,
            np.where(loud, m3 / safe**1.5, 0.0),
            np.where(loud, m4 / safe**2 - 3.0, 0.0),
        ],
        axis=1,
    )  # [4, 11]
    ok = np.ones_like(stats, dtype=bool)
    ok[:, -2:] = loud[:, None]
    add(stats, ok)
    if n_raw_points > 0:
        raw, raw_ok = coarse_resample(q, n_raw_points)
        add(raw.T, raw_ok[None, :].repeat(4, axis=0))
    return np.concatenate(parts), np.concatenate(flags)


# --------------------------------------------------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------------------------------------------------
def metadata_feature_names() -> tuple[str, ...]:
    return (
        "metadata/log_fs",
        "metadata/log_n",
        "metadata/duration_s",
        "metadata/freq_resolution_hz",
        *(f"metadata/bias_{mode}" for mode in BIAS_MODES),
        "metadata/bias_other",
        "metadata/has_rest_reference",
        "metadata/has_rest_mask",
        "metadata/has_known_rest",
        "metadata/rest_fraction",
        "metadata/rest_bias_angle_rad",
        "metadata/rest_spread_rad",
        *(f"metadata/rest_ref_{c}" for c in "wxyz"),
    )


def metadata_features(observer: ObserverRecord, prep: PreparedRecord) -> tuple[np.ndarray, np.ndarray]:
    """Sampling, length, calibration protocol and rest-segment descriptors (observable calibration only)."""

    names = metadata_feature_names()
    vals = np.zeros(len(names))
    avail = np.zeros(len(names), dtype=bool)
    n, fs = prep.n, prep.fs
    vals[:4] = [math.log(fs), math.log(n), float(prep.t[-1] - prep.t[0]), fs / n]
    avail[:4] = True
    protocol = observer.bias_protocol
    k = 4
    for i, mode in enumerate(BIAS_MODES):
        vals[k + i] = float(protocol == mode)
    vals[k + len(BIAS_MODES)] = float(protocol not in BIAS_MODES)
    avail[k : k + len(BIAS_MODES) + 1] = True
    k += len(BIAS_MODES) + 1
    has_ref = observer.rest_reference is not None
    mask = observer.rest_mask
    n_rest = 0 if mask is None else int(np.count_nonzero(mask))
    vals[k : k + 3] = [float(has_ref), float(mask is not None and n_rest >= MIN_REST_SAMPLES), float(observer.has_known_rest)]
    avail[k : k + 3] = True
    if mask is not None:
        vals[k + 3] = n_rest / n
        avail[k + 3] = True
    if n_rest >= MIN_REST_SAMPLES:
        rest = prep.q[mask]
        centre = geo.quaternion_mean(rest)
        vals[k + 5] = float(geo.quat_distance(rest, centre[None, :]).mean())
        avail[k + 5] = True
        if has_ref:
            vals[k + 4] = float(geo.quat_distance(centre[None, :], observer.rest_reference[None, :])[0])
            avail[k + 4] = True
    if has_ref:
        ref = observer.rest_reference
        ref = ref if _lead_sign(ref) > 0.0 else -ref
        vals[k + 6 : k + 10] = ref
        avail[k + 6 : k + 10] = True
    return vals, avail


# --------------------------------------------------------------------------------------------------------------------
# raw sequence branch
# --------------------------------------------------------------------------------------------------------------------
def resample_sequence(
    q: np.ndarray, length: int, *, passband: float = 0.8, stopband_db: float = 60.0
) -> tuple[np.ndarray, int]:
    """Resample the coherent quaternion sequence ``q [N, 4]`` to ``length`` points, zero-padded when shorter.

    * ``N <= length``: the native samples are kept (no fake upsampled data) and zero-padded; ``valid_len = N``.
    * ``N > length``: the whole record is compressed onto ``length`` points spanning the same duration. A zero-phase
      Kaiser-windowed-sinc FIR low-pass (passband edge ``passband / r`` of the original Nyquist, ``r = N / length``,
      ``stopband_db`` attenuation from ``1 / r`` on; odd-reflection padded edges, which preserves a local linear trend at the ends) removes content above the new Nyquist, then
      the filtered components are linearly interpolated at ``length`` equispaced positions ``0 .. N-1`` and every
      quaternion is renormalised. ``valid_len = length``.

    Returns ``[4, length]`` float32 and ``valid_len``. Sampling rate and duration are not encoded here: they live in
    the metadata features.
    """

    n = q.shape[0]
    out = np.zeros((4, length), dtype=np.float32)
    if n <= length:
        out[:, :n] = q.T
        return out, int(n)
    ratio = n / length
    transition = (1.0 - passband) / ratio  # fraction of the original Nyquist
    numtaps, beta = kaiserord(stopband_db, transition)
    numtaps = min(numtaps | 1, 2 * (n - 1) + 1)  # odd; never longer than reflect padding allows
    taps = firwin(numtaps, 0.5 * (passband + 1.0) / ratio, window=("kaiser", beta))
    half = (numtaps - 1) // 2
    padded = np.pad(q, ((half, half), (0, 0)), mode="reflect", reflect_type="odd")
    filtered = fftconvolve(padded, taps[:, None], mode="valid", axes=0)
    pos = np.linspace(0.0, n - 1.0, length)
    i0 = np.minimum(np.floor(pos).astype(np.int64), n - 2)
    frac = (pos - i0)[:, None]
    resampled = filtered[i0] * (1.0 - frac) + filtered[i0 + 1] * frac
    norm = np.maximum(np.linalg.norm(resampled, axis=1, keepdims=True), 1e-8)
    out[:] = (resampled / norm).T
    return out, int(length)
