"""Shared helpers for the HPE tests (kept independent of the simulator module so tests stay meaningful on their own)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rss_hpe import geometry as geo
from rss_hpe.records import CaseTruth, ObserverRecord


def axis_specific_sources(n: int, fs: float, seed: int, *, amp=(0.9, 0.5, 0.3), freqs=(0.31, 0.83, 1.7)) -> np.ndarray:
    """Three smooth, well-separated, near-uncorrelated sources with axis-specific frequencies (rad)."""

    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    out = np.zeros((n, 3))
    for k in range(3):
        phase = rng.uniform(0, 2 * np.pi, 3)
        f = freqs[k] * rng.uniform(0.9, 1.1)
        out[:, k] = amp[k] * (
            np.sin(2 * np.pi * f * t + phase[0]) + 0.35 * np.sin(2 * np.pi * 2.3 * f * t + phase[1])
        ) / 1.35
    return out


def decorrelated_sources(n: int, fs: float, seed: int, **kwargs) -> np.ndarray:
    """Axis-specific sources made exactly uncorrelated over the record (symmetric whitening, original peaks/means kept)."""

    theta = axis_specific_sources(n, fs, seed, **kwargs)
    means = theta.mean(axis=0, keepdims=True)
    centered = theta - means
    peaks = np.abs(centered).max(axis=0)
    cov = centered.T @ centered / n
    vals, vecs = np.linalg.eigh(cov)
    white = centered @ (vecs @ np.diag(vals**-0.5) @ vecs.T)
    return white * (peaks / np.abs(white).max(axis=0)) + means


def make_case(
    seed: int = 0,
    n: int = 600,
    fs: float = 100.0,
    *,
    noise: float = 0.0,
    bias: np.ndarray | None = None,
    rest_seconds: float = 0.0,
    theta: np.ndarray | None = None,
    case_id: str = "case",
) -> tuple[ObserverRecord, CaseTruth]:
    """A synthetic case built directly from the reference geometry (no simulator dependency)."""

    rng = np.random.default_rng(1000 + seed)
    theta_s = axis_specific_sources(n, fs, seed) if theta is None else np.asarray(theta, dtype=float)
    n_rest = int(round(rest_seconds * fs))
    if n_rest:
        ramp = np.ones(n)
        ramp[:n_rest] = 0.0
        ramp[n_rest : n_rest + 25] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 25))
        theta_s = theta_s * ramp[:, None]
    a_true = geo.haar_so3(rng)
    q_clean = geo.mix_source_quat(geo.angles_to_quat(theta_s), a_true)
    tangent = noise * rng.standard_normal((n, 3))
    if bias is not None:
        tangent = tangent + np.asarray(bias)[None, :]
    q_obs = geo.tangent_corrupt(q_clean, tangent) if (noise > 0 or bias is not None) else q_clean.copy()
    t = np.arange(n) / fs
    meta = {"sampling_hz": fs, "n_samples": n, "duration_s": n / fs, "bias_protocol": "known_rest" if n_rest else "none", "has_rest_reference": bool(n_rest)}
    observer = ObserverRecord(
        case_id,
        t,
        q_obs,
        fs,
        meta,
        rest_mask=(np.arange(n) < n_rest) if n_rest else None,
        rest_reference=np.array([1.0, 0.0, 0.0, 0.0]) if n_rest else None,
    )
    truth = CaseTruth(theta_s, a_true, q_clean, {"regime": "test"})
    return observer, truth
