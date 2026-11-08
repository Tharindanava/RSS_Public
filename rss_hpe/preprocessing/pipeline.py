"""Observer preprocessing entry point: bias correction first, then optional SSA, with caching and honest costs.

Order is fixed: (1) known-reference bias correction, only when ``bias_mode == "known_rest"``; (2) SSA, only when
``ssa.enabled``. With ``bias_mode == "none"`` and SSA disabled the output is exactly the sign-coherent, unit-normalised
input: no mean is ever removed implicitly. Every failure is a :class:`PreprocessError` with a machine-readable ``code``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from rss_hpe import geometry as geo
from rss_hpe.preprocessing.cache import (
    PREPROCESS_VERSION,
    CachedPreprocess,
    PreprocessCache,
    json_safe,
    make_key,
)
from rss_hpe.preprocessing.calibration import (
    CalibrationUnavailable,
    PreprocessError,
    apply_known_reference_correction,
)
from rss_hpe.preprocessing.ssa import LEGACY_ALL_COMPONENTS, legacy_ssa_adapter, quaternion_mssa
from rss_hpe.records import BIAS_MODES, ObserverRecord, SSASpec

__all__ = ["CalibrationUnavailable", "PreprocessError", "PreprocessResult", "preprocess"]


@dataclass(frozen=True)
class PreprocessResult:
    q: np.ndarray  # [N, 4] unit, sign-coherent, same length and alignment as the observer
    info: dict[str, Any] = field(default_factory=dict)
    cost: dict[str, Any] = field(default_factory=dict)  # seconds_*, logical_seconds_*, cache_hit (bool)


def _compute(observer: ObserverRecord, ssa: SSASpec, bias_mode: str, mssa_method: str, seed: int) -> CachedPreprocess:
    info: dict[str, Any] = {
        "version": PREPROCESS_VERSION,
        "bias_mode": bias_mode,
        "ssa": ssa.canonical(),
        "n_samples": observer.n_samples,
        "bias": None,
        "ssa_diagnostics": None,
    }
    started = time.perf_counter()
    try:
        q = geo.coherent_signs(observer.q_r)
    except geo.GeometryError as exc:
        raise PreprocessError("invalid_input", str(exc)) from exc
    if bias_mode == "known_rest":
        q, info["bias"] = apply_known_reference_correction(observer)
    seconds_bias = time.perf_counter() - started

    started = time.perf_counter()
    if ssa.enabled:
        if ssa.implementation == "quaternion_mssa":
            q, info["ssa_diagnostics"] = quaternion_mssa(
                q, int(ssa.window), int(ssa.rank), method=mssa_method, seed=seed, return_diagnostics=True
            )
        else:  # legacy: SSASpec.rank None means "all non-drift components" == menu value 0
            rank = LEGACY_ALL_COMPONENTS if ssa.rank is None else int(ssa.rank)
            q, info["ssa_diagnostics"] = legacy_ssa_adapter(q, observer.fs, int(ssa.window), rank)
    seconds_ssa = time.perf_counter() - started
    logical = {
        "seconds_bias": seconds_bias,
        "seconds_ssa": seconds_ssa,
        "seconds_total": seconds_bias + seconds_ssa,
    }
    return CachedPreprocess(q, json_safe(info), logical)


def preprocess(
    observer: ObserverRecord,
    ssa: SSASpec,
    bias_mode: str,
    cache: PreprocessCache | None = None,
    *,
    dtype: str = "float64",
    mssa_method: str = "auto",
    seed: int = 0,
) -> PreprocessResult:
    """Preprocess one observer recording for RSS: ``bias_mode`` correction, then ``ssa`` (if enabled).

    ``bias_mode="known_rest"`` requires the observer's public rest mask and reference and raises
    :class:`CalibrationUnavailable` when they are missing; ``"none"`` leaves the data (including its mean
    orientation) untouched. The cost dict reports ``seconds_bias`` / ``seconds_ssa`` / ``seconds_total`` actually
    spent by this call (a cache hit spends ~0) and ``logical_seconds_bias`` / ``logical_seconds_ssa`` /
    ``logical_seconds_total`` (what the computation took when it was computed) together with ``cache_hit``; use the
    logical numbers in any runtime comparison. ``mssa_method``/``seed`` select the truncated-SVD path; the exact
    ``dense``/``svds`` paths agree to roundoff so they share cache entries, while ``"randomized"`` results are keyed by
    their seed.
    """

    if bias_mode not in BIAS_MODES:
        raise PreprocessError("invalid_bias_mode", f"bias_mode must be one of {BIAS_MODES}, got {bias_mode!r}")
    if dtype not in ("float64", "float32"):
        raise PreprocessError("invalid_input", "dtype must be 'float64' or 'float32'")
    started = time.perf_counter()

    def compute() -> CachedPreprocess:
        result = _compute(observer, ssa, bias_mode, mssa_method, seed)
        q = result.q.astype(dtype) if dtype != "float64" else result.q
        return CachedPreprocess(q, result.info, result.logical_cost)

    if cache is None:
        entry = compute()
        q, info, logical, hit = entry.q, entry.info, entry.logical_cost, False
    else:
        implementation = ssa.implementation if ssa.enabled else None
        if ssa.enabled and ssa.implementation == "quaternion_mssa" and mssa_method == "randomized":
            implementation = f"quaternion_mssa:randomized:{int(seed)}"  # approximate result depends on the seed
        key = make_key(
            observer.content_hash(),
            bias_mode,
            implementation,
            ssa.window if ssa.enabled else None,
            ssa.rank if ssa.enabled else None,
            dtype,
        )
        outcome = cache.get_or_compute(key, compute)
        q, info, logical, hit = outcome.q, outcome.info, outcome.logical_cost, outcome.cache_hit
    total = time.perf_counter() - started
    cost: dict[str, Any] = {
        "seconds_bias": 0.0 if hit else logical["seconds_bias"],
        "seconds_ssa": 0.0 if hit else logical["seconds_ssa"],
        "seconds_total": total,
        "logical_seconds_bias": logical["seconds_bias"],
        "logical_seconds_ssa": logical["seconds_ssa"],
        "logical_seconds_total": logical["seconds_total"],
        "cache_hit": hit,
    }
    return PreprocessResult(q=q, info=info, cost=cost)
