"""SSA options for the observer preprocessing stack: shared quaternion MSSA, the legacy SSA adapter and the menus.

Two *different* methods live here and must not be silently interchanged:

* :func:`quaternion_mssa` is the new shared multichannel SSA on the four sign-coherent quaternion components. It keeps
  constant offsets in the dominant subspace and is equivariant to a constant change of coordinates (design 4.3).
* :func:`legacy_ssa_adapter` wraps the repository's existing per-channel scalar SSA
  (``rss.ssa_preprocessing.apply_ssa_preprocessing``), unmodified, on the observer's Euler-angle channels. That routine
  always classifies slowly varying components as drift and removes them, including the leading mean/trend component, so
  it silently removes constant offsets.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse.linalg import ArpackError, svds

from rss.ssa_preprocessing import apply_ssa_preprocessing
from rss_hpe import geometry as geo
from rss_hpe.preprocessing.calibration import PreprocessError

WINDOW_DURATIONS_S: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0)
WINDOW_FRACTIONS: tuple[float, ...] = (0.05, 0.1, 0.2)
WINDOW_MIN = 4
WINDOW_MAX = 512
MSSA_RANKS: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 32)
LEGACY_RANKS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 32)
LEGACY_ALL_COMPONENTS = 0  # menu value meaning requested_reconstruction_components=None (all non-drift components)

MIN_RECONSTRUCTED_NORM = 0.1
MAX_MEAN_DISTORTION_RAD = 0.5
LEGACY_PITCH_MARGIN_RAD = 0.1
MSSA_METHODS: tuple[str, ...] = ("auto", "dense", "svds", "randomized")

_RANDOMIZED_OVERSAMPLE = 10
_RANDOMIZED_POWER_ITERATIONS = 4
_AXIS_NAMES = ("roll", "pitch", "yaw")


# --------------------------------------------------------------------------------------------------------------------
# menus (pure and deterministic; used to build action masks)
# --------------------------------------------------------------------------------------------------------------------
def window_menu(n_samples: int, fs: float) -> tuple[int, ...]:
    """Candidate SSA windows (samples): durations {0.1, 0.25, 0.5, 1, 2} s and fractions {0.05, 0.1, 0.2} of ``N``.

    Values are rounded half-up to samples, clipped into ``[4, min(512, N // 2)]``, de-duplicated and sorted. Records too
    short for any valid window (``N // 2 < 4``) give an empty menu.
    """

    n = int(n_samples)
    upper = min(WINDOW_MAX, n // 2)
    if upper < WINDOW_MIN:
        return ()
    raw = [d * float(fs) for d in WINDOW_DURATIONS_S] + [f * n for f in WINDOW_FRACTIONS]
    clipped = {int(min(max(int(np.floor(value + 0.5)), WINDOW_MIN), upper)) for value in raw}
    return tuple(sorted(clipped))


def rank_menu(implementation: str, window: int, n_samples: int) -> tuple[int, ...]:
    """Candidate retained ranks for ``implementation`` at ``window`` on a record of ``n_samples``.

    ``"quaternion_mssa"``: ``{1, 2, 4, 6, 8, 12, 16, 32}`` bounded by ``min(4 L, K)``, ``K = N - L + 1``; empty when the
    window itself is invalid (``L`` outside ``[4, N // 2]``).

    ``"legacy"``: ``{1, 2, 3, 4, 6, 8, 12, 16, 32}`` bounded by the effective window (the legacy routine clips ``L`` to
    ``[2, N // 2]``) plus ``0``, which stands for ``requested_reconstruction_components=None`` (keep all non-drift
    components; ``SSASpec.rank is None``). A positive legacy rank is the number of non-drift components kept.
    """

    n, window = int(n_samples), int(window)
    if implementation == "quaternion_mssa":
        if not WINDOW_MIN <= window <= n // 2:
            return ()
        bound = min(4 * window, n - window + 1)
        return tuple(r for r in MSSA_RANKS if r <= bound)
    if implementation == "legacy":
        effective = min(max(2, window), n // 2)
        return (LEGACY_ALL_COMPONENTS,) + tuple(r for r in LEGACY_RANKS if r <= effective)
    raise ValueError(f"Unknown SSA implementation {implementation!r}.")


# --------------------------------------------------------------------------------------------------------------------
# shared quaternion MSSA
# --------------------------------------------------------------------------------------------------------------------
def _as_int(value: Any, code: str, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PreprocessError(code, f"{name} must be an integer, got {value!r}")
    return int(value)


def _prepare_quaternions(q: np.ndarray) -> np.ndarray:
    array = np.asarray(q, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 4:
        raise PreprocessError("invalid_input", f"expected [N,4] quaternions, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise PreprocessError("non_finite", "input quaternions contain NaN or Inf")
    try:
        return geo.coherent_signs(array)
    except geo.GeometryError as exc:
        raise PreprocessError("near_zero_norm", f"input quaternion norm is (near) zero: {exc}") from exc


def _hankel(q: np.ndarray, window: int) -> np.ndarray:
    """``H[4 i + c, j] = q[i + j, c]``, shape ``[4 L, K]``."""

    k = q.shape[0] - window + 1
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(q, k, axis=0).reshape(4 * window, k))


def _antidiagonal_average(h_r: np.ndarray, window: int, n_samples: int) -> np.ndarray:
    k = n_samples - window + 1
    blocks = h_r.reshape(window, 4, k)
    out = np.zeros((n_samples, 4))
    for i in range(window):
        out[i : i + k] += blocks[i].T
    index = np.arange(n_samples)
    counts = np.minimum(np.minimum(index + 1, window), np.minimum(k, n_samples - index))
    return out / counts[:, None]


def _randomized_svd(
    h: np.ndarray, rank: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Halko-style randomised SVD with subspace iteration. Returns ``U, s, Vt`` (top ``rank + 1`` triplets)."""

    rng = np.random.default_rng(int(seed))
    width = min(rank + 1 + _RANDOMIZED_OVERSAMPLE, min(h.shape))
    basis, _ = np.linalg.qr(h @ rng.standard_normal((h.shape[1], width)))
    for _ in range(_RANDOMIZED_POWER_ITERATIONS):
        z, _ = np.linalg.qr(h.T @ basis)
        basis, _ = np.linalg.qr(h @ z)
    projected = basis.T @ h
    u_small, s, vt = np.linalg.svd(projected, full_matrices=False)
    # ||H - Q Q^T H||_F^2 = ||H||_F^2 - ||Q^T H||_F^2 for orthonormal Q: energy outside the sampled range.
    range_residual_sq = max(float(np.sum(h * h)) - float(np.sum(projected * projected)), 0.0)
    keep = min(rank + 1, s.size)
    return basis @ u_small[:, :keep], s[:keep], vt[:keep], float(np.sqrt(range_residual_sq))


def _triplet_residual(h: np.ndarray, u: np.ndarray, s: np.ndarray, vt: np.ndarray, rank: int) -> float:
    """``max_i ||H v_i - s_i u_i|| / s_i`` over the retained triplets: an a-posteriori accuracy check."""

    v = vt[:rank].T
    residual = h @ v - u[:, :rank] * s[:rank]
    return float(np.max(np.linalg.norm(residual, axis=0) / np.maximum(s[:rank], 1e-300)))


def _truncated_svd(h: np.ndarray, rank: int, method: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Top singular triplets (at least ``rank``, plus one more for the gap when cheap) with method diagnostics."""

    smallest = min(h.shape)
    requested = method
    if method == "auto":
        # Dense SVD for small problems or near-full rank; ARPACK for long records with a small retained rank.
        method = "dense" if (smallest <= 96 or 4 * (rank + 1) > smallest) else "svds"
    diag: dict[str, Any] = {"requested_method": requested}
    started = time.perf_counter()
    if method == "svds" and rank + 1 > smallest - 1:
        diag["fallback"] = "dense (rank too close to full for ARPACK)"
        method = "dense"
    if method == "svds":
        try:
            v0 = np.random.default_rng(int(seed)).standard_normal(smallest)
            u, s, vt = svds(h, k=rank + 1, v0=v0, tol=1e-13)
            order = np.argsort(s)[::-1]
            u, s, vt = u[:, order], s[order], vt[order]
            diag["approx_error"] = {"max_triplet_residual": _triplet_residual(h, u, s, vt, rank)}
        except ArpackError as exc:  # no convergence: never return an unconverged subspace
            diag["fallback"] = f"dense ({type(exc).__name__})"
            method = "dense"
    if method == "randomized":
        u, s, vt, range_residual = _randomized_svd(h, rank, seed)
        diag["seed"] = int(seed)
        diag["approx_error"] = {
            "range_residual_rel": range_residual / np.sqrt(float(np.sum(h * h))),
            "max_triplet_residual": _triplet_residual(h, u, s, vt, rank),
        }
    if method == "dense":
        u, s, vt = np.linalg.svd(h, full_matrices=False)
        diag["approx_error"] = {"max_triplet_residual": 0.0}
    diag["method"] = method
    diag["seconds_svd"] = time.perf_counter() - started
    return u, s, vt, diag


def quaternion_mssa(
    q: np.ndarray,
    window: int,
    rank: int,
    *,
    method: str = "auto",
    seed: int = 0,
    return_diagnostics: bool = False,
    min_norm: float = MIN_RECONSTRUCTED_NORM,
    max_mean_distortion: float | None = MAX_MEAN_DISTORTION_RAD,
):
    """Shared multichannel SSA of unit quaternions (design 4.3 / Appendix A).

    The trajectory matrix stacks the four sign-coherent components, ``H[4 i + c, j] = q[i + j, c]`` (``H`` is
    ``4L x K``, ``K = N - L + 1``). ``H`` is truncated to rank ``rank`` (the best rank-r approximation in Frobenius
    norm), each channel is anti-diagonally averaged back to length ``N`` and every quaternion is renormalised, then
    made sign-coherent. The output has exactly the input length and sample alignment; ``rank = min(4L, K)`` reproduces
    the input to roundoff.

    **Extrinsic smoother, not an intrinsic attitude filter.** It operates on the four ambient coordinates; renormalising
    afterwards is a projection back to the sphere, not the geodesic mean. It can fail across large quaternion
    excursions. A constant change of coordinates ``T = diag(1, B)``, ``B`` in SO(3), maps ``H`` to ``(I_L (x) T) H`` with
    ``I_L (x) T`` orthogonal, so at a rank whose singular-value gap is clean the result is equivariant:
    ``mssa(recover(q, B)) = recover(mssa(q), B)``. Channel-wise independent filtering has no such guarantee.

    Failures raise :class:`~rss_hpe.preprocessing.calibration.PreprocessError` with ``code``: ``invalid_input``,
    ``non_finite``, ``near_zero_norm`` (input norm ~ 0, or a reconstructed sample whose pre-renormalisation norm is
    below ``min_norm`` = 0.1: the rank-r average of unit vectors has cancelled, so its direction is noise),
    ``invalid_window`` (``L`` not in ``[4, N // 2]``), ``invalid_rank`` (``rank`` not in ``[1, min(4L, K)]``),
    ``invalid_method`` and ``large_distortion`` (mean geodesic distance between input and output above
    ``max_mean_distortion`` = 0.5 rad; pass ``None`` to disable).

    ``method``: ``"dense"`` (exact LAPACK SVD), ``"svds"`` (ARPACK truncated SVD with a seeded start vector,
    deterministic, falls back to dense if it does not converge), ``"randomized"`` (seeded range finder with power
    iterations; reports ``range_residual_rel`` and ``max_triplet_residual`` as its approximation error) or ``"auto"``
    (dense when small or near full rank, otherwise ``"svds"``).

    Returns ``q_out[N, 4]``, or ``(q_out, diagnostics)`` when ``return_diagnostics`` is true.
    """

    if method not in MSSA_METHODS:
        raise PreprocessError("invalid_method", f"method must be one of {MSSA_METHODS}")
    q_in = _prepare_quaternions(q)
    n = q_in.shape[0]
    window = _as_int(window, "invalid_window", "window")
    rank = _as_int(rank, "invalid_rank", "rank")
    if not WINDOW_MIN <= window <= n // 2:
        raise PreprocessError("invalid_window", f"window {window} outside [{WINDOW_MIN}, {n // 2}] for N={n}")
    k = n - window + 1
    max_rank = min(4 * window, k)
    if not 1 <= rank <= max_rank:
        raise PreprocessError("invalid_rank", f"rank {rank} outside [1, {max_rank}] for N={n}, L={window}")

    h = _hankel(q_in, window)
    u, s, vt, svd_diag = _truncated_svd(h, rank, method, seed)
    h_r = (u[:, :rank] * s[:rank]) @ vt[:rank]
    q_hat = _antidiagonal_average(h_r, window, n)

    norms = np.linalg.norm(q_hat, axis=1)
    smallest_norm = float(norms.min())
    if smallest_norm < float(min_norm):
        raise PreprocessError(
            "near_zero_norm",
            f"reconstructed quaternion norm {smallest_norm:.3g} < {min_norm} at sample {int(np.argmin(norms))}",
        )
    q_out = geo.coherent_signs(q_hat / norms[:, None])
    if float(np.sum(q_out * q_in)) < 0.0:  # keep the input's global sign representative
        q_out = -q_out
    distortion = geo.quat_distance(q_in, q_out)
    mean_distortion = float(distortion.mean())
    if max_mean_distortion is not None and mean_distortion > float(max_mean_distortion):
        raise PreprocessError(
            "large_distortion",
            f"mean geodesic distortion {mean_distortion:.3g} rad > {max_mean_distortion} rad (window {window}, rank {rank})",
        )
    if not return_diagnostics:
        return q_out
    total_energy = float(window * k)  # ||H||_F^2 = L K for unit quaternions
    gap = float(s[rank - 1] / s[rank]) if s.size > rank and s[rank] > 0.0 else None
    diagnostics = {
        "implementation": "quaternion_mssa",
        "window": window,
        "rank": rank,
        "n_samples": n,
        "n_columns": k,
        "singular_values": [float(v) for v in s[: min(s.size, rank + 1, 33)]],
        "retained_energy_fraction": float(np.sum(s[:rank] ** 2) / total_energy),
        "gap_ratio": gap,
        "min_reconstructed_norm": smallest_norm,
        "mean_distortion_rad": mean_distortion,
        "max_distortion_rad": float(distortion.max()),
        **svd_diag,
    }
    return q_out, diagnostics


# --------------------------------------------------------------------------------------------------------------------
# legacy adapter
# --------------------------------------------------------------------------------------------------------------------
def legacy_ssa_adapter(q: np.ndarray, fs: float, window: int, rank: int | None) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the unmodified legacy per-channel SSA to the observer's Euler-angle channels.

    Steps: sign-coherent quaternions -> extrinsic ``xyz`` Euler angles (``geometry.quat_to_angles``) -> ``np.unwrap``
    per channel (roll/yaw continuous) -> ``rss.ssa_preprocessing.apply_ssa_preprocessing`` per axis with
    ``sample_rate_hz=fs``, ``requested_window_length=window`` and ``requested_reconstruction_components=rank`` (``rank``
    ``0``/``None`` maps to ``None``: keep all non-drift components; the legacy routine clips the window to
    ``[2, N // 2]``) -> ``geometry.angles_to_quat``.

    **Hazard (documented, not fixed):** the legacy routine classifies a component as drift when it has fewer than two
    zero crossings or turning points and *always* removes it. The leading mean/trend component is classified drift, so
    this path silently removes constant offsets from every Euler channel (see
    ``tests/fixtures/hpe/legacy_regression.json``). Euler channels are also ill-conditioned near pitch = +-pi/2, so the
    adapter raises ``PreprocessError(code="legacy_ssa_euler_singularity")`` when the observer's own pitch comes within
    ``0.1`` rad of the gimbal singularity.

    Returns ``(q_out[N, 4], diagnostics)`` with per-axis component classifications (``d`` drift, ``k`` kept, ``n``
    noise), removed-drift energy and mean shift, the window used after legacy clipping and the geodesic distortion.
    """

    q_in = _prepare_quaternions(q)
    n = q_in.shape[0]
    if not (np.isfinite(fs) and fs > 0.0):
        raise PreprocessError("invalid_input", "fs must be finite and > 0")
    window = _as_int(window, "invalid_window", "window")
    if window < 2:
        raise PreprocessError("invalid_window", f"legacy window must be >= 2, got {window}")
    if rank is None:
        rank = LEGACY_ALL_COMPONENTS
    rank = _as_int(rank, "invalid_rank", "rank")
    if rank < 0:
        raise PreprocessError("invalid_rank", "legacy rank must be >= 0 (0 = all non-drift components)")
    requested_components = None if rank == LEGACY_ALL_COMPONENTS else rank
    if n < 8:
        raise PreprocessError("invalid_input", "legacy SSA needs at least 8 samples")
    margin = float(geo.pitch_margin(q_in).min())
    if margin < LEGACY_PITCH_MARGIN_RAD:
        raise PreprocessError(
            "legacy_ssa_euler_singularity",
            f"observer pitch comes within {margin:.3g} rad of the Euler singularity (< {LEGACY_PITCH_MARGIN_RAD})",
        )

    angles = np.unwrap(geo.quat_to_angles(q_in), axis=0)
    cleaned = np.empty_like(angles)
    axes: list[dict[str, Any]] = []
    window_used = window
    for axis, name in enumerate(_AXIS_NAMES):
        try:
            result = apply_ssa_preprocessing(
                angles[:, axis],
                sample_rate_hz=float(fs),
                requested_window_length=window,
                requested_reconstruction_components=requested_components,
            )
        except ValueError as exc:
            raise PreprocessError("legacy_ssa_failed", str(exc)) from exc
        cleaned[:, axis] = result.cleaned_signal
        window_used = int(result.window_length)
        letters = {"drift": "d", "kept": "k", "noise": "n"}
        classification = "".join(letters[c.classification] for c in result.component_summaries)
        raw_energy = float(np.sum(angles[:, axis] ** 2))
        drift_energy = float(np.sum(result.removed_drift_signal**2))
        axes.append(
            {
                "axis": name,
                "classification": classification,
                "n_drift": classification.count("d"),
                "n_kept": classification.count("k"),
                "n_noise": classification.count("n"),
                "removed_drift_energy": drift_energy,
                "removed_drift_energy_fraction": drift_energy / max(raw_energy, 1e-300),
                "removed_drift_mean": float(result.removed_drift_signal.mean()),
                "mean_shift_rad": float(angles[:, axis].mean() - result.cleaned_signal.mean()),
            }
        )
    q_out = geo.angles_to_quat(cleaned)
    if float(np.sum(q_out * q_in)) < 0.0:
        q_out = -q_out
    distortion = geo.quat_distance(q_in, q_out)
    diagnostics = {
        "implementation": "legacy",
        "window_requested": window,
        "window_used": window_used,
        "rank_requested": rank,
        "n_samples": n,
        "pitch_margin_min_rad": margin,
        "axes": axes,
        "mean_distortion_rad": float(distortion.mean()),
        "max_distortion_rad": float(distortion.max()),
    }
    return q_out, diagnostics
