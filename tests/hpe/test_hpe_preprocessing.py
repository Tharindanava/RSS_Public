"""Observer preprocessing stack: MSSA, legacy SSA adapter, menus, pipeline ordering, cache and the nuisance estimator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rss.ssa_preprocessing import apply_ssa_preprocessing
from rss_hpe import geometry as geo
from rss_hpe.preprocessing import (
    PolynomialBiasEstimator,
    PreprocessCache,
    PreprocessError,
    apply_known_reference_correction,
    estimate_rest_bias,
    legacy_ssa_adapter,
    preprocess,
    quaternion_mssa,
    rank_menu,
    window_menu,
)
from rss_hpe.preprocessing.cache import PREPROCESS_VERSION, make_key
from rss_hpe.preprocessing.nuisance import evaluate_bias
from rss_hpe.records import ObserverRecord, SSASpec

FS = 100.0


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def _smooth_quats(n: int, noise: float = 0.0, seed: int = 0, fs: float = FS) -> np.ndarray:
    t = np.arange(n) / fs
    theta = np.stack(
        (0.6 * np.sin(1.3 * t) + 0.2 * np.sin(4.0 * t), 0.4 * np.sin(0.7 * t + 1.0), 0.5 * np.cos(0.9 * t)), axis=1
    )
    q = geo.angles_to_quat(theta)
    if noise:
        q = geo.tangent_corrupt(q, noise * np.random.default_rng(seed).standard_normal((n, 3)))
    return q


def _observer(q: np.ndarray, fs: float = FS, rest: np.ndarray | None = None, q0: np.ndarray | None = None) -> ObserverRecord:
    return ObserverRecord("preprocess-test", np.arange(len(q)) / fs, q, fs, rest_mask=rest, rest_reference=q0)


def _max_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(geo.quat_distance(a, b)))


def _clean_gap_rank(q: np.ndarray, window: int, candidates=range(2, 13)) -> tuple[int, float]:
    """The retained rank with the largest singular-value gap ``s_r / s_{r+1}`` (a clean, non-degenerate cutoff)."""

    gaps = {}
    for r in candidates:
        _, diag = quaternion_mssa(q, window, r, method="dense", return_diagnostics=True, max_mean_distortion=None)
        gaps[r] = diag["gap_ratio"]
    best = max(gaps, key=gaps.get)
    return best, gaps[best]


def _reference_mssa(q: np.ndarray, window: int, rank: int) -> np.ndarray:
    """Literal transcription of design Appendix A ``mssa_quaternion`` (loops, dense SVD)."""

    q = geo.coherent_signs(q)
    n = len(q)
    k = n - window + 1
    h = np.concatenate([q[i : i + k].T for i in range(window)], axis=0)
    u, s, vt = np.linalg.svd(h, full_matrices=False)
    h_r = (u[:, :rank] * s[:rank]) @ vt[:rank]
    out, counts = np.zeros_like(q), np.zeros((n, 1))
    for i in range(window):
        out[i : i + k] += h_r[4 * i : 4 * i + 4].T
        counts[i : i + k] += 1
    return geo.coherent_signs(out / counts)


def _channelwise_ssa(q: np.ndarray, window: int, rank: int) -> np.ndarray:
    """Independent scalar SSA of each quaternion channel at the same rank, then renormalise (NOT equivariant)."""

    n = len(q)
    k = n - window + 1
    out = np.zeros_like(q)
    for c in range(4):
        h = np.stack([q[i : i + k, c] for i in range(window)])
        u, s, vt = np.linalg.svd(h, full_matrices=False)
        h_r = (u[:, :rank] * s[:rank]) @ vt[:rank]
        counts = np.zeros(n)
        for i in range(window):
            out[i : i + k, c] += h_r[i]
            counts[i : i + k] += 1
        out[:, c] /= counts
    return geo.coherent_signs(out)


def _clifford_quats(n: int, alpha: float, w1: float = 0.1, w2: float = 0.37) -> np.ndarray:
    """Unit quaternions with an exactly rank-4 Hankel matrix: two orthogonal harmonic pairs, cos^2 + sin^2 = 1."""

    k = np.arange(n)
    return np.stack(
        (np.cos(alpha) * np.cos(w1 * k), np.cos(alpha) * np.sin(w1 * k), np.sin(alpha) * np.cos(w2 * k), np.sin(alpha) * np.sin(w2 * k)),
        axis=1,
    )


# --------------------------------------------------------------------------------------------------------------------
# MSSA
# --------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,window", [(120, 8), (300, 20), (257, 33)])
def test_mssa_full_rank_reproduces_input_to_roundoff(n, window):
    q = geo.coherent_signs(_smooth_quats(n, noise=0.05, seed=3))
    full = min(4 * window, n - window + 1)
    out = quaternion_mssa(q, window, full)
    assert out.shape == q.shape
    assert _max_dist(out, q) < 1e-10
    assert np.max(np.abs(out - q)) < 1e-10  # same sign representative as well
    # ARPACK cannot return a full-rank factorisation: the truncated path says so and falls back to the exact SVD
    out_svds, diag = quaternion_mssa(q, window, full, method="svds", return_diagnostics=True)
    assert diag["method"] == "dense" and "fallback" in diag and _max_dist(out_svds, q) < 1e-10


def test_mssa_matches_the_design_appendix_reference_implementation():
    q = _smooth_quats(300, noise=0.02, seed=1)
    for window, rank in ((20, 5), (40, 8), (12, 3)):
        reference = _reference_mssa(q, window, rank)
        assert _max_dist(quaternion_mssa(q, window, rank, method="dense"), reference) < 1e-12
        assert _max_dist(quaternion_mssa(q, window, rank, method="svds"), reference) < 1e-8


def test_mssa_keeps_length_and_sample_alignment_of_a_transient():
    n = 250
    for n0 in (60, 150, 190):
        theta = np.zeros((n, 3))
        theta[:, 0] = 0.8 * np.exp(-0.5 * ((np.arange(n) - n0) / 2.0) ** 2)  # delta-like transient about x
        q = geo.angles_to_quat(theta)
        identity = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        for rank in (4, 8, 16):
            out = quaternion_mssa(q, 40, rank)
            assert out.shape == q.shape
            deviation = geo.quat_distance(out, identity)
            assert int(np.argmax(deviation)) == n0  # no shift, no edge-induced delay
    # a time-reversed input gives the exactly time-reversed output (symmetry of the Hankel construction)
    q = _smooth_quats(200, noise=0.02, seed=7)
    assert _max_dist(quaternion_mssa(q, 25, 6)[::-1], quaternion_mssa(q[::-1].copy(), 25, 6)) < 1e-10


def test_mssa_output_is_sign_coherent_and_independent_of_input_sign_representatives():
    q = _smooth_quats(200, noise=0.02, seed=2)
    scrambled = q * np.where(np.random.default_rng(0).random(len(q)) < 0.5, -1.0, 1.0)[:, None]
    out = quaternion_mssa(q, 25, 6)
    out_scrambled = quaternion_mssa(scrambled, 25, 6)
    assert np.all(np.einsum("ij,ij->i", out[1:], out[:-1]) >= 0.0)
    assert np.all(np.einsum("ij,ij->i", out_scrambled[1:], out_scrambled[:-1]) >= 0.0)
    assert _max_dist(out, out_scrambled) < 1e-12
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-12)


def test_rank_r_truncation_recovers_a_rank_r_system():
    n, window = 300, 25
    # rank 4: any orthogonal mixing of the four components keeps the Hankel rank and the unit norm
    rotation4, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((4, 4)))
    q = _clifford_quats(n, alpha=0.7) @ rotation4.T
    out, diag = quaternion_mssa(q, window, 4, return_diagnostics=True)
    assert _max_dist(out, q) < 1e-10
    assert diag["retained_energy_fraction"] > 1.0 - 1e-12
    assert diag["gap_ratio"] is None or diag["gap_ratio"] > 1e9  # s_5 is numerically zero
    with pytest.raises(PreprocessError) as excinfo:  # one component fewer genuinely distorts it
        quaternion_mssa(q, window, 3)
    assert excinfo.value.code == "large_distortion"
    assert _max_dist(quaternion_mssa(q, window, 3, max_mean_distortion=None), q) > 0.5
    # rank 2: constant-rate rotation about a fixed axis
    t = np.arange(n) * 0.05
    q2 = geo.rotvec_to_quat(t[:, None] * np.array([[0.6, 0.0, 0.8]]))
    assert _max_dist(quaternion_mssa(q2, window, 2), q2) < 1e-10


def test_mssa_is_coordinate_equivariant_but_channelwise_filtering_is_not():
    window = 20
    q = _smooth_quats(300, noise=0.02, seed=4)
    rank, gap = _clean_gap_rank(q, window)
    assert gap > 2.0  # clean cutoff: equivariance is exact only away from degenerate singular values
    for seed in (1, 2, 3):
        b = geo.haar_so3(np.random.default_rng(seed))
        left = geo.recover_source_quat(quaternion_mssa(q, window, rank, method="dense"), b)
        right = quaternion_mssa(geo.recover_source_quat(q, b), window, rank, method="dense")
        assert _max_dist(left, right) < 1e-10
        left_svds = geo.recover_source_quat(quaternion_mssa(q, window, rank, method="svds"), b)
        assert _max_dist(left_svds, right) < 1e-8
        # the contrast: independent per-channel SSA at the same rank does not commute with the coordinate change
        chan_left = geo.recover_source_quat(_channelwise_ssa(q, window, rank), b)
        chan_right = _channelwise_ssa(geo.recover_source_quat(q, b), window, rank)
        assert _max_dist(chan_left, chan_right) > 1e-3
        assert _max_dist(chan_left, chan_right) > 1e6 * _max_dist(left, right)


def test_mssa_failures_carry_machine_readable_codes():
    q = _smooth_quats(200, noise=0.01)

    def code(call) -> str:
        with pytest.raises(PreprocessError) as excinfo:
            call()
        return excinfo.value.code

    bad = q.copy()
    bad[10, 2] = np.nan
    assert code(lambda: quaternion_mssa(bad, 20, 4)) == "non_finite"
    bad[10, 2] = np.inf
    assert code(lambda: quaternion_mssa(bad, 20, 4)) == "non_finite"
    zero = q.copy()
    zero[50] = 0.0
    assert code(lambda: quaternion_mssa(zero, 20, 4)) == "near_zero_norm"  # degenerate input sample
    assert code(lambda: quaternion_mssa(q[:, :3], 20, 4)) == "invalid_input"
    # a sequence of unrelated orientations: the rank-1 average cancels (pre-renormalisation norm < 0.1)
    random_q = np.random.default_rng(0).standard_normal((300, 4))
    random_q /= np.linalg.norm(random_q, axis=1, keepdims=True)
    assert code(lambda: quaternion_mssa(random_q, 20, 1)) == "near_zero_norm"
    # a dominant harmonic pair is kept but half of the orientation is removed: large geodesic distortion
    assert code(lambda: quaternion_mssa(_clifford_quats(300, 0.7), 30, 2)) == "large_distortion"
    n = len(q)
    assert code(lambda: quaternion_mssa(q, 3, 2)) == "invalid_window"
    assert code(lambda: quaternion_mssa(q, n // 2 + 1, 2)) == "invalid_window"
    assert code(lambda: quaternion_mssa(q, 20.0, 2)) == "invalid_window"
    assert code(lambda: quaternion_mssa(q, 20, 0)) == "invalid_rank"
    assert code(lambda: quaternion_mssa(q, 20, 4 * 20 + 1)) == "invalid_rank"  # > min(4L, K)
    assert code(lambda: quaternion_mssa(q, 20, True)) == "invalid_rank"
    assert code(lambda: quaternion_mssa(q, 20, 4, method="fft")) == "invalid_method"
    quaternion_mssa(q, n // 2, 1, max_mean_distortion=None)  # the largest legal window is accepted


def test_low_rank_ssa_attenuates_a_weak_transient_source_and_is_not_assumed_to_help():
    """Measured with truth (rank-2 background, 0.06 rad transient about y, tangent noise 0.01 rad, L = 40).

    SSA off: error 0.016. Rank 2: global error falls to 0.005 (denoising) but the weak transient is erased
    (recovered peak ~ 6 % of truth) and the error inside the transient window rises from 0.017 to 0.022. Rank 6 keeps the
    transient (~ 97 %) and is best in both. A too-low rank on a rich background is far worse than SSA off.
    """

    n, n0, amplitude = 400, 200, 0.06
    t = np.arange(n) / FS
    q_background = geo.rotvec_to_quat((2 * np.pi * 0.15 * t)[:, None] * np.array([[0.6, 0.0, 0.8]]))
    burst = np.zeros((n, 3))
    burst[:, 1] = amplitude * np.exp(-0.5 * ((np.arange(n) - n0) / 6.0) ** 2)
    q_clean = geo.coherent_signs(geo.quat_multiply(geo.rotvec_to_quat(burst), q_background))
    q_obs = geo.tangent_corrupt(q_clean, 0.01 * np.random.default_rng(4).standard_normal((n, 3)))
    window = slice(n0 - 18, n0 + 19)

    def metrics(q_hat: np.ndarray) -> tuple[float, float, float]:
        error = geo.quat_distance(q_hat, q_clean)
        peak = geo.quat_distance(q_hat[n0 - 2 : n0 + 3], q_background[n0 - 2 : n0 + 3]).mean() / amplitude
        return float(error.mean()), float(error[window].mean()), float(peak)

    off_global, off_window, off_peak = metrics(q_obs)
    low_global, low_window, low_peak = metrics(quaternion_mssa(q_obs, 40, 2))
    good_global, good_window, good_peak = metrics(quaternion_mssa(q_obs, 40, 6))
    assert off_peak > 0.7  # without SSA the weak source is present in the data
    assert low_peak < 0.2  # low-rank SSA removes it
    assert low_global < off_global  # ...while still denoising the dominant motion
    assert low_window > off_window  # SSA-on is WORSE than SSA-off exactly where the weak source lives
    assert good_peak > 0.8 and good_window < off_window and good_global < off_global

    rich = _smooth_quats(400, noise=0.01, seed=8)  # three-axis motion: rank 2 cannot represent it
    rich_clean = _smooth_quats(400)
    assert geo.quat_distance(quaternion_mssa(rich, 40, 2), rich_clean).mean() > 5.0 * geo.quat_distance(rich, rich_clean).mean()


def test_truncated_svd_paths_agree_with_dense_and_report_their_approximation_error():
    q = _smooth_quats(1300, noise=0.01, seed=6)
    window = 100
    rank, gap = _clean_gap_rank(q, window, candidates=range(3, 13))
    assert gap > 3.0
    dense, dense_diag = quaternion_mssa(q, window, rank, method="dense", return_diagnostics=True)
    assert dense_diag["method"] == "dense" and dense_diag["approx_error"]["max_triplet_residual"] == 0.0

    truncated, svds_diag = quaternion_mssa(q, window, rank, method="svds", return_diagnostics=True)
    assert svds_diag["method"] == "svds"
    assert _max_dist(truncated, dense) < 1e-9
    assert svds_diag["approx_error"]["max_triplet_residual"] < 1e-8
    np.testing.assert_allclose(svds_diag["singular_values"][:rank], dense_diag["singular_values"][:rank], rtol=1e-9)
    assert quaternion_mssa(q, window, rank, method="svds").tobytes() == truncated.tobytes()  # deterministic

    randomized, rand_diag = quaternion_mssa(q, window, rank, method="randomized", seed=7, return_diagnostics=True)
    assert _max_dist(randomized, dense) < 1e-6
    assert rand_diag["seed"] == 7 and set(rand_diag["approx_error"]) == {"range_residual_rel", "max_triplet_residual"}
    assert rand_diag["approx_error"]["max_triplet_residual"] < 1e-6
    again = quaternion_mssa(q, window, rank, method="randomized", seed=7)
    assert again.tobytes() == randomized.tobytes()  # reproducible with a fixed seed

    # inside the flat noise floor the subspace is ill-defined: the randomised result is not the dense one and says so
    flat_rank = 40
    flat_dense = quaternion_mssa(q, window, flat_rank, method="dense", max_mean_distortion=None)
    flat, flat_diag = quaternion_mssa(
        q, window, flat_rank, method="randomized", seed=1, return_diagnostics=True, max_mean_distortion=None
    )
    assert _max_dist(flat, flat_dense) > 1e-5
    assert flat_diag["approx_error"]["max_triplet_residual"] > 100.0 * rand_diag["approx_error"]["max_triplet_residual"]

    # automatic choice: dense for a small problem or near-full rank, ARPACK for a long record with a small rank
    small = _smooth_quats(300, noise=0.01)
    assert quaternion_mssa(small, 20, 6, return_diagnostics=True)[1]["method"] == "dense"
    assert quaternion_mssa(q, window, 8, return_diagnostics=True)[1]["method"] == "svds"
    assert quaternion_mssa(q, window, min(4 * window, 1300 - window + 1), return_diagnostics=True)[1]["method"] == "dense"


# --------------------------------------------------------------------------------------------------------------------
# menus
# --------------------------------------------------------------------------------------------------------------------
def test_window_menu_follows_the_design_rules():
    assert window_menu(1300, 100.0) == (10, 25, 50, 65, 100, 130, 200, 260)
    assert window_menu(4000, 200.0) == (20, 50, 100, 200, 400, 512)  # 0.2 N = 800 is clipped to 512 and de-duplicated
    assert window_menu(40, 100.0) == (4, 8, 10, 20)  # clipped into [4, N // 2], de-duplicated, sorted
    assert window_menu(7, 100.0) == ()  # no valid window exists
    for n, fs in ((1300, 100.0), (4000, 200.0), (500, 25.0), (64, 400.0), (9000, 100.0)):
        menu = window_menu(n, fs)
        assert menu == tuple(sorted(set(menu)))
        assert all(4 <= w <= min(512, n // 2) for w in menu)
        assert menu == window_menu(n, fs)


def test_rank_menu_follows_the_design_rules():
    assert rank_menu("quaternion_mssa", 100, 1300) == (1, 2, 4, 6, 8, 12, 16, 32)
    assert rank_menu("quaternion_mssa", 4, 20) == (1, 2, 4, 6, 8, 12, 16)  # min(4L, K) = 16
    assert rank_menu("quaternion_mssa", 4, 8) == (1, 2, 4)  # K = 5 binds
    assert rank_menu("quaternion_mssa", 3, 100) == ()  # invalid window
    assert rank_menu("quaternion_mssa", 51, 100) == ()
    assert rank_menu("legacy", 10, 200) == (0, 1, 2, 3, 4, 6, 8)  # bounded by L; 0 = all non-drift components
    assert rank_menu("legacy", 100, 1300) == (0, 1, 2, 3, 4, 6, 8, 12, 16, 32)
    assert rank_menu("legacy", 500, 40) == (0, 1, 2, 3, 4, 6, 8, 12, 16)  # legacy clips L to N // 2 = 20
    with pytest.raises(ValueError):
        rank_menu("wavelet", 10, 100)
    # every menu entry is accepted by the implementation it was built for
    q = _smooth_quats(260, noise=0.01)
    for window in window_menu(260, FS):
        ranks = rank_menu("quaternion_mssa", window, 260)
        assert ranks == rank_menu("quaternion_mssa", window, 260)
        assert all(1 <= r <= min(4 * window, 260 - window + 1) for r in ranks)
        quaternion_mssa(q, window, ranks[-1], max_mean_distortion=None)


# --------------------------------------------------------------------------------------------------------------------
# legacy adapter
# --------------------------------------------------------------------------------------------------------------------
def _euler_signal(n: int, offset: np.ndarray, noise: float = 0.01, seed: int = 0) -> np.ndarray:
    t = np.arange(n) / FS
    theta = np.asarray(offset) + np.stack(
        (0.3 * np.sin(2 * np.pi * 1.1 * t), 0.2 * np.sin(2 * np.pi * 0.8 * t + 1.0), 0.25 * np.cos(2 * np.pi * 1.7 * t)), axis=1
    )
    return theta + noise * np.random.default_rng(seed).standard_normal(theta.shape)


@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (3.0, 0.2, -0.4)])  # the second crosses the roll +-pi branch cut
@pytest.mark.parametrize("window,rank", [(50, 0), (50, 4), (30, 2), (1000, 0), (50, None)])
def test_legacy_adapter_equals_unmodified_legacy_function_per_euler_channel(offset, window, rank):
    q = geo.angles_to_quat(_euler_signal(400, np.array(offset)))
    out, diag = legacy_ssa_adapter(q, FS, window, rank)
    # independent recomputation: Euler angles -> unwrap -> legacy SSA per axis -> re-encode
    angles = np.unwrap(geo.quat_to_angles(geo.coherent_signs(q)), axis=0)
    cleaned = np.stack(
        [
            apply_ssa_preprocessing(
                angles[:, k],
                sample_rate_hz=FS,
                requested_window_length=window,
                requested_reconstruction_components=None if rank in (0, None) else rank,
            ).cleaned_signal
            for k in range(3)
        ],
        axis=1,
    )
    assert _max_dist(out, geo.angles_to_quat(cleaned)) < 1e-12
    assert diag["window_used"] == min(max(2, window), 400 // 2)  # the legacy clipping is reported
    assert [a["axis"] for a in diag["axes"]] == ["roll", "pitch", "yaw"]
    assert all(len(a["classification"]) == diag["window_used"] for a in diag["axes"])
    assert diag["rank_requested"] == (0 if rank in (0, None) else rank)
    assert np.all(np.einsum("ij,ij->i", out[1:], out[:-1]) >= 0.0)


def test_legacy_adapter_silently_removes_constant_offsets_while_mssa_keeps_them():
    offset = np.array([0.3, 0.2, -0.4])
    angles = _euler_signal(400, offset, noise=0.0)
    q = geo.angles_to_quat(angles)
    out, diag = legacy_ssa_adapter(q, FS, 50, 0)  # rank 0 -> requested_reconstruction_components=None
    mean_in = geo.quat_to_angles(q).mean(axis=0)
    mean_out = np.unwrap(geo.quat_to_angles(out), axis=0).mean(axis=0)
    assert np.all(np.abs(mean_in) > 0.15)
    assert np.all(np.abs(mean_out) < 0.1 * np.abs(mean_in))  # the offset is gone from every Euler channel
    for axis in diag["axes"]:
        assert axis["classification"][0] == "d"  # the leading mean/trend component is classified drift
        assert axis["removed_drift_energy_fraction"] > 0.5
    np.testing.assert_allclose([a["mean_shift_rad"] for a in diag["axes"]], mean_in, atol=0.05)
    assert diag["mean_distortion_rad"] > 0.2
    # the shared quaternion MSSA keeps the offset in its dominant subspace
    rank, _ = _clean_gap_rank(q, 50, candidates=range(2, 13))
    kept = quaternion_mssa(q, 50, rank, max_mean_distortion=None)
    assert _max_dist(kept, q) < 0.05
    assert np.max(np.abs(geo.quat_to_angles(kept).mean(axis=0) - mean_in)) < 0.05


def test_legacy_adapter_refuses_the_euler_singularity_and_non_finite_input():
    accepted_by_pitch = {1.30: True, 1.40: True, 1.50: False, 1.5707: False}  # mean pitch (rad) -> accepted?
    for pitch, accepted in accepted_by_pitch.items():
        angles = _euler_signal(400, np.array([0.0, pitch, 0.0]), noise=0.0)
        angles[:, 1] = pitch + 0.02 * np.sin(np.arange(400) / 20.0)
        q = geo.angles_to_quat(angles)
        if accepted:
            legacy_ssa_adapter(q, FS, 50, 2)
        else:
            with pytest.raises(PreprocessError) as excinfo:
                legacy_ssa_adapter(q, FS, 50, 2)
            assert excinfo.value.code == "legacy_ssa_euler_singularity"
    q = _smooth_quats(100)
    q[5, 1] = np.nan
    with pytest.raises(PreprocessError) as excinfo:
        legacy_ssa_adapter(q, FS, 20, 0)
    assert excinfo.value.code == "non_finite"
    with pytest.raises(PreprocessError) as excinfo:
        legacy_ssa_adapter(_smooth_quats(100), FS, 20, -1)
    assert excinfo.value.code == "invalid_rank"


# --------------------------------------------------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------------------------------------------------
def _biased_observer(n: int = 300, seed: int = 0) -> tuple[ObserverRecord, np.ndarray]:
    q0 = geo.angles_to_quat(np.array([[0.1, 0.2, -0.3]]))[0]
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    ramp = np.clip((np.arange(n) - 50) / 30.0, 0.0, 1.0)
    rotvec = ramp[:, None] * 0.4 * np.stack((np.sin(2 * t), np.sin(1.3 * t + 1), np.cos(0.9 * t)), axis=1)
    q_clean = geo.coherent_signs(geo.quat_multiply(geo.rotvec_to_quat(rotvec), q0))
    q_obs = geo.tangent_corrupt(q_clean, np.array([0.15, -0.1, 0.12]) + 0.003 * rng.standard_normal((n, 3)))
    rest = np.zeros(n, dtype=bool)
    rest[:50] = True
    return _observer(q_obs, rest=rest, q0=q0), q_clean


def test_preprocess_without_bias_or_ssa_returns_the_sign_coherent_unit_input_exactly():
    q = _smooth_quats(120, noise=0.02)
    jitter = q * (1.0 + 2e-7 * np.random.default_rng(1).standard_normal((len(q), 1)))  # unit norm within record tolerance
    jitter *= np.where(np.random.default_rng(2).random(len(q)) < 0.5, -1.0, 1.0)[:, None]
    result = preprocess(_observer(jitter), SSASpec(), "none")
    np.testing.assert_array_equal(result.q, geo.coherent_signs(jitter))
    np.testing.assert_allclose(np.linalg.norm(result.q, axis=1), 1.0, atol=1e-15)
    assert result.q.shape == jitter.shape and result.cost["cache_hit"] is False
    assert result.info["bias"] is None and result.info["ssa_diagnostics"] is None


def test_preprocess_applies_bias_correction_before_ssa():
    observer, _ = _biased_observer()
    corrected, _ = apply_known_reference_correction(observer)
    mssa = SSASpec(True, "quaternion_mssa", 40, 8)
    legacy = SSASpec(True, "legacy", 40, None)

    result_mssa = preprocess(observer, mssa, "known_rest")
    assert _max_dist(result_mssa.q, quaternion_mssa(corrected, 40, 8)) < 1e-12
    assert result_mssa.info["bias"]["protocol"] == "known_rest" and result_mssa.info["ssa_diagnostics"]["rank"] == 8
    assert result_mssa.cost["seconds_bias"] > 0.0 and result_mssa.cost["seconds_ssa"] > 0.0

    result_legacy = preprocess(observer, legacy, "known_rest")
    expected_legacy, _ = legacy_ssa_adapter(corrected, FS, 40, 0)
    assert _max_dist(result_legacy.q, expected_legacy) < 1e-12
    # the order is observable for the (Euler, nonlinear) legacy SSA ...
    q_b, _ = estimate_rest_bias(observer.q_r, observer.rest_mask, observer.rest_reference)
    ssa_first, _ = legacy_ssa_adapter(observer.q_r, FS, 40, 0)
    wrong_order = geo.coherent_signs(geo.quat_multiply(geo.quat_conjugate(q_b), ssa_first))
    assert _max_dist(wrong_order, result_legacy.q) > 1e-3
    # ... but not for MSSA: a constant left multiplication is an orthogonal map of the four components
    rank, gap = _clean_gap_rank(observer.q_r, 40)
    assert gap > 2.0
    a = quaternion_mssa(corrected, 40, rank, max_mean_distortion=None)
    b = geo.coherent_signs(
        geo.quat_multiply(geo.quat_conjugate(q_b), quaternion_mssa(observer.q_r, 40, rank, max_mean_distortion=None))
    )
    assert _max_dist(a, b) < 1e-8


def test_preprocess_failures_are_preprocess_errors_with_codes():
    observer, _ = _biased_observer()
    with pytest.raises(PreprocessError) as excinfo:
        preprocess(observer, SSASpec(True, "quaternion_mssa", 400, 4), "none")
    assert excinfo.value.code == "invalid_window"
    with pytest.raises(PreprocessError) as excinfo:
        preprocess(observer, SSASpec(True, "quaternion_mssa", 40, 4 * 40 + 1), "none")
    assert excinfo.value.code == "invalid_rank"
    steep = geo.angles_to_quat(_euler_signal(300, np.array([0.0, 1.5, 0.0]), noise=0.0))
    with pytest.raises(PreprocessError) as excinfo:
        preprocess(_observer(steep), SSASpec(True, "legacy", 40, None), "none")
    assert excinfo.value.code == "legacy_ssa_euler_singularity"
    cache = PreprocessCache()
    with pytest.raises(PreprocessError):
        preprocess(observer, SSASpec(True, "quaternion_mssa", 400, 4), "none", cache)
    assert len(cache) == 0  # failures are never cached as results


# --------------------------------------------------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------------------------------------------------
def test_cache_hit_returns_identical_arrays_and_still_reports_the_logical_cost():
    observer = _observer(_smooth_quats(1300, noise=0.01))
    spec = SSASpec(True, "quaternion_mssa", 100, 8)
    cache = PreprocessCache()
    first = preprocess(observer, spec, "none", cache)
    second = preprocess(observer, spec, "none", cache)
    assert first.cost["cache_hit"] is False and second.cost["cache_hit"] is True
    np.testing.assert_array_equal(first.q, second.q)
    assert second.info == first.info
    assert first.cost["logical_seconds_total"] > 0.0
    assert second.cost["logical_seconds_total"] == first.cost["logical_seconds_total"]  # the stored first-compute cost
    assert second.cost["logical_seconds_total"] >= second.cost["seconds_total"]
    assert second.cost["seconds_total"] < 0.5 * first.cost["seconds_total"]  # the hit really was cheap
    assert second.cost["seconds_bias"] == 0.0 and second.cost["seconds_ssa"] == 0.0
    assert first.cost["logical_seconds_ssa"] == first.cost["seconds_ssa"] > 0.0
    assert cache.stats() == {"hits": 1, "misses": 1, "size": 1}
    second.q[:] = 0.0  # the caller may mutate its copy without corrupting the cache
    np.testing.assert_array_equal(preprocess(observer, spec, "none", cache).q, first.q)
    # the uncached path reports logical == actual
    plain = preprocess(observer, spec, "none")
    assert plain.cost["cache_hit"] is False
    assert plain.cost["logical_seconds_total"] == pytest.approx(plain.cost["seconds_bias"] + plain.cost["seconds_ssa"])


def test_cache_key_covers_observer_bias_mode_implementation_window_rank_version_and_dtype():
    base = dict(
        observer_hash="a" * 64, bias_mode="none", implementation="quaternion_mssa", window=100, rank=8, dtype="float64"
    )
    keys = {"base": make_key(**base)}
    variants = {
        "observer": dict(observer_hash="b" * 64),
        "bias_mode": dict(bias_mode="known_rest"),
        "implementation": dict(implementation="legacy"),
        "window": dict(window=101),
        "rank": dict(rank=6),
        "dtype": dict(dtype="float32"),
        "version": dict(version=PREPROCESS_VERSION + ".x"),
        "ssa_off": dict(implementation=None, window=None, rank=None),
    }
    for name, change in variants.items():
        keys[name] = make_key(**{**base, **change})
    assert len(set(keys.values())) == len(keys)
    assert make_key(**base) == make_key(**base)

    observer, _ = _biased_observer()
    cache = PreprocessCache()
    spec = SSASpec(True, "quaternion_mssa", 40, 8)
    results = [
        preprocess(observer, spec, "none", cache),
        preprocess(observer, spec, "known_rest", cache),
        preprocess(observer, SSASpec(True, "quaternion_mssa", 40, 6), "none", cache),
        preprocess(observer, SSASpec(True, "quaternion_mssa", 30, 8), "none", cache),
        preprocess(observer, SSASpec(True, "legacy", 40, 4), "none", cache),
        preprocess(observer, SSASpec(), "none", cache),
        preprocess(observer, spec, "none", cache, dtype="float32"),
    ]
    assert [r.cost["cache_hit"] for r in results] == [False] * 7
    assert len(cache) == 7
    assert results[-1].q.dtype == np.float32 and results[0].q.dtype == np.float64
    assert preprocess(observer, spec, "none", cache).cost["cache_hit"] is True
    other = ObserverRecord("renamed", observer.t, observer.q_r, observer.fs, rest_mask=observer.rest_mask, rest_reference=observer.rest_reference)
    assert preprocess(other, spec, "none", cache).cost["cache_hit"] is True  # content, not the logging id, is the key


def test_cache_disk_persistence_lru_eviction_and_threads(tmp_path):
    observer = _observer(_smooth_quats(400, noise=0.01))
    spec = SSASpec(True, "quaternion_mssa", 30, 6)
    first = preprocess(observer, spec, "none", PreprocessCache(directory=tmp_path))
    assert [p.name for p in tmp_path.glob("*.npz")] == [f"{make_key(observer.content_hash(), 'none', 'quaternion_mssa', 30, 6)}.npz"]
    reopened = PreprocessCache(directory=tmp_path)
    second = preprocess(observer, spec, "none", reopened)
    assert second.cost["cache_hit"] is True
    np.testing.assert_array_equal(second.q, first.q)
    assert second.cost["logical_seconds_total"] == pytest.approx(first.cost["logical_seconds_total"])
    assert second.info == first.info
    legacy_spec = SSASpec(True, "legacy", 30, 3)  # legacy diagnostics (nested lists/dicts) survive the JSON round trip
    legacy_first = preprocess(observer, legacy_spec, "none", PreprocessCache(directory=tmp_path))
    legacy_second = preprocess(observer, legacy_spec, "none", PreprocessCache(directory=tmp_path))
    assert legacy_second.cost["cache_hit"] is True and legacy_second.info == legacy_first.info
    np.testing.assert_array_equal(legacy_second.q, legacy_first.q)
    key = make_key(observer.content_hash(), "none", "quaternion_mssa", 30, 6)
    (tmp_path / f"{key}.npz").write_bytes(b"corrupt")  # a damaged file is a miss, not an error
    third = preprocess(observer, spec, "none", PreprocessCache(directory=tmp_path))
    assert third.cost["cache_hit"] is False
    np.testing.assert_array_equal(third.q, first.q)

    lru = PreprocessCache(max_entries=2)
    for rank in (2, 4, 6):
        preprocess(observer, SSASpec(True, "quaternion_mssa", 30, rank), "none", lru)
    assert len(lru) == 2
    assert preprocess(observer, SSASpec(True, "quaternion_mssa", 30, 2), "none", lru).cost["cache_hit"] is False  # evicted
    assert preprocess(observer, SSASpec(True, "quaternion_mssa", 30, 6), "none", lru).cost["cache_hit"] is True

    shared = PreprocessCache()
    with ThreadPoolExecutor(max_workers=6) as pool:
        outputs = list(pool.map(lambda _: preprocess(observer, spec, "none", shared).q, range(12)))
    assert all(np.array_equal(outputs[0], out) for out in outputs)
    assert shared.stats()["hits"] + shared.stats()["misses"] == 12 and len(shared) == 1


# --------------------------------------------------------------------------------------------------------------------
# optional nuisance estimator
# --------------------------------------------------------------------------------------------------------------------
_NUISANCE_FS = 100.0
_NUISANCE_N = 300
_NUISANCE_T = np.arange(_NUISANCE_N) / _NUISANCE_FS


def _random_sources(rng: np.random.Generator, f_min: float, f_max: float) -> np.ndarray:
    theta = np.zeros((_NUISANCE_N, 3))
    for axis in range(3):
        for _ in range(2):
            theta[:, axis] += rng.uniform(0.1, 0.4) * np.sin(
                2 * np.pi * rng.uniform(f_min, f_max) * _NUISANCE_T + rng.uniform(0.0, 2 * np.pi)
            )
    return theta


def _nuisance_case(rng, beta, theta, static_offset=None, noise=0.005) -> ObserverRecord:
    q_clean = geo.mix_source_quat(geo.angles_to_quat(theta), geo.haar_so3(rng))
    if static_offset is not None:  # genuine static source offset (observer-frame rotation)
        q_clean = geo.tangent_corrupt(q_clean, np.tile(static_offset, (_NUISANCE_N, 1)))
    bias = evaluate_bias(beta, _NUISANCE_N) + noise * rng.standard_normal((_NUISANCE_N, 3))
    return ObserverRecord("nuisance", _NUISANCE_T, geo.tangent_corrupt(q_clean, bias), _NUISANCE_FS)


def _training_cases(rng, n, degree, sigma_offset=0.0, f_min=0.15, sigma_bias=0.15):
    cases = []
    for _ in range(n):
        beta = np.zeros((3, degree + 1))
        beta[:, 0] = sigma_bias * rng.standard_normal(3)
        if degree >= 1:
            beta[:, 1] = 0.5 * sigma_bias * rng.standard_normal(3)
        offset = sigma_offset * rng.standard_normal(3) if sigma_offset > 0.0 else None
        cases.append((_nuisance_case(rng, beta, _random_sources(rng, f_min, 3.0), offset), beta))
    return cases


def _rmse(estimator, cases) -> float:
    return float(np.sqrt(np.mean([(estimator.predict(o) - b) ** 2 for o, b in cases])))


def test_nuisance_estimator_beats_the_zero_predictor_on_held_out_bias_and_round_trips(tmp_path):
    rng = np.random.default_rng(100)
    for degree in (0, 1):
        train = _training_cases(rng, 300, degree, f_min=0.5)
        held_out = _training_cases(rng, 80, degree, f_min=0.5)
        estimator = PolynomialBiasEstimator().fit(train, degree=degree, ridge=3.0)
        zero_rmse = float(np.sqrt(np.mean([b**2 for _, b in held_out])))
        assert _rmse(estimator, held_out) < 0.3 * zero_rmse  # measured ~0.08 (degree 0) / ~0.19 (degree 1)
    # apply() removes the predicted bias: Q(b_hat)^{-1} (x) q_obs is closer to the clean signal than the raw record
    estimator = PolynomialBiasEstimator().fit(_training_cases(rng, 300, 0, f_min=0.5), degree=0, ridge=3.0)
    beta = np.array([[0.2], [-0.1], [0.15]])
    observer = _nuisance_case(rng, beta, _random_sources(rng, 0.5, 3.0))
    corrected = estimator.apply(observer)
    raw_bias = np.linalg.norm(beta)
    assert geo.quat_distance(observer.q_r, corrected).mean() == pytest.approx(raw_bias, rel=0.15)  # it moved by ~|b|
    assert corrected.shape == observer.q_r.shape
    estimator.save(tmp_path / "bias.npz")
    loaded = PolynomialBiasEstimator.load(tmp_path / "bias.npz")
    np.testing.assert_array_equal(loaded.predict(observer), estimator.predict(observer))
    with pytest.raises(PreprocessError):
        PolynomialBiasEstimator().predict(observer)


def test_nuisance_estimator_is_prior_dependent_and_does_not_reliably_preserve_offsets_or_slow_motion():
    """Honest offset-preservation numbers (bias sigma 0.15 rad per axis, 3 s records, seed fixed).

    Static source offset m = 0.3 rad, no sensor bias, absorbed fraction of m reported as bias:
      prior without genuine offsets  -> ~0.94 (offset is erased: FAILS to preserve)
      prior with offsets (sigma = sigma_bias) -> ~0.52 (Bayes shrinkage sigma_b^2 / (sigma_b^2 + sigma_m^2) = 0.5)
    Slow genuine motion (0.15-0.4 Hz), no bias, median |b_hat| relative to the naive mean-offset (what mean subtraction
    removes):
      prior without offsets -> ~1.03 (fully absorbed); prior with offsets -> ~0.64 (10-90 % range 0.43-1.16: still
      absorbs a majority and sometimes all of it).
    The model only separates bias from genuine content where the training prior does; it never makes it safe by itself.
    """

    rng = np.random.default_rng(7)
    offset = 0.3 * np.array([1.0, 0.0, 0.0])
    plain = PolynomialBiasEstimator().fit(_training_cases(rng, 400, 0, sigma_offset=0.0), degree=0, ridge=3.0)
    robust = PolynomialBiasEstimator().fit(_training_cases(rng, 400, 0, sigma_offset=0.15), degree=0, ridge=3.0)

    def offset_absorption(estimator) -> float:
        values = []
        for _ in range(60):
            observer = _nuisance_case(rng, np.zeros((3, 1)), _random_sources(rng, 0.5, 3.0), static_offset=offset)
            values.append(float(estimator.predict(observer)[:, 0] @ offset / (offset @ offset)))
        return float(np.median(values))

    def slow_motion_absorption(estimator) -> float:
        ratios = []
        for _ in range(60):
            observer = _nuisance_case(rng, np.zeros((3, 1)), _random_sources(rng, 0.15, 0.4))
            naive = np.linalg.norm(geo.quat_to_rotvec(geo.quaternion_mean(observer.q_r)))
            ratios.append(np.linalg.norm(estimator.predict(observer)[:, 0]) / naive)
        return float(np.median(ratios))

    plain_offset, robust_offset = offset_absorption(plain), offset_absorption(robust)
    assert plain_offset > 0.85  # documented failure: a prior that never contains offsets attributes them to the sensor
    assert 0.3 < robust_offset < 0.65  # the prior-implied shrinkage; still not "preserved"
    assert robust_offset < plain_offset - 0.3
    plain_slow, robust_slow = slow_motion_absorption(plain), slow_motion_absorption(robust)
    assert plain_slow > 0.85  # documented failure
    assert robust_slow < 0.8  # stated tolerance: less than naive mean subtraction removes, but far from zero
    # the price of preservation: worse bias accuracy on in-prior bias-only records
    test_cases = _training_cases(rng, 80, 0, sigma_offset=0.15)
    assert _rmse(robust, test_cases) < 0.9 * float(np.sqrt(np.mean([b**2 for _, b in test_cases])))
