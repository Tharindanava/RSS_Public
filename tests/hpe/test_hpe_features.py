"""Observer-only feature bank: determinism, truth isolation, per-group scientific checks and fitted statistics."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import time

import numpy as np
import pytest
from scipy.fft import dct

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rss_hpe import geometry as geo
from rss_hpe.features import FeatureBank, FeatureConfig, FeatureSchema, FittedFeatureStats, build_schema
from rss_hpe.features import covariance as cov_mod
from rss_hpe.features import dynamics, geometry_feats, polynomial, spectral, wavelet
from rss_hpe.records import ObserverRecord

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------------------------------------------------
# synthetic observers (no dependency on the simulator module)
# --------------------------------------------------------------------------------------------------------------------
def make_observer(
    theta: np.ndarray,
    *,
    a_true: np.ndarray | None = None,
    fs: float = 100.0,
    case_id: str = "case",
    metadata: dict | None = None,
    noise: float = 0.0,
    seed: int = 0,
    rest_mask: np.ndarray | None = None,
    rest_reference: np.ndarray | None = None,
    bias: np.ndarray | None = None,
) -> ObserverRecord:
    n = theta.shape[0]
    q = geo.angles_to_quat(theta)
    if a_true is not None:
        q = geo.mix_source_quat(q, a_true)
    rng = np.random.default_rng(seed)
    tangent = np.zeros((n, 3))
    if bias is not None:
        tangent = tangent + np.asarray(bias)[None, :]
    if noise > 0.0:
        tangent = tangent + rng.normal(0.0, noise, (n, 3))
    if bias is not None or noise > 0.0:
        q = geo.tangent_corrupt(q, tangent)
    return ObserverRecord(
        case_id=case_id,
        t=np.arange(n) / fs,
        q_r=q,
        fs=fs,
        public_metadata=metadata if metadata is not None else {"bias_protocol": "none"},
        rest_mask=rest_mask,
        rest_reference=rest_reference,
    )


def harmonic_theta(n: int, fs: float, amps=(0.4, 0.3, 0.5), freqs=(0.3, 0.7, 0.2), phases=(0.0, 1.0, 2.0)) -> np.ndarray:
    t = np.arange(n) / fs
    return np.stack([a * np.sin(TWO_PI * f * t + p) for a, f, p in zip(amps, freqs, phases)], axis=1)


def varied_observers() -> list[ObserverRecord]:
    rng = np.random.default_rng(7)
    out: list[ObserverRecord] = []
    for i, (fs, dur) in enumerate([(50.0, 6.0), (100.0, 13.0), (200.0, 8.0), (100.0, 6.0)]):
        n = int(fs * dur)
        t = np.arange(n) / fs
        frame = geo.haar_so3(rng)
        out.append(make_observer(harmonic_theta(n, fs), a_true=frame, fs=fs, case_id=f"h{i}"))
        chirp = np.stack([0.5 * np.sin(TWO_PI * (0.2 + 0.4 * t) * t + k) for k in range(3)], axis=1)
        out.append(make_observer(chirp, a_true=frame, fs=fs, case_id=f"c{i}", noise=0.01, seed=i))
        walk = np.cumsum(rng.normal(0.0, 0.01, (n, 3)), axis=0)
        walk[:, 1] = np.clip(walk[:, 1], -1.2, 1.2)
        out.append(make_observer(walk, a_true=frame, fs=fs, case_id=f"w{i}", noise=0.003, seed=10 + i))
    # burst, near-constant, very short, tiny-amplitude, known-rest
    n = 800
    burst = harmonic_theta(n, 100.0, amps=(0.1, 0.1, 0.1))
    burst[400:410, 0] += 0.6 * np.hanning(10)
    out.append(make_observer(burst, a_true=geo.haar_so3(rng), case_id="burst"))
    out.append(make_observer(np.zeros((300, 3)), case_id="const"))
    out.append(make_observer(1e-9 * rng.normal(size=(300, 3)), case_id="tiny"))
    for n_short in (8, 9, 16, 33, 64):
        out.append(make_observer(harmonic_theta(n_short, 100.0), a_true=geo.haar_so3(rng), case_id=f"short{n_short}"))
    n = 600
    mask = np.zeros(n, dtype=bool)
    mask[:120] = True
    rest_theta = harmonic_theta(n, 100.0)
    rest_theta[:120] = 0.0
    out.append(
        make_observer(
            rest_theta,
            case_id="rest",
            metadata={"bias_protocol": "known_rest"},
            rest_mask=mask,
            rest_reference=np.array([1.0, 0.0, 0.0, 0.0]),
            bias=np.array([0.05, -0.04, 0.03]),
            noise=0.002,
        )
    )
    return out


@pytest.fixture(scope="module")
def observers() -> list[ObserverRecord]:
    return varied_observers()


@pytest.fixture(scope="module")
def full_bank() -> FeatureBank:
    return FeatureBank(FeatureConfig(edmd=True))


def _replace(observer: ObserverRecord, **changes) -> ObserverRecord:
    fields = dict(
        case_id=observer.case_id,
        t=observer.t,
        q_r=observer.q_r,
        fs=observer.fs,
        public_metadata=dict(observer.public_metadata),
        rest_mask=observer.rest_mask,
        rest_reference=observer.rest_reference,
    )
    fields.update(changes)
    return ObserverRecord(**fields)


def _index(bank: FeatureBank, name: str) -> int:
    return bank.schema.index(name)


# --------------------------------------------------------------------------------------------------------------------
# determinism, finiteness, truth isolation, sign handling
# --------------------------------------------------------------------------------------------------------------------
def test_extraction_is_deterministic_finite_and_shape_consistent(observers, full_bank):
    dim = full_bank.schema.dim
    for obs in observers:
        a = full_bank.extract(obs)
        b = full_bank.extract(_replace(obs))  # rebuilt copy
        assert a.values.shape == (dim,) and a.available.shape == (dim,)
        assert a.values.dtype == np.float64 and a.available.dtype == bool
        assert np.isfinite(a.values).all()
        assert np.array_equal(a.values, b.values) and np.array_equal(a.available, b.available)
        assert np.all(a.values[~a.available] == 0.0)
        assert a.timings["total"] > 0.0 and {"prepare", *full_bank.schema.groups} <= set(a.timings)
    assert full_bank.schema.dim == len(set(full_bank.schema.names))


def test_extract_many_matches_single_extraction_and_threads(observers, full_bank):
    values, avail = full_bank.extract_many(observers)
    assert values.shape == (len(observers), full_bank.schema.dim) and avail.dtype == bool
    for row, obs in zip(values[:3], observers[:3]):
        assert np.array_equal(row, full_bank.extract(obs).values)
    v2, a2 = full_bank.extract_many(observers, workers=3)
    assert np.array_equal(values, v2) and np.array_equal(avail, a2)
    empty_v, empty_a = full_bank.extract_many([])
    assert empty_v.shape == (0, full_bank.schema.dim) and empty_a.shape == empty_v.shape


def test_whole_record_sign_flip_gives_identical_features(observers, full_bank):
    for obs in observers:
        flipped = _replace(obs, q_r=-obs.q_r)
        a, b = full_bank.extract(obs), full_bank.extract(flipped)
        assert np.array_equal(a.values, b.values), obs.case_id
        assert np.array_equal(a.available, b.available)


def test_sample_sign_alternation_only_changes_sign_flip_counters(full_bank):
    rng = np.random.default_rng(3)
    obs = make_observer(harmonic_theta(900, 100.0), a_true=geo.haar_so3(rng))
    signs = rng.choice([-1.0, 1.0], obs.n_samples)
    noisy = _replace(obs, q_r=obs.q_r * signs[:, None])
    a, b = full_bank.extract(obs), full_bank.extract(noisy)
    flip_cols = [i for i, name in enumerate(full_bank.schema.names) if "sign_flip" in name]
    other = np.setdiff1d(np.arange(full_bank.schema.dim), flip_cols)
    assert np.array_equal(a.values[other], b.values[other])
    n_events = int(np.count_nonzero(signs[1:] != signs[:-1]))
    assert a.values[_index(full_bank, "geometry/sign_flip_frac")] == 0.0
    assert b.values[_index(full_bank, "geometry/sign_flip_frac")] == pytest.approx(n_events / (obs.n_samples - 1))
    assert b.values[_index(full_bank, "geometry/sign_flips_log1p")] == pytest.approx(np.log1p(n_events))


def test_case_id_and_truth_never_influence_features(observers, full_bank):
    for obs in observers[:6]:
        a = full_bank.extract(obs)
        b = full_bank.extract(_replace(obs, case_id="a-completely-different-identifier"))
        assert np.array_equal(a.values, b.values) and np.array_equal(a.available, b.available)


def test_feature_bank_rejects_non_observer_objects(full_bank):
    class Fake:
        q_r = np.zeros((10, 4))

    with pytest.raises(TypeError):
        full_bank.extract(Fake())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        full_bank.raw_sequence(Fake())  # type: ignore[arg-type]


def test_feature_sources_never_read_truth_or_case_id():
    forbidden = re.compile(r"\.case_id\b|CaseTruth|private_metadata|\ba_true\b|theta_s|q_r_clean|import .*simulator|from .*simulator")
    for path in sorted((ROOT / "rss_hpe" / "features").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert not forbidden.search(text), f"{path.name} references truth/identifier fields"


# --------------------------------------------------------------------------------------------------------------------
# Fourier and cross-spectral
# --------------------------------------------------------------------------------------------------------------------
def test_pure_tone_dominant_frequency_amplitude_and_band():
    fs, n = 100.0, 1300
    t = np.arange(n) / fs
    theta = np.zeros((n, 3))
    theta[:, 0] = 0.3 * np.sin(TWO_PI * 2.0 * t)
    bank = FeatureBank(FeatureConfig())
    feats = bank.extract(make_observer(theta, fs=fs))
    resolution = fs / n
    f1 = feats.values[_index(bank, "fourier/q1/peak1_hz")]
    assert abs(f1 - 2.0) < 0.5 * resolution
    assert feats.values[_index(bank, "fourier/q1/peak1_amp")] == pytest.approx(0.15, rel=0.03)
    assert feats.values[_index(bank, "fourier/q1/band_1-3Hz")] > 0.99
    assert feats.available[_index(bank, "fourier/q1/peak1_hz")]
    # a noise-free tone has no credible second peak (more than 40 dB down): unavailable, not noise
    assert not feats.available[_index(bank, "fourier/q1/peak3_hz")]
    # Welch keeps the physical frequency (resolution fs / segment)
    welch_bank = FeatureBank(FeatureConfig(welch=True, welch_segment_s=4.0))
    wf = welch_bank.extract(make_observer(theta, fs=fs))
    assert abs(wf.values[_index(welch_bank, "fourier/q1/peak1_hz")] - 2.0) < 0.5 * (fs / 400.0)
    assert wf.values[_index(welch_bank, "fourier/q1/peak1_amp")] == pytest.approx(0.15, rel=0.03)  # same amplitude units
    spec = spectral.compute_spectra(geometry_feats.prepare_record(make_observer(theta, fs=fs)).qc, fs, welch=True)
    assert (spec.n_fft, spec.n_segments) == (400, 5) and spec.resolution_hz == pytest.approx(0.25)


@pytest.mark.parametrize("welch", [False, True])
def test_cross_spectral_imag_part_preserves_phase_sign(welch):
    fs, n, f0 = 100.0, 1300, 2.0
    t = np.arange(n) / fs
    bank = FeatureBank(FeatureConfig(welch=welch, welch_segment_s=4.0))
    re_name, im_name = "cross_spectral/q1q2/1-3Hz/re", "cross_spectral/q1q2/1-3Hz/im"

    def lag_case(lag: float) -> tuple[float, float]:
        theta = np.zeros((n, 3))
        theta[:, 0] = 0.3 * np.sin(TWO_PI * f0 * t)  # q_x
        theta[:, 1] = 0.3 * np.sin(TWO_PI * f0 * t - lag)  # q_y lags q_x by `lag`
        feats = bank.extract(make_observer(theta, fs=fs))
        assert feats.available[_index(bank, im_name)]
        return feats.values[_index(bank, re_name)], feats.values[_index(bank, im_name)]

    re_p, im_p = lag_case(+np.pi / 2)  # X conj(Y) with y lagging by 90 deg -> +i
    re_m, im_m = lag_case(-np.pi / 2)
    re_0, im_0 = lag_case(0.0)
    re_pi, im_pi = lag_case(np.pi)
    assert im_p > 0.95 and abs(re_p) < 0.1
    assert im_m < -0.95 and abs(re_m) < 0.1
    assert np.hypot(re_p, im_p) == pytest.approx(np.hypot(re_m, im_m), rel=0.02)  # magnitude cannot tell them apart
    assert re_0 > 0.95 and abs(im_0) < 0.1
    assert re_pi < -0.95 and abs(im_pi) < 0.1


def test_cross_spectral_magnitude_bounded_and_bands_above_nyquist_unavailable():
    fs = 20.0  # Nyquist 10 Hz: the "10-nyq" band lies at/above Nyquist
    n = 400
    obs = make_observer(harmonic_theta(n, fs, freqs=(0.3, 1.5, 2.5)), a_true=geo.haar_so3(np.random.default_rng(1)), fs=fs)
    bank = FeatureBank(FeatureConfig())
    feats = bank.extract(obs)
    for name in bank.schema.names:
        if name.startswith("fourier/") and name.endswith("band_10-nyqHz"):
            i = _index(bank, name)
            assert not feats.available[i] and feats.values[i] == 0.0
        if name.startswith("cross_spectral/") and "/10-nyqHz/" in name:
            i = _index(bank, name)
            assert not feats.available[i] and feats.values[i] == 0.0
    ok = feats.available
    mags = []
    for pair in ("q0q1", "q0q2", "q0q3", "q1q2", "q1q3", "q2q3"):
        for label in spectral.BAND_LABELS:
            re_i, im_i = _index(bank, f"cross_spectral/{pair}/{label}/re"), _index(bank, f"cross_spectral/{pair}/{label}/im")
            if ok[re_i]:
                mags.append(np.hypot(feats.values[re_i], feats.values[im_i]))
    assert mags and max(mags) <= 1.0 + 1e-9


def test_spectral_bands_partition_power_and_resolution_is_physical():
    fs, n = 100.0, 1300
    obs = make_observer(harmonic_theta(n, fs, freqs=(0.5, 2.0, 6.0)), a_true=geo.haar_so3(np.random.default_rng(2)), fs=fs)
    spec = spectral.compute_spectra(geometry_feats.prepare_record(obs).qc, fs)
    assert spec.resolution_hz == pytest.approx(fs / n) and spec.freqs[1] == pytest.approx(fs / n)
    masks, ok = spectral.band_masks(spec.freqs, spec.nyquist)
    assert ok.all() and masks.sum(axis=0)[1:].max() == 1 and masks.sum(axis=0)[1:].min() == 1  # a partition of k >= 1
    bank = FeatureBank(FeatureConfig())
    feats = bank.extract(obs)
    for c in range(4):
        fractions = [feats.values[_index(bank, f"fourier/q{c}/band_{label}")] for label in spectral.BAND_LABELS]
        assert sum(fractions) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------------------------------------------------
# Chebyshev
# --------------------------------------------------------------------------------------------------------------------
def test_chebyshev_fit_recovers_known_coefficients_unlike_a_dct_of_uniform_samples():
    n = 500
    t = np.arange(n) / 100.0
    u = polynomial.unit_interval(t)
    assert u[0] == -1.0 and u[-1] == 1.0
    rng = np.random.default_rng(0)
    coef = rng.normal(size=(16, 2))
    y = np.polynomial.chebyshev.chebvander(u, 15) @ coef
    est, resid = polynomial.chebyshev_fit(t, y, 15)
    assert np.max(np.abs(est - coef)) < 1e-9 and np.max(np.abs(resid)) < 1e-9
    # A DCT-II of the uniform samples is NOT the Chebyshev series of these data.
    y3 = np.polynomial.chebyshev.chebval(u, [0, 0, 0, 1.0, 0, 0.5])
    naive = dct(y3, type=2, norm=None) / n
    naive[1:] *= 2.0
    exact, _ = polynomial.chebyshev_fit(t, y3, 15)
    assert abs(exact[3] - 1.0) < 1e-10 and abs(exact[5] - 0.5) < 1e-10
    assert abs(naive[3] - 1.0) > 0.1 or abs(naive[5] - 0.5) > 0.1


def test_bank_chebyshev_features_match_direct_least_squares_and_centred_constant():
    n = 700
    t = np.arange(n) / 100.0
    theta = np.stack([0.3 * (t / t[-1]) ** 2, 0.2 * (t / t[-1]), 0.1 * np.sin(TWO_PI * 0.2 * t)], axis=1)
    obs = make_observer(theta, a_true=geo.haar_so3(np.random.default_rng(5)))
    bank = FeatureBank(FeatureConfig())
    feats = bank.extract(obs)
    prep = geometry_feats.prepare_record(obs)
    direct, _ = polynomial.chebyshev_fit(prep.t, prep.qc, 15)
    uncentred, _ = polynomial.chebyshev_fit(prep.t, prep.q, 15)
    np.testing.assert_allclose(direct[1:], uncentred[1:], atol=1e-12)  # centring only moves c0
    assert np.max(np.abs(direct[0] - (uncentred[0] - prep.mean))) < 1e-12
    for c in range(4):
        for k in range(8):
            assert feats.values[_index(bank, f"chebyshev/q{c}/c{k}")] == pytest.approx(direct[k, c], abs=1e-12)
        ref = np.polynomial.chebyshev.chebfit(polynomial.unit_interval(prep.t), prep.qc[:, c], 15)
        np.testing.assert_allclose(direct[:, c], ref, atol=1e-9)


def test_chebyshev_distinguishes_a_trend_from_an_oscillation():
    n, fs = 1300, 100.0
    t = np.arange(n) / fs
    trend = np.zeros((n, 3))
    trend[:, 0] = 0.4 * (2.0 * t / t[-1] - 1.0)
    osc = np.zeros((n, 3))
    osc[:, 0] = 0.4 * np.sin(TWO_PI * 2.0 * t)
    bank = FeatureBank(FeatureConfig())
    ft = bank.extract(make_observer(trend, fs=fs))
    fo = bank.extract(make_observer(osc, fs=fs))
    r2 = lambda f, name: f.values[_index(bank, f"chebyshev/q1/{name}")]  # noqa: E731
    assert r2(ft, "r2") > 0.999 and r2(fo, "r2") < 0.2
    assert abs(ft.values[_index(bank, "chebyshev/q1/c1")]) > 0.1  # linear trend lives in c1
    assert abs(r2(ft, "c1")) > 4.0 * abs(r2(fo, "c1"))  # the oscillation leaks into low orders far less than a trend fills c1
    assert r2(ft, "decay_slope") < -0.3 and r2(fo, "decay_slope") > -0.1  # steep decay vs flat (oscillation unfit)
    assert r2(ft, "resid_log10") < r2(fo, "resid_log10") - 2.0


# --------------------------------------------------------------------------------------------------------------------
# wavelet
# --------------------------------------------------------------------------------------------------------------------
def test_wavelet_levels_unavailable_for_short_records_without_nan():
    bank = FeatureBank(FeatureConfig())
    rng = np.random.default_rng(0)
    expected = {1300: 6, 200: 4, 40: 2, 16: 1, 8: 0}
    for n, levels in expected.items():
        assert wavelet.valid_levels(n, "db4") == levels
        feats = bank.extract(make_observer(harmonic_theta(n, 100.0), a_true=geo.haar_so3(rng)))
        assert np.isfinite(feats.values).all()
        for c in range(4):
            for j in range(1, 7):
                for stat in wavelet.LEVEL_FEATURES:
                    i = _index(bank, f"wavelet/q{c}/L{j}/{stat}")
                    if j > levels:
                        assert not feats.available[i] and feats.values[i] == 0.0
                    else:
                        assert feats.available[i]
        i = _index(bank, "wavelet/q1/level_entropy")
        assert feats.available[i] == (levels >= 1)


def test_wavelet_energy_localisation_detects_a_burst_and_noise_scale():
    n, fs = 1024, 100.0
    rng = np.random.default_rng(1)
    base = np.zeros((n, 3))
    noise = 0.01
    stationary = make_observer(base, fs=fs, noise=noise, seed=1)
    bursty_theta = base.copy()
    bursty_theta[500:508, 0] = 0.5 * np.hanning(8)
    bursty = make_observer(bursty_theta, fs=fs, noise=noise, seed=1)
    bank = FeatureBank(FeatureConfig())
    a, b = bank.extract(stationary), bank.extract(bursty)
    loc = "wavelet/q1/L1/max_local_energy"
    assert b.values[_index(bank, loc)] > 3.0 * a.values[_index(bank, loc)]
    # white tangent noise of std s gives q component noise s/2 -> level-1 detail energy per coefficient ~ (s/2)^2
    e1 = a.values[_index(bank, "wavelet/q1/L1/log_energy")]
    assert e1 == pytest.approx(np.log10((noise / 2.0) ** 2), abs=0.15)


# --------------------------------------------------------------------------------------------------------------------
# covariance
# --------------------------------------------------------------------------------------------------------------------
def _gaussian_with_covariance(target: np.ndarray, n: int, seed: int) -> np.ndarray:
    z = np.random.default_rng(seed).normal(size=(n, target.shape[0]))
    z -= z.mean(axis=0)
    chol_sample = np.linalg.cholesky(z.T @ z / (n - 1))
    z = np.linalg.solve(chol_sample, z.T).T  # exactly unit sample covariance
    return z @ np.linalg.cholesky(target).T


def _cov_value(names, vals, name):
    return vals[names.index(name)]


def test_covariance_features_match_a_constructed_process():
    names = cov_mod.covariance_feature_names()
    rng = np.random.default_rng(11)
    basis, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    eig = np.array([0.04, 0.01, 0.002, 0.0003])
    target = basis @ np.diag(eig) @ basis.T
    q = _gaussian_with_covariance(target, 3000, 0)
    vals, avail = cov_mod.covariance_features(q)
    assert avail.all()
    for i in range(4):
        assert _cov_value(names, vals, f"covariance/q4/log10_eig{i + 1}") == pytest.approx(np.log10(eig[i]), abs=1e-9)
    assert _cov_value(names, vals, "covariance/q4/ratio21") == pytest.approx(eig[1] / eig[0], rel=1e-8)
    assert _cov_value(names, vals, "covariance/q4/gap12") == pytest.approx((eig[0] - eig[1]) / eig.sum(), rel=1e-8)
    assert _cov_value(names, vals, "covariance/q4/log10_trace") == pytest.approx(np.log10(eig.sum()), abs=1e-9)
    assert _cov_value(names, vals, "covariance/q4/eff_rank") == pytest.approx(eig.sum() ** 2 / np.sum(eig**2), rel=1e-8)
    assert _cov_value(names, vals, "covariance/q4/rank_est") == 4.0  # 3e-4/4e-2 = 7.5e-3 > 1e-3
    for i in range(4):
        for j in range(i, 4):
            assert _cov_value(names, vals, f"covariance/q4/cov{i}{j}") == pytest.approx(target[i, j], abs=1e-12)
            lead = basis[:, 0]
            assert _cov_value(names, vals, f"covariance/q4/proj{i}{j}") == pytest.approx(lead[i] * lead[j], abs=1e-9)
    sub = target[1:, 1:]
    w3, v3 = np.linalg.eigh(sub)
    for i in range(3):
        assert _cov_value(names, vals, f"covariance/v3/log10_eig{i + 1}") == pytest.approx(np.log10(w3[::-1][i]), abs=1e-9)
    lead3 = v3[:, -1]
    assert _cov_value(names, vals, "covariance/v3/proj01") == pytest.approx(lead3[0] * lead3[1], abs=1e-9)


def test_covariance_projector_flagged_unavailable_for_repeated_eigenvalues_and_rank_deficiency():
    names = cov_mod.covariance_feature_names()
    eig = np.array([0.04, 0.0399, 0.002, 0.0003])  # near-repeated leading eigenvalue
    q = _gaussian_with_covariance(np.diag(eig), 2000, 1)
    vals, avail = cov_mod.covariance_features(q)
    proj = [i for i, n in enumerate(names) if n.startswith("covariance/q4/proj")]
    eigs = [i for i, n in enumerate(names) if n.startswith("covariance/q4/log10_eig")]
    assert not avail[proj].any() and np.all(vals[proj] == 0.0) and avail[eigs].all()
    deficient = _gaussian_with_covariance(np.diag([0.04, 0.01, 0.002, 1e-6]), 2000, 2)
    deficient[:, 3] = 0.0
    dv, da = cov_mod.covariance_features(deficient)
    assert _cov_value(names, dv, "covariance/q4/rank_est") == 3.0
    silent_v, silent_a = cov_mod.covariance_features(np.zeros((50, 4)))
    assert np.isfinite(silent_v).all() and not silent_a[[i for i, n in enumerate(names) if "eig" in n]].any()


def test_bank_covariance_eigenvalues_match_numpy_on_coherent_quaternions():
    obs = make_observer(harmonic_theta(900, 100.0), a_true=geo.haar_so3(np.random.default_rng(9)))
    bank = FeatureBank(FeatureConfig())
    feats = bank.extract(obs)
    q = geometry_feats.prepare_record(obs).q
    eig = np.sort(np.linalg.eigvalsh(np.cov(q.T)))[::-1]
    for i in range(4):
        assert feats.values[_index(bank, f"covariance/q4/log10_eig{i + 1}")] == pytest.approx(np.log10(eig[i]), abs=1e-9)
    assert feats.values[_index(bank, "covariance/q4/cov11")] == pytest.approx(np.cov(q.T)[1, 1], abs=1e-12)


# --------------------------------------------------------------------------------------------------------------------
# EDMD
# --------------------------------------------------------------------------------------------------------------------
def _rotation_system_vector_part(n: int, fs: float, f0: float, rho: float, rho_z: float, sigma: float, seed: int):
    theta = TWO_PI * f0 / fs
    m = np.zeros((3, 3))
    m[:2, :2] = rho * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    m[2, 2] = rho_z
    rng = np.random.default_rng(seed)
    v = np.zeros((n, 3))
    v[0] = [0.15, 0.0, 0.1]
    for i in range(1, n):
        v[i] = m @ v[i - 1] + sigma * rng.normal(size=3)
    return v


def _observer_from_vector_part(v: np.ndarray, fs: float = 100.0, case_id: str = "edmd") -> ObserverRecord:
    q = np.concatenate((np.sqrt(1.0 - np.sum(v**2, axis=1, keepdims=True)), v), axis=1)
    return ObserverRecord(case_id, np.arange(v.shape[0]) / fs, q, fs, {"bias_protocol": "none"})


def test_edmd_recovers_modulus_and_frequency_of_a_known_rotation_system():
    fs, rho, rho_z, f0 = 100.0, 0.995, 0.9, 2.0
    # noise-free: the delay embedding is an exact linear function of v_n, so K reproduces M's spectrum
    v = _rotation_system_vector_part(1300, fs, f0, rho, rho_z, 0.0, 0)
    res = dynamics.edmd_descriptor(v, fs)
    assert res.available and res.delay == 5 and res.heldout_rel_resid < 1e-2
    lam = res.eigenvalues
    osc = lam[lam.imag > 1e-6]
    best = osc[np.argmax(np.abs(osc))]
    assert abs(np.abs(best) - rho) < 5e-3
    assert abs(dynamics.mode_frequencies_hz(np.array([best]), fs)[0] - f0) < 0.05
    assert np.min(np.abs(np.abs(lam) - rho_z)) < 0.03
    # persistently excited stochastic system: still recovers the oscillation, with a small held-out residual
    vn = _rotation_system_vector_part(1300, fs, f0, 0.998, rho_z, 0.002, 1)
    noisy = dynamics.edmd_descriptor(vn, fs)
    assert noisy.available and noisy.heldout_rel_resid_v < 0.2 and noisy.persistence_ratio < 1.0
    osc = noisy.eigenvalues[noisy.eigenvalues.imag > 1e-6]
    top = osc[np.argmax(np.abs(osc))]
    assert abs(dynamics.mode_frequencies_hz(np.array([top]), fs)[0] - f0) < 0.15
    assert abs(np.abs(top) - 0.998) < 0.02
    # same numbers through the bank (observer -> vector part of the coherent quaternion)
    bank = FeatureBank(FeatureConfig(edmd=True))
    feats = bank.extract(_observer_from_vector_part(v, fs))
    assert feats.values[_index(bank, "edmd/modulus1")] == pytest.approx(np.abs(res.eigenvalues).max(), rel=1e-9)
    assert feats.values[_index(bank, "edmd/n_oscillatory")] >= 1
    freqs = [feats.values[_index(bank, f"edmd/mode{i}_hz")] for i in (1, 2, 3) if feats.available[_index(bank, f"edmd/mode{i}_hz")]]
    assert any(abs(f - f0) < 0.05 for f in freqs)
    assert feats.values[_index(bank, "edmd/heldout_rel_resid")] < 1e-2


def test_edmd_mode_summary_does_not_depend_on_mode_ordering():
    fs = 100.0
    # two oscillators whose moduli cross when their decay rates swap; the frequency-sorted summary is unchanged
    def two_modes(rho_a: float, rho_b: float) -> np.ndarray:
        n = 1300
        v = np.zeros((n, 3))
        v[0] = [0.1, 0.0, 0.1]
        wa, wb = TWO_PI * 1.0 / fs, TWO_PI * 4.0 / fs
        rng = np.random.default_rng(0)
        state = np.array([0.1, 0.0, 0.1, 0.0])
        rot = lambda w, r: r * np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
        mat = np.zeros((4, 4))
        mat[:2, :2], mat[2:, 2:] = rot(wa, rho_a), rot(wb, rho_b)
        for i in range(n):
            v[i] = [state[0], state[2], 0.5 * (state[1] + state[3])]
            state = mat @ state + 0.0015 * rng.normal(size=4)
        return v

    bank = FeatureBank(FeatureConfig(edmd=True))
    f1 = bank.extract(_observer_from_vector_part(two_modes(0.999, 0.99)))
    f2 = bank.extract(_observer_from_vector_part(two_modes(0.99, 0.999)))
    for f in (f1, f2):
        modes = sorted(f.values[_index(bank, f"edmd/mode{i}_hz")] for i in (1, 2, 3) if f.available[_index(bank, f"edmd/mode{i}_hz")])
        assert any(abs(m - 1.0) < 0.2 for m in modes) and any(abs(m - 4.0) < 0.3 for m in modes)
        listed = [f.values[_index(bank, f"edmd/mode{i}_hz")] for i in (1, 2, 3) if f.available[_index(bank, f"edmd/mode{i}_hz")]]
        assert listed == sorted(listed)  # always presented by ascending frequency


def test_edmd_transitions_never_cross_record_boundaries():
    fs, d = 100.0, 5
    a = _rotation_system_vector_part(600, fs, 2.0, 0.998, 0.9, 0.002, 0)
    b = _rotation_system_vector_part(600, fs, 5.0, 0.99, 0.8, 0.002, 1)
    both = np.concatenate((a, b))
    idx_a = dynamics.delay_transition_indices(600, d)
    idx_b = dynamics.delay_transition_indices(600, d)
    idx = dynamics.delay_transition_indices(1200, d, boundaries=[600])
    horizon = dynamics.N_LAGS * d
    # every pair (m, m+1) and its whole delay window lie inside one record
    assert np.all(((idx - horizon >= 0) & (idx + 1 < 600)) | ((idx - horizon >= 600) & (idx + 1 < 1200)))
    assert idx.size == idx_a.size + idx_b.size
    naive = dynamics.delay_transition_indices(1200, d)
    assert naive.size == idx.size + horizon + 1  # the seam would otherwise contribute 2d + 1 contaminated pairs
    assert set(idx.tolist()) <= set(naive.tolist())

    def psi(v, indices):
        x = dynamics.build_dictionary(dynamics.delay_states(v, indices, d), "linear_delay")
        y = dynamics.build_dictionary(dynamics.delay_states(v, indices + 1, d), "linear_delay")
        return x, y

    xa, ya = psi(a, idx_a)
    xb, yb = psi(b, idx_b)
    xs, ys = psi(both, idx)
    np.testing.assert_array_equal(xs, np.vstack((xa, xb)))
    np.testing.assert_array_equal(ys, np.vstack((ya, yb)))
    k_seamed = dynamics.fit_koopman(xs, ys, 1e-6)
    k_stack = dynamics.fit_koopman(np.vstack((xa, xb)), np.vstack((ya, yb)), 1e-6)
    np.testing.assert_array_equal(k_seamed, k_stack)
    xn, yn = psi(both, naive)
    k_naive = dynamics.fit_koopman(xn, yn, 1e-6)
    assert not np.allclose(k_naive, k_stack, rtol=1e-9, atol=0.0)  # seam pairs change the fit; we never use them


def test_edmd_fit_and_heldout_share_no_samples_and_scale_with_record_length():
    fs, d = 100.0, 5
    v = _rotation_system_vector_part(1000, fs, 2.0, 0.998, 0.9, 0.002, 3)
    res = dynamics.edmd_descriptor(v, fs)
    n_trans = dynamics.delay_transition_indices(1000, d).size
    horizon = dynamics.N_LAGS * d
    assert res.n_fit + horizon + 1 + res.n_heldout == n_trans
    last_fit_sample = (horizon + res.n_fit - 1) + 1  # last current state m plus its successor m + 1
    first_heldout_window_start = (horizon + res.n_fit + horizon + 1) - horizon
    assert first_heldout_window_start > last_fit_sample
    assert res.n_fit / n_trans == pytest.approx(0.7, abs=0.01)


def test_edmd_short_or_silent_record_gives_safe_unavailable_descriptor():
    bank = FeatureBank(FeatureConfig(edmd=True))
    sl = bank.schema.group_slice("edmd")
    short = bank.extract(_observer_from_vector_part(_rotation_system_vector_part(40, 100.0, 2.0, 0.99, 0.9, 0.001, 0)))
    assert not short.available[sl].any() and np.all(short.values[sl] == 0.0)
    silent = bank.extract(make_observer(np.zeros((600, 3))))
    assert not silent.available[sl].any() and np.isfinite(silent.values).all()
    assert not dynamics.edmd_descriptor(np.zeros((600, 3)), 100.0).available
    long = bank.extract(_observer_from_vector_part(_rotation_system_vector_part(1000, 100.0, 2.0, 0.998, 0.9, 0.002, 0)))
    assert long.available[sl].sum() > 20


def test_edmd_quadratic_dictionary_has_55_terms_and_runs():
    assert dynamics.dictionary_dim("quadratic_delay") == 55 == 1 + 9 + 9 * 10 // 2
    z = np.random.default_rng(0).normal(size=(30, 9))
    psi = dynamics.build_dictionary(z, "quadratic_delay")
    assert psi.shape == (30, 55) and np.all(psi[:, 0] == 1.0)
    v = _rotation_system_vector_part(1300, 100.0, 2.0, 0.998, 0.9, 0.002, 0)
    res = dynamics.edmd_descriptor(v, 100.0, dictionary="quadratic_delay")
    assert res.available and res.koopman.shape == (55, 55) and res.heldout_rel_resid < 0.5
    bank = FeatureBank(FeatureConfig(edmd=True, edmd_dictionary="quadratic_delay"))
    feats = bank.extract(_observer_from_vector_part(v))
    assert np.isfinite(feats.values).all() and feats.available[bank.schema.group_slice("edmd")].sum() > 20
    assert bank.schema.schema_hash() != FeatureBank(FeatureConfig(edmd=True)).schema.schema_hash()


# --------------------------------------------------------------------------------------------------------------------
# geometry / metadata
# --------------------------------------------------------------------------------------------------------------------
def test_geometry_features_report_steps_pitch_and_resample():
    fs, n = 100.0, 800
    t = np.arange(n) / fs
    theta = np.zeros((n, 3))
    theta[:, 2] = 0.5 * t  # constant yaw rate 0.5 rad/s -> geodesic step 0.005 rad per sample
    theta[:, 1] = 1.2  # high pitch, margin ~0.37
    bank = FeatureBank(FeatureConfig())
    feats = bank.extract(make_observer(theta, fs=fs))
    # a yaw about the fixed axis is a left multiplication by q_z(d), whose geodesic angle is exactly d
    assert feats.values[_index(bank, "geometry/step_rad_per_s_mean")] == pytest.approx(0.5, rel=1e-6)
    assert feats.values[_index(bank, "geometry/step_rad_mean")] == pytest.approx(0.5 / fs, rel=1e-6)
    assert feats.values[_index(bank, "geometry/step_rad_std")] < 1e-9
    assert feats.values[_index(bank, "geometry/pitch_margin_min")] == pytest.approx(0.5 * np.pi - 1.2, abs=1e-9)
    assert feats.values[_index(bank, "geometry/pitch_frac_near_gimbal")] == 0.0
    near = theta.copy()
    near[:, 1] = 1.5
    near_f = bank.extract(make_observer(near, fs=fs))
    assert near_f.values[_index(bank, "geometry/pitch_frac_near_gimbal")] == 1.0
    # coarse raw resample: unit quaternions, first/last bins reproduce the average of the leading/trailing samples
    for c in range(4):
        row = [feats.values[_index(bank, f"geometry/raw_q{c}_{j:02d}")] for j in range(16)]
        assert np.all(np.abs(row) <= 1.0 + 1e-12)
    raw = np.array([[feats.values[_index(bank, f"geometry/raw_q{c}_{j:02d}")] for c in range(4)] for j in range(16)])
    np.testing.assert_allclose(np.linalg.norm(raw, axis=1), 1.0, atol=1e-12)
    q = geometry_feats.prepare_record(make_observer(theta, fs=fs)).q
    block = q[: n // 16].mean(axis=0)
    np.testing.assert_allclose(raw[0], block / np.linalg.norm(block), atol=1e-12)
    # norm residuals of an exactly normalised record are at rounding level
    assert feats.values[_index(bank, "geometry/norm_res_log10_max_abs")] < -10.0


def test_metadata_features_encode_protocol_and_known_rest_calibration(observers):
    bank = FeatureBank(FeatureConfig())
    rest = next(o for o in observers if o.case_id == "rest")
    plain = next(o for o in observers if o.case_id == "h1")
    fr, fp = bank.extract(rest), bank.extract(plain)
    g = lambda f, name: f.values[_index(bank, f"metadata/{name}")]
    assert g(fp, "log_fs") == pytest.approx(np.log(100.0)) and g(fp, "log_n") == pytest.approx(np.log(1300))
    assert g(fp, "duration_s") == pytest.approx(12.99) and g(fp, "freq_resolution_hz") == pytest.approx(100.0 / 1300)
    assert g(fp, "bias_none") == 1.0 and g(fp, "bias_known_rest") == 0.0 and g(fp, "has_rest_reference") == 0.0
    assert not fp.available[_index(bank, "metadata/rest_bias_angle_rad")]
    assert g(fr, "bias_known_rest") == 1.0 and g(fr, "has_rest_reference") == 1.0 and g(fr, "has_known_rest") == 1.0
    assert g(fr, "rest_fraction") == pytest.approx(0.2)
    assert fr.available[_index(bank, "metadata/rest_bias_angle_rad")]
    # the observable rest offset magnitude is |b| = |(0.05, -0.04, 0.03)| (noise 0.002 rad averages out over 120 samples)
    assert g(fr, "rest_bias_angle_rad") == pytest.approx(np.linalg.norm([0.05, -0.04, 0.03]), abs=3e-3)
    assert 0.0 < g(fr, "rest_spread_rad") < 0.01
    # unknown protocol strings map to the "other" bit
    odd = _replace(plain, public_metadata={"bias_protocol": "mystery"})
    assert bank.extract(odd).values[_index(bank, "metadata/bias_other")] == 1.0


# --------------------------------------------------------------------------------------------------------------------
# schema, configuration, ablations
# --------------------------------------------------------------------------------------------------------------------
GROUP_SIZES = {"geometry": 134, "fourier": 72, "cross_spectral": 72, "chebyshev": 48, "wavelet": 120, "covariance": 55, "edmd": 33, "metadata": 17}


def test_schema_group_sizes_and_partition():
    default = FeatureBank(FeatureConfig()).schema
    assert tuple(default.groups) == ("geometry", "fourier", "cross_spectral", "chebyshev", "wavelet", "covariance", "metadata")
    assert {g: s[1] - s[0] for g, s in default.groups.items()} == {k: v for k, v in GROUP_SIZES.items() if k != "edmd"}
    assert default.dim == sum(v for k, v in GROUP_SIZES.items() if k != "edmd")
    full = FeatureBank(FeatureConfig(edmd=True)).schema
    assert full.dim == sum(GROUP_SIZES.values())
    cursor = 0
    for group, (start, stop) in full.groups.items():
        assert start == cursor and stop > start
        cursor = stop
    assert cursor == full.dim == len(full.names)
    assert all(name.startswith(group + "/") for group, (s, e) in full.groups.items() for name in full.names[s:e])


@pytest.mark.parametrize(
    ("changes", "removed"),
    [
        ({"fourier": False}, {"fourier", "cross_spectral"}),
        ({"cross_spectral": False}, {"cross_spectral"}),
        ({"chebyshev": False}, {"chebyshev"}),
        ({"wavelet": False}, {"wavelet"}),
        ({"covariance": False}, {"covariance"}),
        ({"geometry": False}, {"geometry"}),
        ({"metadata": False}, {"metadata"}),
    ],
)
def test_ablation_switches_remove_exactly_their_group_and_leave_others_unchanged(observers, changes, removed):
    base = FeatureBank(FeatureConfig(edmd=True))
    ablated = FeatureBank(FeatureConfig(edmd=True, **changes))
    assert set(base.schema.groups) - set(ablated.schema.groups) == removed
    assert ablated.schema.dim == base.schema.dim - sum(GROUP_SIZES[g] for g in removed)
    assert ablated.schema.schema_hash() != base.schema.schema_hash()
    obs = observers[1]
    fb, fa = base.extract(obs), ablated.extract(obs)
    for group in ablated.schema.groups:
        assert np.array_equal(fb.values[base.schema.group_slice(group)], fa.values[ablated.schema.group_slice(group)])
        assert np.array_equal(fb.available[base.schema.group_slice(group)], fa.available[ablated.schema.group_slice(group)])


def test_config_options_change_schema_and_validate_strictly():
    base = build_schema(FeatureConfig())
    assert build_schema(FeatureConfig(n_raw_points=8)).dim == base.dim - 32
    assert build_schema(FeatureConfig(n_raw_points=0)).dim == base.dim - 64
    assert build_schema(FeatureConfig(welch=True)).schema_hash() != base.schema_hash()
    assert build_schema(FeatureConfig(wavelet_name="db8")).schema_hash() != base.schema_hash()
    assert build_schema(FeatureConfig(chebyshev_degree=11)).dim == base.dim  # same layout, different semantics -> new hash
    assert build_schema(FeatureConfig(chebyshev_degree=11)).schema_hash() != base.schema_hash()
    cfg = FeatureConfig(edmd=True, welch=True, chebyshev_degree=9, raw_cnn=True, raw_length=1024)
    assert FeatureConfig.from_dict(cfg.to_dict()) == cfg
    assert FeatureConfig.from_dict({}) == FeatureConfig()
    for bad in ({"nonsense": 1}, {"fourier": 1}, {"chebyshev_degree": 2.5}, {"wavelet_name": "nope"}, {"wavelet_boundary": "bogus"},
                {"edmd_dictionary": "cubic"}, {"raw_length": 4}, {"welch_overlap": 1.0}, {"n_raw_points": -1}):
        with pytest.raises(ValueError):
            FeatureConfig.from_dict(bad)
    with pytest.raises(ValueError):
        FeatureBank(FeatureConfig(fourier=False, chebyshev=False, wavelet=False, covariance=False, geometry=False, metadata=False))
    schema = base
    assert FeatureSchema.from_dict(schema.to_dict()).schema_hash() == schema.schema_hash()
    assert len({schema, FeatureSchema.from_dict(schema.to_dict())}) == 1


# --------------------------------------------------------------------------------------------------------------------
# fitted statistics
# --------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_features():
    schema = build_schema(FeatureConfig(wavelet=False, fourier=False, chebyshev=False, n_raw_points=4))
    rng = np.random.default_rng(0)
    m, d = 400, schema.dim
    values = rng.standard_normal((m, d)) * rng.uniform(0.1, 20.0, d) + rng.normal(0.0, 50.0, d)
    values[:, 5] = 3.25  # constant feature -> scale falls back to 1
    avail = rng.random((m, d)) > 0.15
    avail[:, 7] = True
    values = np.where(avail, values, 0.0)
    return schema, values, avail


def test_robust_scaling_uses_available_entries_only(synthetic_features):
    schema, values, avail = synthetic_features
    junk = np.where(avail, values, 1e9)  # contents of unavailable slots must not matter
    s1 = FittedFeatureStats.fit(values, avail, schema, method="robust")
    s2 = FittedFeatureStats.fit(junk, avail, schema, method="robust")
    np.testing.assert_array_equal(s1.loc, s2.loc)
    np.testing.assert_array_equal(s1.scale, s2.scale)
    col = values[avail[:, 7], 7]
    q25, q50, q75 = np.quantile(col, [0.25, 0.5, 0.75])
    assert s1.loc[7] == pytest.approx(q50) and s1.scale[7] == pytest.approx((q75 - q25) * 0.7413)
    assert s1.scale[5] == 1.0 and s1.loc[5] == pytest.approx(3.25)
    z, mask = s1.transform(values, avail)
    assert z.dtype == np.float32 and z.shape == values.shape and mask.dtype == bool and np.array_equal(mask, avail)
    assert np.all(z[~avail] == 0.0)  # unavailable -> exactly 0
    assert np.abs(z).max() <= 10.0
    zz = z[:, 7].astype(np.float64)
    assert np.median(zz) == pytest.approx(0.0, abs=1e-2)
    assert 0.5 < (np.quantile(zz, 0.75) - np.quantile(zz, 0.25)) * 0.7413 < 1.5
    assert (s1.input_dim, s1.output_dim, s1.mask_dim) == (schema.dim,) * 3
    stand = FittedFeatureStats.fit(values, avail, schema, method="standard")
    assert stand.loc[7] == pytest.approx(col.mean()) and stand.scale[7] == pytest.approx(col.std())


def test_transform_clips_propagates_masks_and_handles_nonfinite_and_leading_dims(synthetic_features):
    schema, values, avail = synthetic_features
    stats = FittedFeatureStats.fit(values, avail, schema, clip=5.0)
    x = values[:6].copy()
    x[0, 7] = 1e12
    a = avail[:6].copy()
    a[0, 7] = True
    x[1, 8] = np.nan  # a non-finite value is treated as unavailable
    a[1, 8] = True
    z, mask = stats.transform(x, a)
    assert z[0, 7] == 5.0 and z[1, 8] == 0.0 and not mask[1, 8]
    stacked, m3 = stats.transform(x.reshape(2, 3, -1), a.reshape(2, 3, -1))
    assert stacked.shape == (2, 3, schema.dim) and np.array_equal(stacked.reshape(6, -1), z) and m3.shape == (2, 3, schema.dim)
    single, ms = stats.transform(x[0], a[0])
    assert single.shape == (schema.dim,) and np.array_equal(single, z[0])
    with pytest.raises(ValueError):
        stats.transform(x[:, :-1], a[:, :-1])


def test_fit_sees_only_training_arrays(synthetic_features):
    schema, values, avail = synthetic_features
    train, test = slice(0, 300), slice(300, 400)
    stats = FittedFeatureStats.fit(values[train], avail[train], schema)
    loc, scale, n_fit = stats.loc.copy(), stats.scale.copy(), stats.n_fit
    stats.transform(values[test], avail[test])  # applying to held-out data must not refit anything
    np.testing.assert_array_equal(stats.loc, loc)
    np.testing.assert_array_equal(stats.scale, scale)
    assert n_fit == 300
    again = FittedFeatureStats.fit(values[train], avail[train], schema)
    np.testing.assert_array_equal(again.loc, loc)
    other = FittedFeatureStats.fit(values[test], avail[test], schema)
    assert not np.allclose(other.loc, loc) and other.fitted_on_hash != stats.fitted_on_hash
    with_ids = FittedFeatureStats.fit(values[train], avail[train], schema, case_ids=["b", "a", "c"])
    same_ids = FittedFeatureStats.fit(values[test], avail[test], schema, case_ids=["c", "b", "a"])
    assert with_ids.fitted_on_hash == same_ids.fitted_on_hash  # order-free hash of the sorted case ids
    assert FittedFeatureStats.fit(values, avail, schema, fit_id="train-split-v1").fitted_on_hash == "train-split-v1"
    with pytest.raises(ValueError):
        FittedFeatureStats.fit(values[:, :-1], avail[:, :-1], schema)


def test_pca_is_fit_on_training_features_only_reproducible_and_persisted(synthetic_features, tmp_path):
    schema, values, avail = synthetic_features
    train, test = slice(0, 300), slice(300, 400)
    stats = FittedFeatureStats.fit(values[train], avail[train], schema, pca_components=6)
    again = FittedFeatureStats.fit(values[train], avail[train], schema, pca_components=6)
    np.testing.assert_array_equal(stats.pca_components, again.pca_components)
    np.testing.assert_array_equal(stats.pca_mean, again.pca_mean)
    assert stats.output_dim == 6 and stats.input_dim == schema.dim and stats.mask_dim == schema.dim
    comps = stats.pca_components
    np.testing.assert_allclose(comps @ comps.T, np.eye(6), atol=1e-10)
    assert np.all(comps[np.arange(6), np.argmax(np.abs(comps), axis=1)] > 0.0)  # deterministic sign convention
    z, mask = stats.transform(values[test], avail[test])
    assert z.shape == (100, 6) and mask.shape == (100, schema.dim)
    # training scores are decorrelated with variances equal to the leading covariance eigenvalues (descending)
    zt, _ = stats.transform(values[train], avail[train])
    var = np.var(zt.astype(np.float64), axis=0, ddof=1)
    assert np.all(np.diff(var) <= 1e-6 * var[0] + 1e-9)
    np.testing.assert_allclose(np.corrcoef(zt.T) - np.eye(6), 0.0, atol=2e-5)
    # the held-out split never enters the fit: fitting on the test split gives different components
    other = FittedFeatureStats.fit(values[test], avail[test], schema, pca_components=6)
    assert not np.allclose(np.abs(other.pca_components), np.abs(comps))
    by_variance = FittedFeatureStats.fit(values[train], avail[train], schema, pca_variance=0.8)
    assert 1 <= by_variance.output_dim < schema.dim
    assert by_variance.pca_explained_ratio.sum() >= 0.8 - 1e-9
    assert by_variance.pca_explained_ratio[:-1].sum() < 0.8
    stats.save(tmp_path / "pca_stats")
    back = FittedFeatureStats.load(tmp_path / "pca_stats", schema)
    z2, _ = back.transform(values[test], avail[test])
    np.testing.assert_array_equal(z, z2)
    with pytest.raises(ValueError):
        FittedFeatureStats.fit(values, avail, schema, pca_components=3, pca_variance=0.9)
    with pytest.raises(ValueError):
        FittedFeatureStats.fit(values, avail, schema, pca_components=schema.dim + 1)


def test_save_load_roundtrip_and_schema_mismatch_rejection(synthetic_features, tmp_path):
    schema, values, avail = synthetic_features
    stats = FittedFeatureStats.fit(values, avail, schema, method="standard", clip=7.0, fit_id="train-split-v1")
    stats.save(tmp_path / "stats")
    assert (tmp_path / "stats.npz").exists() and (tmp_path / "stats.json").exists()
    back = FittedFeatureStats.load(tmp_path / "stats.npz", schema)  # suffix is optional
    for name in ("loc", "scale", "n_available"):
        np.testing.assert_array_equal(getattr(back, name), getattr(stats, name))
    assert (back.schema_hash, back.method, back.clip, back.n_fit, back.fitted_on_hash) == (
        schema.schema_hash(), "standard", 7.0, values.shape[0], "train-split-v1"
    )
    a, _ = stats.transform(values, avail)
    b, _ = back.transform(values, avail)
    np.testing.assert_array_equal(a, b)
    other_schema = build_schema(FeatureConfig(wavelet=False, fourier=False, chebyshev=False, n_raw_points=8))
    with pytest.raises(ValueError, match="schema mismatch"):
        FittedFeatureStats.load(tmp_path / "stats", other_schema)
    with pytest.raises(ValueError, match="schema mismatch"):
        back.check_schema(build_schema(FeatureConfig(welch=True)))
    back.check_schema(schema)
    reloaded_without_schema = FittedFeatureStats.load(tmp_path / "stats")
    assert reloaded_without_schema.schema_hash == schema.schema_hash()


def test_end_to_end_bank_to_normalised_features(observers, full_bank):
    values, avail = full_bank.extract_many(observers)
    stats = FittedFeatureStats.fit(values[:12], avail[:12], full_bank.schema)
    z, mask = stats.transform(values, avail)
    assert z.shape == values.shape and np.isfinite(z).all() and np.abs(z).max() <= 10.0
    assert np.all(z[~mask] == 0.0)
    network_input = np.concatenate((z, mask.astype(np.float32)), axis=1)
    assert network_input.shape == (len(observers), 2 * full_bank.schema.dim) and network_input.dtype == np.float32


# --------------------------------------------------------------------------------------------------------------------
# raw sequence branch
# --------------------------------------------------------------------------------------------------------------------
def test_raw_sequence_resamples_pads_and_marks_valid_length():
    bank = FeatureBank(FeatureConfig(raw_cnn=True, raw_length=512))
    long_obs = make_observer(harmonic_theta(1300, 100.0), a_true=geo.haar_so3(np.random.default_rng(4)))
    seq, valid = bank.raw_sequence(long_obs)
    assert seq.shape == (4, 512) and seq.dtype == np.float32 and valid == 512
    np.testing.assert_allclose(np.linalg.norm(seq, axis=0), 1.0, atol=1e-5)
    prep = geometry_feats.prepare_record(long_obs)
    pos = np.linspace(0.0, 1299.0, 512)
    reference = np.stack([np.interp(pos, np.arange(1300), prep.q[:, c]) for c in range(4)])
    assert np.max(np.abs(seq - reference)) < 2e-3  # slow motion: filter + interpolation stay on the original curve
    # a short record is NOT upsampled: native samples, then exact zero padding with valid_len = N
    short = make_observer(harmonic_theta(300, 50.0, freqs=(0.3, 0.5, 0.2)), a_true=geo.haar_so3(np.random.default_rng(4)), fs=50.0)
    s_seq, s_valid = bank.raw_sequence(short)
    assert s_valid == 300 and s_seq.shape == (4, 512)
    assert np.all(s_seq[:, 300:] == 0.0)
    np.testing.assert_allclose(s_seq[:, :300], geometry_feats.prepare_record(short).q.T.astype(np.float32))
    # 1024-point variant and sign invariance
    bank_1024 = FeatureBank(FeatureConfig(raw_cnn=True, raw_length=1024))
    seq_1024, valid_1024 = bank_1024.raw_sequence(long_obs)
    assert valid_1024 == 1024 and seq_1024.shape == (4, 1024)
    flipped, _ = bank.raw_sequence(_replace(long_obs, q_r=-long_obs.q_r))
    assert np.array_equal(flipped, seq)


def test_raw_sequence_antialiases_content_above_the_new_nyquist():
    fs, n = 100.0, 4096  # 512 output points -> decimation ratio 8, new Nyquist 6.25 Hz
    t = np.arange(n) / fs
    bank = FeatureBank(FeatureConfig(raw_cnn=True, raw_length=512))
    amp = 0.05

    def x_channel(freq: float) -> tuple[np.ndarray, np.ndarray]:
        theta = np.zeros((n, 3))
        theta[:, 0] = 2.0 * amp * np.sin(TWO_PI * freq * t)  # q_x ~ amp * sin
        obs = make_observer(theta, fs=fs)
        seq, valid = bank.raw_sequence(obs)
        naive = geometry_feats.prepare_record(obs).q[:: n // 512, 1]
        return seq[1, :valid].astype(np.float64), naive

    out_stop, naive_stop = x_channel(30.0)  # would alias to |30 - 2 * 12.5| = 5 Hz with plain decimation
    assert np.std(naive_stop) == pytest.approx(amp / np.sqrt(2.0), rel=0.05)
    assert np.std(out_stop - out_stop.mean()) < 0.01 * np.std(naive_stop)
    out_pass, _ = x_channel(2.0)  # inside the passband: preserved
    assert np.std(out_pass) == pytest.approx(amp / np.sqrt(2.0), rel=0.05)


# --------------------------------------------------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------------------------------------------------
def test_extraction_cost_per_record_is_reported_and_small(capsys):
    obs = make_observer(harmonic_theta(1300, 100.0), a_true=geo.haar_so3(np.random.default_rng(0)), noise=0.002)
    timings = {}
    for label, cfg in (("edmd_off", FeatureConfig()), ("edmd_on", FeatureConfig(edmd=True))):
        bank = FeatureBank(cfg)
        bank.extract(obs)  # warm-up
        runs = []
        for _ in range(15):
            t0 = time.perf_counter()
            result = bank.extract(obs)
            runs.append(time.perf_counter() - t0)
        timings[label] = (float(np.median(runs)), result.timings)
    with capsys.disabled():
        print()
        for label, (median, groups) in timings.items():
            detail = ", ".join(f"{g}={1e3 * v:.2f}" for g, v in groups.items() if g != "total")
            print(f"[feature cost] {label}: median {1e3 * median:.2f} ms per 13 s / 100 Hz record ({detail} ms)")
    assert timings["edmd_off"][0] < 0.1  # target ~30 ms; a loose bound keeps the test robust on loaded machines
    assert timings["edmd_on"][0] < 0.2
