"""Synthetic three-source simulator: geometry contracts, corruption models, determinism, dependence, regimes."""

from __future__ import annotations

from dataclasses import replace
import functools
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rss_hpe import geometry as geo
from rss_hpe.records import PUBLIC_METADATA_KEYS, ObserverRecord, canonical_json
from rss_hpe.rng import generator
from rss_hpe.simulator import families as fam
from rss_hpe.simulator import generation as gen
from rss_hpe.simulator import regimes as reg
from rss_hpe.simulator.corruption import CorruptionSpec, apply_violation, corrupt_quaternions
from rss_hpe.simulator.dataset_io import jsonable

CFG = gen.SimulatorConfig(master_seed=2024)
SUPPORTED = [name for name in reg.CORE_REGIME_NAMES if reg.support_of(name) == "supported"]


@functools.lru_cache(maxsize=None)
def cases(regime: str, n: int = 120, seed: int = 2024):
    cfg = gen.SimulatorConfig(master_seed=seed)
    return tuple(gen.generate_case(cfg, p, 0, regime) for p in range(n))


def first_case(regime: str, predicate, n: int = 400, seed: int = 2024):
    cfg = gen.SimulatorConfig(master_seed=seed)
    for p in range(n):
        observer, truth = gen.generate_case(cfg, p, 0, regime)
        if predicate(observer, truth):
            return observer, truth
    raise AssertionError(f"no {regime} case satisfied the predicate in {n} parents")


def corruption_of(truth) -> dict:
    return truth.private_metadata["corruption"]["spec"]


def tangent_left(q_obs: np.ndarray, q_clean: np.ndarray) -> np.ndarray:
    """Recover ``a`` from ``Q(a) = q_obs (x) q_clean^-1`` (left model)."""

    return geo.quat_to_rotvec(geo.quat_multiply(q_obs, geo.quat_conjugate(q_clean)))


def identity_quats(n: int) -> np.ndarray:
    q = np.zeros((n, 4))
    q[:, 0] = 1.0
    return q


# --------------------------------------------------------------------------------------------------------------------
# geometry / identity contracts
# --------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("regime", ["clean_independent", "correlated_clean", "known_rest_bias", "true_offset_slow_motion"])
def test_clean_case_round_trip_matches_independent_scipy_composition(regime):
    for observer, truth in cases(regime, 20):
        theta, a_true = truth.theta_s, truth.a_true
        # Independent reference: SciPy extrinsic xyz, then q_R = (w, v_S @ A_true).
        xyzw = Rotation.from_euler("xyz", theta).as_quat()
        q_s = xyzw[:, [3, 0, 1, 2]]
        q_r = q_s.copy()
        q_r[:, 1:] = q_s[:, 1:] @ a_true
        same = np.minimum(np.abs(q_r - truth.q_r_clean).max(axis=1), np.abs(q_r + truth.q_r_clean).max(axis=1))
        assert same.max() < 1e-13
        recovered = geo.recover_source_angles(truth.q_r_clean, a_true)
        assert np.max(np.abs(geo.wrap_angle(recovered - theta))) < 1e-10
        np.testing.assert_allclose(a_true.T @ a_true, np.eye(3), atol=1e-13)
        assert abs(np.linalg.det(a_true) - 1.0) < 1e-13
        # A_true is the *unmixing* matrix: the transpose is a genuinely different frame
        assert np.max(np.abs(geo.recover_source_angles(truth.q_r_clean, a_true.T) - theta)) > 1e-3


def test_zero_noise_is_exact_and_matches_apply_corruption_variant():
    observer, truth = first_case("clean_independent", lambda o, t: corruption_of(t)["noise_rms_rad"] == 0.0)
    assert np.max(np.abs(observer.q_r - truth.q_r_clean)) < 1e-14
    obs2, record = gen.apply_corruption_variant(truth, CorruptionSpec(), np.random.default_rng(0))
    assert np.max(np.abs(obs2.q_r - truth.q_r_clean)) < 1e-14
    assert record["geodesic_rms_error_rad"] == 0.0
    # exactly 70 % of clean_independent cases have exactly zero noise (design: probability 0.7)
    flags = [corruption_of(t)["noise_rms_rad"] == 0.0 for _, t in cases("clean_independent", 300)]
    assert abs(np.mean(flags) - 0.7) < 0.09


def test_every_regime_is_unit_norm_sign_coherent_finite_and_json_clean():
    for regime in reg.CORE_REGIME_NAMES:
        for observer, truth in cases(regime, 10):
            for q in (observer.q_r, truth.q_r_clean):
                assert np.isfinite(q).all()
                assert np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0)) < 1e-12
                assert np.min(np.einsum("ij,ij->i", q[1:], q[:-1])) >= 0.0  # temporally coherent signs
            assert np.isfinite(truth.theta_s).all() and np.isfinite(truth.a_true).all()
            canonical_json(jsonable(truth.private_metadata))  # raises on NaN/Inf or non-serialisable values


def test_left_and_right_corruption_have_declared_forms_and_differ():
    _, truth = first_case("clean_independent", lambda o, t: True)
    q, fs = truth.q_r_clean, float(truth.private_metadata["fs"])
    left = CorruptionSpec(model="tangent_left", noise_kind="white", noise_rms_rad=0.05)
    right = replace(left, model="tangent_right")
    q_left, _ = corrupt_quaternions(q, fs, left, np.random.default_rng(5))
    q_right, _ = corrupt_quaternions(q, fs, right, np.random.default_rng(5))
    a_left = geo.quat_to_rotvec(geo.quat_multiply(q_left, geo.quat_conjugate(q)))  # Q(a) = q_obs (x) q^-1
    a_right = geo.quat_to_rotvec(geo.quat_multiply(geo.quat_conjugate(q), q_right))  # Q(a) = q^-1 (x) q_obs
    np.testing.assert_allclose(a_left, a_right, atol=1e-12)  # identical draws, opposite multiplication side
    assert math.sqrt(float(np.mean(np.sum(a_left**2, axis=1)))) == pytest.approx(0.05, rel=1e-9)
    wrong_side = geo.quat_to_rotvec(geo.quat_multiply(geo.quat_conjugate(q), q_left))
    assert np.max(np.abs(wrong_side - a_left)) > 1e-3  # the left output is not a right-multiplication
    assert np.max(geo.quat_distance(q_left, q_right)) > 1e-3
    for out in (q_left, q_right):
        assert np.max(np.abs(np.linalg.norm(out, axis=1) - 1.0)) < 1e-12


def test_noise_white_ar1_and_heavy_tailed_statistics():
    q = identity_quats(40000)
    white, _ = corrupt_quaternions(q, 100.0, CorruptionSpec(noise_kind="white", noise_rms_rad=0.04), np.random.default_rng(1))
    ar1, _ = corrupt_quaternions(q, 100.0, CorruptionSpec(noise_kind="ar1", noise_rms_rad=0.04, ar_phi=0.9), np.random.default_rng(1))
    heavy, _ = corrupt_quaternions(q, 100.0, CorruptionSpec(noise_kind="student_t", noise_rms_rad=0.1, student_df=3.0), np.random.default_rng(1))

    def lag1(a):
        return float(np.sum(a[1:] * a[:-1]) / np.sum(a * a))

    a_white, a_ar, a_heavy = (tangent_left(x, q) for x in (white, ar1, heavy))
    assert abs(lag1(a_white)) < 0.02
    assert lag1(a_ar) == pytest.approx(0.9, abs=0.02)
    for a, rms in ((a_white, 0.04), (a_ar, 0.04), (a_heavy, 0.1)):
        assert math.sqrt(float(np.mean(np.sum(a**2, axis=1)))) == pytest.approx(rms, rel=1e-6)
    peak_ratio = lambda a: float(np.max(np.linalg.norm(a, axis=1)) / math.sqrt(np.mean(np.sum(a**2, axis=1))))
    assert peak_ratio(a_heavy) > 8.0 > peak_ratio(a_white)  # heavy tails exist only in the Student-t model


def test_outliers_are_recorded_excluded_from_rest_and_hit_exact_samples():
    _, truth = first_case("clean_independent", lambda o, t: o.n_samples > 1500)
    q, fs = truth.q_r_clean, float(truth.private_metadata["fs"])
    protected = np.arange(q.shape[0]) < 100
    spec = CorruptionSpec(outlier_fraction=0.01, outlier_magnitude_range=(0.2, 0.9))
    q_obs, record = corrupt_quaternions(q, fs, spec, np.random.default_rng(3), protected=protected)
    idx = np.asarray(record["outlier_indices"])
    assert idx.size == round(0.01 * q.shape[0]) and idx.min() >= 100 and np.all(np.diff(idx) > 0)
    err = geo.quat_distance(q_obs, q)
    np.testing.assert_allclose(err[idx], record["outlier_severity_rad"], atol=1e-9)  # severity is the geodesic kick
    mask = np.ones(q.shape[0], bool)
    mask[idx] = False
    assert np.max(err[mask]) < 1e-12  # nothing else is touched
    assert 0.2 <= min(record["outlier_severity_rad"]) and max(record["outlier_severity_rad"]) <= 0.9


def test_bias_constant_drift_and_random_walk_follow_eq_2_11():
    q = identity_quats(50000)
    fs = 100.0
    b0 = (0.1, -0.05, 0.2)
    const, _ = corrupt_quaternions(q, fs, CorruptionSpec(bias0=b0), np.random.default_rng(0))
    np.testing.assert_allclose(tangent_left(const, q), np.tile(b0, (q.shape[0], 1)), atol=1e-12)
    q_short = identity_quats(2000)  # 20 s: the drift stays below pi so the rotation vector does not wrap
    drift, _ = corrupt_quaternions(q_short, fs, CorruptionSpec(bias_drift_rad_s=(0.01, 0.0, -0.02)), np.random.default_rng(0))
    a = tangent_left(drift, q_short)
    np.testing.assert_allclose(a[-1], np.array([0.01, 0.0, -0.02]) * (q_short.shape[0] - 1) / fs, atol=1e-12)
    np.testing.assert_allclose(a[:, 0], 0.01 * np.arange(q_short.shape[0]) / fs, atol=1e-12)  # linear in t_n
    walk, _ = corrupt_quaternions(q, fs, CorruptionSpec(bias_walk_sigma=0.05), np.random.default_rng(0))
    steps = np.diff(tangent_left(walk, q), axis=0)
    assert np.std(steps) == pytest.approx(0.05 * math.sqrt(1.0 / fs), rel=0.03)  # u[n+1] = u[n] + sigma sqrt(dt) xi
    assert np.allclose(tangent_left(walk, q)[0], 0.0)


def _rotation_about_x(angles: np.ndarray) -> np.ndarray:
    return geo.angles_to_quat(np.stack((angles, np.zeros_like(angles), np.zeros_like(angles)), axis=1))


def test_stress_models_are_separate_explicit_and_never_silently_combined():
    t = np.arange(600) / 100.0
    q = _rotation_about_x(0.6 * np.sin(2 * np.pi * 0.5 * t))
    rng = np.random.default_rng
    # additive Euler noise: exactly the requested angle-domain noise
    q_euler, rec = corrupt_quaternions(q, 100.0, CorruptionSpec(model="additive_euler", noise_kind="white", noise_rms_rad=0.03), rng(1))
    diff = geo.wrap_angle(geo.quat_to_angles(q_euler) - geo.quat_to_angles(q))
    assert math.sqrt(float(np.mean(np.sum(diff**2, axis=1)))) == pytest.approx(0.03, rel=1e-6)
    assert rec["spec"]["model"] == "additive_euler" and "Euler" in rec["convention"]
    # raw quaternion noise + renormalisation: unit norm, error of the same order as the request (documented approximation)
    q_raw, rec = corrupt_quaternions(q, 100.0, CorruptionSpec(model="raw_quaternion", noise_kind="white", noise_rms_rad=0.04), rng(1))
    assert np.max(np.abs(np.linalg.norm(q_raw, axis=1) - 1.0)) < 1e-12
    assert 0.5 * 0.04 < rec["geodesic_rms_error_rad"] < 1.5 * 0.04
    # bias / outliers / heavy-tailed noise are only defined for the tangent models
    for bad in (dict(bias0=(0.1, 0, 0)), dict(outlier_fraction=0.01), dict(noise_kind="student_t", noise_rms_rad=0.1)):
        with pytest.raises(ValueError):
            CorruptionSpec(model="raw_quaternion", **bad)
    with pytest.raises(ValueError):
        CorruptionSpec(model="not_a_model")
    with pytest.raises(ValueError):
        CorruptionSpec(violation="scale_error", violation_params={"kind": "hysteresis"})


def test_geometry_violations_follow_their_definitions():
    t = np.arange(800) / 100.0
    q = _rotation_about_x(0.5 * np.sin(2 * np.pi * 0.4 * t))
    # A(t) drift: v_obs = v_clean @ R(t), R = Exp(phi(t) [k]x) with phi growing 0 -> total_angle
    axis, total = np.array([0.0, 0.0, 1.0]), 0.25
    drifted = apply_violation(q, "misalignment_drift", {"kind": "misalignment_drift", "axis": axis.tolist(), "total_angle_rad": total})
    phi = total * np.linspace(0.0, 1.0, q.shape[0])
    expected_v = np.stack([Rotation.from_rotvec(-p * axis).apply(v) for p, v in zip(phi, q[:, 1:])])
    np.testing.assert_allclose(drifted[:, 0], q[:, 0], atol=1e-12)  # a pure frame rotation leaves the scalar untouched
    np.testing.assert_allclose(drifted[:, 1:], expected_v, atol=1e-12)
    assert np.max(np.abs(drifted[0] - q[0])) < 1e-14 and np.max(geo.quat_distance(drifted, q)) > 0.01
    # non-orthogonal sensor axes: a pure x-rotation is measured with a y component = shear / |row|
    shear = np.zeros((3, 3))
    shear[1, 0] = 0.05
    skew = apply_violation(q, "non_orthogonal", {"kind": "non_orthogonal", "shear": shear.tolist()})
    big = np.abs(q[:, 1]) > 0.05
    ratio = skew[big, 2] / skew[big, 1]
    np.testing.assert_allclose(ratio, 0.05 / math.sqrt(1.0 + 0.05**2), rtol=1e-9)
    assert np.max(np.abs(np.linalg.norm(skew, axis=1) - 1.0)) < 1e-12
    # per-axis scale error: (v_k / w) is multiplied by (1 + eps_k) before renormalisation
    eps = np.array([0.1, -0.05, 0.08])
    scaled = apply_violation(q, "scale_error", {"kind": "scale_error", "scale_error": eps.tolist()})
    np.testing.assert_allclose(scaled[big, 1] / scaled[big, 0], (1.0 + eps[0]) * q[big, 1] / q[big, 0], rtol=1e-9)
    # hysteresis: backlash on the rotation-vector components, bounded by the half width, with a visible dead band
    h = 0.05
    out = apply_violation(q, "hysteresis", {"kind": "hysteresis", "half_width_rad": h})
    r_in, r_out = geo.quat_to_rotvec(q), geo.quat_to_rotvec(out)
    assert np.max(np.abs(r_out - r_in)) <= h + 1e-9 and np.max(np.abs(r_out - r_in)) > 0.9 * h
    dead = (np.abs(np.diff(r_out[:, 0])) < 1e-12) & (np.abs(np.diff(r_in[:, 0])) > 1e-4)
    assert dead.sum() > 5
    assert np.max(np.abs(r_out[0])) < 1e-12  # starts at rest


# --------------------------------------------------------------------------------------------------------------------
# public/private boundary
# --------------------------------------------------------------------------------------------------------------------
def test_observer_has_no_truth_fields_even_for_unanchored_bias():
    observer, truth = first_case("unanchored_bias", lambda o, t: True)
    assert isinstance(observer, ObserverRecord)
    assert set(observer.public_metadata) <= PUBLIC_METADATA_KEYS
    assert observer.public_metadata["bias_protocol"] == "none" and not observer.public_metadata["has_rest_reference"]
    assert observer.rest_mask is None and observer.rest_reference is None
    assert np.linalg.norm(corruption_of(truth)["bias0"]) > 0.02  # the truth has a bias the observer is not told about
    assert truth.private_metadata["support"] == "unsupported" and "regime" not in observer.public_metadata
    forbidden = {"theta_s", "a_true", "q_r_clean", "regime", "support", "family_labels", "bias0", "snr_db", "pearson_corr"}
    assert not (forbidden & set(observer.__dict__)) and not (forbidden & set(observer.public_metadata))
    # the public record is bit-identical for two cases that differ only in private truth
    clone = ObserverRecord(observer.case_id, observer.t, observer.q_r, observer.fs, dict(observer.public_metadata))
    assert clone.content_hash() == observer.content_hash()


# --------------------------------------------------------------------------------------------------------------------
# determinism and stream independence
# --------------------------------------------------------------------------------------------------------------------
def _same(a, b) -> bool:
    return np.array_equal(a, b)


def test_generation_is_deterministic_in_seed_parent_variant():
    for regime in ("noisy_independent", "correlated_noisy", "hybrid_hard"):
        o1, t1 = gen.generate_case(CFG, 7, 2, regime)
        o2, t2 = gen.generate_case(CFG, 7, 2, regime)
        assert _same(o1.q_r, o2.q_r) and _same(t1.theta_s, t2.theta_s) and _same(t1.a_true, t2.a_true)
        assert canonical_json(t1.private_metadata) == canonical_json(t2.private_metadata)
        assert o1.content_hash() == o2.content_hash()
        o3, t3 = gen.generate_case(gen.SimulatorConfig(master_seed=2025), 7, 2, regime)
        assert not _same(t1.theta_s, t3.theta_s) if t1.theta_s.shape == t3.theta_s.shape else True
        assert o1.content_hash() != o3.content_hash()


def test_variants_share_the_clean_waveform_and_differ_in_frame_and_corruption():
    parent = 11
    base_o, base_t = gen.generate_case(CFG, parent, 0, "noisy_independent")
    for variant in (1, 2):
        o, t = gen.generate_case(CFG, parent, variant, "noisy_independent")
        assert _same(t.theta_s, base_t.theta_s)  # variants differ in noise/bias/frame only
        assert not np.allclose(t.a_true, base_t.a_true)
        assert not _same(o.q_r, base_o.q_r)
        assert t.private_metadata["case_id"] == f"p{parent:06d}_v{variant:02d}"
        assert t.private_metadata["sources"]["family_labels"] == base_t.private_metadata["sources"]["family_labels"]


def test_corruption_stream_is_independent_of_waveform_and_frame_streams():
    parent, regime = 5, "noisy_independent"
    o0, t0 = gen.generate_case(CFG, parent, 0, regime)
    o1, t1 = gen.generate_case(CFG, parent, 0, regime, corruption_variant=9)
    assert _same(t1.theta_s, t0.theta_s) and _same(t1.a_true, t0.a_true) and _same(t1.q_r_clean, t0.q_r_clean)
    assert not _same(o1.q_r, o0.q_r)  # only the observation changed
    o2, t2 = gen.generate_case(CFG, parent, 0, regime, frame_variant=9)
    assert _same(t2.theta_s, t0.theta_s)
    assert not np.allclose(t2.a_true, t0.a_true) and not _same(t2.q_r_clean, t0.q_r_clean)
    # same corruption draws: the tangent error q_obs (x) q_clean^-1 is untouched by the frame change
    np.testing.assert_allclose(tangent_left(o2.q_r, t2.q_r_clean), tangent_left(o0.q_r, t0.q_r_clean), atol=1e-12)
    # the raw streams really are distinct
    draws = [generator(1, 2, 3, s).random() for s in ("waveform", "frame", "corruption", "split", "misc")]
    assert len(set(draws)) == len(draws)


def test_regime_of_a_parent_is_a_pure_function_of_seed_and_parent_and_matches_weights():
    n = 5000
    regimes = [gen.regime_for_parent(CFG, p) for p in range(n)]
    assert regimes == [gen.regime_for_parent(CFG, p) for p in range(n)]
    assert all(gen.regime_for_parent(CFG, p) == gen.generate_case(CFG, p, 0)[1].private_metadata["regime"] for p in range(0, 60, 7))
    assert abs(sum(reg.DEFAULT_REGIME_WEIGHTS.values()) - 1.0) < 1e-12
    for name, weight in reg.DEFAULT_REGIME_WEIGHTS.items():
        freq = regimes.count(name) / n
        assert abs(freq - weight) < 4 * math.sqrt(weight * (1 - weight) / n) + 1e-3
    assert {spec.support for spec in reg.REGIMES.values()} == {"supported", "ambiguous", "unsupported"}


def test_config_is_strict_and_round_trips():
    cfg = gen.SimulatorConfig(master_seed=5, fs_choices=(50.0, 100.0), regime_weights={"clean_independent": 1.0})
    assert gen.SimulatorConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.config_sha256() == gen.SimulatorConfig.from_dict(cfg.to_dict()).config_sha256()
    for bad in (
        {"unknown_key": 1},
        {"regime_weights": {"not_a_regime": 1.0}},
        {"regime_weights": {"clean_independent": -1.0}},
        {"split_fractions": (0.5, 0.5, 0.5)},
        {"fs_choices": ()},
        {"duration_range_s": (2.0, 5.0)},  # shorter than rest + ramp + 1 s
        {"pitch_bound_rad": 2.0},
    ):
        with pytest.raises(ValueError):
            gen.SimulatorConfig.from_dict({**cfg.to_dict(), **bad})
    assert {gen.regime_for_parent(cfg, p) for p in range(50)} == {"clean_independent"}


# --------------------------------------------------------------------------------------------------------------------
# axis-specific priors, ranges, band limits, pitch bound
# --------------------------------------------------------------------------------------------------------------------
def test_axis_priors_are_the_documented_numbers_and_are_honoured():
    p = fam.AXIS_PRIORS
    assert [x.amplitude_rad for x in p] == [(0.30, 1.30), (0.10, 0.90), (0.05, 0.70)]
    assert [x.frequency_hz for x in p] == [(0.05, 0.8), (0.2, 2.5), (0.5, 6.0)]
    assert [x.offset_half_range_rad for x in p] == [0.4, 0.3, 0.4]
    assert fam.OVERLAP_PROBABILITY == 0.25 and fam.OVERLAP_BAND_HZ == (0.2, 2.5)
    overlaps = []
    for _, truth in cases("clean_independent", 300):
        info = truth.private_metadata["sources"]
        overlap = info["frequency_bands_overlap"]
        overlaps.append(overlap)
        assert info["label_mechanism"] == "axis_specific_prior"
        for i, prior in enumerate(p):
            lo, hi = fam.OVERLAP_BAND_HZ if overlap else prior.frequency_hz
            assert lo - 1e-12 <= info["f0_target_hz"][i] <= hi + 1e-12
            assert prior.amplitude_rad[0] <= info["amplitudes_rad"][i] <= prior.amplitude_rad[1]
            assert abs(info["offsets_rad"][i]) <= prior.offset_half_range_rad
    assert abs(np.mean(overlaps) - 0.25) < 0.08


def test_labels_are_statistically_distinguishable_in_supported_and_exchangeable_in_the_control():
    def column(regime, key, axis, n=240):
        return np.array([t.private_metadata["sources"][key][axis] for _, t in cases(regime, n)])

    alpha = 1e-3  # Bonferroni-style threshold for the nine exchangeability comparisons
    for key in ("amplitudes_rad", "f0_target_hz", "dominant_freq_hz"):
        for a, b in ((0, 1), (0, 2), (1, 2)):
            x, y = column("exchangeable", key, a), column("exchangeable", key, b)
            assert ks_2samp(x, y).pvalue > alpha, f"exchangeable axes {a},{b} differ in {key}"
    # supported regime: fixed slot -> distribution, so the axes are separable
    assert ks_2samp(column("clean_independent", "f0_target_hz", 0), column("clean_independent", "f0_target_hz", 2)).pvalue < 1e-6
    assert ks_2samp(column("clean_independent", "amplitudes_rad", 0), column("clean_independent", "amplitudes_rad", 2)).pvalue < 1e-6
    medians = [np.median(column("clean_independent", "f0_target_hz", i)) for i in range(3)]
    assert medians[0] < medians[1] < medians[2]
    amp_medians = [np.median(column("clean_independent", "amplitudes_rad", i)) for i in range(3)]
    assert amp_medians[0] > amp_medians[1] > amp_medians[2]


def test_sampling_ranges_and_corruption_ranges_follow_the_design():
    fs_seen = set()
    for regime in reg.CORE_REGIME_NAMES:
        for observer, truth in cases(regime, 40):
            fs_seen.add(observer.fs)
            assert 6.0 - 1.0 / observer.fs <= observer.n_samples / observer.fs <= 20.0 + 1.0 / observer.fs
            assert observer.n_samples == round(observer.public_metadata["duration_s"] * observer.fs)
            spec = corruption_of(truth)
            if spec["noise_rms_rad"] > 0:
                assert 0.001 - 1e-12 <= spec["noise_rms_rad"] <= 0.10 + 1e-12
            assert np.linalg.norm(spec["bias0"]) <= 0.25 + 1e-12
            assert spec["outlier_fraction"] <= 0.01 + 1e-12
            assert truth.private_metadata["corruption"]["outlier_fraction_realized"] <= 0.01 + 1.0 / observer.n_samples
    assert fs_seen == {50.0, 100.0, 200.0}


def test_sources_are_band_limited_below_0_4_fs_for_every_mechanism():
    mechanisms = set()
    for regime in ("clean_independent", "correlated_clean", "true_offset_slow_motion"):
        for observer, truth in cases(regime, 80):
            theta, fs = truth.theta_s, observer.fs
            mechanisms.add(truth.private_metadata["sources"]["dependence"]["mechanism"])
            n = theta.shape[0]
            x = theta - theta.mean(axis=0)
            power = np.abs(np.fft.rfft(x * np.hanning(n)[:, None], 4 * n, axis=0)) ** 2
            f = np.fft.rfftfreq(4 * n, 1.0 / fs)
            assert np.max(power[f > 0.4 * fs].sum(axis=0) / power.sum(axis=0)) < 1e-4
    assert set(fam.CORRELATED_MECHANISMS) | {"independent"} <= mechanisms  # every dependence mechanism was exercised


def test_every_registered_component_is_finite_nonconstant_band_limited_and_continuous():
    rng = np.random.default_rng(0)
    for fs in (50.0, 200.0):
        t = np.arange(int(12 * fs)) / fs
        for name in list(fam.COMPONENTS) + list(fam.OOD_COMPONENTS):
            for f0 in (0.05, 0.8, 6.0):
                y = fam.make_component(name, rng, t, f0, fs)
                assert y.shape == t.shape and np.isfinite(y).all(), (name, f0, fs)
                if name in ("min_jerk", "spline_knots") and f0 <= 0.8:  # abrupt but physically plausible: no jumps
                    assert np.max(np.abs(np.diff(y))) < 0.35 * np.ptp(y) + 1e-12
        y = fam.make_component("quasiperiodic", rng, t, 1.0, fs)
        assert np.std(y) > 0
    assert set(fam.OOD_COMPONENTS).isdisjoint(fam.COMPONENTS)  # held-out mechanisms are absent from the core registry
    assert set(fam.GROUPS) | {"hybrid"} == set(fam.GROUP_WEIGHTS)
    assert {"harmonic", "chirp", "colored", "burst", "spline", "regime_switch", "hybrid"} == set(fam.GROUP_WEIGHTS)


def test_waveform_families_have_their_characteristic_structure():
    rng = np.random.default_rng(3)
    fs, t = 100.0, np.arange(1500) / 100.0
    shifts = []
    for _ in range(20):  # a linear chirp's spectral centroid moves between the two halves of the record
        y = fam.make_component("chirp_linear", rng, t, 2.0, fs)
        shifts.append(abs(fam.spectral_centroid(y[750:], fs) / fam.spectral_centroid(y[:750], fs) - 1.0))
    assert np.median(shifts) > 0.15
    close = fam.make_component("close_peaks", rng, t, 2.0, fs)
    spectrum = np.abs(np.fft.rfft((close - close.mean()) * np.hanning(t.size), 8 * t.size))
    f = np.fft.rfftfreq(8 * t.size, 1 / fs)
    band = (f > 1.5) & (f < 2.8)
    assert fam.dominant_frequency(close, fs) == pytest.approx(2.0, rel=0.2)
    assert spectrum[band].max() > 0.5 * spectrum.max()
    pulses = fam.make_component("gaussian_pulses", rng, t, 2.0, fs)
    assert np.max(np.abs(pulses)) / (np.std(pulses) + 1e-12) > 2.5  # localised transients, not stationary noise
    ar = fam.make_component("ar1", rng, np.arange(20000) / fs, 1.0, fs)
    rho1 = float(np.corrcoef(ar[1:], ar[:-1])[0, 1])
    assert rho1 == pytest.approx(math.exp(-2 * math.pi * 1.0 / fs), abs=0.03)  # AR(1) pole at the corner frequency


def test_pitch_is_bounded_by_smooth_compression_in_supported_regimes_and_unbounded_in_singular():
    for regime in SUPPORTED:
        worst = max(float(np.max(np.abs(t.theta_s[:, 1]))) for _, t in cases(regime, 60))
        assert worst <= 1.25 + 1e-12, regime
    pitch = [float(np.max(np.abs(t.theta_s[:, 1]))) for _, t in cases("singular_pitch", 40)]
    assert all(1.25 <= p <= 1.5 + 1e-9 for p in pitch)
    # compression is smooth (no clipping plateau), identity below the knee, strictly below the bound
    x = np.linspace(0.0, 4.0, 4001)
    y = fam.soft_bound(x, 1.25)
    knee = fam.PITCH_KNEE_FRACTION * 1.25
    np.testing.assert_array_equal(y[x <= knee], x[x <= knee])
    assert np.all(np.diff(y) > -1e-15) and y.max() <= 1.25 and np.all(np.diff(y[x > knee][:200]) > 0)
    np.testing.assert_allclose(fam.soft_bound(-x, 1.25), -y)
    assert abs(float(np.max(np.abs(np.diff(y, 2)))) * (x[1] - x[0]) ** -2) < 1e3  # no kink: curvature stays finite


# --------------------------------------------------------------------------------------------------------------------
# dependence
# --------------------------------------------------------------------------------------------------------------------
def test_dependence_plans_draw_signed_couplings_and_lags_in_the_requested_ranges():
    rng = np.random.default_rng(1)
    rhos, lags = [], []
    for _ in range(200):
        plan = fam.draw_dependence_plan(rng, "lagged_latent")
        rhos += list(plan.rho)
        lags += list(plan.lag_s)
    rhos, lags = np.array(rhos), np.array(lags)
    assert 0.3 <= np.abs(rhos).min() and np.abs(rhos).max() <= 0.95
    assert 0.05 <= np.abs(lags).min() and np.abs(lags).max() <= 1.0
    assert (rhos > 0).any() and (rhos < 0).any() and (lags > 0).any() and (lags < 0).any()  # positive and negative
    assert fam.draw_dependence_plan(rng, "independent").mechanism == "independent"
    with pytest.raises(ValueError):
        fam.draw_dependence_plan(rng, "telepathy")


def test_shared_latent_sources_have_the_stated_rho_and_the_matrix_stores_actual_correlations():
    rng = np.random.default_rng(5)
    fs, n = 100.0, 1300
    off = ~np.eye(3, dtype=bool)
    errors = []
    for _ in range(40):
        axes, _ = fam.draw_axis_plans(rng, fs=fs, offsets=False)
        dep = replace(fam.draw_dependence_plan(rng, "shared_latent"), coupling_switch=False)
        s = fam.realize_sources(fam.SourcePlan(axes, dep, fs, n, pitch_bound_rad=None), rng)
        rho = np.asarray(s.info["dependence"]["rho"])
        assert 0.3 <= np.abs(rho).min() and np.abs(rho).max() <= 0.95
        # u_i is orthogonalised against the latent over the finite record, so the stated rho is exactly the realised one
        realised = [float(np.corrcoef(s.theta[:, i], s.latent[:, i])[0, 1]) for i in range(3)]
        np.testing.assert_allclose(realised, rho, atol=1e-9)
        stored = np.asarray(s.info["pearson_corr"])
        np.testing.assert_allclose(stored, np.corrcoef(s.theta.T), atol=1e-10)  # actual, not asserted
        errors.append(np.max(np.abs((stored - np.outer(rho, rho))[off])))
    assert np.median(errors) < 0.15  # pairwise correlation ~ rho_i rho_j up to finite-record chance correlation of the u_i


def test_correlated_regimes_are_really_correlated_and_independent_ones_are_not_whitened():
    corr = np.array([t.private_metadata["sources"]["max_abs_pearson_offdiag"] for _, t in cases("correlated_clean", 150)])
    indep = np.array([t.private_metadata["sources"]["max_abs_pearson_offdiag"] for _, t in cases("clean_independent", 150)])
    assert np.median(corr) > np.median(indep) + 0.15 and np.percentile(corr, 25) > np.median(indep)
    assert np.median(corr) > 0.3
    assert np.max(indep) > 0.2  # chance correlations of the finite records are kept, not whitened away
    for _, truth in cases("correlated_clean", 60):
        info = truth.private_metadata["sources"]
        assert info["dependence"]["mechanism"] in fam.CORRELATED_MECHANISMS
        np.testing.assert_allclose(info["pearson_corr"], np.corrcoef(truth.theta_s.T), atol=1e-9)
        assert 0.0 <= info["max_abs_lagged_corr_1s"] <= 1.0 and np.asarray(info["lagged_corr_max_abs"]).shape == (3, 3)
        assert info["max_abs_lagged_corr_1s"] >= info["max_abs_pearson_offdiag"] - 1e-9  # zero lag is within the lag window


def test_lagged_dependence_peaks_at_the_stated_lag_not_at_zero():
    rng = np.random.default_rng(11)
    fs, n = 100.0, 1500
    lag = (0.3, -0.2, 0.5)  # all pairwise lag differences stay inside the +-1 s analysis window
    dep = replace(
        fam.draw_dependence_plan(rng, "lagged_latent"), rho=(0.9, 0.9, 0.9), lag_s=lag, latent_component="smooth_noise", latent_f0_hz=1.0
    )
    axes, _ = fam.draw_axis_plans(rng, fs=fs, offsets=False, mode="exchangeable")
    s = fam.realize_sources(fam.SourcePlan(axes, dep, fs, n, pitch_bound_rad=None), rng)
    peak_lag = np.asarray(s.info["lagged_corr_lag_s"])  # x_i(t) ~ x_j(t - lag)
    peak = np.asarray(s.info["lagged_corr_max_abs"])
    pearson = np.asarray(s.info["pearson_corr"])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        stated = lag[i] - lag[j]  # x_i = c(t - tau_i), x_j = c(t - tau_j)  =>  x_i(t) = x_j(t - (tau_i - tau_j))
        assert peak_lag[i, j] == pytest.approx(stated, abs=0.06)
        assert peak[i, j] > 0.55
        if abs(stated) >= 0.4:  # lags beyond the latent's correlation time: invisible to the zero-lag Pearson matrix
            assert peak[i, j] > abs(pearson[i, j]) + 0.3
    assert s.info["dependence"]["lag_s"] == [0.3, -0.2, 0.5]


def test_nonlinear_dependence_has_near_zero_pearson_but_high_correlation_of_squares():
    rng = np.random.default_rng(4)
    fs, n = 100.0, 1300
    axes, _ = fam.draw_axis_plans(rng, fs=fs, offsets=False, components=("chirp_linear",), mode="exchangeable")
    dep = fam.DependencePlan(mechanism="nonlinear", kappa=1.5, nonlinear_g="square", nonlinear_pair=(0, 1), own_weight=0.1)
    plan = fam.SourcePlan(tuple(replace(a, f0_hz=2.0) for a in axes), dep, fs, n, pitch_bound_rad=None)  # type: ignore[arg-type]
    s = fam.realize_sources(plan, rng)
    x, y = s.theta[:, 0] - s.theta[:, 0].mean(), s.theta[:, 1] - s.theta[:, 1].mean()
    pearson = float(np.corrcoef(x, y)[0, 1])
    dependence = float(np.corrcoef(x * x, y)[0, 1])  # the stated mechanism: theta_1 += kappa g(theta_0), g = square
    assert abs(pearson) < 0.2 and dependence > 0.8
    assert s.info["dependence"]["pair"] == [0, 1] and s.info["dependence"]["g"] == "square"
    assert s.info["max_abs_pearson_offdiag"] < 0.5  # the stored Pearson summary alone would call these sources uncorrelated
    assert abs(s.info["pearson_corr"][0][1]) < 0.2
    assert s.info["corr_of_squares"][0][1] > 0.3


def test_state_space_has_stable_dynamics_and_a_valid_innovation_covariance_and_phase_locking_is_integer():
    rng = np.random.default_rng(8)
    fs, n = 100.0, 1300
    for _ in range(15):
        axes, _ = fam.draw_axis_plans(rng, fs=fs, offsets=False)
        s = fam.realize_sources(fam.SourcePlan(axes, fam.draw_dependence_plan(rng, "state_space"), fs, n, pitch_bound_rad=None), rng)
        info = s.info["dependence"]
        assert 0.0 < info["spectral_radius"] < 1.0
        c = np.asarray(info["innovation_corr"])
        np.testing.assert_allclose(np.diag(c), 1.0, atol=1e-12)
        assert np.min(np.linalg.eigvalsh(c)) > 0.0 and np.max(np.abs(c - c.T)) < 1e-12  # valid L L^T
        assert np.isfinite(s.theta).all()
    for _ in range(15):
        axes, _ = fam.draw_axis_plans(rng, fs=fs, offsets=False, overlap=True)
        s = fam.realize_sources(fam.SourcePlan(axes, fam.draw_dependence_plan(rng, "phase_locked"), fs, n, pitch_bound_rad=None), rng)
        info = s.info["dependence"]
        assert all(isinstance(r, int) and 1 <= r <= 8 for r in info["locking_ratios"])
        carrier = info["carrier_hz"]
        for ratio, measured in zip(info["locking_ratios"], s.info["spectral_centroid_hz"]):
            assert measured > 0.0 and ratio * carrier <= 0.4 * fs


# --------------------------------------------------------------------------------------------------------------------
# bias protocol
# --------------------------------------------------------------------------------------------------------------------
def _known_rest_cases():
    for regime in ("known_rest_bias", "hybrid_hard"):
        for observer, truth in cases(regime, 80):
            if observer.bias_protocol == "known_rest":
                yield observer, truth


def test_known_rest_segment_is_exactly_identity_in_the_clean_signal_and_published_publicly():
    count = 0
    for observer, truth in _known_rest_cases():
        count += 1
        meta = truth.private_metadata
        n_rest = meta["rest_samples"]
        assert n_rest == round(1.0 * observer.fs) and observer.has_known_rest
        assert observer.rest_mask.sum() == n_rest and observer.rest_mask[:n_rest].all() and not observer.rest_mask[n_rest:].any()
        np.testing.assert_array_equal(observer.rest_reference, [1.0, 0.0, 0.0, 0.0])
        assert observer.public_metadata["bias_protocol"] == "known_rest" and observer.public_metadata["has_rest_reference"]
        np.testing.assert_array_equal(truth.theta_s[:n_rest], 0.0)
        np.testing.assert_array_equal(truth.q_r_clean[:n_rest], np.tile([1.0, 0.0, 0.0, 0.0], (n_rest, 1)))
        ramp_end = n_rest + round(0.5 * observer.fs)
        assert np.max(np.abs(truth.theta_s[ramp_end:])) > 0.0  # motion/offsets start after the ramp
        assert not set(meta["corruption"]["outlier_indices"]) & set(range(n_rest))  # the rest segment is screened
    assert count >= 30
    # known_rest_bias always has the protocol; hybrid_hard has it for about half of its cases
    assert all(o.bias_protocol == "known_rest" for o, _ in cases("known_rest_bias", 60))
    share = np.mean([o.bias_protocol == "known_rest" for o, _ in cases("hybrid_hard", 120)])
    assert 0.3 < share < 0.7
    # every other regime is bias_protocol "none" without rest fields
    for regime in reg.CORE_REGIME_NAMES:
        if regime in ("known_rest_bias", "hybrid_hard"):
            continue
        assert all(o.bias_protocol == "none" and o.rest_mask is None for o, _ in cases(regime, 15))


def test_known_rest_estimates_the_constant_bias_within_noise():
    checked = 0
    for observer, truth in cases("known_rest_bias", 80):
        spec = corruption_of(truth)
        b0 = np.asarray(spec["bias0"])
        n_rest = int(observer.rest_mask.sum())
        q_b = geo.quaternion_mean(observer.q_r[observer.rest_mask])
        estimate = geo.quat_to_rotvec(q_b)
        rms, phi = spec["noise_rms_rad"], spec["ar_phi"] if spec["noise_kind"] == "ar1" else 0.0
        sigma = rms / math.sqrt(3.0) * math.sqrt((1.0 + phi) / (1.0 - phi) / n_rest)
        assert np.linalg.norm(estimate - b0) <= 5.0 * math.sqrt(3.0) * sigma + 2e-3 * rms + 1e-9
        assert 0.02 - 1e-12 <= np.linalg.norm(b0) <= 0.25 + 1e-12
        checked += 1
    assert checked == 80


def test_known_rest_correction_preserves_true_offsets_while_naive_mean_removal_destroys_them():
    def noiseless(o, t):
        spec = corruption_of(t)
        offsets = np.asarray(t.private_metadata["sources"]["offsets_rad"])
        return spec["noise_rms_rad"] == 0.0 and spec["outlier_fraction"] == 0.0 and np.max(np.abs(offsets)) > 0.15

    observer, truth = first_case("known_rest_bias", noiseless, n=600)
    q_b = geo.quaternion_mean(observer.q_r[observer.rest_mask])
    corrected = geo.quat_multiply(geo.quat_conjugate(q_b), observer.q_r)  # q_b^-1 (x) q_obs  (design Sec. 4.1)
    theta_hat = geo.recover_source_angles(corrected, truth.a_true)
    assert np.max(np.abs(geo.wrap_angle(theta_hat - truth.theta_s))) < 1e-9  # known-rest correction is exact here
    post = slice(int(observer.rest_mask.sum()) + round(0.5 * observer.fs), None)
    offsets = np.asarray(truth.private_metadata["sources"]["offsets_rad"])
    assert np.max(np.abs(offsets)) > 0.15
    # naive mean subtraction of the recovered angles removes the genuine offsets that known-rest correction keeps
    naive = theta_hat - theta_hat.mean(axis=0, keepdims=True)
    k = int(np.argmax(np.abs(offsets)))
    assert abs(float(np.median(theta_hat[post, k]) - np.median(naive[post, k]))) > 0.05
    assert abs(float(theta_hat[:, k].mean())) > 0.0
    # without the rest segment the offset and the bias are not separable: a bias-only observer shifts every angle
    assert np.max(np.abs(geo.wrap_angle(geo.recover_source_angles(observer.q_r, truth.a_true) - truth.theta_s))) > 1e-3


def test_true_offset_slow_motion_has_offsets_slow_drift_like_motion_low_noise_and_no_bias():
    for observer, truth in cases("true_offset_slow_motion", 60):
        info, spec = truth.private_metadata["sources"], corruption_of(truth)
        assert np.all(np.abs(info["offsets_rad"]) > 0.0) and not any(o == 0 for o in info["offsets_rad"])
        assert observer.bias_protocol == "none" and np.linalg.norm(spec["bias0"]) == 0.0
        assert spec["noise_rms_rad"] <= 0.01 + 1e-12 and spec["outlier_fraction"] == 0.0
        plan = truth.private_metadata["plan"]["axes"]
        for axis in plan:
            assert 0.15 <= axis["slow_amplitude_rad"] <= 0.5 and 0.02 <= axis["slow_f0_hz"] <= 0.08
        # genuine slow motion: a heavily low-passed copy of every angle still moves by a drift-like amount
        win = max(1, int(observer.fs * 2.0))
        slow = np.stack([np.convolve(truth.theta_s[:, i], np.ones(win) / win, mode="valid") for i in range(3)], axis=1)
        assert np.max(np.ptp(slow, axis=0)) > 0.1


# --------------------------------------------------------------------------------------------------------------------
# control regimes
# --------------------------------------------------------------------------------------------------------------------
def test_symmetric_near_identical_has_both_halves():
    seen = {"identical": 0, "rotational_symmetric": 0}
    for observer, truth in cases("symmetric_near_identical", 80):
        info = truth.private_metadata["sources"]
        seen[info["special"]] += 1
        theta = truth.theta_s
        assert truth.private_metadata["support"] == "ambiguous"
        if info["special"] == "identical":
            amp = max(info["amplitudes_rad"])
            assert np.max(np.abs(theta[:, 0] - theta[:, 1])) < 0.08 * amp + 1e-12  # theta_i equal up to 1 % noise
            assert np.max(np.abs(theta[:, 1] - theta[:, 2])) < 0.08 * amp + 1e-12
            assert np.max(np.abs(theta[:, 0] - theta[:, 1])) > 0.0
        else:
            q_s = geo.angles_to_quat(theta)
            axis = np.asarray(info["dependence"]["rotation_axis_source"])
            v = q_s[:, 1:]
            assert np.max(np.linalg.norm(np.cross(v, axis), axis=1)) < 1e-9  # one rotation about a fixed axis
            np.testing.assert_allclose(np.linalg.norm(axis), 1.0)
            assert info["max_abs_pitch_rad"] <= 1.25
    assert min(seen.values()) >= 20
    # the rotation axis is uniform on the sphere (rotationally symmetric): mean ~ 0, per-axis variance ~ 1/3
    axes = np.array([t.private_metadata["sources"]["dependence"]["rotation_axis_source"] for _, t in cases("symmetric_near_identical", 200)
                     if t.private_metadata["sources"]["special"] == "rotational_symmetric"])
    assert np.max(np.abs(axes.mean(axis=0))) < 0.25 and np.all(np.abs((axes**2).mean(axis=0) - 1 / 3) < 0.1)


def test_geometry_violation_has_exactly_one_violation_and_unanchored_bias_has_a_hidden_bias():
    kinds = set()
    for observer, truth in cases("geometry_violation", 60):
        spec = corruption_of(truth)
        assert spec["violation"] in ("misalignment_drift", "non_orthogonal", "scale_error", "hysteresis")
        assert spec["violation_params"]["kind"] == spec["violation"] and spec["model"] == "tangent_left"
        assert np.linalg.norm(spec["bias0"]) == 0.0 and spec["outlier_fraction"] == 0.0
        kinds.add(spec["violation"])
        if spec["violation"] == "misalignment_drift":
            assert 0.1 <= spec["violation_params"]["total_angle_rad"] <= 0.3
        if spec["violation"] == "non_orthogonal":
            shear = np.abs(np.asarray(spec["violation_params"]["shear"]))
            assert np.all((shear == 0) | ((shear >= 0.02) & (shear <= 0.1)))
        # the nominal model is intact in the truth; the observation violates it
        q_nominal = geo.mix_source_quat(geo.angles_to_quat(truth.theta_s), truth.a_true)
        assert np.max(geo.quat_distance(q_nominal, truth.q_r_clean)) < 1e-12
        assert np.max(geo.quat_distance(observer.q_r, truth.q_r_clean)) > 1e-4
    assert len(kinds) == 4
    for observer, truth in cases("unanchored_bias", 40):
        assert observer.bias_protocol == "none" and not observer.has_known_rest
        spec = corruption_of(truth)
        assert 0.02 <= np.linalg.norm(spec["bias0"]) <= 0.25


def test_exchangeable_regime_caps_peaks_identically_and_stays_below_the_pitch_bound():
    for _, truth in cases("exchangeable", 100):
        info = truth.private_metadata["sources"]
        assert info["prior_mode"] == "exchangeable"
        for amp, off in zip(info["amplitudes_rad"], info["offsets_rad"]):
            assert fam.AXIS_PRIORS[0].amplitude_rad[0] <= amp <= fam.AXIS_PRIORS[0].amplitude_rad[1]
            assert amp + abs(off) <= 1.2 + 1e-12
        assert np.max(np.abs(truth.theta_s)) <= 1.25


# --------------------------------------------------------------------------------------------------------------------
# suites
# --------------------------------------------------------------------------------------------------------------------
def test_replication_suite_is_clean_decorrelated_legacy_family_data():
    parents = [gen.suite_offset("replication") + i for i in range(24)]
    families, lengths, tiers = set(), set(), set()
    for parent in parents:
        observer, truth = gen.generate_case(CFG, parent, 0, suite="replication")
        meta = truth.private_metadata
        corr = np.corrcoef(truth.theta_s.T)
        assert np.max(np.abs(corr[~np.eye(3, dtype=bool)])) < 0.01  # legacy limit, realised on the stored record
        assert meta["sources"]["max_abs_pearson_offdiag"] < 0.01
        assert observer.fs == 100.0 and observer.n_samples in gen.REPLICATION_LENGTHS and meta["suite"] == "replication"
        assert meta["regime"] == "paper_replication" and meta["support"] == "supported"
        assert np.max(np.abs(observer.q_r - truth.q_r_clean)) < 1e-14  # clean: no noise at all
        np.testing.assert_allclose(truth.theta_s.mean(axis=0), 0.0, atol=1e-12)  # legacy zero-mean sources
        low, high = dict(gen.REPLICATION_TIERS)[meta["replication"]["tier"]]
        assert all(low <= a <= high for a in meta["sources"]["amplitudes_rad"])
        recovered = geo.recover_source_angles(truth.q_r_clean, truth.a_true)
        assert np.max(np.abs(geo.wrap_angle(recovered - truth.theta_s))) < 1e-9
        families.add(meta["replication"]["family"])
        lengths.add(observer.n_samples)
        tiers.add(meta["replication"]["tier"])
    assert families == set(gen.REPLICATION_FAMILIES) and lengths == set(gen.REPLICATION_LENGTHS[:4]) and tiers == {"low", "medium", "high"}
    # deterministic
    a = gen.generate_case(CFG, parents[3], 0, suite="replication")[1]
    b = gen.generate_case(CFG, parents[3], 0, suite="replication")[1]
    assert _same(a.theta_s, b.theta_s) and _same(a.a_true, b.a_true)


def test_ood_suite_uses_held_out_waveforms_and_stronger_stress():
    kinds, labels = set(), set()
    for i in range(48):
        parent = gen.suite_offset("ood") + i
        observer, truth = gen.generate_case(CFG, parent, 0, suite="ood")
        meta = truth.private_metadata
        spec = corruption_of(truth)
        kinds.add(meta["ood_kind"])
        labels.update(meta["sources"]["family_labels"])
        assert meta["suite"] == "ood" and meta["support"] == "unsupported"
        assert set(meta["sources"]["family_labels"]) <= set(fam.OOD_COMPONENTS) and meta["sources"]["family_labels"][0] not in fam.COMPONENTS
        assert spec["outlier_fraction"] <= 0.02 + 1e-12 and spec["noise_rms_rad"] <= 0.2 + 1e-12
        assert np.isfinite(observer.q_r).all() and np.max(np.abs(np.linalg.norm(observer.q_r, axis=1) - 1)) < 1e-12
        if meta["ood_kind"] == "geometry_violation":
            assert spec["violation"] != "none"
        else:
            assert spec["violation"] == "none"
        if meta["ood_kind"] in ("heavy_tailed_noise", "heavy_tailed_plus_outliers"):
            assert spec["noise_kind"] == "student_t" and spec["student_df"] <= 4.0
    assert kinds == set(gen.OOD_KINDS) and labels == set(fam.OOD_COMPONENTS)


def test_no_nan_or_inf_anywhere_across_all_regimes_and_suites():
    pool = [(regime, p) for regime in reg.CORE_REGIME_NAMES for p in range(10)]
    for regime, p in pool:
        observer, truth = gen.generate_case(CFG, 100 + p, p % 2, regime)
        for array in (observer.t, observer.q_r, truth.theta_s, truth.a_true, truth.q_r_clean):
            assert np.isfinite(array).all(), (regime, p)
        assert observer.q_r.dtype == np.float64 and truth.theta_s.dtype == np.float64
        sources = truth.private_metadata["sources"]
        for key in ("pearson_corr", "lagged_corr_max_abs", "corr_of_squares"):
            assert np.isfinite(np.asarray(sources[key], dtype=float)).all(), (regime, key)
    for suite in ("ood", "replication"):
        for i in range(4):
            observer, truth = gen.generate_case(CFG, gen.suite_offset(suite) + i, 0, suite=suite)
            assert np.isfinite(observer.q_r).all() and np.isfinite(truth.theta_s).all()


def test_generation_speed_100hz_13s_is_far_below_0_1_s_per_case():
    cfg = gen.SimulatorConfig(master_seed=3, fs_choices=(100.0,), duration_range_s=(13.0, 13.0))
    gen.generate_case(cfg, 0, 0)  # warm-up
    start = time.perf_counter()
    for parent in range(60):
        observer, _ = gen.generate_case(cfg, parent, 0)
        assert observer.n_samples == 1300
    assert (time.perf_counter() - start) / 60 < 0.1


def test_apply_corruption_variant_recorrupts_a_clean_truth_and_keeps_the_rest_segment():
    observer, truth = first_case("known_rest_bias", lambda o, t: True)
    spec = CorruptionSpec(noise_kind="white", noise_rms_rad=0.02, bias0=(0.05, 0.0, 0.0), outlier_fraction=0.01)
    obs2, record = gen.apply_corruption_variant(truth, spec, np.random.default_rng(1), case_id="stress_a")
    assert obs2.case_id == "stress_a" and obs2.has_known_rest and obs2.bias_protocol == "known_rest"
    assert not set(record["outlier_indices"]) & set(np.flatnonzero(obs2.rest_mask))
    assert record["noise_rms_realized_rad"] == pytest.approx(0.02, rel=1e-9)
    assert record["snr_db"] is not None
    # the clean truth is unchanged by re-corruption
    assert np.allclose(geo.quat_distance(truth.q_r_clean, geo.mix_source_quat(geo.angles_to_quat(truth.theta_s), truth.a_true)), 0.0, atol=1e-12)
