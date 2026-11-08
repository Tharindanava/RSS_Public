"""Loss registry, statistics, scales, objective builder and the design-9.6 correlated-source negative control."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.optimize import differential_evolution

from hpe_testutils import decorrelated_sources
from rss.solver import lagged_cross_correlation_loss, rotational_action_loss
from rss_hpe import geometry as geo
from rss_hpe.geometry_torch import exp_so3_torch, haar_frames_torch, source_angles_torch
from rss_hpe.losses import (
    RECIPES,
    TERMS,
    JointARPrior,
    LossScales,
    ObjectiveSpec,
    PriorConfig,
    RSSObjective,
    evaluate_term,
    fit_loss_scales,
    recipe_available,
    resolve_weights,
)
from rss_hpe.losses import registry
from rss_hpe.losses import statistics as st
from rss_hpe.losses.registry import KNOWN_UNAVAILABLE_APP_SPECIFIC, TermInputs

torch.set_num_threads(1)
FS = 100.0


# --------------------------------------------------------------------------------------------------------------------
# own synthetic generators (independent of the simulator module)
# --------------------------------------------------------------------------------------------------------------------
def sinusoid_sources(n: int = 600, seed: int = 0, amps=(0.5, 0.35, 0.25), freqs=(0.7, 1.9, 3.1), fs: float = FS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return np.stack([a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for a, f in zip(amps, freqs)], axis=1)


def observe(theta: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    a_true = geo.haar_so3(np.random.default_rng(100 + seed))
    return geo.mix_source_quat(geo.angles_to_quat(theta), a_true), a_true


def correlated_sources(n: int = 1200, coupling: float = 0.237, fs: float = FS) -> np.ndarray:
    """Sources 1 and 2 with sample correlation ~0.86 (design 9.6: 1200 samples at 100 Hz, bounded sinusoids + coupling)."""

    t = np.arange(n) / fs
    s1 = 0.5 * np.sin(2 * np.pi * 0.7 * t + 0.3)
    s2 = 0.8 * s1 + coupling * np.sin(2 * np.pi * 1.9 * t + 1.0)
    s3 = 0.4 * np.sin(2 * np.pi * 3.1 * t + 2.0)
    return np.stack([s1, s2, s3], axis=1)


def untrained_prior(order: int = 4, hidden: int = 16, seed: int = 0) -> JointARPrior:
    """A random-weight frozen float64 prior: its gradients are exactly as testable as a trained one's."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        prior = JointARPrior(PriorConfig(order=order, hidden=hidden, window_len=64))
    with torch.no_grad():
        for parameter in prior.net.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    prior.set_standardisation([0, 0, 0], [0.3, 0.3, 0.3], [0.02, 0.02, 0.02], [math.log(FS), math.log(6.0)], [1.0, 1.0])
    return prior.freeze()


def rot_frames(count: int, seed: int) -> torch.Tensor:
    return haar_frames_torch(count, torch.Generator().manual_seed(seed))


ALL_TERMS = tuple(TERMS)
UNIT = LossScales.unit(ALL_TERMS)


def objective_for(recipe: str, q_r: np.ndarray, *, weights=None, scales: LossScales = UNIT, prior=None) -> RSSObjective:
    return RSSObjective(q_r, FS, ObjectiveSpec(recipe, weights, scales, prior))


# --------------------------------------------------------------------------------------------------------------------
# registry and recipe bank
# --------------------------------------------------------------------------------------------------------------------
def test_term_metadata_is_complete_and_consistent():
    assert set(TERMS) == {
        "corr_zero", "lagged_corr", "hsic", "psd_overlap", "kurtosis_ng", "kurtosis_prior", "smoothness",
        "mi_ksg", "action_legacy", "isotropic_vector_action", "observer_self_fit", "joint_prior",
    }  # fmt: skip
    for name, term in TERMS.items():
        assert term.name == name
        assert all(isinstance(getattr(term, f), str) and getattr(term, f) for f in ("version", "units", "scale_id", "assumptions"))
        assert term.scale_id == f"{name}@{term.version}"
    assert len({t.scale_id for t in TERMS.values()}) == len(TERMS)
    assert [n for n, t in TERMS.items() if not t.differentiable] == ["mi_ksg"]
    assert {n for n, t in TERMS.items() if t.requires_prior} == {"joint_prior", "kurtosis_prior"}
    assert {n for n, t in TERMS.items() if t.requires_calibration} == {"action_legacy"}
    assert {n for n, t in TERMS.items() if t.diagnostic_only} == {"isotropic_vector_action", "observer_self_fit"}
    assert TERMS["hsic"].subsampling and TERMS["mi_ksg"].subsampling
    assert "NOT mutual information" in TERMS["hsic"].units  # HSIC must never be mislabelled as MI
    assert "sigma=1.0" in TERMS["hsic"].assumptions


def test_recipe_bank_order_weights_and_flags():
    assert list(RECIPES) == [
        "legacy_corr", "lagged_corr", "ng_corr", "psd_prior", "hsic", "joint_prior", "joint_prior_smooth",
        "app_specific", "mi_ksg",
    ]  # fmt: skip
    assert dict(RECIPES["ng_corr"].terms) == {"kurtosis_ng": 0.5, "corr_zero": 0.5}
    assert dict(RECIPES["joint_prior_smooth"].terms) == {"joint_prior": 0.9, "smoothness": 0.1}
    for recipe in RECIPES.values():
        weights = [w for _, w in recipe.terms]
        assert all(w > 0 for w in weights) and abs(sum(weights) - 1.0) < 1e-12
        assert recipe.differentiable == all(TERMS[t].differentiable for t, _ in recipe.terms)
        assert recipe.requires_prior == any(TERMS[t].requires_prior for t, _ in recipe.terms)
        assert recipe.requires_calibration == any(TERMS[t].requires_calibration for t, _ in recipe.terms)
    assert not RECIPES["mi_ksg"].differentiable
    assert [r for r, v in RECIPES.items() if v.requires_prior] == ["joint_prior", "joint_prior_smooth"]
    assert st.lags_to_samples(st.LAG_SECONDS, 100.0) == (0, 10, 25)  # lagged_corr recipe: {0, 0.1, 0.25} s


def test_no_diagnostic_only_term_is_the_sole_informative_term_of_a_recipe():
    for recipe in RECIPES.values():
        assert any(not TERMS[t].diagnostic_only for t, _ in recipe.terms), recipe.name
    # the import-time guard itself
    with pytest.raises(ValueError, match="informative"):
        registry._recipe("only_diag", (("observer_self_fit", 1.0),), "bad")
    with pytest.raises(ValueError, match="informative"):
        registry._recipe("two_diag", (("observer_self_fit", 0.5), ("isotropic_vector_action", 0.5)), "bad")
    registry._recipe("diag_plus_real", (("observer_self_fit", 0.1), ("corr_zero", 0.9)), "allowed: one informative term")
    with pytest.raises(ValueError, match="sum to 1"):
        registry._recipe("bad_weights", (("corr_zero", 0.7), ("hsic", 0.7)), "bad")
    registry._check_registry()


def test_recipe_masks():
    for name in ("legacy_corr", "lagged_corr", "ng_corr", "psd_prior", "hsic", "mi_ksg"):
        assert recipe_available(name, prior_loaded=False, calibration_available=False) == (True, "ok")
    for name in ("joint_prior", "joint_prior_smooth"):
        ok, reason = recipe_available(name, prior_loaded=False, calibration_available=True)
        assert not ok and "prior" in reason
        assert recipe_available(name, prior_loaded=True, calibration_available=False)[0]
    for prior_loaded in (False, True):
        for calibration in (False, True):
            ok, reason = recipe_available("app_specific", prior_loaded=prior_loaded, calibration_available=calibration)
            assert not ok and reason == KNOWN_UNAVAILABLE_APP_SPECIFIC
    assert not recipe_available("no_such_recipe", prior_loaded=True, calibration_available=True)[0]
    # record-length compatibility: the 0.25 s lag must leave >= 16 samples
    assert recipe_available("lagged_corr", prior_loaded=False, calibration_available=False, n_samples=600, fs=100.0)[0]
    ok, reason = recipe_available("lagged_corr", prior_loaded=False, calibration_available=False, n_samples=30, fs=100.0)
    assert not ok and "lag" in reason
    assert not recipe_available("legacy_corr", prior_loaded=False, calibration_available=False, n_samples=8, fs=100.0)[0]


def test_constructing_an_objective_for_an_unavailable_recipe_raises():
    q_r, _ = observe(sinusoid_sources())
    with pytest.raises(ValueError, match="prior"):
        objective_for("joint_prior", q_r)
    with pytest.raises(ValueError, match="prior"):
        objective_for("joint_prior_smooth", q_r)
    with pytest.raises(ValueError, match="application-specific"):
        objective_for("app_specific", q_r)
    with pytest.raises(ValueError, match="application-specific"):  # never, even if a calibration is declared
        RSSObjective(q_r, FS, ObjectiveSpec("app_specific", None, UNIT, None), calibration_available=True)
    with pytest.raises(ValueError, match="Unknown recipe"):
        objective_for("nonsense", q_r)
    unfrozen = JointARPrior(PriorConfig(order=4, hidden=8, window_len=64))
    with pytest.raises(ValueError, match="frozen"):
        objective_for("joint_prior", q_r, prior=unfrozen)
    with pytest.raises(ValueError, match="lag"):
        RSSObjective(q_r[:30], FS, ObjectiveSpec("lagged_corr", None, UNIT, None))
    with pytest.raises(ValueError, match="LossScales lack"):
        objective_for("hsic", q_r, scales=LossScales({"corr_zero": 1.0}))
    with pytest.raises(ValueError, match="unit"):
        RSSObjective(2.0 * q_r, FS, ObjectiveSpec("legacy_corr", None, UNIT, None))
    with pytest.raises(ValueError):
        ObjectiveSpec("legacy_corr", None, UNIT, None, invalid_penalty=-1.0)


# --------------------------------------------------------------------------------------------------------------------
# weights
# --------------------------------------------------------------------------------------------------------------------
def test_simplex_weight_validation():
    assert resolve_weights("ng_corr", None) == {"kurtosis_ng": 0.5, "corr_zero": 0.5}
    assert resolve_weights("ng_corr", {"corr_zero": 0.25, "kurtosis_ng": 0.75}) == {"kurtosis_ng": 0.75, "corr_zero": 0.25}
    assert resolve_weights("ng_corr", {"corr_zero": 1.0}) == {"corr_zero": 1.0}  # an inactive term is simply absent
    for bad in (
        {"corr_zero": 0.6, "kurtosis_ng": 0.6},  # does not sum to 1
        {"corr_zero": 1.0, "kurtosis_ng": 0.0},  # zero weight: omit the term instead
        {"corr_zero": 1.5, "kurtosis_ng": -0.5},  # negative
        {"corr_zero": float("nan"), "kurtosis_ng": 1.0},
        {"hsic": 1.0},  # not a term of the recipe
        {},
    ):
        with pytest.raises(ValueError):
            resolve_weights("ng_corr", bad)
        with pytest.raises(ValueError):
            ObjectiveSpec("ng_corr", bad, UNIT, None)


def test_weights_scales_and_inactive_terms_in_the_objective(monkeypatch):
    theta = sinusoid_sources(600, seed=2)
    q_r, a_true = observe(theta, seed=2)
    frames = torch.cat((torch.as_tensor(a_true)[None], rot_frames(5, 1)))
    scales = LossScales({"corr_zero": 4.0, "kurtosis_ng": 0.5})
    obj = objective_for("ng_corr", q_r, weights={"kurtosis_ng": 0.3, "corr_zero": 0.7}, scales=scales)
    terms = obj.terms(frames)
    assert set(terms) == {"kurtosis_ng", "corr_zero"}
    np.testing.assert_allclose(obj(frames).numpy(), (0.3 * terms["kurtosis_ng"] + 0.7 * terms["corr_zero"]).numpy(), rtol=1e-13)
    raw = objective_for("ng_corr", q_r).terms(frames)
    np.testing.assert_allclose(terms["corr_zero"].numpy(), raw["corr_zero"].numpy() / 4.0, rtol=1e-13)
    np.testing.assert_allclose(terms["kurtosis_ng"].numpy(), raw["kurtosis_ng"].numpy() / 0.5, rtol=1e-13)
    assert (terms["kurtosis_ng"] < 0).all()  # the negative contrast keeps its sign after scaling

    # an inactive term contributes exactly nothing and is not evaluated at all
    def boom(inputs):
        raise AssertionError("inactive term evaluated")

    monkeypatch.setitem(registry._EVALUATORS, "kurtosis_ng", (boom, True))
    only_corr = objective_for("ng_corr", q_r, weights={"corr_zero": 1.0})
    legacy = objective_for("legacy_corr", q_r)
    assert only_corr.active_terms == ("corr_zero",)
    np.testing.assert_array_equal(only_corr(frames).numpy(), legacy(frames).numpy())


# --------------------------------------------------------------------------------------------------------------------
# statistics: normalisation, analytic values, validity
# --------------------------------------------------------------------------------------------------------------------
def test_corr_zero_is_the_legacy_manuscript_normalisation():
    theta = correlated_sources()
    q_r, a_true = observe(theta, seed=3)
    S = source_angles_torch(torch.as_tensor(q_r), torch.as_tensor(a_true)[None])
    value, valid = st.corr_zero(S)
    assert bool(valid)
    legacy = lagged_cross_correlation_loss(S, (0,), eps=1e-12)
    assert float(value) == float(legacy)  # delegates to the legacy function, bit for bit
    rho = np.corrcoef(theta.T)
    offdiag = rho - np.diag(np.diag(rho))
    assert float(value) == pytest.approx(float((offdiag**2).sum() / 3.0), rel=1e-12)  # ||offdiag(R)||_F^2 / 3
    pairs = sum(rho[i, j] ** 2 for i, j in ((0, 1), (0, 2), (1, 2)))
    assert float(value) == pytest.approx(2.0 * pairs / 3.0, rel=1e-12)  # = 2 x design Eq. 8.2
    assert 0.40 < float(value) < 0.55  # rho_12 ~ 0.86 -> ~0.49 (design Eq. 8.2 normalisation: ~0.25)


def test_lagged_corr_sees_delayed_dependence_that_zero_lag_misses():
    n, period = 1000, 100  # integer periods, quarter-period delay: zero-lag correlation is exactly 0
    t = np.arange(n + 25)
    s0 = np.sin(2 * np.pi * t / period)
    s1 = np.roll(s0, 25)  # s1(t) = s0(t - 25 samples)
    s2 = 0.5 * np.sin(2 * np.pi * t / 31.0 + 0.4)
    S = torch.as_tensor(np.stack([s0, s1, s2])[None, :, 25:])
    zero, _ = st.corr_zero(S)
    lag25, ok = st.lagged_corr(S, (25,))
    mixed, _ = st.lagged_corr(S, (0, 25))
    assert bool(ok) and float(zero) < 1e-3
    assert float(lag25) == pytest.approx(2.0 / 3.0, abs=0.03)  # directed correlations +1 and -1 at the delay
    assert float(mixed) == pytest.approx(0.5 * (float(zero) + float(lag25)), rel=1e-9)
    with pytest.raises(ValueError):
        st.lagged_corr(S, (S.shape[-1] - 5,))  # leaves fewer than 16 overlapping samples


def test_lags_to_samples():
    assert st.lags_to_samples((0.0, 0.1, 0.25), 100.0) == (0, 10, 25)
    assert st.lags_to_samples((0.25, 0.0, 0.1), 50.0) == (0, 5, 12)
    assert st.lags_to_samples((0.0, 0.1, 0.25), 4.0) == (0, 1)  # 0 and 0.4 -> 0 collapse; duplicates removed
    with pytest.raises(ValueError):
        st.lags_to_samples((-0.1,), 100.0)
    with pytest.raises(ValueError):
        st.lags_to_samples((0.1,), 0.0)


def test_kurtosis_smoothness_and_action_analytic_values():
    n = 4000
    t = np.arange(n) / 1000.0  # fs = 1000 Hz
    amps, freqs = np.array([0.4, 0.3, 0.2]), np.array([1.0, 2.0, 5.0])
    S = torch.as_tensor(np.stack([a * np.sin(2 * np.pi * f * t + p) for a, f, p in zip(amps, freqs, (0.1, 0.5, 0.9))]))
    kurt, ok = st.kurtosis_ng(S)
    assert bool(ok) and float(kurt) == pytest.approx(-2.25, abs=0.05)  # excess kurtosis of a sinusoid is -1.5
    kappa_target = (-1.5, -1.5, -1.5)
    prior_value, _ = st.kurtosis_prior(S, kappa_target)
    assert float(prior_value) < 0.01
    assert float(st.kurtosis_prior(S, (0.0, 0.0, 0.0))[0]) == pytest.approx(2.25, abs=0.05)
    gaussian = torch.as_tensor(np.random.default_rng(0).standard_normal((3, 60000)))
    assert float(st.kurtosis_ng(gaussian)[0]) > -5e-3  # Gaussian: kappa ~ 0
    w = 2 * np.pi * freqs
    v1, _ = st.smoothness(S, 1000.0, order=1)
    v2, _ = st.smoothness(S, 1000.0, order=2)
    assert float(v1) == pytest.approx(float(np.mean(amps**2 * w**2 / 2)), rel=0.02)
    assert float(v2) == pytest.approx(float(np.mean(amps**2 * w**4 / 2)), rel=0.02)
    # unwrapping: a steadily rotating angle must not be scored as a train of 2 pi jumps
    fs_r, n_r = 50.0, 2000
    turn = np.arange(n_r) / fs_r  # seconds
    wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))  # noqa: E731
    S_wrapping = torch.as_tensor(np.stack([wrap(1.5 * turn), wrap(0.1 * turn), np.sin(np.arange(n_r) / 70.0)]))
    assert np.abs(np.diff(S_wrapping[0].numpy())).max() > 6.0  # the stored first source jumps by ~2 pi at +-pi
    expected = (1.5**2 + 0.1**2 + 0.5 * (fs_r / 70.0) ** 2) / 3.0  # velocities 1.5 and 0.1 rad/s + sinusoid mean square
    assert float(st.smoothness(S_wrapping, fs_r, order=1)[0]) == pytest.approx(expected, rel=0.05)
    np.testing.assert_allclose(st.unwrap_angles(S_wrapping)[0].numpy(), 1.5 * turn, atol=1e-9)


def test_action_legacy_wraps_the_legacy_loss():
    S = source_angles_torch(torch.as_tensor(observe(sinusoid_sources(500), 4)[0]), rot_frames(3, 2))
    value, valid = st.action_legacy(S, FS)
    assert bool(valid.all())
    np.testing.assert_array_equal(value.numpy(), rotational_action_loss(S, sample_interval_seconds=1.0 / FS).numpy())


def test_hsic_detects_nonlinear_dependence_that_correlation_misses():
    rng = np.random.default_rng(0)
    n = 1200
    x = rng.uniform(-1, 1, n)
    y = x**2 - np.mean(x**2)  # uncorrelated with x, fully dependent on it
    z, w = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    dependent = torch.as_tensor(0.3 * np.stack([x, y, z]))
    independent = torch.as_tensor(0.3 * np.stack([x, w, z]))
    assert float(st.corr_zero(dependent)[0]) < 0.01  # correlation is blind
    h_dep, h_ind = float(st.hsic(dependent)[0]), float(st.hsic(independent)[0])
    assert h_dep > 0.08 and h_ind < 0.03 and h_dep > 4 * h_ind
    assert float(st.hsic(dependent, m_max=128)[0]) > 0.05  # subsample size is a parameter
    # standardisation makes it invariant to positive rescaling and offsets; the subsample is deterministic
    assert float(st.hsic(3.0 * dependent + 1.0)[0]) == pytest.approx(h_dep, abs=1e-9)
    assert float(st.hsic(dependent)[0]) == h_dep
    # the independence-oriented KSG estimator agrees in direction (and its raw estimate is not clipped at zero)
    assert float(st.mi_ksg(dependent)[0]) > 0.5 > abs(float(st.mi_ksg(independent)[0]))


def test_hsic_matches_the_explicit_centring_formula():
    rng = np.random.default_rng(3)
    n, m = 700, 256
    t = np.arange(n) / FS
    raw = np.stack([np.sin(2 * np.pi * 0.9 * t) + 0.3 * rng.standard_normal(n), 0.4 * rng.standard_normal(n) + 0.5 * np.sin(2 * np.pi * 0.9 * t) ** 2,
                    rng.standard_normal(n)])  # fmt: skip
    z = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True)
    z = z[:, np.round(np.linspace(0, n - 1, m)).astype(int)]  # fixed evenly spaced subsample
    K = [np.exp(-((zi[:, None] - zi[None, :]) ** 2) / 2.0) for zi in z]  # RBF, sigma = 1 on standardised signals
    H = np.eye(m) - np.ones((m, m)) / m
    tr = lambda a, b: float(np.trace(a @ H @ b @ H))  # noqa: E731  (design Eq. 8.4, literal)
    pairs = [tr(K[i], K[j]) / np.sqrt(tr(K[i], K[i]) * tr(K[j], K[j]) + 1e-12) for i, j in ((0, 1), (0, 2), (1, 2))]
    value, valid = st.hsic(torch.as_tensor(raw), FS, m_max=m)
    assert bool(valid) and float(value) == pytest.approx(float(np.mean(pairs)), rel=1e-9)


def test_mi_ksg_is_the_legacy_estimator_unclipped_and_nondifferentiable():
    from rss.mutual_information import estimate_pairwise_ksg_mutual_information

    rng = np.random.default_rng(5)
    values = []
    for _ in range(30):
        S = torch.as_tensor(0.3 * rng.standard_normal((3, 200)))
        values.append(float(st.mi_ksg(S)[0]))
    assert min(values) < 0.0  # raw estimates of independent signals scatter around 0: never silently clipped
    S = torch.as_tensor(sinusoid_sources(900, seed=7).T + 0.01 * rng.standard_normal((3, 900)))
    direct = estimate_pairwise_ksg_mutual_information(
        tuple(S.numpy()), ((0, 1), (0, 2), (1, 2)), k=4, standardize=True, max_samples=512, subsample_seed=0
    )
    value, valid = st.mi_ksg(S)
    assert bool(valid) and float(value) == pytest.approx(float(np.mean(direct)), rel=1e-12)
    leaf = S.clone().requires_grad_(True)
    assert not st.mi_ksg(leaf)[0].requires_grad  # detached: no gradient path
    assert not TERMS["mi_ksg"].differentiable and not RECIPES["mi_ksg"].differentiable


def test_psd_overlap_separates_spectra_and_is_trend_and_scale_invariant():
    t = np.arange(1200) / FS
    disjoint = torch.as_tensor(
        np.stack([np.sin(2 * np.pi * 0.5 * t), 0.7 * np.sin(2 * np.pi * 3.0 * t + 1), 0.5 * np.sin(2 * np.pi * 7 * t)])
    )
    shared = torch.as_tensor(np.stack([a * np.sin(2 * np.pi * 1.5 * t + p) for a, p in ((1, 0), (0.7, 1), (0.5, 2))]))
    low, ok_low = st.psd_overlap(disjoint, FS)
    high, ok_high = st.psd_overlap(shared, FS)
    assert bool(ok_low) and bool(ok_high)
    assert float(low) < 0.05 and float(high) > 0.9 and 0.0 <= float(low) <= float(high) <= 1.0
    trend = disjoint + torch.as_tensor(np.stack([0.1 * t, -0.05 * t, 0.02 * t]))  # linear trends are detrended away
    assert float(st.psd_overlap(trend, FS)[0]) == pytest.approx(float(low), abs=1e-9)
    assert float(st.psd_overlap(3.0 * disjoint, FS)[0]) == pytest.approx(float(low), abs=1e-9)
    banded, _ = st.psd_overlap(shared, FS, band_hz=(1.0, 2.0))
    assert float(banded) > 0.9


@pytest.mark.parametrize(
    "name",
    ["corr_zero", "lagged_corr", "hsic", "psd_overlap", "kurtosis_ng", "kurtosis_prior", "smoothness1", "smoothness2",
     "mi_ksg", "action_legacy"],
)  # fmt: skip
def test_invalid_signals_are_flagged_never_scored_as_zero(name):
    fns = {
        "corr_zero": lambda S: st.corr_zero(S),
        "lagged_corr": lambda S: st.lagged_corr(S, (0, 5)),
        "hsic": lambda S: st.hsic(S, FS),
        "psd_overlap": lambda S: st.psd_overlap(S, FS),
        "kurtosis_ng": lambda S: st.kurtosis_ng(S),
        "kurtosis_prior": lambda S: st.kurtosis_prior(S, (0.0, 0.0, 0.0)),
        "smoothness1": lambda S: st.smoothness(S, FS, 1),
        "smoothness2": lambda S: st.smoothness(S, FS, 2),
        "mi_ksg": lambda S: st.mi_ksg(S),
        "action_legacy": lambda S: st.action_legacy(S, FS),
    }
    fn = fns[name]
    good = torch.as_tensor(sinusoid_sources(400, seed=1).T)
    constant = good.clone()
    constant[1] = 0.3  # a collapsed (constant) source
    tiny = good.clone()
    tiny[2] = 0.2 + 1e-8 * torch.sin(torch.arange(400) / 5.0)  # numerically constant
    nan = good.clone()
    nan[0, 7] = float("nan")
    batch = torch.stack((good, constant, good, tiny, nan))
    value, valid = fn(batch)
    assert valid.tolist() == [True, False, True, False, False]
    assert torch.isnan(value[~valid]).all()  # NaN, never a perfect 0
    assert torch.isfinite(value[valid]).all()
    single, single_valid = fn(good)  # [3, N] input drops the batch axis
    assert single.ndim == 0 and bool(single_valid) and float(single) == pytest.approx(float(value[0]), rel=1e-12)
    short_value, short_valid = fn(good[:, :8])  # fewer than the minimum number of samples
    assert not bool(short_valid) and bool(torch.isnan(short_value))
    # the other candidates of a batch are unaffected by an invalid neighbour
    assert float(value[2]) == pytest.approx(float(value[0]), rel=1e-12)


def test_legacy_loss_scores_a_constant_source_as_a_finite_number_which_is_why_we_flag_it():
    good = torch.as_tensor(sinusoid_sources(400, seed=1).T)
    constant = good.clone()
    constant[1] = 0.3
    legacy = lagged_cross_correlation_loss(constant, (0,))
    assert torch.isfinite(legacy)  # the legacy clamp silently produces a number...
    assert not bool(st.corr_zero(constant)[1])  # ...ours refuses it


def test_gimbal_validity_flag():
    S = torch.as_tensor(sinusoid_sources(100, seed=1).T)[None].clone()
    assert bool(st.gimbal_valid(S))
    S[0, 1, 3] = 0.5 * math.pi - 1e-5
    assert not bool(st.gimbal_valid(S))
    S[0, 1, 3] = -(0.5 * math.pi - 0.01)
    assert bool(st.gimbal_valid(S))


# --------------------------------------------------------------------------------------------------------------------
# objective: shapes, penalty, counting, gradients
# --------------------------------------------------------------------------------------------------------------------
def test_objective_shapes_dtype_counters_and_rotvec_entrypoint():
    q_r, a_true = observe(sinusoid_sources(500, seed=5), 5)
    obj = objective_for("legacy_corr", q_r)
    single = obj(torch.as_tensor(a_true))
    batch = obj(rot_frames(6, 0).float())
    assert single.ndim == 0 and single.dtype == torch.float64 and batch.shape == (6,) and batch.dtype == torch.float64
    assert obj.differentiable and obj.n_invalid() == 0 and obj.n_evaluated() == 7
    omega = torch.tensor([[0.1, -0.2, 0.3], [0.0, 0.0, 0.0]], dtype=torch.float64)
    np.testing.assert_array_equal(obj.from_rotvec(omega).numpy(), obj(exp_so3_torch(omega)).numpy())
    with pytest.raises(ValueError):
        obj(torch.zeros(4, 4))


def test_collapsed_candidates_get_the_penalty_and_are_counted_never_zero():
    # a source (the pitch) that is identically zero at the true frame: that candidate is collapsed
    t = np.arange(600) / FS
    theta = np.stack([0.4 * np.sin(2 * np.pi * 0.8 * t), np.zeros_like(t), 0.3 * np.sin(2 * np.pi * 1.7 * t + 1.0)], axis=1)
    q_r, a_true = observe(theta, 6)
    obj = objective_for("legacy_corr", q_r)
    frames = torch.stack((torch.as_tensor(a_true), rot_frames(1, 4)[0]))
    loss = obj(frames)
    assert float(loss[0]) == 10.0 and 0.0 < float(loss[1]) < 10.0  # the penalty, not a perfect 0
    assert obj.n_invalid() == 1
    obj.terms(frames)  # diagnostics do not touch the counters
    assert obj.n_invalid() == 1 and obj.n_evaluated() == 2
    obj(frames)
    assert obj.n_invalid() == 2 and obj.n_evaluated() == 4
    terms = obj.terms(frames)
    assert torch.isnan(terms["corr_zero"][0]) and torch.isfinite(terms["corr_zero"][1])
    # a custom penalty is honoured; an observer that never moves invalidates every candidate
    still = np.tile([1.0, 0.0, 0.0, 0.0], (300, 1))
    for recipe in ("legacy_corr", "hsic", "psd_prior", "ng_corr"):
        constant = RSSObjective(still, FS, ObjectiveSpec(recipe, None, UNIT, None, invalid_penalty=7.5))
        np.testing.assert_array_equal(constant(rot_frames(4, 0)).numpy(), np.full(4, 7.5))
        assert constant.n_invalid() == 4
    # penalised candidates carry a finite, exactly zero gradient even next to valid ones
    omega = torch.stack((torch.as_tensor(geo.log_so3(a_true)), torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)))
    omega.requires_grad_(True)
    obj.from_rotvec(omega).sum().backward()
    assert torch.isfinite(omega.grad).all()
    assert float(omega.grad[0].abs().max()) == 0.0 and float(omega.grad[1].abs().max()) > 0.0


def test_gimbal_singular_candidates_are_penalised():
    theta = np.stack([0.3 * np.sin(np.arange(200) / 17.0), 0.2 * np.sin(np.arange(200) / 23.0), 0.3 * np.cos(np.arange(200) / 31.0)], 1)
    theta[100, 1] = 0.5 * math.pi - 1e-5  # one sample at the Euler singularity under the identity frame
    q_r = geo.angles_to_quat(theta)
    obj = objective_for("legacy_corr", q_r)
    loss = obj(torch.stack((torch.eye(3, dtype=torch.float64), exp_so3_torch(torch.tensor([0.0, 0.0, 0.4], dtype=torch.float64)))))
    assert float(loss[0]) == 10.0 and obj.n_invalid() >= 1


def _fd_vs_autograd(fn, omega0: torch.Tensor, h: float = 1e-6, rtol: float = 1e-5) -> None:
    omega = omega0.clone().requires_grad_(True)
    fn(omega).backward()
    fd = torch.zeros(3, dtype=torch.float64)
    for i in range(3):
        e = torch.zeros(3, dtype=torch.float64)
        e[i] = h
        fd[i] = (fn(omega0 + e) - fn(omega0 - e)) / (2 * h)
    scale = float(fd.abs().max())
    assert scale > 1e-4, "gradient check would be vacuous"
    np.testing.assert_allclose(omega.grad.numpy(), fd.numpy(), rtol=rtol, atol=rtol * scale)


def _gradient_setup(seed: int = 11):
    theta = sinusoid_sources(500, seed=seed)
    q_r, a_true = observe(theta, seed)
    omega0 = torch.as_tensor(geo.log_so3(a_true)) + torch.tensor([0.12, -0.08, 0.1], dtype=torch.float64)
    S = source_angles_torch(torch.as_tensor(q_r), exp_so3_torch(omega0))
    assert float(0.5 * math.pi - S[1].abs().max()) > 0.5 and float(S.abs().max()) < 2.5  # away from gimbal and wrap
    return q_r, omega0


@pytest.mark.parametrize(
    "recipe,rtol",
    [("legacy_corr", 1e-6), ("lagged_corr", 1e-6), ("ng_corr", 1e-6), ("psd_prior", 1e-4), ("hsic", 1e-4),
     ("joint_prior", 1e-6), ("joint_prior_smooth", 1e-6)],
)  # fmt: skip
def test_objective_gradients_match_finite_differences_through_the_rotation_vector(recipe, rtol):
    q_r, omega0 = _gradient_setup()
    prior = untrained_prior() if RECIPES[recipe].requires_prior else None
    obj = objective_for(recipe, q_r, prior=prior)
    assert obj.differentiable
    _fd_vs_autograd(lambda om: obj(exp_so3_torch(om)), omega0, rtol=rtol)
    assert obj.n_invalid() == 0


@pytest.mark.parametrize("name", ["smoothness", "action_legacy", "kurtosis_prior", "isotropic_vector_action", "observer_self_fit"])
def test_non_recipe_terms_have_correct_gradients_through_the_dispatcher(name):
    q_r, omega0 = _gradient_setup(seed=12)
    q = torch.as_tensor(q_r)
    options = {"target_kappa": (-1.0, -1.2, -1.4)}

    def fn(om):
        frames = exp_so3_torch(om)[None]
        inputs = TermInputs(q, FS, frames, source_angles_torch(q, frames), None, options)
        value, valid = evaluate_term(name, inputs)
        assert bool(valid)
        return value[0]

    if name in ("isotropic_vector_action", "observer_self_fit"):
        # invariant by construction: the gradient w.r.t. the frame vanishes
        omega = omega0.clone().requires_grad_(True)
        fn(omega).backward()
        assert float(omega.grad.abs().max()) < 1e-6 * max(1.0, abs(float(fn(omega0))))
    else:
        _fd_vs_autograd(fn, omega0, rtol=1e-5)


def test_ksg_objective_is_flagged_non_differentiable_and_detached():
    q_r, a_true = observe(sinusoid_sources(500, seed=8), 8)
    obj = objective_for("mi_ksg", q_r)
    assert obj.differentiable is False and RECIPES["mi_ksg"].differentiable is False
    omega = torch.as_tensor(geo.log_so3(a_true)).clone().requires_grad_(True)
    loss = obj(exp_so3_torch(omega))
    assert not loss.requires_grad and bool(torch.isfinite(loss))
    np.testing.assert_array_equal(loss.numpy(), obj(exp_so3_torch(omega.detach())).numpy())  # deterministic subsample


# --------------------------------------------------------------------------------------------------------------------
# frame invariance of the diagnostics
# --------------------------------------------------------------------------------------------------------------------
def test_isotropic_action_and_self_fit_are_invariant_to_the_frame_while_correlation_is_not():
    theta = sinusoid_sources(600, seed=9)
    q_r, a_true = observe(theta, 9)
    q = torch.as_tensor(q_r)
    frames = rot_frames(40, 3)
    S = source_angles_torch(q, frames)
    assert bool(st.gimbal_valid(S).all())
    action, ok_a = st.isotropic_vector_action(q, frames, FS)
    fit, ok_f = st.observer_self_fit(q, frames, S)
    assert bool(ok_a.all() and ok_f.all())
    expected = float(np.mean(np.sum(np.diff(q_r[:, 1:], axis=0) ** 2, axis=1)) * FS**2)  # independent of any frame
    np.testing.assert_allclose(action.numpy(), expected, rtol=1e-10)
    assert float(action.max() - action.min()) < 1e-10 * expected
    assert float(fit.max()) < 1e-8 and float(fit.max() - fit.min()) < 1e-8  # ~0 for EVERY frame
    corr, _ = st.corr_zero(S)
    assert float(corr.max() - corr.min()) > 0.05  # a genuine separation criterion is NOT invariant
    # the invariants are not vacuous: a wrong decode or a mismatched frame is detected by the self-fit
    assert float(st.observer_self_fit(q, frames[:1], S[:1] + 0.01)[0]) > 1e-3
    assert float(st.observer_self_fit(q, frames[1:2], S[:1])[0]) > 1e-3
    # and they are invariant through the objective dispatcher too (this is why they can never be a sole criterion)
    inputs = TermInputs(q, FS, frames, S)
    np.testing.assert_allclose(evaluate_term("isotropic_vector_action", inputs)[0].numpy(), expected, rtol=1e-10)
    assert float(torch.as_tensor(a_true).det()) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------------------------------------
# LossScales and fit_loss_scales
# --------------------------------------------------------------------------------------------------------------------
def test_loss_scales_apply_preserves_sign_and_validates(tmp_path):
    scales = LossScales({"kurtosis_ng": 2.0, "corr_zero": 0.25}, {"note": "x"})
    assert scales.apply("kurtosis_ng", -3.0) == -1.5  # negative contrasts stay negative, nothing is clipped
    assert scales.apply("corr_zero", 0.5) == 2.0
    values = torch.tensor([-4.0, -0.5, 0.0, 6.0], dtype=torch.float64)
    np.testing.assert_array_equal(scales.apply("kurtosis_ng", values).numpy(), [-2.0, -0.25, 0.0, 3.0])
    assert "corr_zero" in scales and "hsic" not in scales
    with pytest.raises(ValueError, match="No scale"):
        scales.apply("hsic", 1.0)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            LossScales({"corr_zero": bad})
    with pytest.raises(ValueError):
        LossScales({"not_a_term": 1.0})
    with pytest.raises(ValueError):
        LossScales({})
    # id = hash of the numbers only
    assert LossScales({"corr_zero": 0.25, "kurtosis_ng": 2.0}, {"other": "meta"}).scale_id == scales.scale_id
    assert LossScales({"corr_zero": 0.25 + 1e-12, "kurtosis_ng": 2.0}).scale_id != scales.scale_id
    # JSON round trip with tamper detection
    path = tmp_path / "scales.json"
    scales.save(path)
    loaded = LossScales.load(path)
    assert loaded == scales and loaded.scales == scales.scales and loaded.scale_id == scales.scale_id
    assert loaded.fit_meta == {"note": "x"}
    path.write_text(path.read_text().replace("0.25", "0.5"))
    with pytest.raises(ValueError, match="corrupt"):
        LossScales.load(path)
    path.write_text('{"format": "other"}')
    with pytest.raises(ValueError):
        LossScales.load(path)


def _training_cases(seeds, n: int = 500):
    for seed in seeds:
        theta = sinusoid_sources(n, seed=seed, amps=(0.3 + 0.05 * (seed % 4), 0.35, 0.25))
        q_r, a_true = observe(theta, seed)
        yield q_r, FS, a_true


def _numpy_corr_loss(q_r: np.ndarray, a: np.ndarray) -> float:
    rho = np.corrcoef(geo.recover_source_angles(q_r, a).T)
    return float(((rho - np.diag(np.diag(rho))) ** 2).sum() / 3.0)


def test_fit_loss_scales_matches_an_independent_recomputation_and_is_deterministic():
    cases = list(_training_cases(range(6)))
    scales = fit_loss_scales(cases, ["corr_zero"], n_random_frames=0, seed=0)
    # n_random_frames = 0: reference candidates are exactly {A_true, I}; recompute with NumPy and the manuscript formula
    expected = [abs(_numpy_corr_loss(q, a)) for q, _, a in cases] + [abs(_numpy_corr_loss(q, np.eye(3))) for q, _, _ in cases]
    assert scales.scales["corr_zero"] == pytest.approx(float(np.quantile(expected, 0.90)), rel=1e-9)
    assert scales.fit_meta["n_cases"] == 6 and scales.fit_meta["n_valid_evaluations"] == {"corr_zero": 12}

    terms = ["corr_zero", "lagged_corr", "hsic", "psd_overlap", "kurtosis_ng", "smoothness", "mi_ksg", "observer_self_fit"]
    first = fit_loss_scales(cases, terms, n_random_frames=8, seed=3)
    again = fit_loss_scales(iter(cases), terms, n_random_frames=8, seed=3)
    assert first.scales == again.scales and first.scale_id == again.scale_id  # deterministic given the seed
    other_seed = fit_loss_scales(cases, terms, n_random_frames=8, seed=4)
    assert other_seed.scale_id != first.scale_id  # the random reference frames really are seeded
    assert all(v > 0 for v in first.scales.values())
    assert first.scales["observer_self_fit"] == 1e-6  # ~1e-15 values are floored by s_min
    # negative contrasts: the fitted scale is positive, the scaled term stays negative
    assert first.scales["kurtosis_ng"] > 0 and first.apply("kurtosis_ng", -1.0) < 0


def test_fit_loss_scales_uses_only_the_supplied_training_cases():
    cases = list(_training_cases(range(8)))
    consumed = []

    def stream():
        for case in cases[:4]:
            consumed.append(1)
            yield case

    on_first = fit_loss_scales(stream(), ["corr_zero", "hsic"], n_random_frames=4, seed=0)
    assert len(consumed) == 4 and on_first.fit_meta["n_cases"] == 4
    on_second = fit_loss_scales(cases[4:], ["corr_zero", "hsic"], n_random_frames=4, seed=0)
    on_all = fit_loss_scales(cases, ["corr_zero", "hsic"], n_random_frames=4, seed=0)
    assert len({on_first.scale_id, on_second.scale_id, on_all.scale_id}) == 3  # scale_id changes when the data change
    assert fit_loss_scales(cases[:4], ["corr_zero", "hsic"], n_random_frames=4, seed=0).scale_id == on_first.scale_id
    for name in ("corr_zero", "hsic"):
        assert on_first.scales[name] != on_second.scales[name]
    # scales are fitted on training data and then frozen: applying them never refits
    assert on_first.apply("corr_zero", on_first.scales["corr_zero"]) == pytest.approx(1.0)


def test_fit_loss_scales_error_paths():
    cases = list(_training_cases(range(2)))
    with pytest.raises(ValueError, match="prior"):
        fit_loss_scales(cases, ["joint_prior"])
    with pytest.raises(ValueError, match="empty"):
        fit_loss_scales([], ["corr_zero"])
    with pytest.raises(ValueError):
        fit_loss_scales(cases, ["not_a_term"])
    with pytest.raises(ValueError):
        fit_loss_scales(cases, ["corr_zero"], s_min=0.0)
    still = [(np.tile([1.0, 0.0, 0.0, 0.0], (300, 1)), FS, np.eye(3))]
    with pytest.raises(ValueError, match="no valid evaluation"):
        fit_loss_scales(still, ["corr_zero"])  # a term that is invalid everywhere cannot be scaled
    with_prior = fit_loss_scales(cases, ["joint_prior", "corr_zero"], n_random_frames=3, prior=untrained_prior())
    assert with_prior.scales["joint_prior"] > 0


# --------------------------------------------------------------------------------------------------------------------
# design 9.6: the wrong-prior negative control
# --------------------------------------------------------------------------------------------------------------------
def _minimise_corr_over_so3(q_r: np.ndarray):
    q = torch.as_tensor(q_r)

    def f(x):  # vectorised DE: x is [3, population]
        S = source_angles_torch(q, exp_so3_torch(torch.as_tensor(x.T, dtype=torch.float64)))
        value, valid = st.corr_zero(S)
        return torch.where(valid, value, torch.full_like(value, 10.0)).numpy()

    result = differential_evolution(
        f, [(-math.pi, math.pi)] * 3, seed=0, vectorized=True, updating="deferred", popsize=30, maxiter=300, tol=1e-12, atol=0
    )
    return result, f


def _strict_rmse(theta_hat: np.ndarray, theta: np.ndarray) -> float:
    return float(np.sqrt(np.mean(geo.wrap_angle(theta_hat - theta) ** 2)))  # wrapped difference, no matching/rescaling


def test_correlated_sources_negative_control_decorrelating_loss_returns_a_wrong_frame():
    theta = correlated_sources(1200, 0.237)
    assert 0.84 < np.corrcoef(theta[:, 0], theta[:, 1])[0, 1] < 0.88  # design 9.6: ~0.861
    q_r, a_true = observe(theta, 7)
    result, f = _minimise_corr_over_so3(q_r)
    loss_true = float(f(np.asarray(geo.log_so3(a_true))[:, None])[0])
    a_hat = geo.exp_so3(result.x)
    rmse_hat = _strict_rmse(geo.recover_source_angles(q_r, a_hat), theta)
    rmse_true = _strict_rmse(geo.recover_source_angles(q_r, a_true), theta)
    print(f"[9.6] corr loss true {loss_true:.4f} (design norm {loss_true / 2:.4f}), minimised {result.fun:.2e}, "
          f"RMSE true {rmse_true:.2e}, RMSE minimiser {rmse_hat:.3f}, frame error {geo.geodesic_distance(a_hat, a_true):.3f} rad")
    assert loss_true == pytest.approx(0.49, abs=0.05)  # legacy normalisation: twice the design's ~0.2478
    assert result.fun < 1e-8 and result.fun < 1e-7 * loss_true  # the minimiser decorrelates (almost) perfectly...
    assert rmse_true < 1e-10
    assert rmse_hat > 0.1  # ...and is a clearly WRONG reconstruction (strict labels, no matching, no rescaling)
    assert geo.geodesic_distance(a_hat, a_true) > 0.3


def test_uncorrelated_sources_positive_control_decorrelation_finds_the_frame_up_to_the_declared_symmetries():
    theta = decorrelated_sources(1200, FS, 1)
    a_true = geo.haar_so3(np.random.default_rng(1))
    q_r = geo.mix_source_quat(geo.angles_to_quat(theta), a_true)
    result, f = _minimise_corr_over_so3(q_r)
    group = geo.signed_permutation_group()
    nearest = min(geo.geodesic_distance(geo.exp_so3(result.x), g @ a_true) for g in group)
    print(f"[positive control] min loss {result.fun:.2e}, geodesic to nearest of G A_true {nearest:.2e} rad")
    assert result.fun < 1e-8
    assert nearest < 0.05  # correct up to signed permutations: the loss alone cannot fix the labels either
