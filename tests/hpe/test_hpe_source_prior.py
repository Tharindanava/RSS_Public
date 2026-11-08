"""Frozen joint autoregressive source prior: covariance, NLL stability, training, identity, frame ranking, controls."""

from __future__ import annotations

import copy
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hpe_testutils import axis_specific_sources
from rss_hpe import geometry as geo
from rss_hpe.geometry_torch import exp_so3_torch, haar_frames_torch, source_angles_torch
from rss_hpe.losses import (
    JointARPrior,
    LossScales,
    ObjectiveSpec,
    PriorConfig,
    RSSObjective,
    axis_symmetric_control,
    load_prior,
    prior_identity,
    save_prior,
    train_source_prior,
    validate_frame_ranking,
)
from rss_hpe.losses.source_prior import MIN_STEPS

torch.set_num_threads(1)
FS = 100.0
OFFSETS = (0.2, -0.15, 0.1)  # true source offsets: they make sign flips of the sources distinguishable


# --------------------------------------------------------------------------------------------------------------------
# synthetic systems (own generators; the simulator module is independent)
# --------------------------------------------------------------------------------------------------------------------
def _ar2(rng, n: int, fs: float, f0: float, radius: float, std: float) -> np.ndarray:
    w = 2 * np.pi * f0 / fs
    a1, a2 = 2 * radius * np.cos(w), -radius * radius
    burn = 500
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for i in range(2, n + burn):
        x[i] = a1 * x[i - 1] + a2 * x[i - 2] + e[i]
    x = x[burn:]
    return x / x.std() * std


def _ar1(rng, n: int, phi: float, std: float) -> np.ndarray:
    burn = 500
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for i in range(1, n + burn):
        x[i] = phi * x[i - 1] + e[i]
    x = x[burn:]
    return x / x.std() * std


def axis_specific_stochastic(rng, n: int = 500, fs: float = FS, offsets=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Axis 1: slow resonator (0.5-0.9 Hz), axis 2: faster resonator (1.8-2.6 Hz), axis 3: slow AR(1) drift."""

    cols = [
        _ar2(rng, n, fs, rng.uniform(0.5, 0.9), 0.995, 0.35),
        _ar2(rng, n, fs, rng.uniform(1.8, 2.6), 0.99, 0.20),
        _ar1(rng, n, 0.995, 0.30),
    ]
    return np.stack(cols, axis=1) + np.asarray(offsets)


def chirp_sources(rng, n: int = 500, fs: float = FS, offsets=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Unseen motion: deterministic linear chirps inside (or near) each axis' band."""

    t = np.arange(n) / fs
    cols = []
    for (lo, hi), amp in zip(((0.4, 1.0), (1.6, 2.8), (0.05, 0.3)), (0.35, 0.2, 0.3)):
        f0, f1 = rng.uniform(lo, hi), rng.uniform(lo, hi)
        phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / t[-1] * t * t) + rng.uniform(0, 2 * np.pi)
        cols.append(amp * np.sin(phase))
    return np.stack(cols, axis=1) + np.asarray(offsets)


def make_cases(rng, maker, count: int, fs: float = FS) -> list[tuple[np.ndarray, float, np.ndarray]]:
    cases = []
    for _ in range(count):
        a_true = geo.haar_so3(rng)
        cases.append((geo.mix_source_quat(geo.angles_to_quat(maker(rng)), a_true), fs, a_true))
    return cases


def _fit(maker, *, n_train=100, n_val=20, seed=0, hidden=32, order=8, window=96, epochs=24, patience=6, steps=30):
    rng = np.random.default_rng(seed)
    train = [(maker(rng), FS) for _ in range(n_train)]
    val = [(maker(rng), FS) for _ in range(n_val)]
    cfg = PriorConfig(order=order, hidden=hidden, window_len=window)
    prior, history = train_source_prior(
        train, val, cfg, seed=seed, max_epochs=epochs, patience=patience, steps_per_epoch=steps, batch_size=32
    )
    prior.freeze()
    return SimpleNamespace(prior=prior, history=history, train=train, val=val, rng=rng, maker=maker)


def _report(title: str, report: dict) -> None:
    print(f"\n[{title}] cases={report['n_cases']} invalid_true={report['n_true_invalid']}")
    for key in ("signed_permutations", "axis_permutations", "sign_flips", "haar_random", "perturb_0.05", "perturb_0.2"):
        r = report[key]
        print(
            f"   {key:20s} true-lowest {r['frac_true_lowest']:.3f} (or tied {r['frac_true_lowest_or_tied']:.3f})  "
            f"AUC {r['auc']:.3f}  median margin {r['median_margin']:+.4f} nats  n={r['n_comparisons']}"
        )


@pytest.fixture(scope="module")
def axis_system():
    """Offset, sign-asymmetric axis-specific stochastic sources (the main frame-ranking system)."""

    system = _fit(lambda rng: axis_specific_stochastic(rng, offsets=OFFSETS))
    system.cases = make_cases(system.rng, system.maker, 30)
    system.report = validate_frame_ranking(system.prior, system.cases, n_random=12, seed=1)
    _report("axis-specific system with source offsets", system.report)
    return system


@pytest.fixture(scope="module")
def symmetric_system():
    """The same system without offsets: its law is symmetric under theta -> -theta (a sign flip cannot be seen)."""

    system = _fit(lambda rng: axis_specific_stochastic(rng))
    system.cases = make_cases(system.rng, system.maker, 30)
    system.report = validate_frame_ranking(system.prior, system.cases, n_random=12, seed=1)
    _report("axis-specific system, zero-mean (sign-symmetric)", system.report)
    return system


PHI = np.array([[0.90, 0.05, 0.0], [-0.05, 0.85, 0.10], [0.0, 0.0, 0.95]])
SIGMA_STAR = np.outer([0.02, 0.03, 0.015], [0.02, 0.03, 0.015]) * np.array(
    [[1.0, 0.6, 0.0], [0.6, 1.0, -0.4], [0.0, -0.4, 1.0]]
)  # genuine off-diagonal residual correlation (0.6 and -0.4)


def _var1(rng, n: int) -> np.ndarray:
    chol = np.linalg.cholesky(SIGMA_STAR)
    e = (chol @ rng.standard_normal((3, n + 300))).T
    x = np.zeros((n + 300, 3))
    for i in range(1, n + 300):
        x[i] = PHI @ x[i - 1] + e[i]
    return x[300:]


@pytest.fixture(scope="module")
def var1_system():
    rng = np.random.default_rng(0)
    train = [(_var1(rng, 400), FS) for _ in range(64)]
    val = [(_var1(rng, 400), FS) for _ in range(16)]
    cfg = PriorConfig(order=2, hidden=32, window_len=128)
    prior, history = train_source_prior(train, val, cfg, seed=0, max_epochs=40, patience=8, steps_per_epoch=40)
    prior.freeze()
    test = torch.as_tensor(np.stack([_var1(rng, 400).T for _ in range(20)]))
    return SimpleNamespace(prior=prior, history=history, train=train, val=val, test=test)


# --------------------------------------------------------------------------------------------------------------------
# architecture, covariance and numerically stable NLL
# --------------------------------------------------------------------------------------------------------------------
def test_default_architecture_and_strict_config():
    cfg = PriorConfig()
    assert (cfg.order, cfg.hidden, cfg.n_hidden, cfg.dtype) == (8, 128, 2, "float64")
    net = JointARPrior(cfg).net
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in layers] == [(26, 128), (128, 128), (128, 9)]  # 3p+2 -> 128 -> 128 -> 9
    assert sum(isinstance(m, torch.nn.GELU) for m in net) == 2
    assert PriorConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="Unknown"):
        PriorConfig.from_dict({**cfg.to_dict(), "extra_option": 1})
    for bad in ({"order": 0}, {"eps": 0.0}, {"dtype": "float16"}, {"window_len": 5}, {"hidden": 2.5}):
        with pytest.raises(ValueError):
            PriorConfig.from_dict(bad)


def _random_prior(order: int = 4, hidden: int = 16, head_scale: float = 1.0, diag_shift: float = 0.0) -> JointARPrior:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        prior = JointARPrior(PriorConfig(order=order, hidden=hidden, window_len=64))
    with torch.no_grad():
        for parameter in prior.net.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
        prior.net[-1].weight.mul_(head_scale)
        prior.net[-1].bias[3:6] += diag_shift
    prior.set_standardisation([0.1, 0.0, -0.1], [0.3, 0.3, 0.3], [0.02, 0.03, 0.015], [math.log(FS), math.log(0.6)], [1.0, 1.0])
    return prior.freeze()


@pytest.mark.parametrize(
    "head_scale,diag_shift",
    [(1.0, 0.0), (1.0, -40.0), (1.0, 12.0), (30.0, 0.0), (30.0, 8.0)],  # tiny, huge and ill-conditioned factors
)
def test_covariance_is_positive_definite_and_cholesky_nll_matches_a_dense_float64_reference(head_scale, diag_shift):
    prior = _random_prior(head_scale=head_scale, diag_shift=diag_shift)
    S = torch.as_tensor(np.stack([axis_specific_sources(60, FS, seed).T * 0.4 for seed in range(4)]))
    params = prior.innovation_params(S, FS)
    sigma, chol, mu, target = (params[k].numpy() for k in ("Sigma", "L", "mu", "target"))
    eps = prior.config.eps
    np.testing.assert_allclose(sigma, np.swapaxes(sigma, -1, -2), atol=1e-12 * np.abs(sigma).max())
    eigenvalues = np.linalg.eigvalsh(sigma)
    assert eigenvalues.min() >= eps * (1 - 1e-9)  # Sigma = L L^T + eps I: every eigenvalue is at least eps
    np.testing.assert_allclose(sigma - chol @ np.swapaxes(chol, -1, -2), eps * np.eye(3) * np.ones_like(sigma), atol=1e-12 * np.abs(sigma).max())
    assert (np.diagonal(chol, axis1=-2, axis2=-1) > 0).all()  # softplus diagonal
    if diag_shift == 0.0 and head_scale == 1.0:
        assert np.abs(chol[..., 1, 0]).min() > 0 and np.abs(sigma[..., 0, 1]).min() > 0  # a FULL covariance, not diagonal
    # dense float64 reference of Eq. 8.10, step by step
    e = target - mu
    reference = np.empty(e.shape[:2])
    for p in range(e.shape[0]):
        for m in range(e.shape[1]):
            reference[p, m] = 0.5 * e[p, m] @ np.linalg.solve(sigma[p, m], e[p, m]) + 0.5 * np.linalg.slogdet(sigma[p, m])[1]
    value, valid = prior.nll(S, FS)
    assert bool(valid.all())
    np.testing.assert_allclose(value.numpy(), reference.mean(axis=1), rtol=1e-7, atol=1e-7)


def test_nll_validity_collapsed_short_and_wrapped_inputs():
    prior = _random_prior()
    good = torch.as_tensor(axis_specific_sources(80, FS, 0).T * 0.4)
    constant = good.clone()
    constant[1] = 0.2
    batch = torch.stack((good, constant, good))
    value, valid = prior.nll(batch, FS)
    assert valid.tolist() == [True, False, True] and bool(torch.isnan(value[1]))
    # without the guard a constant signal would look excellent (the failure mode the flag exists for)
    naive = prior._step_nll(constant[None], prior.context(FS, 80).expand(1, 2))[0].mean()
    assert float(naive) < float(value[0])
    short_value, short_valid = prior.nll(good[:, : prior.order + MIN_STEPS - 1], FS)
    assert not bool(short_valid) and bool(torch.isnan(short_value))
    assert prior.nll(good, FS)[0].ndim == 0  # [3, N] input drops the batch axis
    with pytest.raises(ValueError):
        prior.nll(torch.zeros(4, 80), FS)
    wrapped = good.clone()
    wrapped[0, 40:] += 2 * math.pi  # wrapped Euler angles are accepted: a branch jump is just a large innovation
    assert float(prior.nll(wrapped, FS)[0]) > float(prior.nll(good, FS)[0]) + 10.0
    # float32 networks keep float64 covariances and float64 outputs
    small = JointARPrior(PriorConfig(order=4, hidden=8, window_len=64, dtype="float32")).freeze()
    out, ok = small.nll(good, FS)
    assert out.dtype == torch.float64 and bool(ok) and bool(torch.isfinite(out))


def test_context_is_only_log_fs_and_log_duration_and_inputs_are_standardised_histories():
    # no side channel: angles and sampling rate only (``max_steps`` is a compute knob choosing a deterministic AR-step subset)
    assert list(inspect.signature(JointARPrior.nll).parameters) == ["self", "S", "fs", "max_steps"]
    prior = _random_prior(order=4)
    assert prior.net[0].in_features == 3 * 4 + 2
    np.testing.assert_allclose(JointARPrior.context(50.0, 60).numpy(), [math.log(50.0), math.log(60 / 50.0)])
    captured = {}
    handle = prior.net[0].register_forward_hook(lambda module, inputs, output: captured.__setitem__("x", inputs[0].detach()))
    S = torch.as_tensor(np.stack([axis_specific_sources(60, 50.0, seed).T * 0.4 for seed in (1, 2)]))
    prior.nll(S, 50.0)
    handle.remove()
    x = captured["x"].numpy()  # [P, M, 3p+2]
    assert x.shape == (2, 60 - 4, 14)
    expected_ctx = (np.array([math.log(50.0), math.log(60 / 50.0)]) - prior.ctx_mean.numpy()) / prior.ctx_std.numpy()
    np.testing.assert_allclose(x[..., -2:], np.broadcast_to(expected_ctx, x[..., -2:].shape), atol=1e-12)
    mean, std = prior.angle_mean.numpy(), prior.angle_std.numpy()
    for p_i in range(2):
        for m in (0, 7, 55):
            for lag in range(1, 5):  # lag-major layout: lag 1 first, then axes
                want = (S[p_i, :, m + 4 - lag].numpy() - mean) / std
                np.testing.assert_allclose(x[p_i, m, 3 * (lag - 1) : 3 * lag], want, atol=1e-12)
    # fs changes the context (and only through the context): same angles, different fs -> different NLL
    assert float(prior.nll(S[0], 50.0)[0]) != float(prior.nll(S[0], 200.0)[0])


# --------------------------------------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------------------------------------
def test_training_decreases_the_nll_and_early_stops(var1_system):
    h = var1_system.history
    print(f"\n[VAR(1) training] validation NLL {h['initial_val_nll']:.3f} (init) -> {h['best_val_nll']:.3f} "
          f"(best, epoch {h['best_epoch']} of {len(h['epoch'])})")
    # the initial network already is N(theta_{n-1}, d^2 I) (a random-walk model), so the gain over it is 0.4-0.5 nats
    assert h["best_val_nll"] < h["initial_val_nll"] - 0.3 and h["val_nll"][0] < h["initial_val_nll"]
    assert h["train_nll"][-1] < h["train_nll"][0] and h["train_nll"][-1] < h["initial_val_nll"] - 0.3
    assert h["best_val_nll"] == min(h["val_nll"])
    assert h["stopped_early"] and len(h["epoch"]) < h["settings"]["max_epochs"]  # patience triggered on validation NLL
    assert h["n_steps"] == len(h["epoch"]) * h["settings"]["steps_per_epoch"]
    assert h["settings"]["config"] == var1_system.prior.config.to_dict()


def test_learned_prior_recovers_a_var1_innovation_covariance_with_genuine_cross_correlation(var1_system):
    prior, S = var1_system.prior, var1_system.test
    value, valid = prior.nll(S, FS)
    assert bool(valid.all())
    oracle = 1.5 + 0.5 * np.log(np.linalg.det(SIGMA_STAR))  # entropy of the true innovations (Eq. 8.10 convention)
    diagonal_oracle = 1.5 + 0.5 * np.log(np.prod(np.diag(SIGMA_STAR)))  # best model that assumes independent residuals
    print(f"\n[VAR(1)] learned NLL {float(value.mean()):.4f}, oracle {oracle:.4f}, diagonal-covariance oracle {diagonal_oracle:.4f}")
    assert float(value.mean()) == pytest.approx(oracle, abs=0.05)  # reaches the oracle likelihood...
    assert float(value.mean()) < diagonal_oracle - 0.2  # ...and is clearly better than residual independence
    sigma = prior.innovation_params(S, FS)["Sigma"].mean(dim=(0, 1)).numpy()
    relative = np.linalg.norm(sigma - SIGMA_STAR) / np.linalg.norm(SIGMA_STAR)
    sd = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(sd, sd)
    print(f"[VAR(1)] relative Frobenius error of Sigma {relative:.3f}; learned correlations "
          f"{corr[0, 1]:+.3f} (true +0.6), {corr[1, 2]:+.3f} (true -0.4), {corr[0, 2]:+.3f} (true 0)")
    assert relative < 0.1
    assert corr[0, 1] == pytest.approx(0.6, abs=0.08) and corr[1, 2] == pytest.approx(-0.4, abs=0.08)
    assert abs(corr[0, 2]) < 0.1
    # the learned conditional mean is the VAR(1) transition: mu_n ~ Phi theta_{n-1} (order 2: targets start at n = 2)
    mu = prior.innovation_params(S, FS)["mu"].numpy()
    predicted = np.einsum("ij,pjm->pmi", PHI, S.numpy()[:, :, 1:-1])
    mean_error = float(np.sqrt(np.mean((mu - predicted) ** 2)))
    print(f"[VAR(1)] RMS error of the learned conditional mean {mean_error:.5f} (innovation RMS {np.sqrt(np.mean(np.diag(SIGMA_STAR))):.5f})")
    assert mean_error < 0.3 * np.sqrt(np.mean(np.diag(SIGMA_STAR)))


def test_training_is_deterministic_seed_dependent_and_uses_training_statistics_only():
    rng = np.random.default_rng(2)
    train = [(axis_specific_stochastic(rng, 200), FS) for _ in range(12)]
    val = [(axis_specific_stochastic(rng, 200) + 5.0, FS) for _ in range(4)]  # distinctive validation data
    cfg = PriorConfig(order=4, hidden=8, window_len=48)
    kwargs = dict(max_epochs=3, patience=3, steps_per_epoch=5, batch_size=8)
    a, ha = train_source_prior(train, val, cfg, seed=1, **kwargs)
    b, hb = train_source_prior(train, val, cfg, seed=1, **kwargs)
    c, _ = train_source_prior(train, val, cfg, seed=2, **kwargs)
    assert a.identity == b.identity and ha["train_nll"] == hb["train_nll"]
    assert a.identity != c.identity
    stacked = np.concatenate([t for t, _ in train])
    np.testing.assert_allclose(a.angle_mean.numpy(), stacked.mean(axis=0), atol=1e-12)  # validation data are not used
    np.testing.assert_allclose(a.angle_std.numpy(), stacked.std(axis=0), atol=1e-12)
    assert not a.frozen and any(p.requires_grad for p in a.parameters())
    for bad in ([(np.zeros((10, 3)), FS)], [(np.full((60, 3), np.nan), FS)], [(np.zeros((60, 2)), FS)], [(np.zeros((60, 3)), 0.0)], []):
        with pytest.raises(ValueError):
            train_source_prior(bad, val, cfg, seed=0, max_epochs=1)
    with pytest.raises(ValueError):
        train_source_prior(train, [], cfg, seed=0, max_epochs=1)


# --------------------------------------------------------------------------------------------------------------------
# freezing and checkpoints
# --------------------------------------------------------------------------------------------------------------------
def test_freeze_stops_parameter_gradients_but_not_gradients_with_respect_to_the_input(var1_system):
    fresh = JointARPrior(PriorConfig(order=2, hidden=8, window_len=64))
    S = var1_system.test[:2].clone().requires_grad_(True)
    fresh.nll(S, FS)[0].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fresh.parameters())  # trainable before freeze
    assert not fresh.frozen
    fresh.zero_grad()
    assert fresh.freeze() is fresh and fresh.frozen
    assert all(not p.requires_grad for p in fresh.parameters())
    assert fresh.train(True).training is False  # a frozen prior cannot be switched back to training mode
    S2 = var1_system.test[:2].clone().requires_grad_(True)
    value, _ = fresh.nll(S2, FS)
    value.sum().backward()
    assert all(p.grad is None for p in fresh.parameters())
    assert S2.grad is not None and bool(torch.isfinite(S2.grad).all()) and float(S2.grad.abs().max()) > 0
    # never refit per candidate: many evaluations and backward passes leave the identity untouched
    prior = var1_system.prior
    before = prior.identity
    for _ in range(3):
        x = var1_system.test[:3].clone().requires_grad_(True)
        prior.nll(x, FS)[0].sum().backward()
    assert prior.identity == before


def test_checkpoint_round_trip_identity_and_tamper_detection(tmp_path, var1_system):
    prior = var1_system.prior
    path = tmp_path / "ckpt" / "prior.pt"
    identity = save_prior(path, prior, extra={"note": "unit-test", "train_seed": 0})
    assert isinstance(identity, str) and len(identity) == 64 and identity == prior.identity == prior_identity(prior)
    loaded = load_prior(path)
    assert isinstance(loaded, JointARPrior)  # the prior alone, not a tuple
    assert loaded.frozen and loaded.identity == identity and loaded.config == prior.config
    assert loaded.extra == {"note": "unit-test", "train_seed": 0}
    assert all(not p.requires_grad for p in loaded.parameters())
    value_a, _ = prior.nll(var1_system.test, FS)
    value_b, _ = loaded.nll(var1_system.test, FS)
    assert torch.equal(value_a, value_b)  # bit-identical NLL after the round trip
    assert not list(path.parent.glob("*.tmp"))  # atomic write leaves no temporary file
    # identity depends on weights, standardisation and config
    tweaked = copy.deepcopy(prior)
    with torch.no_grad():
        tweaked.net[0].bias[0] += 1e-9
    assert tweaked.identity != identity
    shifted = copy.deepcopy(prior)
    shifted.ctx_mean += 1e-6
    assert shifted.identity != identity
    assert JointARPrior(PriorConfig(order=2, hidden=33, window_len=128)).identity != identity
    # corrupted or non-frozen checkpoints are rejected
    payload = torch.load(path, weights_only=True)
    corrupt = dict(payload, state_dict={**payload["state_dict"], "net.0.bias": payload["state_dict"]["net.0.bias"] + 1e-3})
    torch.save(corrupt, tmp_path / "corrupt.pt")
    with pytest.raises(ValueError, match="corrupt"):
        load_prior(tmp_path / "corrupt.pt")
    torch.save(dict(payload, frozen=False), tmp_path / "unfrozen.pt")
    with pytest.raises(ValueError, match="frozen"):
        load_prior(tmp_path / "unfrozen.pt")
    torch.save(dict(payload, format="something_else"), tmp_path / "format.pt")
    with pytest.raises(ValueError, match="source-prior"):
        load_prior(tmp_path / "format.pt")
    torch.save(dict(payload, config={**payload["config"], "bogus": 1}), tmp_path / "config.pt")
    with pytest.raises(ValueError, match="Unknown"):
        load_prior(tmp_path / "config.pt")


# --------------------------------------------------------------------------------------------------------------------
# frame ranking
# --------------------------------------------------------------------------------------------------------------------
def test_true_frame_has_the_lowest_nll_on_an_axis_specific_system(axis_system):
    r = axis_system.report
    assert r["n_cases"] == 30 and r["n_true_invalid"] == 0
    for name in ("signed_permutations", "axis_permutations", "sign_flips", "haar_random", "perturb_0.05", "perturb_0.2"):
        assert r[name]["n_invalid_alternatives"] == 0 and r[name]["median_margin"] > 0
    assert r["haar_random"]["frac_true_lowest"] >= 0.9 and r["haar_random"]["auc"] >= 0.99
    assert r["axis_permutations"]["frac_true_lowest"] >= 0.9  # relabelling the axes is detected (chance: 1/21)
    assert r["signed_permutations"]["frac_true_lowest"] >= 0.8  # incl. sign flips: far above chance 1/24 = 0.04
    assert r["perturb_0.2"]["frac_true_lowest"] >= 0.9
    assert r["perturb_0.05"]["frac_true_lowest"] >= 0.8 and r["perturb_0.05"]["auc"] >= 0.95  # 2.9 degrees of frame error
    assert r["haar_random"]["median_margin"] > 10.0 and r["perturb_0.2"]["median_margin"] > r["perturb_0.05"]["median_margin"]
    assert r["sign_flips"]["frac_true_lowest"] >= 0.8  # offsets break the sign symmetry, so signs ARE identified here


def test_sign_flips_of_sign_symmetric_sources_are_not_identifiable_by_any_zero_mean_prior(symmetric_system):
    r = symmetric_system.report
    assert r["axis_permutations"]["frac_true_lowest"] >= 0.9 and r["haar_random"]["frac_true_lowest"] >= 0.9
    flips = r["sign_flips"]
    # the 3 diagonal G map theta -> (+-theta1, +-theta2, +-theta3) of a law that is symmetric under theta -> -theta:
    # the trained prior cannot prefer the truth: chance among the 4 equivalent frames is 1/4
    assert flips["frac_true_lowest"] <= 0.5 and abs(flips["median_margin"]) < 0.05
    assert 0.3 <= flips["auc"] <= 0.7
    assert symmetric_system.report["signed_permutations"]["frac_true_lowest"] <= 0.5  # reported honestly, not hidden


def test_axis_symmetric_prior_cannot_separate_signed_permuted_frames(axis_system):
    control = axis_symmetric_control(axis_system.train, axis_system.cases, order=8, n_random=12, seed=1)
    ranking, neural = control["ranking"], axis_system.report
    _report("axis-symmetric control (same cases)", ranking)
    assert control["column_permutation_gap"] < 1e-12  # NLL exactly invariant to permuting/flipping the source columns
    flips = ranking["sign_flips"]
    assert flips["auc"] == 0.5 and abs(flips["median_margin"]) < 1e-9  # exact ties: indistinguishable
    assert flips["frac_true_lowest"] == 0.0 and flips["frac_true_lowest_or_tied"] == 1.0
    # the only trace left is an O(0.1 nat) second-order Euler-angle artefact, hundreds of times below the axis-specific prior
    for name in ("axis_permutations", "haar_random"):
        assert 0 <= ranking[name]["median_margin"] < 1.0
        assert neural[name]["median_margin"] > 100 * ranking[name]["median_margin"]
    assert ranking["signed_permutations"]["frac_true_lowest"] == 0.0  # never strictly lowest against its tied sign flips
    assert neural["signed_permutations"]["frac_true_lowest"] >= 0.8  # the structured prior is what identifies the frame


def test_unseen_motion_robustness_chirps_are_finite_and_coarse_errors_still_ranked(axis_system):
    rng = np.random.default_rng(77)
    chirp_cases = make_cases(rng, lambda r: chirp_sources(r, offsets=OFFSETS), 30)
    report = validate_frame_ranking(axis_system.prior, chirp_cases, n_random=12, seed=1)
    _report("unseen motion: chirps scored by a prior trained on stochastic resonators", report)
    assert report["n_true_invalid"] == 0
    for name in ("signed_permutations", "axis_permutations", "sign_flips", "haar_random", "perturb_0.05", "perturb_0.2"):
        assert all(np.isfinite(report[name][k]) for k in ("frac_true_lowest", "auc", "median_margin", "mean_margin"))
        assert report[name]["n_invalid_alternatives"] == 0
    assert report["haar_random"]["frac_true_lowest"] >= 0.8 and report["axis_permutations"]["frac_true_lowest"] >= 0.8
    assert report["haar_random"]["median_margin"] > 0
    # honest expectation: fine (3 degree) errors of smooth deterministic motion are NOT reliably resolved out of distribution
    assert report["haar_random"]["median_margin"] < axis_system.report["haar_random"]["median_margin"]


def _band_chirps(rng, n: int = 600, fs: float = FS) -> np.ndarray:
    """Chirps sweeping +-30 % around each axis' sinusoid frequency (same amplitudes and 2.3x harmonic as the training)."""

    t = np.arange(n) / fs
    cols = []
    for amp, f in zip((0.9, 0.5, 0.3), (0.31, 0.83, 1.7)):
        f0, f1 = f * rng.uniform(0.7, 1.3), f * rng.uniform(0.7, 1.3)
        phase = lambda mult: 2 * np.pi * mult * (f0 * t + 0.5 * (f1 - f0) / t[-1] * t * t)  # noqa: E731
        p = rng.uniform(0, 2 * np.pi, 2)
        cols.append(amp * (np.sin(phase(1.0) + p[0]) + 0.35 * np.sin(phase(2.3) + p[1])) / 1.35)
    return np.stack(cols, axis=1)


def test_train_on_axis_specific_sinusoids_test_on_chirps():
    train = [(axis_specific_sources(600, FS, 1000 + i), FS) for i in range(100)]
    val = [(axis_specific_sources(600, FS, 5000 + i), FS) for i in range(20)]
    prior, history = train_source_prior(
        train, val, PriorConfig(order=8, hidden=32, window_len=96), seed=0, max_epochs=24, patience=6, steps_per_epoch=30
    )
    prior.freeze()
    rng = np.random.default_rng(3)
    seen = [
        (geo.mix_source_quat(geo.angles_to_quat(axis_specific_sources(600, FS, 9000 + i)), a), FS, a)
        for i, a in enumerate(geo.haar_so3(rng) for _ in range(30))
    ]
    chirps = make_cases(rng, _band_chirps, 30)
    in_dist = validate_frame_ranking(prior, seen, n_random=12, seed=1)
    unseen = validate_frame_ranking(prior, chirps, n_random=12, seed=1)
    _report("trained on sinusoids, same-family test", in_dist)
    _report("trained on sinusoids, UNSEEN chirp test", unseen)
    assert history["best_val_nll"] < history["initial_val_nll"] - 1.0
    for report in (in_dist, unseen):
        assert report["n_true_invalid"] == 0
        assert all(np.isfinite(report[k][m]) for k in ("haar_random", "perturb_0.05") for m in ("auc", "median_margin"))
    # coarse frame errors are still ranked correctly on unseen motion; sign flips of zero-mean sinusoids and 3-degree
    # errors are not (honest limits: reported above, only the former is asserted)
    assert unseen["haar_random"]["frac_true_lowest"] >= 0.9 and unseen["axis_permutations"]["frac_true_lowest"] >= 0.9
    assert unseen["perturb_0.2"]["frac_true_lowest"] >= 0.9
    assert unseen["haar_random"]["median_margin"] > 0.5 * in_dist["haar_random"]["median_margin"]


def test_ranking_report_is_deterministic_and_excludes_invalid_alternatives(axis_system):
    again = validate_frame_ranking(axis_system.prior, axis_system.cases[:5], n_random=6, seed=9)
    once_more = validate_frame_ranking(axis_system.prior, axis_system.cases[:5], n_random=6, seed=9)
    assert again == once_more
    assert again["signed_permutations"]["n_comparisons"] == 5 * 23 and again["haar_random"]["n_comparisons"] == 5 * 6
    assert again["axis_permutations"]["n_comparisons"] == 5 * 20 and again["sign_flips"]["n_comparisons"] == 5 * 3
    # a case whose observer never moves has an invalid true frame: it is counted, not scored
    still = (np.tile([1.0, 0.0, 0.0, 0.0], (300, 1)), FS, np.eye(3))
    report = validate_frame_ranking(axis_system.prior, [still, axis_system.cases[0]], n_random=4, seed=0)
    assert report["n_cases"] == 2 and report["n_true_invalid"] == 1 and report["haar_random"]["n_cases"] == 1


# --------------------------------------------------------------------------------------------------------------------
# prior inside the objective
# --------------------------------------------------------------------------------------------------------------------
def test_joint_prior_objective_ranks_the_true_frame_and_its_gradient_points_toward_it(axis_system):
    q_r, fs, a_true = axis_system.cases[3]
    scales = LossScales({"joint_prior": 10.0})
    objective = RSSObjective(q_r, fs, ObjectiveSpec("joint_prior", None, scales, axis_system.prior))
    frames = haar_frames_torch(20, torch.Generator().manual_seed(5))
    true_loss = float(objective(torch.as_tensor(a_true)))
    assert true_loss < float(objective(frames).min()) and objective.n_invalid() == 0
    assert true_loss < 0  # the scaled NLL keeps its (negative) sign: no clipping
    # local descent on the rotation vector from a 0.1 rad frame error recovers most of it (gradient flows to A)
    start = torch.as_tensor(geo.log_so3(geo.exp_so3(0.1 * np.array([0.6, -0.5, 0.62])) @ a_true))
    omega = start.clone().requires_grad_(True)
    optimiser = torch.optim.Adam([omega], lr=0.01)
    initial_error = geo.geodesic_distance(geo.exp_so3(start.numpy()), a_true)
    for _ in range(60):
        optimiser.zero_grad()
        objective.from_rotvec(omega).backward()
        optimiser.step()
    final_error = geo.geodesic_distance(geo.exp_so3(omega.detach().numpy()), a_true)
    print(f"\n[descent on joint prior] frame error {initial_error:.3f} -> {final_error:.3f} rad")
    assert final_error < 0.5 * initial_error
    # a constant-source candidate is penalised, not rewarded: the prior would otherwise score it very well
    flat = np.tile([1.0, 0.0, 0.0, 0.0], (300, 1))
    assert float(RSSObjective(flat, FS, ObjectiveSpec("joint_prior", None, scales, axis_system.prior))(np.eye(3))) == 10.0


def test_step_subsampling_is_deterministic_equal_for_every_candidate_and_consistent_with_the_full_nll():
    prior = _random_prior(order=4)
    rng = np.random.default_rng(0)
    t = np.arange(900) / FS
    S = torch.as_tensor(np.stack([0.5 * np.sin(2 * np.pi * (0.4 + 0.3 * k) * t + p) for k, p in enumerate((0.1, 0.9, 1.7))]))
    batch = torch.stack([S, S + 0.01 * torch.as_tensor(rng.standard_normal(S.shape))])
    full, ok = prior.nll(batch, FS)
    sub1, ok1 = prior.nll(batch, FS, max_steps=200)
    sub2, _ = prior.nll(batch, FS, max_steps=200)
    assert bool(ok.all()) and bool(ok1.all())
    torch.testing.assert_close(sub1, sub2)  # deterministic
    assert torch.all(torch.abs(sub1 - full) < 0.5 * torch.abs(full) + 1.0)  # a faithful estimate of the full-record value
    assert (sub1[1] - sub1[0]).sign() == (full[1] - full[0]).sign()  # preserves the ranking of candidates
    short, _ = prior.nll(S[:, :150], FS, max_steps=10_000)  # a cap above the record length means: use every step
    torch.testing.assert_close(short, prior.nll(S[:, :150], FS)[0])
    grad_input = batch.clone().requires_grad_(True)
    prior.nll(grad_input, FS, max_steps=200)[0].sum().backward()
    assert torch.isfinite(grad_input.grad).all()
