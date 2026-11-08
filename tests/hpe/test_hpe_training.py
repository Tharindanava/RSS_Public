"""Outer-loop training: BC targets, supervised selectors, PPO on a synthetic bandit, deterministic resume (design 10.x, 16)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import hpe_testutils  # noqa: F401
from rss_hpe.checkpoint import CheckpointError, load_checkpoint
from rss_hpe.config import ExperimentConfig
from rss_hpe.networks import PolicyModel, QualityScorer, config_features, CONFIG_FEATURE_DIM
from rss_hpe.portfolio import PortfolioEntry, default_portfolio
from rss_hpe.training import bc_targets, fit_ranker, ppo_update, train_quality_scorer, warm_start_portfolio, validity_matrix

ROOT = Path(__file__).resolve().parents[2]
CFG = ExperimentConfig.load(ROOT / "configs" / "hpe" / "smoke.yaml")
ENTRIES = tuple(PortfolioEntry(f"e{k}") for k in range(4))


def test_bc_targets_are_reward_weighted_and_restricted_to_valid_evaluated_entries():
    rewards = np.array([[1.0, 0.0, -1.0, np.nan], [0.5, 0.5, 0.5, 0.5], [np.nan, np.nan, np.nan, np.nan]])
    valid = np.array([[True, True, True, True], [True, True, False, True], [True, True, True, True]])
    w = bc_targets(rewards, valid, temperature=0.5)
    np.testing.assert_allclose(w.sum(1), [1.0, 1.0, 0.0])  # a case with nothing evaluated contributes nothing
    assert w[0, 3] == 0.0 and w[1, 2] == 0.0  # NaN and masked entries get no mass
    assert w[0, 0] > w[0, 1] > w[0, 2]
    np.testing.assert_allclose(w[1, [0, 1, 3]], 1 / 3)
    sharp = bc_targets(rewards, valid, temperature=1e-3)
    np.testing.assert_allclose(sharp[0], [1, 0, 0, 0], atol=1e-6)  # T -> 0 is the argmax (hard imitation of the best config)


def _synthetic(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 4, (n, 6)).astype(np.float32)
    best = np.clip(np.floor(x[:, 0]).astype(int), 0, 3)  # instance dependence: the best entry is a function of the context
    rewards = -np.abs(np.arange(4)[None, :] - best[:, None]).astype(float) + 0.1 * rng.standard_normal((n, 4))
    return x, rewards, best


def test_supervised_warm_start_and_ranker_learn_instance_dependent_choices():
    x, r, best = _synthetic(1500, 0)
    xv, rv, bv = _synthetic(500, 1)
    valid = np.ones((1500, 4), bool)
    torch.manual_seed(0)
    policy = PolicyModel(6, kind="portfolio", entries=ENTRIES, hidden=(32,), embed_dim=16)
    warm_start_portfolio(policy, x, r, valid, xv, rv, np.ones((500, 4), bool), temperature=0.3, epochs=60, lr=3e-3, seed=0)
    with torch.no_grad():
        logits = policy.actor.head(policy.actor.trunk(policy.embed(torch.as_tensor(xv))))
    assert (logits.argmax(1).numpy() == bv).mean() > 0.8
    ranker, hist = fit_ranker(x, r, xv, rv, epochs=60, lr=3e-3, seed=0)
    assert (ranker.select(xv, np.ones((500, 4), bool)) == bv).mean() > 0.8
    assert hist.best_epoch >= 0


def test_ppo_learns_a_synthetic_contextual_bandit_through_the_encoder():
    """No RSS involved: reward 1 for the context-dependent best arm. Exercises ratios, clipping, advantages and encoder gradients."""

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    gen = torch.Generator().manual_seed(0)
    policy = PolicyModel(6, kind="portfolio", entries=ENTRIES, hidden=(32,), embed_dim=16)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)
    valid = torch.ones(256, 4, dtype=torch.bool)
    means = []
    for update in range(60):
        x, _, best = _synthetic(256, 100 + update)
        xt = torch.as_tensor(x)
        with torch.no_grad():
            action = policy.actor.sample(policy.embed(xt), valid, gen)
            rewards = torch.as_tensor((action.idx.numpy() == best).astype(np.float32))
            adv = rewards - policy.value(xt)
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        stats = ppo_update(policy, optimizer, xt, action, rewards, adv, CFG, rng)
        assert np.isfinite(list(stats.values())).all()
        means.append(float(rewards.mean()))
    assert np.mean(means[:5]) < 0.4 and np.mean(means[-5:]) > 0.75  # from chance (0.25) to a context-aware policy


def test_ppo_first_minibatch_ratio_is_one_for_the_frozen_old_policy():
    torch.manual_seed(1)
    policy = PolicyModel(6, kind="portfolio", entries=ENTRIES, hidden=(16,), embed_dim=16)
    x = torch.as_tensor(_synthetic(64, 5)[0])
    with torch.no_grad():
        action = policy.actor.sample(policy.embed(x), torch.ones(64, 4, dtype=torch.bool), torch.Generator().manual_seed(2))
        ev, _ = policy.evaluate(x, action)
    torch.testing.assert_close(torch.exp(ev.logp - action.logp_old), torch.ones(64), atol=1e-6, rtol=1e-6)


def test_quality_scorer_learns_a_config_dependent_reward_and_never_touches_the_policy():
    torch.manual_seed(0)
    policy = PolicyModel(6, kind="portfolio", entries=ENTRIES, hidden=(16,), embed_dim=16)
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    configs = [e.to_config(__import__("rss_hpe.actions", fromlist=["CaseContext"]).CaseContext(1000, 100.0, (50, 100), True, False), work_units=4000) for e in default_portfolio()[:4]]
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(600):
        x = rng.standard_normal(6).astype(np.float32)
        k = int(rng.integers(0, 4))
        rows.append((x, config_features(configs[k], 1000), float(x[0] + (1.0 if k == 1 else -0.5 * k))))
    scorer = QualityScorer(embed_dim=16, members=3)
    report = train_quality_scorer(policy, scorer, rows[:450], rows[450:], epochs=40, lr=3e-3, seed=0)
    assert report["val_pearson"] > 0.8
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())  # the scorer is trained on detached embeddings


def test_validity_matrix_masks_prior_recipes_until_a_prior_exists():
    from rss_hpe.actions import CaseContext

    ctx = [CaseContext(1300, 100.0, (10, 25, 50, 100, 130, 200, 260), True, False)]
    none = validity_matrix(ctx, default_portfolio(), 4000, prior_loaded=False)
    some = validity_matrix(ctx, default_portfolio(), 4000, prior_loaded=True)
    assert some.sum() - none.sum() == 2  # exactly the two joint-prior entries


# ---- deterministic, resumable PPO on real (tiny) RSS runs ------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_env(tmp_path_factory):
    from rss_hpe.config import ExperimentConfig
    from rss_hpe.datastore import DatasetStore
    from rss_hpe.pipeline import RunPaths, stage_features
    from rss_hpe.simulator import SimulatorConfig, generate_dataset

    root = tmp_path_factory.mktemp("tiny")
    generate_dataset(SimulatorConfig(duration_range_s=(6.0, 8.0)), root / "data", 24, workers=1)
    d = CFG.to_dict()
    d["training"].update(rollout_size=6, minibatch_size=3, update_epochs=2, max_updates=3, validation_every=100, checkpoint_every=1, validation_cases=3)
    d["policy"].update(encoder_hidden=[16], embedding_dim=16)
    d["budget"]["work_units_per_case"] = 96
    d["source_prior"]["enabled"] = False
    cfg = ExperimentConfig.from_dict(d)
    store = DatasetStore(root / "data")
    paths = RunPaths(root / "run").ensure()
    stage_features(store, cfg, paths, 1, splits=("train", "val"), log=lambda *_: None)
    return cfg, store, root


def _train(cfg, store, root, name, **kwargs):
    from rss_hpe.experiments import stage_ppo
    from rss_hpe.pipeline import RunPaths

    paths = RunPaths(root / name).ensure()
    # share the features of the base run
    import shutil

    if not (paths.features / "stats.json").exists():
        shutil.rmtree(paths.features)
        shutil.copytree(root / "run" / "features", paths.features)
    return paths, stage_ppo(store, cfg, paths, workers=1, training_seed=0, init="random", log=lambda *_: None, **kwargs)


def test_interrupted_ppo_resumes_to_exactly_the_same_parameters_and_rejects_incompatible_schemas(tiny_env):
    cfg, store, root = tiny_env
    paths_a, state_a = _train(cfg, store, root, "straight", max_updates=3)
    paths_b, _ = _train(cfg, store, root, "interrupted", max_updates=2)
    paths_b, state_b = _train(cfg, store, root, "interrupted", max_updates=3, resume=True)
    assert state_a.update == state_b.update == 3 and state_a.total_runs == state_b.total_runs == 18
    ka = load_checkpoint(paths_a.ppo / "categorical_portfolio_seed0" / "ckpt_last.pt")
    kb = load_checkpoint(paths_b.ppo / "categorical_portfolio_seed0" / "ckpt_last.pt")
    for name, value in ka["model_state"].items():
        assert torch.equal(value, kb["model_state"][name]), name  # bit-identical after interrupt + resume
    assert ka["rng"]["torch_generator"].equal(kb["rng"]["torch_generator"])
    assert "optimizer_state" in kb and kb["ppo_state"]["update"] == 3
    with pytest.raises(CheckpointError):
        load_checkpoint(paths_b.ppo / "categorical_portfolio_seed0" / "ckpt_last.pt", expect={"feature_schema_hash": "deadbeef"})
    with pytest.raises(CheckpointError):
        load_checkpoint(paths_b.ppo / "categorical_portfolio_seed0" / "ckpt_last.pt", expect={"action_schema_hash": "other"})


def _hybrid_setup(recipes=("legacy_corr", "psd_prior", "ng_corr", "hsic", "lagged_corr")):
    from rss_hpe.actions import ActionSchema, CaseContext
    from rss_hpe.preprocessing.ssa import window_menu

    schema = ActionSchema(recipes=recipes, optimizers=("pso", "de", "adam", "lbfgs"))
    policy = PolicyModel(6, kind="hybrid", schema=schema, hidden=(32,), embed_dim=16)
    ctx = CaseContext(1300, 100.0, tuple(window_menu(1300, 100.0)), True, False)
    return schema, policy, ctx


def test_every_portfolio_entry_is_representable_as_a_hybrid_action_and_decodes_back():
    from rss_hpe.actions import OPTIMIZER_SPECS, decode_action, encode_config_action
    from rss_hpe.portfolio import extended_portfolio

    torch.manual_seed(0)
    schema, policy, ctx = _hybrid_setup(recipes=("legacy_corr", "lagged_corr", "ng_corr", "psd_prior", "hsic", "joint_prior", "joint_prior_smooth"))
    n_ok = 0
    for entry in extended_portfolio():
        cfg = entry.to_config(ctx, work_units=4000)
        assert cfg is not None
        batch = encode_config_action(policy.actor, cfg, ctx, prior_loaded=True)
        back = decode_action(batch, 0, schema, ctx)
        assert (back.optimizer, back.loss_recipe, back.restarts, back.ssa.canonical()) == (cfg.optimizer, cfg.loss_recipe, cfg.restarts, cfg.ssa.canonical()), entry.name
        spec = OPTIMIZER_SPECS[cfg.optimizer]
        for p in spec.categorical:
            if p.name != "restarts":
                assert back.optimizer_params[p.name] == cfg.optimizer_params[p.name]
        for p in spec.continuous:  # continuous values survive the logit/sigmoid round trip (edges are clamped)
            assert back.optimizer_params[p.name] == pytest.approx(cfg.optimizer_params[p.name], rel=0.02, abs=0.02 * (p.hi - p.lo))
        assert back.omega0 == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
        with torch.no_grad():
            ev = policy.actor.evaluate(torch.randn(1, 16), batch)
        assert torch.isfinite(ev.logp).all()  # the stored masks admit the stored choices
        n_ok += 1
    assert n_ok == 23
    with pytest.raises(ValueError):  # an unrepresentable configuration is refused, never silently mangled
        bad = extended_portfolio()[0].to_config(ctx, work_units=4000)
        from dataclasses import replace as _r

        encode_config_action(policy.actor, _r(bad, optimizer_params={**bad.optimizer_params, "particles": 33}), ctx, prior_loaded=True)


def test_bank_distillation_teaches_the_hybrid_policy_which_entry_to_choose():
    from rss_hpe.actions import decode_action
    from rss_hpe.portfolio import extended_portfolio
    from rss_hpe.training import warm_start_hybrid_from_bank

    torch.manual_seed(0)
    schema, policy, ctx = _hybrid_setup()
    names = ("pso_legacy_corr", "pso_psd_prior", "lbfgs4_psd_prior", "de32_legacy_corr")
    entries = [e for e in extended_portfolio() if e.name in names]
    rng = np.random.default_rng(0)

    def make(n, seed):
        r = np.random.default_rng(seed)
        x = r.standard_normal((n, 6)).astype(np.float32)
        best = (x[:, 0] > 0).astype(int) * 2  # entry 0 or 2, decided by the context
        rewards = -np.abs(np.arange(4)[None, :] - best[:, None]) + 0.05 * r.standard_normal((n, 4))
        return x, rewards, best

    x, rewards, best = make(800, 1)
    xv, rv, bv = make(300, 2)
    valid = np.ones((800, 4), bool)
    history = warm_start_hybrid_from_bank(
        policy, x, [ctx] * 800, rewards, valid, xv, [ctx] * 300, rv, np.ones((300, 4), bool), entries, work_units=4000, prior_loaded=False,
        temperature=0.3, epochs=60, lr=3e-3, seed=0,
    )
    assert history.val_loss[history.best_epoch] < history.val_loss[0]  # generalises: validation likelihood improved, not memorised
    with torch.no_grad():
        action = policy.actor.sample(policy.embed(torch.as_tensor(xv)), [ctx] * 300, torch.Generator().manual_seed(0), prior_loaded=False, deterministic=True)
    chosen = [decode_action(action, i, schema, ctx) for i in range(300)]
    target = [entries[b] for b in bv]
    hit = np.mean([(c.optimizer, c.loss_recipe) == (t.optimizer, t.recipe) for c, t in zip(chosen, target)])
    assert hit > 0.8  # chance is 0.25: the distilled hybrid policy picks the rewarded configuration for each context
    assert np.mean([abs(sum(c.omega0)) < 0.5 for c in chosen]) > 0.9  # omega0 latents were pulled to the entries' identity start
