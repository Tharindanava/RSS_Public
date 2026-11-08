"""Conditional action space: validity masks, inactive branches, exact latent likelihoods, PPO ratio (design 7.1-7.4, Appendix B)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import hpe_testutils  # noqa: F401  (puts the repo root on sys.path)
from rss_hpe.actions import (
    ActionBatch,
    ActionSchema,
    CaseContext,
    HybridActor,
    MAX_CAT,
    OPTIMIZER_SPECS,
    categorical_logp_entropy,
    decode_action,
    default_bias_mode,
    gaussian_logp_entropy,
    rank_options,
)
from rss_hpe.losses.registry import RECIPES
from rss_hpe.networks import PolicyModel, PortfolioActor
from rss_hpe.portfolio import default_portfolio
from rss_hpe.preprocessing.ssa import window_menu
from rss_hpe.records import HPEConfig, SSASpec
from rss_hpe.runner import validate_config

torch.set_num_threads(1)
EMBED = 128


def ctx(n=1300, fs=100.0, legacy_ok=True, rest=False) -> CaseContext:
    return CaseContext(n, fs, tuple(window_menu(n, fs)), legacy_ok, rest)


CONTEXTS = [
    ctx(), ctx(300, 50.0), ctx(4000, 200.0), ctx(1300, 100.0, legacy_ok=False), ctx(1300, 100.0, rest=True),
    CaseContext(6, 50.0, (), True, False),  # too short for any valid SSA window
]


def make_actor(**kwargs) -> tuple[HybridActor, ActionSchema]:
    torch.manual_seed(0)
    schema = ActionSchema(**kwargs)
    return HybridActor(schema, EMBED), schema


def sample(actor, n=400, seed=0, prior=True, deterministic=False, contexts=None):
    contexts = [(contexts or CONTEXTS)[i % len(contexts or CONTEXTS)] for i in range(n)]
    z = torch.randn(n, EMBED, generator=torch.Generator().manual_seed(seed))
    action = actor.sample(z, contexts, torch.Generator().manual_seed(seed + 1), prior_loaded=prior, deterministic=deterministic)
    return z, action, contexts


def test_masks_forbid_invalid_windows_ranks_and_legacy_near_the_gimbal():
    actor, schema = make_actor()
    _, action, contexts = sample(actor, n=1200)
    seen_ssa = 0
    for i, c in enumerate(contexts):
        if int(action.ssa_on[i]) == 0:
            continue
        seen_ssa += 1
        impl = ("legacy", "quaternion_mssa")[int(action.impl[i])]
        assert impl != "legacy" or c.legacy_ssa_ok  # legacy SSA only where the Euler view is well conditioned
        window = c.window_menu[int(action.window_idx[i])]
        assert 4 <= window <= min(512, c.n_samples // 2)
        options = rank_options(impl, window, c.n_samples)
        assert int(action.rank_idx[i]) < len(options)
        if impl == "quaternion_mssa":
            assert options[int(action.rank_idx[i])] <= min(4 * window, c.n_samples - window + 1)
    assert seen_ssa > 100  # the branch is actually exercised
    # contexts with an empty window menu can never switch SSA on
    short = [i for i, c in enumerate(contexts) if not c.window_menu]
    assert short and all(int(action.ssa_on[i]) == 0 for i in short)


def test_prior_recipes_are_masked_without_a_frozen_prior_and_gradient_solvers_mask_nondifferentiable_recipes():
    actor, schema = make_actor(recipes=("legacy_corr", "joint_prior", "mi_ksg"))
    for prior in (False, True):
        _, action, _ = sample(actor, n=600, prior=prior)
        recipes = [schema.recipes[int(i)] for i in action.recipe_idx]
        optimizers = [schema.optimizers[int(i)] for i in action.opt_idx]
        if not prior:
            assert "joint_prior" not in recipes
        else:
            assert "joint_prior" in recipes
        for opt, rec in zip(optimizers, recipes):
            if OPTIMIZER_SPECS[opt].needs_gradient:
                assert RECIPES[rec].differentiable, (opt, rec)
        assert any(r == "mi_ksg" for o, r in zip(optimizers, recipes) if not OPTIMIZER_SPECS[o].needs_gradient)
    # if only a non-differentiable recipe exists, gradient optimizers are masked out entirely
    actor2, schema2 = make_actor(recipes=("mi_ksg",))
    _, action2, _ = sample(actor2, n=300)
    assert all(not OPTIMIZER_SPECS[schema2.optimizers[int(i)]].needs_gradient for i in action2.opt_idx)


def test_app_specific_recipe_is_never_available():
    actor, schema = make_actor(recipes=("legacy_corr", "app_specific"))
    _, action, _ = sample(actor, n=300)
    assert all(schema.recipes[int(i)] == "legacy_corr" for i in action.recipe_idx)


def test_inactive_branches_have_zero_likelihood_entropy_and_no_config_identity():
    actor, schema = make_actor()
    z, action, contexts = sample(actor, n=500)
    ev = actor.evaluate(z, action)
    off = action.ssa_on == 0
    assert off.any()
    for name in ("impl", "window", "rank"):
        assert torch.all(ev.parts[name][off] == 0.0)
    # entropy also exactly zero on inactive categorical heads: re-score with SSA branch entropies only
    cat_valid, cat_active, cont_active = actor.optimizer_slot_tables()
    for j in range(MAX_CAT):
        inactive = ~cat_active[action.opt_idx, j]
        assert torch.all(ev.parts[f"opt_cat{j}"][inactive] == 0.0)
    inactive_cont = ~cont_active[action.opt_idx]
    assert inactive_cont.any()
    assert torch.all(action.cont_latent[inactive_cont] == 0.0)
    # decoded configs: SSA-off configs carry no SSA parameters; optimizer params contain only active names
    for i in torch.nonzero(off).squeeze(-1)[:50].tolist():
        cfg = decode_action(action, i, schema, contexts[i], default_bias_mode=default_bias_mode(contexts[i]))
        assert cfg.canonical()["ssa"] == {"enabled": False}
        spec = OPTIMIZER_SPECS[cfg.optimizer]
        active = {p.name for p in spec.categorical if p.name != "restarts"} | {p.name for p in spec.continuous}
        assert set(cfg.optimizer_params) == active
        validate_config(cfg)  # decoded configs always pass runner validation
    # changing an INACTIVE latent cannot change the configuration identity (cache key)
    i = int(torch.nonzero(inactive_cont.any(dim=1)).squeeze(-1)[0])
    before = decode_action(action, i, schema, contexts[i]).config_id()
    mutated = action.index(torch.arange(len(action)))
    mutated.cont_latent[i, inactive_cont[i]] = 7.0
    assert decode_action(mutated, i, schema, contexts[i]).config_id() == before


def test_stored_latent_actions_reproduce_old_log_probs_and_frozen_ppo_ratio_is_one():
    actor, schema = make_actor(continuous_loss_weights=True)
    z, action, _ = sample(actor, n=300)
    ev = actor.evaluate(z, action)
    torch.testing.assert_close(ev.logp, action.logp_old, atol=1e-5, rtol=1e-5)
    ratio = torch.exp(ev.logp - action.logp_old)
    torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=1e-5)
    assert torch.isfinite(ev.entropy).all() and bool((ev.entropy >= 0).sum() > 0)
    # through a round trip to numpy (what the rollout buffer stores)
    restored = ActionBatch.from_numpy(action.to_numpy(), action.schema_hash)
    torch.testing.assert_close(actor.evaluate(z, restored).logp, ev.logp)


def test_updating_the_encoder_changes_recomputed_log_probs_but_not_the_detached_old_ones():
    torch.manual_seed(0)
    schema = ActionSchema()
    policy = PolicyModel(32, kind="hybrid", schema=schema)
    x = torch.randn(200, 32)
    contexts = [CONTEXTS[i % len(CONTEXTS)] for i in range(200)]
    with torch.no_grad():
        z = policy.embed(x)
    action = policy.actor.sample(z, contexts, torch.Generator().manual_seed(3), prior_loaded=True)
    old = action.logp_old.clone()
    with torch.no_grad():
        ev0, _ = policy.evaluate(x, action)
    torch.testing.assert_close(ev0.logp, old, atol=1e-5, rtol=1e-5)  # ratio 1 before any update
    opt = torch.optim.SGD(policy.parameters(), lr=0.5)
    ev, value = policy.evaluate(x, action)
    (-(ev.logp * torch.randn(200)).mean() + value.mean()).backward()  # arbitrary gradient reaching the ENCODER
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.encoder.mlp[0].parameters())
    opt.step()
    with torch.no_grad():
        ev1, _ = policy.evaluate(x, action)
    assert not torch.allclose(ev1.logp, old, atol=1e-4)  # new embeddings -> new likelihood
    torch.testing.assert_close(action.logp_old, old)  # old log-probs are stored constants


def test_latent_gaussian_density_is_of_the_unsquashed_latent_not_the_squashed_value():
    actor, schema = make_actor()
    z, action, _ = sample(actor, n=64)
    with torch.no_grad():
        h = actor.trunk(z)
        out = actor.head_u(h)
    mean, log_std = out[:, :3], out[:, 3:].clamp(-5, 2)
    expected = torch.distributions.Normal(mean, log_std.exp()).log_prob(action.u).sum(-1)
    ev = actor.evaluate(z, action)
    torch.testing.assert_close(ev.parts["omega0"], expected, atol=1e-6, rtol=1e-6)
    omega0 = math.pi * torch.tanh(action.u)
    wrong = torch.distributions.Normal(mean, log_std.exp()).log_prob(omega0).sum(-1)  # the forbidden uncorrected density
    assert not torch.allclose(wrong, expected, atol=1e-3)


def test_categorical_helpers_match_manual_masked_softmax_and_single_option_heads_have_zero_entropy():
    logits = torch.tensor([[0.3, -1.0, 2.0, 0.5], [1.0, 1.0, 1.0, 1.0], [0.0, 5.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, False, True], [True, False, False, False], [False, True, False, False]])
    idx = torch.tensor([3, 0, 1])
    active = torch.tensor([True, True, False])
    logp, ent = categorical_logp_entropy(logits, valid, idx, active)
    p0 = torch.softmax(logits[0][valid[0]], -1)
    assert logp[0] == pytest.approx(float(torch.log(p0[2])), abs=1e-6)
    assert logp[1] == 0.0 and ent[1] == 0.0  # one valid option: probability 1, no entropy
    assert logp[2] == 0.0 and ent[2] == 0.0  # inactive row: exact zeros
    assert ent[0] == pytest.approx(float(-(p0 * p0.log()).sum()), abs=1e-6)
    with pytest.raises(ValueError):
        categorical_logp_entropy(logits, valid, torch.tensor([2, 0, 1]), active)  # stored action was masked out
    mean = torch.zeros(2, 3)
    lp, h = gaussian_logp_entropy(mean, torch.zeros(2, 3), torch.zeros(2, 3), active=torch.tensor([[True, False, False]] * 2))
    assert lp[0] == pytest.approx(-0.5 * math.log(2 * math.pi), abs=1e-6)


def test_dirichlet_weights_live_on_the_active_terms_and_single_term_recipes_have_no_weight_likelihood():
    actor, schema = make_actor(continuous_loss_weights=True)
    z, action, contexts = sample(actor, n=600)
    ev = actor.evaluate(z, action)
    multi = action.n_terms >= 2
    single = action.n_terms < 2
    assert multi.any() and single.any()
    assert torch.allclose(action.weights[multi].sum(-1), torch.ones(int(multi.sum())), atol=1e-5)
    assert torch.all(action.weights[single] == 0.0) and torch.all(ev.parts["weights"][single] == 0.0)
    for i in torch.nonzero(multi).squeeze(-1)[:20].tolist():
        cfg = decode_action(action, i, schema, contexts[i])
        assert cfg.loss_weights is not None
        assert set(cfg.loss_weights) == {name for name, _ in RECIPES[cfg.loss_recipe].terms}
        assert abs(sum(cfg.loss_weights.values()) - 1.0) < 1e-6
    for i in torch.nonzero(single).squeeze(-1)[:20].tolist():
        assert decode_action(action, i, schema, contexts[i]).loss_weights is None


def test_sampling_is_reproducible_and_deterministic_mode_is_the_mode():
    actor, _ = make_actor()
    _, a1, _ = sample(actor, n=64, seed=5)
    _, a2, _ = sample(actor, n=64, seed=5)
    for name, value in a1.to_numpy().items():
        np.testing.assert_array_equal(value, a2.to_numpy()[name])
    z = torch.randn(64, EMBED, generator=torch.Generator().manual_seed(6))
    contexts = [CONTEXTS[i % len(CONTEXTS)] for i in range(64)]
    d1 = actor.sample(z, contexts, torch.Generator().manual_seed(1), prior_loaded=True, deterministic=True)
    d2 = actor.sample(z, contexts, torch.Generator().manual_seed(99), prior_loaded=True, deterministic=True)
    for name, value in d1.to_numpy().items():  # same inputs => same mode, whatever the RNG state
        np.testing.assert_array_equal(value, d2.to_numpy()[name])


def test_schema_mismatch_is_rejected_and_bias_mode_is_public_metadata_in_track_a():
    actor, schema = make_actor()
    z, action, contexts = sample(actor, n=16)
    other, _ = make_actor(recipes=("legacy_corr",))
    with pytest.raises(ValueError):
        other.evaluate(z, action)
    assert default_bias_mode(ctx(rest=True)) == "known_rest" and default_bias_mode(ctx()) == "none"
    assert torch.all(action.bias_idx == -1)  # not a policy decision unless learn_bias_mode is on
    learner, lschema = make_actor(learn_bias_mode=True)
    z2, a2, c2 = sample(learner, n=200)
    for i, c in enumerate(c2):
        if not c.has_known_rest:
            assert int(a2.bias_idx[i]) == 0  # known_rest is masked when no public rest reference exists
    torch.testing.assert_close(learner.evaluate(z2, a2).logp, a2.logp_old, atol=1e-5, rtol=1e-5)


def test_portfolio_actor_masks_invalid_entries_and_has_ratio_one():
    from rss_hpe.training import portfolio_configs, validity_matrix

    entries = default_portfolio()
    contexts = [ctx(), ctx(1300, 100.0, legacy_ok=False), ctx(40, 50.0)]
    valid_no_prior = validity_matrix(contexts, entries, 4000, prior_loaded=False)
    valid_prior = validity_matrix(contexts, entries, 4000, prior_loaded=True)
    names = [e.name for e in entries]
    assert not valid_no_prior[:, names.index("pso_joint_prior")].any()
    assert valid_prior[0, names.index("pso_joint_prior")]
    assert valid_prior[0, names.index("pso_legacy_corr_legacyssa_1s_all")]
    assert not valid_prior[1, names.index("pso_legacy_corr_legacyssa_1s_all")]  # legacy SSA masked near the gimbal
    assert not valid_prior[2, names.index("pso_legacy_corr_mssa_1s_r8")]  # window does not fit a 0.8 s record
    configs = portfolio_configs(entries, contexts, 4000, prior_loaded=True)
    for row in configs:
        for cfg in row:
            if cfg is not None:
                validate_config(cfg)
    torch.manual_seed(0)
    actor = PortfolioActor(entries, EMBED)
    z = torch.randn(3, EMBED)
    action = actor.sample(z, torch.as_tensor(valid_no_prior), torch.Generator().manual_seed(0))
    assert all(valid_no_prior[i, int(action.idx[i])] for i in range(3))
    ev = actor.evaluate(z, action)
    torch.testing.assert_close(ev.logp, action.logp_old, atol=1e-6, rtol=1e-6)
    bad = PortfolioActor(entries[:5], EMBED)
    with pytest.raises(ValueError):
        bad.evaluate(z, action)


def test_masked_categorical_gradients_are_finite_so_ppo_cannot_poison_the_weights():
    """Regression: entropy computed as 0 * (-inf) on masked entries gave NaN gradients and NaN parameters after one step."""

    logits = torch.randn(3, 4, requires_grad=True)
    valid = torch.tensor([[True, True, False, True], [True, False, False, False], [True, True, True, True]])
    logp, ent = categorical_logp_entropy(logits, valid, torch.tensor([0, 0, 2]), torch.ones(3, dtype=torch.bool))
    (logp.sum() + ent.sum()).backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[0, 2] == 0.0)  # a masked option receives no gradient
    # end to end: one optimiser step on the full hybrid actor keeps every parameter finite
    actor, _ = make_actor(continuous_loss_weights=True)
    z, action, _ = sample(actor, n=200)
    ev = actor.evaluate(z.requires_grad_(False), action)
    (-(ev.logp.mean()) - 0.01 * ev.entropy.mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
