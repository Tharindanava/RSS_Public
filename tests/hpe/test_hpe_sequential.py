"""Optional sequential controller: observable-only state, observable incumbent rule, masks, truth isolation (design 12)."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

import hpe_testutils  # noqa: F401
from rss_hpe import geometry as geo
from rss_hpe.actions import CaseContext
from rss_hpe.config import ExperimentConfig
from rss_hpe.portfolio import default_portfolio
from rss_hpe.sequential import (
    OBSERVABLE_ROW_KEYS,
    Attempt,
    SequentialConfig,
    SequentialPolicy,
    action_validity,
    consensus_incumbent,
    episode_result,
    extras_vector,
    finish_episodes,
    run_episodes,
    sequential_ppo_update,
)

ROOT = Path(__file__).resolve().parents[2]
CFG = ExperimentConfig.load(ROOT / "configs" / "hpe" / "smoke.yaml")
ENTRIES = default_portfolio()


def row(entry, omega, *, reward=0.0, ok=True, objective=0.1, units=100.0, ssa=False, **truth_fields):
    return {
        "status": "success" if ok else "invalid", "c_work_units": units, "c_forward_evals": units, "diag_objective": objective, "diag_n_invalid": 2,
        "diag_omega_hat": list(omega), "entry_idx": entry, "config": {"ssa": {"enabled": ssa}}, "reward": reward, **truth_fields,
    }


def test_state_is_built_from_observable_keys_only():
    assert not any(k == "reward" or k.startswith(("m_", "e_")) for k in OBSERVABLE_ROW_KEYS)
    base = [row(0, (0.1, 0.0, 0.0), reward=1.0, m_rmse_mean=0.01, e_total=0.0), row(3, (0.12, 0.0, 0.0), reward=2.0, m_frame_geodesic_deg=1.0)]
    perturbed = [row(0, (0.1, 0.0, 0.0), reward=-6.0, m_rmse_mean=9.0, e_total=99.0), row(3, (0.12, 0.0, 0.0), reward=-6.0, m_frame_geodesic_deg=170.0)]
    a = extras_vector([Attempt.from_row(r) for r in base], 0.5, len(ENTRIES), 3)
    b = extras_vector([Attempt.from_row(r) for r in perturbed], 0.5, len(ENTRIES), 3)
    np.testing.assert_array_equal(a, b)  # changing every truth-derived field leaves the state identical
    assert a.shape == (3 + 1 + 3 * (len(ENTRIES) + 5),)


def test_consensus_incumbent_is_observable_and_ignores_failed_attempts_and_loss_values():
    near = [row(0, (0.30, 0.0, 0.0), objective=5.0), row(1, (0.31, 0.0, 0.0), objective=7.0), row(2, (1.9, -1.0, 0.5), objective=0.0001)]
    attempts = [Attempt.from_row(r) for r in near]
    assert consensus_incumbent(attempts) in (0, 1)  # the outlier wins on raw loss value, but not on consensus
    failed = [Attempt.from_row(row(0, (0, 0, 0), ok=False)), Attempt.from_row(row(1, (0.2, 0, 0))), Attempt.from_row(row(2, (0.21, 0, 0)))]
    assert consensus_incumbent(failed) in (1, 2)
    assert consensus_incumbent([Attempt.from_row(row(0, (0, 0, 0), ok=False))]) == 0
    two = [Attempt.from_row(row(0, (0.1, 0, 0))), Attempt.from_row(row(1, (1.0, 0, 0)))]
    assert consensus_incumbent(two) == 0  # earliest wins without a tie-break
    assert consensus_incumbent(two, tiebreak=[0.1, 0.9]) == 1  # a frozen observable scorer can break the tie


def test_action_validity_stop_only_after_an_attempt_and_no_repeats():
    ctx = [CaseContext(1300, 100.0, (10, 25, 50, 100, 130, 200, 260), True, False)] * 2
    tried = [Attempt.from_row(row(0, (0, 0, 0)))]
    valid = action_validity(ctx, ENTRIES, [[], tried], 1333, prior_loaded=False).numpy()
    assert not valid[0, len(ENTRIES)] and valid[1, len(ENTRIES)]  # STOP is illegal before the first attempt
    assert valid[0, 0] and not valid[1, 0]  # an entry already tried is masked
    names = [e.name for e in ENTRIES]
    assert not valid[0, names.index("pso_joint_prior")]  # prior recipes masked without a frozen prior


def test_episode_result_returns_the_private_reward_of_the_observable_incumbent_minus_cost():
    rows = [row(0, (0.30, 0, 0), reward=1.0, units=100), row(1, (0.31, 0, 0), reward=3.0, units=100), row(2, (1.9, 0, 0), reward=-1.0, units=100)]
    attempts = [Attempt.from_row(r) for r in rows]
    out = episode_result(attempts, rows, SequentialConfig(cost_weight=0.5, cost_ref=300.0), total_units=300)
    assert out["chosen"] in (0.0, 1.0) and out["work_units"] == 300.0
    assert out["reward"] == pytest.approx(rows[int(out["chosen"])]["reward"] - 0.5 * 1.0)
    first = episode_result(attempts, rows, SequentialConfig(incumbent_rule="first"), 300)
    assert first["chosen"] == 0.0
    with pytest.raises(ValueError):
        SequentialConfig(max_attempts=4)


def test_policy_update_runs_and_learns_to_prefer_the_rewarded_entry():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    gen = torch.Generator().manual_seed(0)
    n_e = len(ENTRIES)
    policy = SequentialPolicy(8, n_e, 3, hidden=(16,), embed_dim=16)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)
    valid = torch.ones(128, n_e + 1, dtype=torch.bool)
    valid[:, n_e] = False  # first step: no STOP
    hist = []
    for _ in range(50):
        x = torch.randn(128, 8)
        extras = torch.zeros(128, policy.extras_dim)
        action, logp, value = policy.sample(x, extras, valid, gen)
        returns = (action == 5).float().numpy()  # entry 5 is the best first attempt
        trans = [{"x": x[i].numpy(), "extras": extras[i].numpy(), "valid": valid[i].numpy(), "action": int(action[i]), "logp": float(logp[i]), "value": float(value[i])} for i in range(128)]
        sequential_ppo_update(policy, optimizer, trans, returns, CFG, rng)
        hist.append(float(returns.mean()))
    assert hist[0] < 0.2 and np.mean(hist[-5:]) > 0.9  # from the (near-uniform) initial policy to the rewarded entry


def test_episodes_run_on_real_rss_with_a_split_budget_and_the_state_never_sees_truth(tmp_path):
    from rss_hpe.datastore import DatasetStore
    from rss_hpe.pipeline import RunPaths, load_stats, load_table, make_identity, stage_features, worker_spec
    from rss_hpe.simulator import SimulatorConfig, generate_dataset

    generate_dataset(SimulatorConfig(duration_range_s=(6.0, 8.0)), tmp_path / "a", 20, workers=1)
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    rng = np.random.default_rng(1)
    for f in (tmp_path / "b" / "truth").glob("*.npz"):  # same observers, completely different truth
        with np.load(f, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        data["theta_s"] = rng.uniform(-1, 1, data["theta_s"].shape)
        np.savez_compressed(f, **data)
    cfg = ExperimentConfig.from_dict({**CFG.to_dict(), "source_prior": {**CFG.to_dict()["source_prior"], "enabled": False}})
    outs = {}
    for name in ("a", "b"):
        store = DatasetStore(tmp_path / name)
        paths = RunPaths(tmp_path / f"run_{name}").ensure()
        stage_features(store, cfg, paths, 1, splits=("train",), log=lambda *_: None)
        table = load_table(paths, "train", load_stats(paths, cfg))
        ids = store.case_ids("train", support="supported")[:4]
        x, contexts = table.rows(ids)
        torch.manual_seed(0)
        policy = SequentialPolicy(x.shape[1], len(ENTRIES), 2, hidden=(16,), embed_dim=16)
        seq = SequentialConfig(max_attempts=2)
        batch = run_episodes(policy, x, contexts, ids, ENTRIES, seq, store=store, spec=worker_spec(store, cfg, paths), identity=make_identity(cfg, paths), total_work_units=192,
                             prior_loaded=False, workers=1, generator=torch.Generator().manual_seed(4), deterministic=False, base_seed=9, tag="seq")
        outs[name] = (batch, finish_episodes(batch, seq, 192))
    a, b = outs["a"][0], outs["b"][0]
    assert [t["action"] for t in a["transitions"]] == [t["action"] for t in b["transitions"]]  # actions never depended on truth
    for ea, eb in zip(a["attempts"], b["attempts"]):
        assert [x_.entry_idx for x_ in ea] == [x_.entry_idx for x_ in eb]
        for xa, xb in zip(ea, eb):
            np.testing.assert_array_equal(xa.omega_hat, xb.omega_hat)
    for tr in a["transitions"]:
        assert tr["extras"].shape == (2 + 1 + 2 * (len(ENTRIES) + 5),)
    results_a, results_b = outs["a"][1], outs["b"][1]
    assert any(ra["reward"] != rb["reward"] for ra, rb in zip(results_a, results_b))  # only the private reward differs
    for ep, res in zip(a["attempts"], results_a):
        assert len({at.entry_idx for at in ep}) == len(ep)  # no entry is repeated within an episode
        assert res["work_units"] <= 192 + 1e-9 and len(ep) <= 2  # fixed overall budget, split per attempt
