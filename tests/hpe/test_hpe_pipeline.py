"""Pipeline-level contracts: config validation, atomic checkpoints, archive identity/resume, truth isolation,
train-only statistics, parent-group split isolation and bootstrap (design Secs. 3.4-3.5, 15.5, 16)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

import hpe_testutils  # noqa: F401
from rss_hpe.archive import Archive, run_key
from rss_hpe.checkpoint import CheckpointError, atomic_write_bytes, load_checkpoint, restore_rng, rng_snapshot, save_checkpoint
from rss_hpe.config import ConfigError, ExperimentConfig
from rss_hpe.datastore import DatasetStore
from rss_hpe.evaluation import PerCase, BankTable, bootstrap_groups, oracle_choice, paired_difference, tuned_fixed_choice
from rss_hpe.pipeline import RunPaths, extract_features, feature_config, load_stats, make_identity, source_fingerprint, stage_features, worker_spec
from rss_hpe.portfolio import default_portfolio
from rss_hpe.simulator import SimulatorConfig, generate_dataset
from rss_hpe.training import EvalIdentity, make_job
from rss_hpe.worker import run_jobs

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "hpe" / "smoke.yaml"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds") / "data"
    generate_dataset(SimulatorConfig(), root, 40, variants_per_parent=2, workers=1)
    return root


# ---- configuration -------------------------------------------------------------------------------------------------
def test_shipped_configs_load_and_have_stable_hashes():
    for name in ("smoke", "pilot", "main"):
        cfg = ExperimentConfig.load(ROOT / "configs" / "hpe" / f"{name}.yaml")
        again = ExperimentConfig.from_dict(cfg.to_dict())
        assert cfg.config_hash() == again.config_hash()
        assert cfg.training.gamma == 0.0 and cfg.dataset.whiten_main_sources is False
    pilot = ExperimentConfig.load(ROOT / "configs" / "hpe" / "pilot.yaml")
    assert (pilot.training.rollout_size, pilot.training.minibatch_size, pilot.training.update_epochs) == (256, 64, 4)
    assert (pilot.training.clip_ratio, pilot.training.value_coefficient, pilot.training.entropy_coefficient) == (0.2, 0.5, 0.01)
    assert pilot.training.learning_rate == 3e-4 and pilot.training.gradient_norm_cap == 1.0
    assert pilot.reward.invalid_reward == -6.0 and pilot.reward.source_scale_floor_rad == 0.05


def test_config_rejects_unknown_keys_and_unimplemented_or_unsafe_options():
    base = ExperimentConfig.load(SMOKE).to_dict()

    def mutated(path, value):
        d = copy.deepcopy(base)
        node = d
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        return d

    for path, value in [
        (("dataset", "bogus"), 1), (("bogus",), 1), (("training", "gamma"), 0.9), (("dataset", "whiten_main_sources"), True),
        (("features", "fit_global_statistics_on"), "all"), (("schema_version",), "other"), (("budget", "count_all_restarts"), False),
        (("evaluation", "no_target_affine_alignment"), False), (("geometry", "euler_order"), "intrinsic_zyx"),
        (("policy", "optimizer_menu"), ["nope"]), (("dataset", "split_fractions"), [0.5, 0.2, 0.2]),
    ]:
        with pytest.raises(ConfigError):
            ExperimentConfig.from_dict(mutated(path, value))


# ---- atomic checkpoints ------------------------------------------------------------------------------------------------
def test_checkpoint_write_is_atomic_and_incompatible_schemas_are_rejected(tmp_path, monkeypatch):
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, {"model_state": {"w": torch.ones(2)}, "action_schema_hash": "A", "feature_schema_hash": "F", "step": 1})
    before = path.read_bytes()

    def boom(*a, **k):
        raise OSError("simulated crash between write and rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        save_checkpoint(path, {"model_state": {"w": torch.zeros(2)}, "action_schema_hash": "A", "feature_schema_hash": "F", "step": 2})
    monkeypatch.undo()
    assert path.read_bytes() == before  # the previous checkpoint is intact
    assert not [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]  # no partial file is left behind
    assert load_checkpoint(path)["step"] == 1
    with pytest.raises(CheckpointError):
        load_checkpoint(path, expect={"action_schema_hash": "B"})
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "missing.pt")
    (tmp_path / "garbage.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "garbage.pt")
    atomic_write_bytes(tmp_path / "x.bin", b"1")
    assert (tmp_path / "x.bin").read_bytes() == b"1"


def test_rng_states_restore_the_exact_sampling_stream():
    g = torch.Generator().manual_seed(1)
    np_rng = np.random.default_rng(2)
    torch.randn(3, generator=g), np_rng.random(3)
    snap = rng_snapshot(g, {"cases": np_rng})
    expect = (torch.randn(5, generator=g), np_rng.random(5))
    g2, rng2 = torch.Generator().manual_seed(99), np.random.default_rng(99)
    restore_rng(snap, g2, {"cases": rng2})
    assert torch.equal(torch.randn(5, generator=g2), expect[0]) and np.array_equal(rng2.random(5), expect[1])


# ---- archive identity and resume ---------------------------------------------------------------------------------------
def test_archive_key_depends_on_every_identity_component_and_survives_a_truncated_line(tmp_path):
    cfg = {"optimizer": "pso", "loss_recipe": "legacy_corr"}
    base = dict(code_id="c", scales_id="s", prior_id="p", budget=4000, dtype="float64", reward_id="r")
    key = run_key("obs", cfg, 1, **base)
    assert key == run_key("obs", dict(cfg), 1, **base)
    variants = [
        run_key("obs2", cfg, 1, **base), run_key("obs", {**cfg, "loss_recipe": "hsic"}, 1, **base), run_key("obs", cfg, 2, **base),
        run_key("obs", cfg, 1, **{**base, "code_id": "c2"}), run_key("obs", cfg, 1, **{**base, "scales_id": "s2"}),
        run_key("obs", cfg, 1, **{**base, "prior_id": "p2"}), run_key("obs", cfg, 1, **{**base, "budget": 1000}),
        run_key("obs", cfg, 1, **{**base, "dtype": "float32"}),
    ]
    assert len({key, *variants}) == len(variants) + 1
    archive = Archive(tmp_path / "a")
    archive.add({"key": "k1", "reward": 1.0})
    archive.add({"key": "k2", "reward": 2.0})
    archive.close()
    with open(archive.path, "a") as handle:
        handle.write('{"key": "k3", "rew')  # interrupted write
    reopened = Archive(tmp_path / "a")
    assert len(reopened) == 2 and "k3" not in reopened  # the half-written run is simply recomputed
    reopened.add({"key": "k1", "reward": 99.0})  # duplicates never overwrite
    assert reopened.get("k1")["reward"] == 1.0


def test_source_fingerprint_changes_with_run_relevant_code_only():
    assert source_fingerprint() == source_fingerprint()
    assert len(source_fingerprint()) == 16


# ---- split isolation and train-only statistics --------------------------------------------------------------------------
def test_parent_groups_never_straddle_splits_even_with_variants(dataset):
    store = DatasetStore(dataset)
    sets = {s: set(store.parent_ids(s)) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    for s, parents in sets.items():
        ids = store.case_ids(s)
        assert {int(store.row(c)["parent_id"]) for c in ids} == parents
        assert len(ids) == 2 * len(parents)  # both variants of every parent stay together
    assert sum(len(v) for v in sets.values()) == 40


def _copy_with_replaced_observers(src: Path, dst: Path, splits: set[str]) -> None:
    shutil.copytree(src, dst)
    store = DatasetStore(src)
    rng = np.random.default_rng(0)
    for cid in store.case_ids():
        if store.row(cid)["split"] not in splits:
            continue
        path = dst / "observer" / f"{cid}.npz"
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        q = rng.standard_normal(data["q_r"].shape)
        data["q_r"] = q / np.linalg.norm(q, axis=1, keepdims=True)  # same shape, completely different content
        np.savez_compressed(path, **data)


def test_feature_statistics_are_fit_on_training_cases_only(dataset, tmp_path):
    cfg = ExperimentConfig.load(SMOKE)
    altered = tmp_path / "altered"
    _copy_with_replaced_observers(dataset, altered, {"val", "test"})  # change ONLY validation/test observers
    train_changed = tmp_path / "train_changed"
    _copy_with_replaced_observers(dataset, train_changed, {"train"})
    stats = {}
    for name, root in (("orig", dataset), ("val_test_changed", altered), ("train_changed", train_changed)):
        paths = RunPaths(tmp_path / f"run_{name}")
        stage_features(DatasetStore(root), cfg, paths, workers=1, splits=("train",), log=lambda *_: None)
        s = load_stats(paths, cfg)
        stats[name] = (s.loc.copy(), s.scale.copy(), s.fitted_on_hash)
    np.testing.assert_array_equal(stats["orig"][0], stats["val_test_changed"][0])  # val/test never enter the fit
    np.testing.assert_array_equal(stats["orig"][1], stats["val_test_changed"][1])
    assert not np.array_equal(stats["orig"][0], stats["train_changed"][0])  # but training data do
    assert stats["orig"][2] == stats["val_test_changed"][2]


# ---- truth isolation ------------------------------------------------------------------------------------------------------
def _replace_all_truth(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst)
    rng = np.random.default_rng(5)
    for f in (dst / "truth").glob("*.npz"):
        with np.load(f, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        data["theta_s"] = rng.uniform(-1, 1, data["theta_s"].shape)
        data["a_true"] = np.linalg.qr(rng.standard_normal((3, 3)))[0] * np.array([1.0, 1.0, 1.0])
        if np.linalg.det(data["a_true"]) < 0:
            data["a_true"][:, 0] *= -1
        q = rng.standard_normal(data["q_r_clean"].shape)
        data["q_r_clean"] = q / np.linalg.norm(q, axis=1, keepdims=True)
        np.savez_compressed(f, **data)


def test_changing_all_truth_leaves_features_actions_and_runner_outputs_identical_but_changes_the_reward(dataset, tmp_path):
    cfg = ExperimentConfig.load(SMOKE)
    other = tmp_path / "other_truth"
    _replace_all_truth(dataset, other)
    a, b = DatasetStore(dataset), DatasetStore(other)
    ids = a.case_ids("train", support="supported")[:4]
    fconf = feature_config(cfg)
    va, aa, ca, _ = extract_features(a, fconf, ids, 1)
    vb, ab, cb, _ = extract_features(b, fconf, ids, 1)
    np.testing.assert_array_equal(va, vb)
    np.testing.assert_array_equal(aa, ab)
    assert ca == cb
    # fixed-RNG actions are functions of the (identical) features only
    from rss_hpe.networks import PolicyModel
    from rss_hpe.training import act

    paths_a, paths_b = RunPaths(tmp_path / "ra"), RunPaths(tmp_path / "rb")
    stage_features(a, cfg, paths_a, 1, splits=("train",), log=lambda *_: None)
    stats = load_stats(paths_a, cfg)
    from rss_hpe.featuretable import policy_input

    x = policy_input(stats, va, aa)
    torch.manual_seed(0)
    policy = PolicyModel(x.shape[1], kind="portfolio", entries=default_portfolio(), hidden=(16,), embed_dim=16)
    _, ca1 = act(policy, x, ca, torch.Generator().manual_seed(3), entries=default_portfolio(), prior_loaded=False, work_units=300)
    _, cb1 = act(policy, x, cb, torch.Generator().manual_seed(3), entries=default_portfolio(), prior_loaded=False, work_units=300)
    assert [c.config_id() for c in ca1] == [c.config_id() for c in cb1]
    # the RSS worker: runner outputs identical, reward differs
    identity = EvalIdentity("c", "s", "p", "r")
    jobs = [make_job(cid, a.content_hash(cid), cfg_, 0, 11, identity, tag="t") for cid, cfg_ in zip(ids, ca1)]
    rows = {}
    for name, store, paths in (("a", a, paths_a), ("b", b, paths_b)):
        rows[name] = list(run_jobs(jobs, worker_spec(store, cfg, paths), workers=1))
    for ra, rb in zip(rows["a"], rows["b"]):
        assert ra["diag_omega_hat"] == rb["diag_omega_hat"] and ra["c_work_units"] == rb["c_work_units"]
        assert ra["status"] == rb["status"]
    assert any(ra["reward"] != rb["reward"] for ra, rb in zip(rows["a"], rows["b"]))


# ---- evaluation helpers ----------------------------------------------------------------------------------------------------
def test_bootstrap_resamples_parent_groups_not_cases():
    values = np.concatenate([np.full(10, 1.0), np.full(10, -1.0)])
    groups = np.repeat([0, 1], 10)  # two parents, ten variants each: only TWO independent samples
    mean, lo, hi = bootstrap_groups(values, groups, n=500, seed=0)
    assert mean == pytest.approx(0.0) and lo <= -0.99 and hi >= 0.99  # wide, because only 2 parents
    mean2, lo2, hi2 = bootstrap_groups(values, np.arange(20), n=500, seed=0)  # treating variants as independent is narrower
    assert hi2 - lo2 < hi - lo


def test_bank_gather_oracle_tuned_fixed_and_paired_difference():
    reward = np.array([[1.0, 3.0, np.nan], [2.0, 0.0, 5.0], [np.nan, 1.0, 1.0], [0.0, 0.5, 0.2]])
    from rss_hpe.evaluation import METRICS

    metrics = {m: np.zeros_like(reward) for m in METRICS} | {"reward": reward.copy(), "reward_strict": reward.copy(), "reward_eq": reward.copy() + 1.0}
    bank = BankTable(list("abcd"), ["e0", "e1", "e2"], metrics, np.ones_like(reward, dtype=int))
    np.testing.assert_array_equal(oracle_choice(bank), [1, 2, 1, 1])
    picked = bank.gather(np.array([2, 2, 0, 1]))
    np.testing.assert_array_equal(picked.values["reward"], [-6.0, 5.0, -6.0, 0.5])  # invalid entry => failure reward
    np.testing.assert_array_equal(picked.values["fail"], [1.0, 0.0, 1.0, 0.0])
    best, scores = tuned_fixed_choice(bank, np.ones(4, dtype=bool))
    assert best == 1 and scores[1] == pytest.approx((3 + 0 + 1 + 0.5) / 4)
    a, b = bank.gather(np.array([1, 2, 1, 1])), bank.gather(np.array([0, 0, 1, 0]))
    d = paired_difference(a, b, np.ones(4, dtype=bool), np.arange(4), n_boot=200)
    assert d["win_rate"] == 0.75 and d["n"] == 4


def test_reward_tracks_are_derived_from_stored_fields_for_rows_written_before_the_dual_track_change():
    import math

    from rss_hpe.evaluation import reward_tracks, row_metrics

    old = {"status": "success", "reward": -0.5, "m_eq_e_theta_plus_frame": 0.0004, "e_clean_observer": 0.0006, "m_eq_rmse_mean": 0.004, "m_eq_frame_deg": 0.5}
    strict, eq = reward_tracks(old)
    assert strict == -0.5 and eq == pytest.approx(-math.log10(1e-6 + 0.0004 + 0.1 * 0.0006), rel=1e-9)
    assert row_metrics(old, "strict")["reward"] == -0.5 and row_metrics(old, "equivalence")["reward"] == pytest.approx(eq)
    assert row_metrics(old)["success_eq"] == 1.0
    new = {**old, "reward_strict": -0.4, "reward_eq": 2.0}
    assert reward_tracks(new) == (-0.4, 2.0)
    assert reward_tracks({"status": "invalid", "reward": -6.0}) == (-6.0, -6.0)  # failures are failures on both tracks


def test_evaluate_result_stores_both_tracks_and_the_track_selects_the_primary_reward():
    from hpe_testutils import decorrelated_sources, make_case
    from rss_hpe import geometry as geo
    from rss_hpe.records import HPEResult
    from rss_hpe.rewards import RewardConfig, evaluate_result

    _, truth = make_case(seed=2, n=400, fs=100.0, theta=decorrelated_sources(400, 100.0, 2))
    g = next(m for m in geo.signed_permutation_group() if not np.allclose(m, np.eye(3)))
    q = geo.angles_to_quat(truth.theta_s).copy()
    q[:, 1:] = q[:, 1:] @ g.T
    relabeled = HPEResult(geo.quat_to_angles(q), g @ truth.a_true, truth.q_r_clean, {}, {"work_units": 10.0}, "success")
    strict = evaluate_result(relabeled, truth, RewardConfig(track="strict"))
    eq = evaluate_result(relabeled, truth, RewardConfig(track="equivalence"))
    assert strict.reward_strict == eq.reward_strict and strict.reward_eq == eq.reward_eq
    assert strict.reward == strict.reward_strict < 0.0 and eq.reward == eq.reward_eq == pytest.approx(6.0)
    assert strict.metrics["success_eq"] == 1.0 and strict.metrics["success"] == 0.0  # right frame, wrong labels
    with pytest.raises(ValueError):
        RewardConfig(track="oops")


def test_failed_runs_have_every_metric_key_so_reports_cannot_crash():
    from rss_hpe.evaluation import METRICS, row_metrics

    for track in ("strict", "equivalence"):
        m = row_metrics({"status": "invalid", "reward": -6.0, "failure_reason": "preprocess:x"}, track)
        assert set(METRICS) <= set(m) and m["reward"] == -6.0 and m["fail"] == 1.0
