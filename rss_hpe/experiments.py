"""Experiment stages: bank evaluation, supervised baselines / warm start, quality scorer, PPO and method comparison.

All stages work on a run directory (see :mod:`rss_hpe.pipeline`) and are resumable: archives are keyed caches and
checkpoints are atomic. The bank archive holds every valid portfolio entry on every case with the SAME predetermined
seeds, so portfolio-based methods are scored by lookup and compared in a paired way.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from rss_hpe import geometry as geo
from rss_hpe.actions import CaseContext, default_bias_mode
from rss_hpe.archive import Archive
from rss_hpe.checkpoint import atomic_torch_save, atomic_write_json, atomic_write_text, load_checkpoint, save_checkpoint
from rss_hpe.config import ExperimentConfig
from rss_hpe.datastore import DatasetStore
from rss_hpe.evaluation import (
    BankTable,
    PerCase,
    build_bank,
    legacy_default_config,
    manuscript_pso_config,
    oracle_choice,
    per_case_from_rows,
    reference_methods_table,
    summarize,
    tuned_fixed_choice,
)
from rss_hpe.featuretable import FeatureTable
from rss_hpe.networks import CONFIG_FEATURE_DIM, PolicyModel, QualityScorer, config_features
from rss_hpe.pipeline import RunPaths, load_stats, load_table, make_identity, prior_available, worker_spec
from rss_hpe.portfolio import PortfolioEntry, default_portfolio, portfolio_from_dicts, portfolio_to_dicts
from rss_hpe.records import canonical_json, sha256_hex
from rss_hpe.rewards import evaluate_result, true_frame_result
from rss_hpe.rng import derive_int_seed
from rss_hpe.training import (
    EvalIdentity,
    act,
    bc_targets,
    build_policy,
    evaluate_policy_rows,
    evaluate_portfolio,
    fit_ranker,
    load_policy,
    make_job,
    policy_checkpoint_payload,
    portfolio_configs,
    ppo_train,
    train_quality_scorer,
    validity_matrix,
    warm_start_portfolio,
)
from rss_hpe.worker import run_jobs

Log = Callable[[str], None]


def track_suffix(cfg: ExperimentConfig) -> str:
    """'' for the primary strict track, '_eq' for the equivalence track (keeps strict artifact names unchanged)."""

    return "" if cfg.reward.track == "strict" else "_eq"


def warm_dir(paths: RunPaths, cfg: ExperimentConfig) -> Path:
    directory = paths.warmstart if cfg.reward.track == "strict" else paths.run / "warmstart_eq"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_entries(cfg: ExperimentConfig) -> tuple[PortfolioEntry, ...]:
    if cfg.policy.portfolio == "default":
        return default_portfolio()
    if cfg.policy.portfolio == "extended":
        from rss_hpe.portfolio import extended_portfolio

        return extended_portfolio()
    import yaml

    return portfolio_from_dicts(yaml.safe_load(Path(cfg.policy.portfolio).read_text()))


def subsample_cases(store: DatasetStore, split: str, n: int | None, *, support: str | Sequence[str] | None = None, seed: int = 0, nested_from: int | None = None) -> list[str]:
    """Deterministic subsample of PARENT groups (all variants of a chosen parent are kept).

    ``nested_from=m`` makes the result a SUPERSET of the ``m``-group subsample (so a larger archive reuses every run of a
    smaller one, e.g. the 256-group pilot inside a 1,500-group experiment): the first ``m`` groups are exactly
    ``subsample_cases(..., n=m)`` and the remaining ones are drawn from the other parents with an independent seeded draw.
    """

    ids = store.case_ids(split, support=support)
    if n is None:
        return ids
    parents = sorted({int(store.row(c)["parent_id"]) for c in ids})
    if len(parents) <= n:
        return ids

    def draw(pool: list[int], k: int, salt: int) -> list[int]:
        rng = np.random.default_rng(seed + salt)
        return [int(p) for p in rng.choice(pool, size=k, replace=False)]

    if nested_from is None or nested_from >= n:
        chosen = set(draw(parents, n, 0))
    else:
        base = draw(parents, nested_from, 0)
        rest_pool = [p for p in parents if p not in set(base)]
        chosen = set(base) | set(draw(rest_pool, n - nested_from, 1))
    return [c for c in ids if int(store.row(c)["parent_id"]) in chosen]


def train_seed_list(cfg: ExperimentConfig) -> list[int]:
    return [derive_int_seed(cfg.master_seed, 7001, k, stream="solver") for k in range(cfg.training.pilot_solver_seeds)]


def encoder_hash(policy: PolicyModel) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(policy.encoder.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


def stage_bank(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, split: str, case_ids: Sequence[str], base_seeds: Sequence[int],
    tag: str, workers: int, entries: Sequence[PortfolioEntry] | None = None, max_runs: int | None = None, max_seconds: float | None = None, log: Log = print,
) -> dict[str, Any]:
    """Evaluate every valid portfolio entry on ``case_ids`` with ``base_seeds`` (resumable)."""

    paths.ensure()
    entries = entries or get_entries(cfg)
    stats = load_stats(paths, cfg)
    table = load_table(paths, split, stats)
    archive = Archive(paths.archive / tag)
    identity = make_identity(cfg, paths)
    info = evaluate_portfolio(
        store, table, case_ids, entries, list(range(len(base_seeds))), archive, worker_spec(store, cfg, paths), identity,
        master_seed=cfg.master_seed, work_units=cfg.budget.work_units_per_case, prior_loaded=prior_available(paths), workers=workers,
        tag=tag, max_runs=max_runs, max_seconds=max_seconds, log=log, base_seeds=base_seeds,
    )
    archive.close()
    log(f"bank {tag}: {info['new_runs']} new runs in {info['seconds']:.0f}s (archive {info['archive_size']})")
    return info


def load_bank(paths: RunPaths, case_ids: Sequence[str], entries: Sequence[PortfolioEntry], tag: str, track: str = "strict") -> BankTable:
    return build_bank(Archive(paths.archive / tag), case_ids, entries, tag=tag, track=track)


# --------------------------------------------------------------------------------------------------------------------
# supervised selectors, warm start, quality scorer
# --------------------------------------------------------------------------------------------------------------------
def _xv(table: FeatureTable, ids: Sequence[str], entries, cfg, prior_loaded) -> tuple[np.ndarray, np.ndarray]:
    x, contexts = table.rows(ids)
    return x, validity_matrix(contexts, entries, cfg.budget.work_units_per_case, prior_loaded)


def stage_warmstart(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, train_ids: Sequence[str], val_ids: Sequence[str],
    train_tag: str = "bank_train", val_tag: str = "bank_val", log: Log = print,
) -> dict[str, Any]:
    """Supervised portfolio selection from the evaluation archive: reward-weighted BC policy (warm start), regression ranker,
    and the quality scorer. Training uses the TRAINING bank; the validation bank only picks epochs."""

    paths.ensure()
    entries = get_entries(cfg)
    stats = load_stats(paths, cfg)
    prior_loaded = prior_available(paths)
    tr_table, va_table = load_table(paths, "train", stats), load_table(paths, "val", stats)
    tr_bank, va_bank = load_bank(paths, train_ids, entries, train_tag, cfg.reward.track), load_bank(paths, val_ids, entries, val_tag, cfg.reward.track)
    x_tr, v_tr = _xv(tr_table, train_ids, entries, cfg, prior_loaded)
    x_va, v_va = _xv(va_table, val_ids, entries, cfg, prior_loaded)
    t = cfg.training
    torch.manual_seed(cfg.master_seed)
    policy = PolicyModel(
        x_tr.shape[1], kind="portfolio", entries=entries, hidden=cfg.policy.encoder_hidden, embed_dim=cfg.policy.embedding_dim, layer_norm=cfg.policy.layer_norm,
    )
    history = warm_start_portfolio(
        policy, x_tr, tr_bank.reward, v_tr, x_va, va_bank.reward, v_va, temperature=t.bc_temperature, epochs=t.warm_start_epochs,
        lr=t.warm_start_lr, seed=cfg.master_seed, freeze_encoder=t.freeze_encoder,
    )
    prior_id = make_identity(cfg, paths).prior_id
    scales_id = make_identity(cfg, paths).scales_id
    ckpt = policy_checkpoint_payload(
        policy, cfg, feature_schema_hash=stats.schema_hash, feature_stats_hash=stats.fitted_on_hash, prior_id=prior_id, scales_id=scales_id,
        entries=entries, extra={"stage": "supervised_bc_warm_start", "history": history.__dict__, "encoder_hash": encoder_hash(policy)},
    )
    save_checkpoint(warm_dir(paths, cfg) / "bc_policy.pt", ckpt)
    ranker, rh = fit_ranker(x_tr, tr_bank.reward, x_va, va_bank.reward, epochs=t.warm_start_epochs, lr=t.warm_start_lr, seed=cfg.master_seed)
    atomic_torch_save({"state_dict": ranker.state_dict(), "input_dim": x_tr.shape[1], "n_entries": len(entries), "portfolio_hash": policy.actor.portfolio_hash(), "history": rh.__dict__}, warm_dir(paths, cfg) / "ranker.pt")
    scorer_report = stage_scorer(store, cfg, paths, policy, entries, tr_table, va_table, train_ids, val_ids, tr_bank, va_bank, "bc_policy", log=log)
    report = {"bc": {"train_loss": history.train_loss[-1:], "val_loss": history.val_loss[-1:], "best_epoch": history.best_epoch}, "ranker": {"val_mse": rh.val_loss[-1:] if rh.val_loss else None, "best_epoch": rh.best_epoch}, "scorer": scorer_report}
    atomic_write_json(warm_dir(paths, cfg) / "report.json", report)
    log(f"warm start: BC best epoch {history.best_epoch}, ranker best epoch {rh.best_epoch}, scorer val pearson {scorer_report.get('val_pearson')}")
    return report


def stage_scorer(
    store, cfg, paths, policy: PolicyModel, entries, tr_table, va_table, train_ids, val_ids, tr_bank: BankTable, va_bank: BankTable, name: str, *, log: Log = print,
) -> dict[str, Any]:
    """Fit the optional action-quality scorer ``Q_nu(x, h)`` on logged (context, configuration, reward) tuples."""

    prior_loaded = prior_available(paths)

    def rows(table, ids, bank):
        x, contexts = table.rows(ids)
        configs = portfolio_configs(entries, contexts, cfg.budget.work_units_per_case, prior_loaded=prior_loaded)
        out = []
        for i in range(len(ids)):
            for j in range(len(entries)):
                if configs[i][j] is not None and np.isfinite(bank.reward[i, j]):
                    out.append((x[i], config_features(configs[i][j], contexts[i].n_samples), float(bank.reward[i, j])))
        return out

    tr_rows, va_rows = rows(tr_table, train_ids, tr_bank), rows(va_table, val_ids, va_bank)
    if len(tr_rows) < 8:
        return {"skipped": "too few logged tuples"}
    scorer = QualityScorer(embed_dim=cfg.policy.embedding_dim)
    report = train_quality_scorer(policy, scorer, tr_rows, va_rows or None, epochs=20, seed=cfg.master_seed)
    atomic_torch_save(
        {"state_dict": scorer.state_dict(), "members": len(scorer.members), "policy_hash": policy.action_schema_hash, "encoder_hash": encoder_hash(policy)},
        warm_dir(paths, cfg) / f"scorer_{name}.pt",
    )
    return {k: v for k, v in report.items() if k != "history"} | {"n_train_tuples": len(tr_rows), "n_val_tuples": len(va_rows)}


# --------------------------------------------------------------------------------------------------------------------
# PPO
# --------------------------------------------------------------------------------------------------------------------
def stage_ppo(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, workers: int, training_seed: int, init: str = "random",
    max_updates: int | None = None, resume: bool = True, stop_after_updates: int | None = None, log: Log = print,
):
    paths.ensure()
    entries = get_entries(cfg) if cfg.policy.initial_mode == "categorical_portfolio" else None
    stats = load_stats(paths, cfg)
    tr_table, va_table = load_table(paths, "train", stats), load_table(paths, "val", stats)
    train_ids = store.case_ids("train", support="supported")
    val_ids = subsample_cases(store, "val", cfg.training.validation_cases, support="supported", seed=cfg.master_seed)
    torch.manual_seed(derive_int_seed(cfg.master_seed, training_seed, 3, stream="policy"))
    policy = build_policy(cfg, tr_table.x.shape[1], entries)
    if init == "warm":
        warm = warm_dir(paths, cfg) / ("bc_policy.pt" if cfg.policy.initial_mode == "categorical_portfolio" else "hybrid_policy.pt")
        if not warm.exists():
            raise RuntimeError(f"Warm-start initialisation needs {warm.name} (run `warm-start` / `hybrid-warm-start` first).")
        policy.load_state_dict(load_checkpoint(warm, expect={"feature_schema_hash": stats.schema_hash})["model_state"])
    identity = make_identity(cfg, paths)
    spec = worker_spec(store, cfg, paths)
    run_cfg = cfg if max_updates is None else ExperimentConfig.from_dict({**cfg.to_dict(), "training": {**cfg.to_dict()["training"], "max_updates": max_updates}})
    state = ppo_train(
        run_cfg, policy, tr_table, train_ids, va_table, val_ids, store, spec, identity, paths.ppo / f"{cfg.policy.initial_mode}{track_suffix(cfg)}{'_warm' if init == 'warm' else ''}_seed{training_seed}",
        entries=entries, prior_loaded=prior_available(paths), feature_schema_hash=stats.schema_hash, feature_stats_hash=stats.fitted_on_hash,
        prior_id=identity.prior_id, scales_id=identity.scales_id, workers=workers, training_seed=training_seed, resume=resume,
        stop_after_updates=stop_after_updates, log=log,
    )
    return state


# --------------------------------------------------------------------------------------------------------------------
# method comparison
# --------------------------------------------------------------------------------------------------------------------
def _policy_choice_portfolio(policy, entries, table, ids, cfg, prior_loaded):
    x, contexts = table.rows(ids)
    action, decoded = act(policy, x, contexts, torch.Generator().manual_seed(0), entries=entries, prior_loaded=prior_loaded, work_units=cfg.budget.work_units_per_case, deterministic=True)
    return action.idx.numpy().astype(int)


def true_frame_diagnostics(store: DatasetStore, ids: Sequence[str], cfg: ExperimentConfig) -> tuple[PerCase, PerCase]:
    """Oracle diagnostics: the TRUE frame on clean observations (geometry ceiling) and on the noisy observation (corruption floor)."""

    from rss_hpe.preprocessing import preprocess
    from rss_hpe.records import SSASpec

    rows_clean, rows_noisy = [], []
    for cid in ids:
        truth, observer = store.truth(cid), store.observer(cid)
        for name, q, bucket in (("clean", truth.q_r_clean, rows_clean), ("noisy", geo.coherent_signs(observer.q_r), rows_noisy)):
            rec = evaluate_result(true_frame_result(q, truth, {"work_units": 0.0}), truth, cfg.reward)
            bucket.append({"case_id": cid, **rec.to_dict(), "c_work_units": 0.0})
    return per_case_from_rows(rows_clean, ids, cfg.reward.track), per_case_from_rows(rows_noisy, ids, cfg.reward.track)


def run_config_on_cases(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, ids: Sequence[str], config, tag: str, base_seeds: Sequence[int], workers: int, archive: Archive, log: Log = print,
) -> list[dict[str, Any]]:
    """Run ONE fixed configuration on every case with predetermined seeds (cached in ``archive``)."""

    identity = make_identity(cfg, paths)
    jobs, rows = [], []
    for cid in ids:
        for slot, base in enumerate(base_seeds):
            job = make_job(cid, store.content_hash(cid), config, slot, derive_int_seed(int(base), store.global_index(cid), stream="solver"), identity, tag=tag)
            cached = archive.get(job["key"])
            if cached is not None:
                rows.append(cached)
            else:
                jobs.append(job)
    t0 = time.perf_counter()
    for row in run_jobs(jobs, worker_spec(store, cfg, paths), workers=workers):
        archive.add(row)
        rows.append(row)
    archive.flush()
    if jobs:
        log(f"  {tag}: {len(jobs)} runs in {time.perf_counter() - t0:.0f}s")
    return rows


def compare_methods(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, split: str, ids: Sequence[str], bank_tag: str, train_bank_tag: str, train_ids: Sequence[str],
    base_seeds: Sequence[int], workers: int, checkpoints: Mapping[str, str | Path] | None = None, include_manuscript: int = 0, include_hybrid: Mapping[str, str | Path] | None = None,
    scorer_name: str | None = None, selection: Mapping[str, Any] | None = None, include_sequential: Mapping[str, str | Path] | None = None, log: Log = print,
) -> dict[str, Any]:
    """Evaluate every method on ``ids`` (a split) and return the full comparison report (also saved under reports/).

    ``selection`` (tuned fixed entry etc.) is derived from TRAINING data and, when supplied, reused verbatim so a locked
    test evaluation makes no new choices.
    """

    entries = get_entries(cfg)
    stats = load_stats(paths, cfg)
    table = load_table(paths, split, stats)
    prior_loaded = prior_available(paths)
    track = cfg.reward.track
    bank = load_bank(paths, ids, entries, bank_tag, track)
    tr_bank = load_bank(paths, train_ids, entries, train_bank_tag, track)
    support_mask_tr = np.asarray([store.row(c)["support"] == "supported" for c in train_ids])
    if selection is None:
        best, scores = tuned_fixed_choice(tr_bank, support_mask_tr)
        selection = {"fixed_entry": entries[best].name, "fixed_entry_idx": best, "train_mean_reward_by_entry": dict(zip([e.name for e in entries], map(float, scores)))}
    fixed_idx = int(selection["fixed_entry_idx"])
    methods: dict[str, PerCase] = {}
    labels: dict[str, str] = {}

    def add(name: str, pc: PerCase, label: str) -> None:
        methods[name], labels[name] = pc, label

    n = len(ids)
    add("fixed_tuned", bank.gather(np.full(n, fixed_idx)), f"deployable: best single portfolio entry on training data ({entries[fixed_idx].name})")
    valid = bank.valid()
    rr = np.where(valid, bank.reward, np.nan)
    uniform = PerCase.empty(ids)
    for m in uniform.values:
        uniform.values[m] = np.nanmean(np.where(valid, bank.metrics[m], np.nan), axis=1)
    add("random_entry_mean", uniform, "reference: expected value of picking a valid entry uniformly at random")
    add("oracle_bank", bank.gather(oracle_choice(bank)), "TRUTH-ASSISTED ORACLE over the evaluated bank (not deployable)")
    ckpts = dict(checkpoints or {})
    bc = warm_dir(paths, cfg) / "bc_policy.pt"
    if "supervised_bc" not in ckpts and bc.exists():
        ckpts["supervised_bc"] = bc
    for name, path in ckpts.items():
        policy, ck, ck_entries = load_policy(path, expect={"feature_schema_hash": stats.schema_hash})
        if policy.kind == "portfolio":
            add(name, bank.gather(_policy_choice_portfolio(policy, entries, table, ids, cfg, prior_loaded)), f"deployable: {name} (categorical portfolio policy, deterministic)")
    ranker_path = warm_dir(paths, cfg) / "ranker.pt"
    if ranker_path.exists():
        from rss_hpe.training import SupervisedRanker

        rk = torch.load(ranker_path, map_location="cpu", weights_only=False)
        ranker = SupervisedRanker(rk["input_dim"], rk["n_entries"])
        ranker.load_state_dict(rk["state_dict"])
        ranker.eval()
        x, contexts = table.rows(ids)
        add("supervised_ranker", bank.gather(ranker.select(x, validity_matrix(contexts, entries, cfg.budget.work_units_per_case, prior_loaded))), "deployable: regression ranker over the portfolio")
    for name, path in (include_hybrid or {}).items():
        policy, ck, _ = load_policy(path, expect={"feature_schema_hash": stats.schema_hash})
        arch = Archive(paths.archive / f"policy_{name}_{split}")
        rows = evaluate_policy_rows(
            policy, table, ids, store, worker_spec(store, cfg, paths), make_identity(cfg, paths), entries=None, prior_loaded=prior_loaded,
            work_units=cfg.budget.work_units_per_case, master_seed=cfg.master_seed, solver_seed_values=base_seeds, workers=workers, tag=f"policy_{name}", archive=arch,
        )
        arch.close()
        add(name, per_case_from_rows(rows, ids, track), f"deployable: {name} (hybrid conditional policy, deterministic)")
    for name, path in (include_sequential or {}).items():
        from rss_hpe.sequential import SequentialConfig

        seq_policy, seq_ck, seq_entries = load_sequential(path)
        seq = SequentialConfig(max_attempts=seq_ck["seq"]["max_attempts"])
        pc, _ = eval_sequential(store, cfg, paths, seq_policy, seq_entries, seq, table, ids, base_seeds=base_seeds, workers=workers, tag=f"seq_{name}_{split}")
        add(name, pc, f"deployable: {name} (optional sequential controller, <= {seq.max_attempts} attempts, equal total budget, observable consensus incumbent)")
    # scorer-reranked random candidates (observable selection, no truth)
    if scorer_name and (warm_dir(paths, cfg) / f"scorer_{scorer_name}.pt").exists() and bc.exists():
        policy, _, _ = load_policy(bc)
        sc = torch.load(warm_dir(paths, cfg) / f"scorer_{scorer_name}.pt", map_location="cpu", weights_only=False)
        scorer = QualityScorer(embed_dim=cfg.policy.embedding_dim, members=sc["members"])
        scorer.load_state_dict(sc["state_dict"])
        scorer.eval()
        x, contexts = table.rows(ids)
        configs = portfolio_configs(entries, contexts, cfg.budget.work_units_per_case, prior_loaded=prior_loaded)
        with torch.no_grad():
            z = policy.embed(torch.as_tensor(x))
        rng = np.random.default_rng(cfg.master_seed)
        choice = np.full(n, -1)
        for i in range(n):
            cand = [j for j in range(len(entries)) if configs[i][j] is not None]
            pick = list(rng.choice(cand, size=min(4, len(cand)), replace=False))
            feats = torch.as_tensor(np.stack([config_features(configs[i][j], contexts[i].n_samples) for j in pick]))
            with torch.no_grad():
                mean, _ = scorer.predict(z[i : i + 1].expand(len(pick), -1), feats)
            choice[i] = pick[int(torch.argmax(mean))]
        add("random4_scorer_rerank", bank.gather(choice), "deployable: 4 random valid entries ranked by the frozen quality scorer (single run at full budget)")
    # legacy and manuscript rows (new runs, same seeds)
    arch = Archive(paths.archive / f"methods_{split}")
    add("legacy_defaults", per_case_from_rows(run_config_on_cases(store, cfg, paths, ids, legacy_default_config(), "legacy_defaults", base_seeds[:1], workers, arch, log), ids, track), "legacy existing defaults (Adam, 200 epochs; ~601 work units; different budget)")
    equal_epochs = max(1, (cfg.budget.work_units_per_case - 1) // 3)
    add("legacy_defaults_equal_budget", per_case_from_rows(run_config_on_cases(store, cfg, paths, ids, legacy_default_config(equal_epochs), "legacy_defaults_equal_budget", base_seeds[:1], workers, arch, log), ids, track),
        f"legacy existing defaults with the same Adam schedule stretched to {equal_epochs} epochs (~{3 * equal_epochs + 1} work units, i.e. the same budget as the learned methods)")
    if include_manuscript:
        sub = subsample_cases(store, split, include_manuscript, support="supported", seed=cfg.master_seed)
        sub_set = set(sub)
        rows = run_config_on_cases(store, cfg, paths, sub, manuscript_pso_config(), "manuscript_pso", base_seeds[:1], workers, arch, log)
        pc = per_case_from_rows(rows, ids, track)
        methods["manuscript_pso"], labels["manuscript_pso"] = pc, f"manuscript PSO replication (80x1000, {len(sub)} supported cases only; ~80,000 work units)"
        manuscript_mask = np.asarray([c in sub_set for c in ids])
    else:
        manuscript_mask = None
    arch.close()
    clean, noisy = true_frame_diagnostics(store, ids, cfg)
    add("true_frame_clean_observation", clean, "ORACLE diagnostic: true A on the clean observer (geometry ceiling)")
    add("true_frame_noisy_observation", noisy, "ORACLE diagnostic: true A on the noisy observer (corruption floor)")

    groups = np.asarray([int(store.row(c)["parent_id"]) for c in ids])
    supports = np.asarray([store.row(c)["support"] for c in ids])
    regimes = np.asarray([store.row(c)["regime"] for c in ids])
    n_boot = cfg.evaluation.bootstrap_resamples
    strata: dict[str, np.ndarray] = {"supported": supports == "supported", "ambiguous_controls": supports == "ambiguous", "unsupported_controls": supports == "unsupported", "all": np.ones(n, bool)}
    for r in sorted(set(regimes)):
        strata[f"regime:{r}"] = regimes == r
    report: dict[str, Any] = {"split": split, "track": track, "n_cases": n, "base_seeds": list(base_seeds), "selection": selection, "labels": labels, "strata": {}, "bank_entries": [e.name for e in entries]}
    for sname, mask in strata.items():
        if not mask.any():
            continue
        sub_methods = {k: v for k, v in methods.items() if not (k == "manuscript_pso")}
        table_s = reference_methods_table(sub_methods, mask, groups, n_boot=n_boot, baseline="fixed_tuned")
        if "manuscript_pso" in methods and manuscript_mask is not None:
            table_s["manuscript_pso"] = summarize(methods["manuscript_pso"], mask & manuscript_mask, groups, n_boot=n_boot)
        oracle = methods["oracle_bank"]
        for name, pc in methods.items():
            if name in table_s and name not in ("oracle_bank",) and "reward" in table_s[name]:
                table_s[name]["regret_vs_oracle_bank"] = float(np.nanmean((oracle.values["reward"] - pc.values["reward"])[mask])) if name != "manuscript_pso" else None
        report["strata"][sname] = table_s
    report["per_case_file"] = f"{split}{track_suffix(cfg)}_per_case.csv"
    _write_per_case(paths.reports / report["per_case_file"], ids, methods, store)
    atomic_write_json(paths.reports / f"{split}{track_suffix(cfg)}_comparison.json", report)
    atomic_write_text(paths.reports / f"{split}{track_suffix(cfg)}_comparison.md", render_markdown(report))
    return report


def _write_per_case(path: Path, ids: Sequence[str], methods: Mapping[str, PerCase], store: DatasetStore) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        w = csv.writer(handle)
        names = list(methods)
        w.writerow(["case_id", "parent_id", "regime", "support", *[f"{n}:{m}" for n in names for m in ("reward", "rmse", "frame_deg", "fail")]])
        for i, cid in enumerate(ids):
            row = store.row(cid)
            w.writerow([cid, row["parent_id"], row["regime"], row["support"], *[f"{methods[n].values[m][i]:.6g}" for n in names for m in ("reward", "rmse", "frame_deg", "fail")]])


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# Method comparison on `{report['split']}` ({report['n_cases']} cases)", "",
        "Two reward tracks are reported for every method. **Strict**: physical source labels, no matching/affine alignment (the primary metric). "
        "**Equivalence-aware (eq)**: best of the 24 signed permutations of the frame, with the truth regenerated for the same permutation "
        "(the declared track for label-unidentifiable regimes). CIs are 95% parent-group bootstrap. Selection of the 'primary' track "
        f"(`reward` column in the per-case CSV, policy training target, oracle, tuned fixed entry) is `{report.get('track', 'strict')}`.", "",
    ]
    for sname, table in report["strata"].items():
        lines += [
            f"## Stratum: {sname}", "",
            "| method | n | strict reward (CI) | strict success | strict frame deg | eq reward (CI) | eq success | eq frame deg (median) | fail | work units | paired diff vs fixed_tuned, primary track (CI, win) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, s in table.items():
            if "reward_strict" not in s:
                continue
            diff = s.get("vs_fixed_tuned")
            ci = lambda k: f"{s[k]:.3f} [{s[k + '_ci'][0]:.3f}, {s[k + '_ci'][1]:.3f}]"  # noqa: E731
            lines.append(
                f"| {name} | {s['n_cases']} | {ci('reward_strict')} | {s['success']:.3f} | {s['frame_deg']:.1f} | {ci('reward_eq')} | {s['success_eq']:.3f} | {s['eq_frame_deg_median']:.1f} | {s['fail']:.3f} | {s['work']:.0f} | "
                + (f"{diff['mean_diff']:+.3f} [{diff['ci_low']:+.3f}, {diff['ci_high']:+.3f}] win {diff['win_rate']:.2f}" if diff else "-") + " |"
            )
        lines.append("")
    lines += ["## Method definitions", ""] + [f"* **{k}**: {v}" for k, v in report["labels"].items()]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------------
# profiling (controlled single-worker timing)
# --------------------------------------------------------------------------------------------------------------------
def stage_profile(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, split: str = "train", n_cases: int = 12, work_units: int | None = None, seed: int = 0, log: Log = print,
) -> dict[str, Any]:
    """Time representative RSS calls and feature extraction serially in THIS process (one torch thread): the measured
    per-run costs that size every larger experiment. Reported as p50/p95 wall time and logical work units per entry."""

    from rss_hpe.features import FeatureBank
    from rss_hpe.pipeline import feature_config
    from rss_hpe.runner import RSSRunner

    paths.ensure()
    entries = get_entries(cfg)
    ids = subsample_cases(store, split, n_cases, support="supported", seed=seed)[:n_cases]
    stats = load_stats(paths, cfg) if paths.stats.with_suffix(".json").exists() else None
    prior = None
    if paths.prior_path.exists():
        from rss_hpe.losses.source_prior import load_prior

        prior = load_prior(paths.prior_path)
    scales = None
    if paths.scales.exists():
        from rss_hpe.losses.scales import LossScales

        scales = LossScales.load(paths.scales)
    runner = RSSRunner(cfg.runner_config(), loss_scales=scales, prior=prior)
    bank = FeatureBank(feature_config(cfg))
    wu = int(work_units or cfg.budget.work_units_per_case)
    feature_times = []
    observers = [store.observer(c) for c in ids]
    for obs in observers:
        t0 = time.perf_counter()
        bank.extract(obs)
        feature_times.append(time.perf_counter() - t0)
    report: dict[str, Any] = {
        "cases": ids, "n_samples": [o.n_samples for o in observers], "fs": [o.fs for o in observers], "work_units": wu,
        "feature_ms_p50": float(np.percentile(feature_times, 50) * 1e3), "feature_ms_p95": float(np.percentile(feature_times, 95) * 1e3), "entries": {},
    }
    for entry in entries:
        times, pre, sol, units, failures = [], [], [], [], 0
        for k, obs in enumerate(observers):
            ctx = CaseContext.from_observer(obs)
            config = entry.to_config(ctx, work_units=wu, default_bias=default_bias_mode(ctx))
            if config is None or (entry.recipe in ("joint_prior", "joint_prior_smooth") and prior is None):
                continue
            result = runner.run(obs, config, 100 + k)
            if not result.ok:
                failures += 1
                continue
            times.append(result.cost["time_total"])
            pre.append(result.cost["time_preprocess"])
            sol.append(result.cost["time_solver"])
            units.append(result.cost["work_units"])
        if times:
            report["entries"][entry.name] = {
                "runs": len(times), "failures": failures, "seconds_p50": float(np.percentile(times, 50)), "seconds_p95": float(np.percentile(times, 95)),
                "seconds_mean": float(np.mean(times)), "preprocess_mean": float(np.mean(pre)), "solver_mean": float(np.mean(sol)), "work_units_mean": float(np.mean(units)),
            }
            log(f"  {entry.name:38s} p50 {report['entries'][entry.name]['seconds_p50']:6.2f}s  p95 {report['entries'][entry.name]['seconds_p95']:6.2f}s  work {np.mean(units):7.0f}")
    legacy = {}
    for name, config in (("legacy_defaults", legacy_default_config()), ("manuscript_pso", manuscript_pso_config())):
        ts = []
        for k, obs in enumerate(observers[: min(3, len(observers))]):
            r = runner.run(obs, config, 100 + k)
            if r.ok:
                ts.append(r.cost["time_total"])
        if ts:
            legacy[name] = {"seconds_mean": float(np.mean(ts)), "runs": len(ts), "work_units": float(config.work_units)}
    report["legacy_rows"] = legacy
    means = [v["seconds_mean"] for v in report["entries"].values()]
    report["mean_seconds_per_run_over_entries"] = float(np.mean(means)) if means else float("nan")
    atomic_write_json(paths.reports / "profile.json", report)
    return report


# --------------------------------------------------------------------------------------------------------------------
# optional sequential controller (M4)
# --------------------------------------------------------------------------------------------------------------------
def _seq_payload(policy, cfg, stats, paths, entries, extra):
    ident = make_identity(cfg, paths)
    return {
        "model_state": policy.state_dict(), "kind": "sequential", "input_dim": policy.encoder.mlp[0].in_features, "config": cfg.to_dict(), "config_hash": cfg.config_hash(),
        "resume_hash": cfg.resume_hash(), "action_schema_hash": sha256_hex(canonical_json(portfolio_to_dicts(entries)))[:16], "portfolio": portfolio_to_dicts(entries),
        "feature_schema_hash": stats.schema_hash, "feature_stats_hash": stats.fitted_on_hash, "prior_id": ident.prior_id, "scales_id": ident.scales_id, **extra,
    }


def load_sequential(path: str | Path, cfg: ExperimentConfig | None = None):
    from rss_hpe.sequential import SequentialPolicy

    ck = load_checkpoint(path)
    if ck.get("kind") != "sequential":
        raise ValueError(f"{path} is not a sequential-controller checkpoint.")
    c = cfg or ExperimentConfig.from_dict(ck["config"])
    entries = portfolio_from_dicts(ck["portfolio"])
    policy = SequentialPolicy(ck["input_dim"], len(entries), ck["seq"]["max_attempts"], c.policy.encoder_hidden, c.policy.embedding_dim)
    policy.load_state_dict(ck["model_state"])
    policy.eval()
    return policy, ck, entries


def eval_sequential(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, policy, entries, seq, table: FeatureTable, ids: Sequence[str], *, base_seeds: Sequence[int], workers: int, tag: str,
) -> tuple[PerCase, list[dict[str, float]]]:
    """Deterministic sequential policy on ``ids`` with paired seeds; the returned PerCase uses the PRIVATE reward of the incumbent."""

    from rss_hpe.sequential import finish_episodes, run_episodes

    x, contexts = table.rows(ids)
    per_case = PerCase.empty(ids)
    results_all = []
    acc = {m: [[] for _ in ids] for m in ("reward", "reward_strict", "reward_eq", "work", "attempts", "rmse", "frame_deg", "success", "success_eq", "eq_frame_deg")}
    for slot, base in enumerate(base_seeds):
        batch = run_episodes(
            policy, x, contexts, ids, entries, seq, store=store, spec=worker_spec(store, cfg, paths), identity=make_identity(cfg, paths), total_work_units=cfg.budget.work_units_per_case,
            prior_loaded=prior_available(paths), workers=workers, generator=torch.Generator().manual_seed(0), deterministic=True, base_seed=int(base), tag=f"{tag}_s{slot}",
        )
        res = finish_episodes(batch, seq, cfg.budget.work_units_per_case)
        results_all.append(res)
        for i, (r, rows) in enumerate(zip(res, batch["rows"])):
            acc["reward"][i].append(r["reward"])
            acc["reward_strict"][i].append(r["reward_strict"])
            acc["reward_eq"][i].append(r["reward_eq"])
            acc["work"][i].append(r["work_units"])
            acc["attempts"][i].append(r["attempts"])
            if rows:
                chosen = rows[int(r["chosen"])]
                acc["rmse"][i].append(chosen.get("m_rmse_mean", np.nan))
                acc["frame_deg"][i].append(chosen.get("m_frame_geodesic_deg", np.nan))
                acc["success"][i].append(chosen.get("m_success", np.nan))
                acc["success_eq"][i].append(float(chosen.get("m_success_eq", np.nan)) if chosen.get("m_success_eq") is not None else np.nan)
                acc["eq_frame_deg"][i].append(chosen.get("m_eq_frame_deg", np.nan))
    for i in range(len(ids)):
        for m in ("reward", "reward_strict", "reward_eq"):
            per_case.values[m][i] = float(np.mean(acc[m][i]))
        per_case.values["work"][i] = float(np.mean(acc["work"][i]))
        per_case.values["fail"][i] = 0.0
        for k, m in (("rmse", "rmse"), ("frame_deg", "frame_deg"), ("success", "success"), ("success_eq", "success_eq"), ("eq_frame_deg", "eq_frame_deg")):
            v = np.asarray(acc[k][i], dtype=float)
            per_case.values[m][i] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    per_case.values["attempts"] = np.asarray([float(np.mean(a)) for a in acc["attempts"]])
    return per_case, results_all


def stage_sequential(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, workers: int, training_seed: int = 0, max_updates: int | None = None,
    episodes_per_update: int = 64, max_attempts: int = 3, resume: bool = True, log: Log = print,
):
    """PPO for the optional sequential controller with a terminal (private) reward; atomic resumable checkpoints."""

    from rss_hpe.checkpoint import restore_rng, rng_snapshot
    from rss_hpe.sequential import SequentialConfig, SequentialPolicy, finish_episodes, run_episodes, sequential_ppo_update

    paths.ensure()
    entries = get_entries(cfg)
    stats = load_stats(paths, cfg)
    tr_table, va_table = load_table(paths, "train", stats), load_table(paths, "val", stats)
    train_ids = store.case_ids("train", support="supported")
    val_ids = subsample_cases(store, "val", cfg.training.validation_cases, support="supported", seed=cfg.master_seed)
    torch.manual_seed(derive_int_seed(cfg.master_seed, training_seed, 5, stream="policy"))
    seq = SequentialConfig(max_attempts=max_attempts)
    policy = SequentialPolicy(tr_table.x.shape[1], len(entries), max_attempts, cfg.policy.encoder_hidden, cfg.policy.embedding_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.training.learning_rate)
    generator = torch.Generator().manual_seed(derive_int_seed(cfg.master_seed, training_seed, 6, stream="policy"))
    rng = np.random.default_rng(derive_int_seed(cfg.master_seed, training_seed, 7, stream="policy"))
    run_dir = paths.ppo / f"sequential{track_suffix(cfg)}_seed{training_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    last = run_dir / "ckpt_last.pt"
    history, update, total_runs, best_val = [], 0, 0, -math.inf
    if resume and last.exists():
        ck = load_checkpoint(last, expect={"resume_hash": cfg.resume_hash(), "feature_schema_hash": stats.schema_hash})
        policy.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        restore_rng(ck["rng"], generator, {"cases": rng})
        history, update, total_runs, best_val = ck["history"], ck["update"], ck["total_runs"], ck["best_val"]
        log(f"resumed sequential controller from update {update}")
    identity = make_identity(cfg, paths)
    spec = worker_spec(store, cfg, paths)
    final = cfg.training.max_updates if max_updates is None else max_updates
    t0 = time.perf_counter()

    def save(path):
        save_checkpoint(path, _seq_payload(policy, cfg, stats, paths, entries, {"optimizer_state": optimizer.state_dict(), "rng": rng_snapshot(generator, {"cases": rng}), "history": history, "update": update, "total_runs": total_runs, "best_val": best_val, "seq": {"max_attempts": max_attempts}}))

    while update < final:
        ids = [train_ids[i] for i in rng.choice(len(train_ids), size=episodes_per_update, replace=len(train_ids) < episodes_per_update)]
        x, contexts = tr_table.rows(ids)
        policy.eval()
        batch = run_episodes(policy, x, contexts, ids, entries, seq, store=store, spec=spec, identity=identity, total_work_units=cfg.budget.work_units_per_case, prior_loaded=prior_available(paths), workers=workers,
                             generator=generator, deterministic=False, base_seed=derive_int_seed(cfg.master_seed, training_seed, update, stream="solver"), tag="seq_ppo")
        results = finish_episodes(batch, seq, cfg.budget.work_units_per_case)
        returns = np.asarray([results[tr["episode"]]["reward"] for tr in batch["transitions"]], dtype=np.float32)
        policy.train()
        stats_u = sequential_ppo_update(policy, optimizer, batch["transitions"], returns, cfg, rng)
        policy.eval()
        update += 1
        runs = int(sum(len(a) for a in batch["attempts"]))
        total_runs += runs
        rec = {"update": update, "episode_reward_mean": float(np.mean([r["reward"] for r in results])), "attempts_mean": float(np.mean([r["attempts"] for r in results])),
               "work_units_mean": float(np.mean([r["work_units"] for r in results])), "rss_runs": runs, "total_runs": total_runs, "seconds_total": time.perf_counter() - t0, **stats_u}
        if update % cfg.training.validation_every == 0 or update == final:
            pc, _ = eval_sequential(store, cfg, paths, policy, entries, seq, va_table, val_ids, base_seeds=list(cfg.evaluation.validation_solver_seeds)[:1], workers=workers, tag="seq_val")
            rec["val_reward_mean"] = float(np.nanmean(pc.values["reward"]))
            rec["val_attempts_mean"] = float(np.nanmean(pc.values["attempts"]))
            if rec["val_reward_mean"] > best_val:
                best_val = rec["val_reward_mean"]
                save(run_dir / "ckpt_best.pt")
        history.append(rec)
        log(f"seq update {update:3d} | episode r={rec['episode_reward_mean']:+.3f} attempts={rec['attempts_mean']:.2f} work={rec['work_units_mean']:.0f} " + (f"| val r={rec['val_reward_mean']:+.3f} att={rec['val_attempts_mean']:.2f}" if "val_reward_mean" in rec else ""))
        if update % cfg.training.checkpoint_every == 0 or update == final:
            save(last)
            atomic_write_json(run_dir / "training_log.json", history)
    return {"update": update, "total_runs": total_runs, "best_val_reward": best_val, "history": history}


def stage_hybrid_warmstart(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, train_ids: Sequence[str], val_ids: Sequence[str], train_tag: str = "bank_train", val_tag: str = "bank_val", log: Log = print,
) -> dict[str, Any]:
    """Warm-start the HYBRID policy by distilling the configuration bank (see :func:`training.warm_start_hybrid_from_bank`)."""

    from rss_hpe.training import warm_start_hybrid_from_bank

    if cfg.policy.initial_mode != "hybrid":
        raise RuntimeError("hybrid-warm-start needs policy.initial_mode: hybrid (use --policy hybrid).")
    paths.ensure()
    entries = get_entries(cfg)
    stats = load_stats(paths, cfg)
    prior_loaded = prior_available(paths)
    tr_table, va_table = load_table(paths, "train", stats), load_table(paths, "val", stats)
    tr_bank = load_bank(paths, train_ids, entries, train_tag, cfg.reward.track)
    va_bank = load_bank(paths, val_ids, entries, val_tag, cfg.reward.track)
    x_tr, ctx_tr = tr_table.rows(train_ids)
    x_va, ctx_va = va_table.rows(val_ids)
    wu = cfg.budget.work_units_per_case
    v_tr = validity_matrix(ctx_tr, entries, wu, prior_loaded)
    v_va = validity_matrix(ctx_va, entries, wu, prior_loaded)
    torch.manual_seed(derive_int_seed(cfg.master_seed, 11, stream="policy"))
    policy = build_policy(cfg, tr_table.x.shape[1], None)
    t0 = time.perf_counter()
    history = warm_start_hybrid_from_bank(
        policy, x_tr, ctx_tr, tr_bank.reward, v_tr, x_va, ctx_va, va_bank.reward, v_va, entries, work_units=wu, prior_loaded=prior_loaded,
        temperature=cfg.training.bc_temperature, epochs=cfg.training.warm_start_epochs, lr=cfg.training.warm_start_lr, seed=cfg.master_seed,
    )
    ident = make_identity(cfg, paths)
    payload = policy_checkpoint_payload(
        policy, cfg, feature_schema_hash=stats.schema_hash, feature_stats_hash=stats.fitted_on_hash, prior_id=ident.prior_id, scales_id=ident.scales_id, entries=None,
        extra={"stage": "hybrid_bank_distillation_warm_start", "history": history.__dict__},
    )
    save_checkpoint(warm_dir(paths, cfg) / "hybrid_policy.pt", payload)
    report = {"best_epoch": history.best_epoch, "train_loss": history.train_loss[-1:], "val_loss": history.val_loss[-1:], "seconds": time.perf_counter() - t0}
    atomic_write_json(warm_dir(paths, cfg) / "hybrid_report.json", report)
    log(f"hybrid warm start (bank distillation): best epoch {history.best_epoch}, val loss {history.val_loss[-1:]}")
    return report

