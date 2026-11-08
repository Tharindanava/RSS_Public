"""Stage functions shared by the command line, the smoke test and the experiments.

Each stage reads/writes a fixed layout under the run directory so every command is resumable and independently
re-runnable::

    <run>/resolved_config.json   <run>/features/{stats.npz,stats.json,<split>.npz}   <run>/prior/prior.pt
    <run>/scales.json            <run>/archive/<name>/records.jsonl                 <run>/warmstart/...
    <run>/ppo/seed<k>/ckpt_*.pt  <run>/reports/...

Truth is read only by stages that legitimately need it (source-prior training, loss-scale fitting on TRAINING cases,
the reward worker and the evaluation reports); feature extraction and the policy see observers only.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from rss_hpe.actions import CaseContext
from rss_hpe.checkpoint import atomic_write_json
from rss_hpe.config import ExperimentConfig
from rss_hpe.datastore import DatasetStore
from rss_hpe.featuretable import FeatureTable, save_feature_table
from rss_hpe.features import FeatureBank, FeatureConfig, FittedFeatureStats
from rss_hpe.records import canonical_json, sha256_hex
from rss_hpe.training import EvalIdentity

REPO_ROOT = Path(__file__).resolve().parents[1]
# Source files whose content changes what an RSS run (preprocess + solve) returns. Scoring code (rewards.py) only scores the
# stored result and both reward tracks are stored in every row, so it is deliberately NOT part of the run identity.
_RUN_RELEVANT = (
    "rss_hpe/geometry.py", "rss_hpe/geometry_torch.py", "rss_hpe/solvers.py", "rss_hpe/runner.py",
    "rss_hpe/records.py", "rss/solver.py", "rss/model.py", "rss/ssa_preprocessing.py", "rss/mutual_information.py",
)
_RUN_RELEVANT_DIRS = ("rss_hpe/losses", "rss_hpe/preprocessing")


def source_fingerprint() -> str:
    """Hash of the code that determines RSS-run results (part of every archive cache key)."""

    digest = hashlib.sha256()
    files = [REPO_ROOT / f for f in _RUN_RELEVANT]
    for directory in _RUN_RELEVANT_DIRS:
        files += sorted((REPO_ROOT / directory).glob("*.py"))
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


class RunPaths:
    def __init__(self, run_dir: str | Path):
        self.run = Path(run_dir)
        self.features = self.run / "features"
        self.prior = self.run / "prior"
        self.scales = self.run / "scales.json"
        self.archive = self.run / "archive"
        self.warmstart = self.run / "warmstart"
        self.ppo = self.run / "ppo"
        self.reports = self.run / "reports"

    def ensure(self) -> "RunPaths":
        for d in (self.run, self.features, self.prior, self.archive, self.warmstart, self.ppo, self.reports):
            d.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def stats(self) -> Path:
        return self.features / "stats"

    @property
    def prior_path(self) -> Path:
        return self.prior / "prior.pt"


def feature_config(cfg: ExperimentConfig) -> FeatureConfig:
    allowed = set(FeatureConfig.__dataclass_fields__)
    data = {k: v for k, v in cfg.features.__dict__.items() if k in allowed}
    return FeatureConfig.from_dict(data)


# --------------------------------------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------------------------------------
_FEATURE_STATE: dict[str, Any] = {}


def _init_feature_worker(root: str, config: dict[str, Any]) -> None:
    import torch

    torch.set_num_threads(1)
    _FEATURE_STATE["store"] = DatasetStore(root, cache_size=2)
    _FEATURE_STATE["bank"] = FeatureBank(FeatureConfig.from_dict(config))


def _feature_job(case_id: str):
    store, bank = _FEATURE_STATE["store"], _FEATURE_STATE["bank"]
    observer = store.observer(case_id)  # public observer only
    raw = bank.extract(observer)
    ctx = CaseContext.from_observer(observer)
    return case_id, raw.values, raw.available, ctx, raw.timings


def extract_features(
    store: DatasetStore, fconfig: FeatureConfig, case_ids: Sequence[str], workers: int
) -> tuple[np.ndarray, np.ndarray, list[CaseContext], dict[str, float]]:
    """Features (raw, unnormalised) + availability + public case contexts for ``case_ids``, in order."""

    case_ids = list(case_ids)
    timings: dict[str, float] = {}
    results = {}
    if workers <= 1 or len(case_ids) < 64:
        _init_feature_worker(str(store.root), fconfig.to_dict())
        for cid in case_ids:
            results[cid] = _feature_job(cid)
    else:
        from rss_hpe.worker import limit_threads

        limit_threads()
        context = mp.get_context("spawn")
        with context.Pool(workers, initializer=_init_feature_worker, initargs=(str(store.root), fconfig.to_dict())) as pool:
            for out in pool.imap_unordered(_feature_job, case_ids, chunksize=32):
                results[out[0]] = out
    values = np.stack([results[c][1] for c in case_ids])
    available = np.stack([results[c][2] for c in case_ids])
    contexts = [results[c][3] for c in case_ids]
    for c in case_ids:
        for k, v in results[c][4].items():
            timings[k] = timings.get(k, 0.0) + float(v)
    return values, available, contexts, timings


def stage_features(
    store: DatasetStore,
    cfg: ExperimentConfig,
    paths: RunPaths,
    workers: int,
    splits: Sequence[str] = ("train", "val", "test", "replication", "ood"),
    *,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fit global feature statistics on the TRAINING split only, then extract every requested split with them."""

    paths.ensure()
    fconfig = feature_config(cfg)
    bank = FeatureBank(fconfig)
    report: dict[str, Any] = {"schema_hash": bank.schema.schema_hash(), "dim": bank.schema.dim, "splits": {}}
    train_ids = store.case_ids("train")
    if not train_ids:
        raise RuntimeError("The dataset has no training cases to fit feature statistics on.")
    tick = time.perf_counter()
    values, available, contexts, timings = extract_features(store, fconfig, train_ids, workers)
    stats = FittedFeatureStats.fit(
        values, available, bank.schema, method=cfg.features.normalization,
        pca_components=cfg.features.pca_components, fit_id=sha256_hex(store.dataset_id, "train"), case_ids=train_ids,
    )
    stats.save(paths.stats)
    save_feature_table(paths.features / "train.npz", train_ids, values, available, contexts, schema_hash=bank.schema.schema_hash())
    report["splits"]["train"] = {"n": len(train_ids), "seconds": time.perf_counter() - tick, "feature_seconds_by_group": timings}
    log(f"features: fitted on {len(train_ids)} training cases (dim {bank.schema.dim} -> {stats.output_dim}) in {report['splits']['train']['seconds']:.1f}s")
    for split in splits:
        if split == "train":
            continue
        ids = store.case_ids(split)
        if not ids:
            continue
        tick = time.perf_counter()
        v, a, c, t = extract_features(store, fconfig, ids, workers)
        save_feature_table(paths.features / f"{split}.npz", ids, v, a, c, schema_hash=bank.schema.schema_hash())
        report["splits"][split] = {"n": len(ids), "seconds": time.perf_counter() - tick, "feature_seconds_by_group": t}
        log(f"features: {split}: {len(ids)} cases in {report['splits'][split]['seconds']:.1f}s")
    report["stats_fitted_on"] = "train_only"
    report["stats_fit_id"] = stats.fitted_on_hash
    atomic_write_json(paths.features / "report.json", report)
    return report


def load_stats(paths: RunPaths, cfg: ExperimentConfig) -> FittedFeatureStats:
    bank = FeatureBank(feature_config(cfg))
    return FittedFeatureStats.load(paths.stats, bank.schema)


def load_table(paths: RunPaths, split: str, stats: FittedFeatureStats) -> FeatureTable:
    return FeatureTable.load(paths.features / f"{split}.npz", stats)


# --------------------------------------------------------------------------------------------------------------------
# identities for the run cache
# --------------------------------------------------------------------------------------------------------------------
def file_identity(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "none"


def make_identity(cfg: ExperimentConfig, paths: RunPaths) -> EvalIdentity:
    prior_id = "none"
    if paths.prior_path.exists():
        from rss_hpe.losses.source_prior import load_prior, prior_identity

        prior_id = prior_identity(load_prior(paths.prior_path))
    scales_id = "unit"
    if paths.scales.exists():
        from rss_hpe.losses.scales import LossScales

        scales_id = LossScales.load(paths.scales).scale_id
    reward_id = sha256_hex(canonical_json({k: v for k, v in cfg.reward.__dict__.items() if k != "track"}))[:12]
    return EvalIdentity(code_id=source_fingerprint(), scales_id=scales_id, prior_id=prior_id, reward_id=reward_id)


def worker_spec(store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, with_equivalence: bool = True) -> dict[str, Any]:
    from rss_hpe.worker import make_spec

    return make_spec(
        dataset_root=str(store.root),
        runner_cfg=cfg.runner_config().__dict__,
        reward_cfg=cfg.reward.__dict__,
        scales_path=str(paths.scales) if paths.scales.exists() else None,
        prior_path=str(paths.prior_path) if paths.prior_path.exists() else None,
        with_equivalence=with_equivalence,
    )


def prior_available(paths: RunPaths) -> bool:
    return paths.prior_path.exists()


# --------------------------------------------------------------------------------------------------------------------
# source prior and loss scales (training data only)
# --------------------------------------------------------------------------------------------------------------------
def _ranking_cases(store: DatasetStore, ids: Sequence[str], limit: int, seed: int = 0) -> list[tuple[np.ndarray, float, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ids = list(ids)
    if len(ids) > limit:
        ids = [ids[i] for i in sorted(rng.choice(len(ids), size=limit, replace=False))]
    cases = []
    for cid in ids:
        observer = store.observer(cid)  # the PUBLIC measured quaternions: what an RSS candidate is scored on at inference
        cases.append((observer.q_r, observer.fs, store.truth(cid).a_true))  # truth only supplies A_true for validation
    return cases


def stage_prior(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, device: str = "cpu", log: Callable[[str], None] = print
) -> dict[str, Any]:
    """Train the joint AR source prior on CLEAN TRAINING sources of the supported track, validate it, freeze it and save it."""

    from rss_hpe.losses.source_prior import PriorConfig, save_prior, train_source_prior, validate_frame_ranking

    paths.ensure()
    sp = cfg.source_prior
    train_ids = store.case_ids("train", support="supported")
    val_ids = store.case_ids("val", support="supported")
    if not train_ids or not val_ids:
        raise RuntimeError("Source-prior training needs supported training and validation cases.")
    train = [(store.truth(c).theta_s, float(store.row(c)["fs"])) for c in train_ids]
    val = [(store.truth(c).theta_s, float(store.row(c)["fs"])) for c in val_ids]
    tick = time.perf_counter()
    prior, history = train_source_prior(
        train, val, PriorConfig(order=sp.order, hidden=sp.hidden), seed=sp.seed, device=device, max_epochs=sp.max_epochs, patience=sp.patience,
    )
    prior.freeze()
    identity = save_prior(
        paths.prior_path, prior,
        extra={"dataset_id": store.dataset_id, "n_train_sources": len(train), "n_val_sources": len(val), "trained_on": "clean training sources (support=supported)"},
    )
    seconds = time.perf_counter() - tick
    report: dict[str, Any] = {"prior_identity": identity, "seconds": seconds, "n_train": len(train), "n_val": len(val), "history": history}
    # validation: does the prior rank the true frame first? (validation split; controls and OOD reported separately)
    prior_cpu = prior.to("cpu")
    for name, ids, limit in (
        ("val_supported", val_ids, 150),
        ("val_ambiguous_controls", store.case_ids("val", support="ambiguous"), 60),
        ("ood_suite", store.case_ids(None, suite="ood"), 100),
    ):
        if ids:
            report[f"ranking_{name}"] = validate_frame_ranking(prior_cpu, _ranking_cases(store, ids, limit), seed=0)
    atomic_write_json(paths.prior / "validation.json", report)
    sup = report.get("ranking_val_supported", {})
    log(
        f"prior {identity[:12]}: {len(train)} train / {len(val)} val sources, {seconds:.0f}s; frame ranking on validation "
        + ", ".join(f"{k}: true lowest {sup[k]['frac_true_lowest']:.2f}" for k in ("haar_random", "signed_permutations") if k in sup)
    )
    return report


def stage_scales(
    store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, *, n_cases: int = 400, log: Callable[[str], None] = print
) -> dict[str, Any]:
    """Fit the fixed, training-derived loss-term scales on TRAINING cases (supported track) and save them."""

    from rss_hpe.losses.registry import RECIPES, TERMS
    from rss_hpe.losses.scales import fit_loss_scales
    from rss_hpe.preprocessing import preprocess
    from rss_hpe.records import SSASpec

    prior = None
    if paths.prior_path.exists():
        from rss_hpe.losses.source_prior import load_prior

        prior = load_prior(paths.prior_path)
    from rss_hpe.portfolio import default_portfolio

    used = {r for r in cfg.policy.recipe_menu} | {e.recipe for e in default_portfolio()}
    wanted = {t for r in used if r in RECIPES for t in RECIPES[r].term_names}
    terms = [
        t for t, spec in TERMS.items()
        if t in wanted and not spec.diagnostic_only and (prior is not None or not spec.requires_prior) and not spec.requires_calibration
    ]
    ids = store.case_ids("train", support="supported")
    rng = np.random.default_rng(cfg.master_seed)
    if len(ids) > n_cases:
        ids = [ids[i] for i in sorted(rng.choice(len(ids), size=n_cases, replace=False))]

    def cases():
        for cid in ids:
            observer = store.observer(cid)
            bias = "known_rest" if (observer.has_known_rest and observer.bias_protocol == "known_rest") else "none"
            q = preprocess(observer, SSASpec(False), bias).q
            yield q, observer.fs, store.truth(cid).a_true  # truth: training cases only, to place reference frames

    tick = time.perf_counter()
    scales = fit_loss_scales(cases(), terms, n_random_frames=8, seed=cfg.master_seed, prior=prior)
    scales.save(paths.scales)
    report = {"scale_id": scales.scale_id, "scales": scales.to_dict(), "n_cases": len(ids), "seconds": time.perf_counter() - tick}
    atomic_write_json(paths.reports / "loss_scales.json", report)
    log(f"loss scales {scales.scale_id}: {len(terms)} terms fitted on {len(ids)} training cases ({report['seconds']:.0f}s)")
    return report


def migrate_archive_keys(store: DatasetStore, cfg: ExperimentConfig, paths: RunPaths, tag: str, *, log: Callable[[str], None] = print) -> int:
    """Re-key an archive under the CURRENT run identity (used once when only scoring code changed: the stored RSS results are
    unaffected). Rows keep every field; only ``key`` is recomputed from the stored case, configuration, seed and budget."""

    from rss_hpe.archive import Archive, run_key
    from rss_hpe.records import HPEConfig

    directory = paths.archive / tag
    old = Archive(directory)
    rows = list(old.rows())
    old.close()
    identity = make_identity(cfg, paths)
    migrated = []
    for row in rows:
        config = HPEConfig.from_canonical(row["config"])
        row = dict(row)
        row["key"] = run_key(store.content_hash(row["case_id"]), config.canonical(), int(row["solver_seed"]), code_id=identity.code_id, scales_id=identity.scales_id, prior_id=identity.prior_id,
                             budget=config.work_units, dtype=identity.dtype, reward_id=identity.reward_id)
        migrated.append(row)
    backup = directory / "records.pre_migration.jsonl"
    if not backup.exists():
        (directory / "records.jsonl").replace(backup)
    else:
        (directory / "records.jsonl").unlink()
    new = Archive(directory)
    new.add_many(migrated)
    new.close()
    log(f"migrated {len(migrated)} rows of {tag} to run identity {identity.code_id}")
    return len(migrated)
