"""Command-line interface for the RSS hyperparameter estimator: ``python -m rss_hpe <command>``.

Every command is resumable (archives are keyed caches, checkpoints are atomic, dataset generation journals finished cases)
and takes a validated YAML configuration (``configs/hpe/*.yaml``). The legacy ``python -m rss ...`` CLI is unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from rss_hpe.config import ExperimentConfig


def _add_common(p: argparse.ArgumentParser, *, dataset: bool = True) -> None:
    p.add_argument("--config", default="configs/hpe/pilot.yaml", help="Validated YAML configuration (default: configs/hpe/pilot.yaml).")
    p.add_argument("--run-dir", default=None, help="Run directory (default: <run.output_root>/<run.name> from the config).")
    if dataset:
        p.add_argument("--dataset", required=True, help="Dataset directory produced by `generate`.")
    p.add_argument("--workers", type=int, default=None, help="Worker processes (default: run.workers, 0 = auto).")
    p.add_argument("--track", choices=("strict", "equivalence"), default=None, help="Override reward.track: the primary reward used for training, selection and the oracle.")
    p.add_argument("--policy", choices=("categorical_portfolio", "hybrid"), default=None, help="Override policy.initial_mode.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rss_hpe", description="RSS hyperparameter estimator")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="Record legacy conventions as executed checks and compare the frozen legacy fixture.")
    audit.add_argument("--output", default=None, help="Write audit.json here.")
    audit.add_argument("--write-fixture", default=None, help="(Re)generate the legacy regression fixture at this path (only when legacy code changed on purpose).")

    gen = sub.add_parser("generate", help="Generate the synthetic dataset (resumable) and run integrity checks.")
    _add_common(gen, dataset=False)
    gen.add_argument("--output", required=True, help="Dataset directory.")
    gen.add_argument("--cases", type=int, default=None, help="Number of core parent groups (default: dataset.n_parent_cases).")
    gen.add_argument("--suite", choices=("core", "replication", "ood", "all"), default="core")

    chk = sub.add_parser("check-data", help="Integrity checks: hashes, parent-group split isolation, public-only observers, clean round trip.")
    chk.add_argument("--dataset", required=True)
    chk.add_argument("--shallow", action="store_true", help="Skip the per-case deep checks.")

    feat = sub.add_parser("fit-features", aliases=["build-features"], help="Fit feature statistics on TRAIN only, then extract all splits.")
    _add_common(feat)
    feat.add_argument("--splits", nargs="*", default=["train", "val", "test", "replication", "ood"])

    prior = sub.add_parser("fit-source-prior", help="Train, validate and freeze the joint AR source prior on clean TRAINING sources.")
    _add_common(prior)

    scales = sub.add_parser("fit-loss-scales", help="Fit the fixed training-derived loss-term scales (TRAIN only).")
    _add_common(scales)
    scales.add_argument("--cases", type=int, default=400)

    prof = sub.add_parser("profile", help="Serial timing of representative RSS calls and features (sizes all later experiments).")
    _add_common(prof)
    prof.add_argument("--split", default="train")
    prof.add_argument("--cases", type=int, default=12)
    prof.add_argument("--work-units", type=int, default=None)

    ev = sub.add_parser("evaluate-portfolio", help="Build the configuration-evaluation archive (every valid portfolio entry x case x seed).")
    _add_common(ev)
    ev.add_argument("--split", choices=("train", "val"), required=True)
    ev.add_argument("--pilot", action="store_true", help="Use training.pilot_unique_training_groups groups and pilot seeds (design Sec. 11.2).")
    ev.add_argument("--groups", type=int, default=None, help="Number of parent groups (default: all).")
    ev.add_argument("--seeds", type=int, default=None, help="Number of solver seeds (default: pilot seeds / validation seed list).")
    ev.add_argument("--supported-only", action="store_true", help="Restrict to the supported training track (default for train).")
    ev.add_argument("--max-runs", type=int, default=None, help="Stop after this many NEW runs (resume later).")
    ev.add_argument("--max-hours", type=float, default=None, help="Stop after this wall-clock budget (resume later).")
    ev.add_argument("--tag", default=None)

    ws = sub.add_parser("warm-start", help="Supervised selectors from the archive: reward-weighted BC policy, regression ranker, quality scorer.")
    _add_common(ws)
    ws.add_argument("--train-tag", default="bank_train")
    ws.add_argument("--val-tag", default="bank_val")

    hw = sub.add_parser("hybrid-warm-start", help="Warm-start the HYBRID policy by distilling the configuration bank (needs the train and val bank archives).")
    _add_common(hw)
    hw.add_argument("--train-tag", default="bank_train")
    hw.add_argument("--val-tag", default="bank_val")

    tr = sub.add_parser("train", help="On-policy PPO for the contextual bandit (atomic resumable checkpoints).")
    _add_common(tr)
    tr.add_argument("--seed", type=int, default=0, help="Outer training seed index.")
    tr.add_argument("--init", choices=("random", "warm"), default="random")
    tr.add_argument("--max-updates", type=int, default=None)
    tr.add_argument("--stop-after", type=int, default=None, help="Stop after this many updates in THIS invocation (resume continues).")
    tr.add_argument("--no-resume", action="store_true")
    tr.add_argument("--sequential", action="store_true", help="Optional M4: train the multi-attempt sequential controller instead (terminal private reward, observable-only state).")
    tr.add_argument("--episodes", type=int, default=64, help="Episodes per update for --sequential.")
    tr.add_argument("--max-attempts", type=int, default=3)

    val = sub.add_parser("validate", help="Compare all methods on the VALIDATION split (paired seeds, parent-group bootstrap).")
    _add_common(val)
    val.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH", help="Named policy checkpoints (portfolio or hybrid).")
    val.add_argument("--groups", type=int, default=None)
    val.add_argument("--manuscript-cases", type=int, default=0, help="Also run the manuscript PSO replication on this many supported cases.")
    val.add_argument("--train-groups", type=int, default=None, help="Training groups of the training bank to use for selecting the fixed configuration.")

    inf = sub.add_parser("infer", help="Estimate sources for an observer .npz using ONLY observer information and saved model state.")
    inf.add_argument("--observer", required=True)
    inf.add_argument("--checkpoint", required=True)
    inf.add_argument("--run-dir", default=None)
    inf.add_argument("--output", default=None)
    inf.add_argument("--solver-seed", type=int, default=0)
    inf.add_argument("--top-k", type=int, default=1)
    inf.add_argument("--scorer", default=None)

    ev2 = sub.add_parser("evaluate", help="Final evaluation on the TEST split. With --locked the models are frozen and the test set is spent once.")
    _add_common(ev2)
    ev2.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    ev2.add_argument("--split", choices=("test", "replication", "ood"), default="test")
    ev2.add_argument("--locked", action="store_true")
    ev2.add_argument("--allow-rerun", action="store_true", help="Re-run a locked evaluation (recorded as a re-run).")
    ev2.add_argument("--manuscript-cases", type=int, default=0)
    ev2.add_argument("--groups", type=int, default=None)

    smoke = sub.add_parser("smoke", help="16-case end-to-end smoke run (generate -> features -> prior -> archive -> train -> validate -> infer).")
    smoke.add_argument("--config", default="configs/hpe/smoke.yaml")
    smoke.add_argument("--cases", type=int, default=16)
    smoke.add_argument("--output", default="outputs/hpe/smoke")
    smoke.add_argument("--workers", type=int, default=None)
    return parser


def _load(args, *, need_dataset: bool = True):
    from rss_hpe.datastore import DatasetStore
    from rss_hpe.pipeline import RunPaths

    cfg = ExperimentConfig.load(args.config)
    if getattr(args, "track", None) or getattr(args, "policy", None):
        d = cfg.to_dict()
        if args.track:
            d["reward"]["track"] = args.track
        if args.policy:
            d["policy"]["initial_mode"] = args.policy
        cfg = ExperimentConfig.from_dict(d)
    run_dir = Path(args.run_dir) if args.run_dir else cfg.run_dir()
    paths = RunPaths(run_dir).ensure()
    cfg.write_resolved(run_dir)
    store = DatasetStore(args.dataset) if need_dataset else None
    workers = args.workers if args.workers is not None else cfg.n_workers()
    if workers <= 0:
        workers = cfg.n_workers()
    return cfg, store, paths, workers


def _parse_checkpoints(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--checkpoint expects NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        out[name] = path
    return out


def _train_ids(store, cfg, groups):
    from rss_hpe.experiments import subsample_cases

    return subsample_cases(store, "train", groups, support="supported", seed=cfg.master_seed)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cmd = args.command
    if cmd == "audit":
        from rss_hpe.audit import run_audit
        from rss_hpe.legacy_fixture import write_legacy_fixture

        if args.write_fixture:
            print(f"wrote {write_legacy_fixture(args.write_fixture)}")
        report = run_audit()
        text = json.dumps(report, indent=2, default=str)
        if args.output:
            Path(args.output).mkdir(parents=True, exist_ok=True)
            (Path(args.output) / "audit.json").write_text(text)
        print(text)
        return
    if cmd == "generate":
        from rss_hpe.simulator import SimulatorConfig, check_dataset, generate_dataset
        from rss_hpe.simulator.dataset_io import raise_on_failure

        cfg = ExperimentConfig.load(args.config)
        workers = args.workers if args.workers else cfg.n_workers()
        sim = SimulatorConfig.from_dict(simulator_dict(cfg))
        suites = {"core": [("core", args.cases or cfg.dataset.n_parent_cases)], "replication": [("replication", cfg.dataset.replication_cases)], "ood": [("ood", cfg.dataset.ood_cases)]}
        todo = suites[args.suite] if args.suite != "all" else [("core", args.cases or cfg.dataset.n_parent_cases)] + ([("replication", cfg.dataset.replication_cases)] if cfg.dataset.replication_cases else []) + ([("ood", cfg.dataset.ood_cases)] if cfg.dataset.extra_ood_suite and cfg.dataset.ood_cases else [])
        for suite, n in todo:
            if n <= 0:
                continue
            tick = time.perf_counter()
            info = generate_dataset(sim, args.output, n, cfg.dataset.variants_per_parent if suite == "core" else 1, workers=workers, suite=suite,
                                    progress=lambda d, t: print(f"\r  {suite}: {d}/{t}", end="", file=sys.stderr, flush=True) if d % 200 == 0 or d == t else None)
            print(f"\n{suite}: {info['n_cases']} cases ({info['generated']} new) in {time.perf_counter() - tick:.1f}s, dataset_id {info['dataset_id'][:12]}")
        report = check_dataset(args.output)
        failed = [k for k, v in report["checks"].items() if not v["ok"]]
        print("integrity:", "OK" if not failed else f"FAILED {failed}")
        raise_on_failure(report)
        return
    if cmd == "check-data":
        from rss_hpe.simulator import check_dataset

        report = check_dataset(args.dataset, deep=not args.shallow)
        failed = [k for k, v in report["checks"].items() if not v["ok"]]
        print(json.dumps({"ok": not failed, "failed": failed, "checks": {k: v["ok"] for k, v in report["checks"].items()}}, indent=2))
        raise SystemExit(1 if failed else 0)
    if cmd == "infer":
        from rss_hpe.inference import infer_file

        out = Path(args.output) if args.output else Path(args.observer).with_suffix("").parent / (Path(args.observer).stem + "_rss_hpe")
        summary = infer_file(args.observer, args.checkpoint, out, run_dir=args.run_dir, solver_seed=args.solver_seed, top_k=args.top_k, scorer_path=args.scorer)
        print(json.dumps({"output": str(out), "status": summary["status"], "failure_reason": summary["failure_reason"], "truth_used": False}, indent=2))
        return
    if cmd == "smoke":
        from rss_hpe.smoke import run_smoke

        raise SystemExit(0 if run_smoke(args.config, args.output, args.cases, args.workers) else 1)

    cfg, store, paths, workers = _load(args)
    from rss_hpe import experiments as ex
    from rss_hpe import pipeline as pl

    if cmd in ("fit-features", "build-features"):
        pl.stage_features(store, cfg, paths, workers, splits=args.splits)
    elif cmd == "fit-source-prior":
        pl.stage_prior(store, cfg, paths, device=cfg.run.device)
    elif cmd == "fit-loss-scales":
        pl.stage_scales(store, cfg, paths, n_cases=args.cases)
    elif cmd == "profile":
        report = ex.stage_profile(store, cfg, paths, split=args.split, n_cases=args.cases, work_units=args.work_units)
        print(json.dumps({k: v for k, v in report.items() if k not in ("cases",)}, indent=2)[:6000])
    elif cmd == "evaluate-portfolio":
        if args.split == "train":
            groups = cfg.training.pilot_unique_training_groups if args.pilot else args.groups
            ids = ex.subsample_cases(store, "train", groups, support="supported", seed=cfg.master_seed, nested_from=cfg.training.pilot_unique_training_groups)
            seeds = ex.train_seed_list(cfg)[: args.seeds or len(ex.train_seed_list(cfg))]
            tag = args.tag or "bank_train"
        else:
            ids = ex.subsample_cases(store, "val", args.groups, seed=cfg.master_seed)
            seeds = list(cfg.evaluation.validation_solver_seeds)[: args.seeds or len(cfg.evaluation.validation_solver_seeds)]
            tag = args.tag or "bank_val"
        ex.stage_bank(store, cfg, paths, split=args.split, case_ids=ids, base_seeds=seeds, tag=tag, workers=workers, max_runs=args.max_runs,
                      max_seconds=None if args.max_hours is None else args.max_hours * 3600.0)
    elif cmd == "warm-start":
        train_ids = sorted({r["case_id"] for r in _archive_rows(paths, args.train_tag)})
        val_ids = sorted({r["case_id"] for r in _archive_rows(paths, args.val_tag)})
        ex.stage_warmstart(store, cfg, paths, train_ids=train_ids, val_ids=val_ids, train_tag=args.train_tag, val_tag=args.val_tag)
    elif cmd == "hybrid-warm-start":
        train_ids = sorted({r["case_id"] for r in _archive_rows(paths, args.train_tag)})
        val_ids = sorted({r["case_id"] for r in _archive_rows(paths, args.val_tag)})
        ex.stage_hybrid_warmstart(store, cfg, paths, train_ids=train_ids, val_ids=val_ids, train_tag=args.train_tag, val_tag=args.val_tag)
    elif cmd == "train" and args.sequential:
        out = ex.stage_sequential(store, cfg, paths, workers=workers, training_seed=args.seed, max_updates=args.max_updates, episodes_per_update=args.episodes, max_attempts=args.max_attempts, resume=not args.no_resume)
        print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=2))
    elif cmd == "train":
        state = ex.stage_ppo(store, cfg, paths, workers=workers, training_seed=args.seed, init=args.init, max_updates=args.max_updates, resume=not args.no_resume, stop_after_updates=args.stop_after)
        print(json.dumps({"updates": state.update, "total_runs": state.total_runs, "total_work_units": state.total_work_units, "best_val_reward": state.best_val_reward}, indent=2))
    elif cmd in ("validate", "evaluate"):
        _run_comparison(args, cfg, store, paths, workers, locked=(cmd == "evaluate" and args.locked))
    else:  # pragma: no cover
        raise SystemExit(f"unknown command {cmd}")


def _archive_rows(paths, tag):
    from rss_hpe.archive import Archive

    return list(Archive(paths.archive / tag).rows())


def simulator_dict(cfg: ExperimentConfig) -> dict:
    """Map the experiment ``dataset`` section onto :class:`SimulatorConfig` keys (strict; overrides last)."""

    d = cfg.dataset
    base = {
        "master_seed": cfg.master_seed,
        "fs_choices": list(d.sampling_hz),
        "duration_range_s": list(d.duration_sec),
        "pitch_bound_rad": d.pitch_abs_max_rad,
        "split_fractions": list(d.split_fractions),
        "offsets_enabled": bool(d.include_true_source_offsets),
    }
    if d.regime_weights:
        base["regime_weights"] = dict(d.regime_weights)
    base.update(d.simulator_overrides)
    return base


def _run_comparison(args, cfg, store, paths, workers, *, locked: bool) -> None:
    from rss_hpe import experiments as ex
    from rss_hpe.checkpoint import atomic_write_json
    from rss_hpe.plots import plot_method_rewards

    split = "val" if args.command == "validate" else args.split
    if args.command == "validate":
        banked = sorted({r["case_id"] for r in _archive_rows(paths, "bank_val")})
        ids = banked if args.groups is None else [c for c in ex.subsample_cases(store, "val", args.groups, seed=cfg.master_seed) if c in set(banked)]
        bank_tag = "bank_val"
    else:
        ids = ex.subsample_cases(store, split, args.groups, seed=cfg.master_seed)
        bank_tag = f"bank_{split}"
    ckpts = _parse_checkpoints(args.checkpoint)
    hybrids, sequentials = {}, {}
    from rss_hpe.checkpoint import load_checkpoint

    portfolio_ckpts = {}
    for name, path in ckpts.items():
        kind = load_checkpoint(path)["kind"]
        {"hybrid": hybrids, "sequential": sequentials}.get(kind, portfolio_ckpts)[name] = path
    train_tag = "bank_train"
    train_ids = sorted({r["case_id"] for r in _archive_rows(paths, train_tag)})
    if not train_ids:
        raise SystemExit("No training bank archive found: run `evaluate-portfolio --split train` first (the tuned fixed configuration is chosen on training data).")
    seeds = list(cfg.evaluation.validation_solver_seeds)
    lock = paths.reports / f"{split}{ex.track_suffix(cfg)}.lock.json"
    if locked:
        if lock.exists() and not args.allow_rerun:
            raise SystemExit(f"{lock} exists: the {split} split was already evaluated with locked models. Use --allow-rerun to repeat (recorded).")
        selection_path = paths.reports / f"selection{ex.track_suffix(cfg)}.json"
        if not selection_path.exists():
            raise SystemExit("No frozen selection (reports/selection.json): run `validate` first so every choice is made on training/validation data.")
        selection = json.loads(selection_path.read_text())
        from rss_hpe.pipeline import make_identity

        atomic_write_json(lock, {"checkpoints": {k: str(v) for k, v in ckpts.items()}, "selection": selection, "identity": make_identity(cfg, paths).__dict__, "time": time.time(), "rerun": lock.exists()})
        # the held-out bank is built only now, with the frozen configuration list and paired validation seeds
        ex.stage_bank(store, cfg, paths, split=split, case_ids=ids, base_seeds=seeds, tag=bank_tag, workers=workers)
    else:
        selection = None
    report = ex.compare_methods(
        store, cfg, paths, split=split, ids=ids, bank_tag=bank_tag, train_bank_tag=train_tag, train_ids=train_ids, base_seeds=seeds, workers=workers,
        checkpoints=portfolio_ckpts, include_hybrid=hybrids, include_manuscript=args.manuscript_cases, scorer_name="bc_policy", selection=selection, include_sequential=sequentials,
    )
    if args.command == "validate":
        atomic_write_json(paths.reports / f"selection{ex.track_suffix(cfg)}.json", report["selection"])
    prefix = f"{split}{ex.track_suffix(cfg)}{'_locked' if locked else ''}"
    plot_method_rewards(paths.reports / f"{prefix}_rewards.png", report, "supported")
    print((paths.reports / f"{split}{ex.track_suffix(cfg)}_comparison.md").read_text())


if __name__ == "__main__":
    main()
