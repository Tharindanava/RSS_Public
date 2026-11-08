"""16-case end-to-end smoke run: every stage on a tiny dataset with tiny budgets.

It demonstrates that the whole chain (generation -> integrity -> features -> frozen source prior -> loss scales ->
configuration archive -> supervised warm start -> PPO (categorical and hybrid, with checkpoint resume) -> validation ->
inference WITHOUT any truth file) produces finite artifacts. It is a plumbing check, NOT a research result.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
import traceback
from typing import Any, Callable

import numpy as np

from rss_hpe.config import ExperimentConfig
from rss_hpe.datastore import DatasetStore


def run_smoke(config_path: str | Path, output: str | Path, n_cases: int = 16, workers: int | None = None, log: Callable[[str], None] = print) -> bool:
    from rss_hpe import experiments as ex
    from rss_hpe import pipeline as pl
    from rss_hpe.checkpoint import atomic_write_json, load_checkpoint
    from rss_hpe.cli import simulator_dict
    from rss_hpe.inference import infer_file
    from rss_hpe.plots import plot_method_rewards, plot_reconstruction, plot_training
    from rss_hpe.simulator import SimulatorConfig, check_dataset, generate_dataset

    started = time.perf_counter()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig.load(config_path)
    n_workers = workers if workers else cfg.n_workers()
    checks: dict[str, dict[str, Any]] = {}

    def step(name: str):
        class _Ctx:
            def __enter__(self_inner):
                self_inner.t = time.perf_counter()
                log(f"[smoke] {name} ...")
                return self_inner

            def __exit__(self_inner, exc_type, exc, tb):
                checks[name] = {"ok": exc is None, "seconds": round(time.perf_counter() - self_inner.t, 2), "error": None if exc is None else "".join(traceback.format_exception_only(exc_type, exc)).strip()}
                if exc is not None:
                    log(f"[smoke] {name} FAILED: {exc}")
                return True  # keep going so one failure still reports the rest

        return _Ctx()

    dataset_dir, paths = out / "dataset", pl.RunPaths(out / "run").ensure()
    cfg.write_resolved(paths.run)
    store = None
    with step("generate + integrity"):
        sim = SimulatorConfig.from_dict(simulator_dict(cfg))
        generate_dataset(sim, dataset_dir, n_cases, workers=1)
        report = check_dataset(dataset_dir)
        bad = [k for k, v in report["checks"].items() if not v["ok"]]
        assert not bad, f"integrity checks failed: {bad}"
        store = DatasetStore(dataset_dir)
        assert len(store) == n_cases
    if store is None:
        atomic_write_json(out / "smoke_summary.json", {"ok": False, "checks": checks})
        return False
    with step("features (train-only statistics)"):
        rep = pl.stage_features(store, cfg, paths, n_workers if n_workers > 1 else 1, splits=("train", "val", "test"), log=log)
        stats = pl.load_stats(paths, cfg)
        table = pl.load_table(paths, "train", stats)
        assert np.isfinite(table.x).all() and rep["stats_fitted_on"] == "train_only"
    with step("frozen source prior + validation"):
        prep = pl.stage_prior(store, cfg, paths, log=log)
        assert paths.prior_path.exists() and np.isfinite(prep["history"]["val_nll"][-1] if "val_nll" in prep["history"] else 0.0)
    with step("loss scales (train only)"):
        srep = pl.stage_scales(store, cfg, paths, n_cases=20, log=log)
        assert srep["scale_id"]
    train_ids = store.case_ids("train", support="supported")
    val_ids = store.case_ids("val")
    with step("configuration archive (train + val banks)"):
        ex.stage_bank(store, cfg, paths, split="train", case_ids=train_ids, base_seeds=ex.train_seed_list(cfg)[:1], tag="bank_train", workers=n_workers, log=log)
        ex.stage_bank(store, cfg, paths, split="val", case_ids=val_ids, base_seeds=list(cfg.evaluation.validation_solver_seeds), tag="bank_val", workers=n_workers, log=log)
        rows = ex._archive_rows(paths, "bank_train") if hasattr(ex, "_archive_rows") else []
    with step("supervised warm start + quality scorer"):
        ex.stage_warmstart(store, cfg, paths, train_ids=train_ids, val_ids=val_ids, log=log)
        assert (paths.warmstart / "bc_policy.pt").exists() and (paths.warmstart / "ranker.pt").exists()
    with step("PPO categorical bandit (+ interrupted-run resume)"):
        ex.stage_ppo(store, cfg, paths, workers=n_workers, training_seed=0, init="warm", max_updates=1, log=log)
        state = ex.stage_ppo(store, cfg, paths, workers=n_workers, training_seed=0, init="warm", max_updates=2, resume=True, log=log)
        assert state.update == 2, f"resume did not continue from the checkpoint (update={state.update})"
        ckpt = load_checkpoint(paths.ppo / "categorical_portfolio_warm_seed0" / "ckpt_last.pt")
        assert ckpt["ppo_state"]["update"] == 2 and "optimizer_state" in ckpt and "rng" in ckpt
        plot_training(paths.reports / "ppo_categorical_training.png", state.history)
    hybrid_cfg = ExperimentConfig.from_dict({**cfg.to_dict(), "policy": {**cfg.to_dict()["policy"], "initial_mode": "hybrid"}})
    with step("PPO hybrid conditional bandit"):
        hstate = ex.stage_ppo(store, hybrid_cfg, paths, workers=n_workers, training_seed=0, init="random", max_updates=2, log=log)
        assert hstate.update == 2
    with step("optional sequential controller (M4, 2 attempts)"):
        sres = ex.stage_sequential(store, cfg, paths, workers=n_workers, training_seed=0, max_updates=1, episodes_per_update=6, max_attempts=2, log=log)
        assert sres["update"] == 1 and (paths.ppo / "sequential_seed0" / "ckpt_last.pt").exists()
    ckpt_cat = paths.ppo / "categorical_portfolio_warm_seed0" / "ckpt_last.pt"
    ckpt_hyb = paths.ppo / "hybrid_seed0" / "ckpt_last.pt"
    with step("validation: all methods, paired seeds, bootstrap"):
        report = ex.compare_methods(
            store, cfg, paths, split="val", ids=val_ids, bank_tag="bank_val", train_bank_tag="bank_train", train_ids=train_ids,
            base_seeds=list(cfg.evaluation.validation_solver_seeds), workers=n_workers, checkpoints={"ppo_categorical": ckpt_cat},
            include_hybrid={"ppo_hybrid": ckpt_hyb}, include_sequential={"sequential": paths.ppo / "sequential_seed0" / "ckpt_last.pt"},
            include_manuscript=0, scorer_name="bc_policy", log=log,
        )
        plot_method_rewards(paths.reports / "val_rewards.png", report, "all")
        assert {"fixed_tuned", "ppo_hybrid", "sequential"} <= set(report["strata"]["all"])
        for method, s in report["strata"]["all"].items():
            assert np.isfinite(s["reward"]), method
    with step("inference WITHOUT any truth file"):
        test_ids = store.case_ids("test")
        cid = test_ids[0]
        infer_dir = out / "infer_input"
        (infer_dir / "observer").mkdir(parents=True, exist_ok=True)
        shutil.copy(dataset_dir / "observer" / f"{cid}.npz", infer_dir / "observer" / f"{cid}.npz")
        assert not (infer_dir / "truth").exists()
        summary = infer_file(infer_dir / "observer" / f"{cid}.npz", ckpt_cat, out / "infer_output", run_dir=paths.run)
        assert summary["status"] == "success" and summary["truth_used"] is False
        res = np.load(out / "infer_output" / "result.npz")
        assert np.isfinite(res["theta_hat"]).all() and np.isfinite(res["a_hat"]).all()
        truth = store.truth(cid)  # truth is opened only now, for the evaluation plot
        plot_reconstruction(paths.reports / "smoke_reconstruction.png", res["t"], truth.theta_s, res["theta_hat"], f"{cid} (smoke: tiny budget, no accuracy claim)")
    ok = all(c["ok"] for c in checks.values())
    atomic_write_json(out / "smoke_summary.json", {"ok": ok, "n_cases": n_cases, "seconds": round(time.perf_counter() - started, 1), "checks": checks, "artifacts": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.suffix in {".pt", ".json", ".png", ".jsonl", ".npz", ".md"} and "dataset" not in p.parts)[:200]})
    log(f"[smoke] {'ALL CHECKS PASSED' if ok else 'FAILURES: ' + ', '.join(k for k, v in checks.items() if not v['ok'])} in {time.perf_counter() - started:.0f}s")
    return ok
