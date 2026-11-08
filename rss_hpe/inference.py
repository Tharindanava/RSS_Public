"""Inference from observer information and saved model state only (design 13.1).

``Estimator`` loads a policy checkpoint together with the feature statistics, frozen source prior and loss scales it
was trained against, REJECTS any schema/identity mismatch, and turns an observer record into a configuration and an RSS
result. No truth is read or accepted anywhere on this path: the observer is a file containing only public fields, and
candidate selection (when ``top_k > 1``) uses a frozen observable quality scorer, never a reconstruction error.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from rss_hpe.actions import CaseContext, default_bias_mode
from rss_hpe.checkpoint import atomic_write_json, load_checkpoint
from rss_hpe.config import ExperimentConfig
from rss_hpe.featuretable import policy_input
from rss_hpe.features import FeatureBank, FittedFeatureStats
from rss_hpe.networks import QualityScorer, config_features
from rss_hpe.pipeline import RunPaths, feature_config
from rss_hpe.portfolio import PortfolioEntry
from rss_hpe.records import HPEConfig, ObserverRecord
from rss_hpe.runner import RSSRunner
from rss_hpe.simulator.dataset_io import read_observer
from rss_hpe.training import act, load_policy


def locate_run_dir(checkpoint: str | Path) -> Path:
    """Walk up from a checkpoint until the directory holding ``features/stats.json`` is found."""

    for parent in Path(checkpoint).resolve().parents:
        if (parent / "features" / "stats.json").exists():
            return parent
    raise FileNotFoundError(f"No run directory (with features/stats.json) above {checkpoint}.")


class Estimator:
    def __init__(self, checkpoint: str | Path, run_dir: str | Path | None = None, *, scorer_path: str | Path | None = None, max_seconds: float | None = None):
        self.checkpoint = Path(checkpoint)
        self.paths = RunPaths(run_dir if run_dir is not None else locate_run_dir(checkpoint))
        raw = load_checkpoint(self.checkpoint)
        self.cfg = ExperimentConfig.from_dict(raw["config"])
        self.bank = FeatureBank(feature_config(self.cfg))
        # incompatible feature or action schemas are rejected here, before any observer is processed
        if self.bank.schema.schema_hash() != raw["feature_schema_hash"]:
            raise RuntimeError("Feature schema of this build differs from the one the checkpoint was trained with.")
        self.stats = FittedFeatureStats.load(self.paths.stats, self.bank.schema)
        if self.stats.fitted_on_hash != raw.get("feature_stats_hash", self.stats.fitted_on_hash):
            raise RuntimeError("Feature statistics on disk are not the ones used to train this checkpoint.")
        self.policy, self.ckpt, self.entries = load_policy(
            self.checkpoint, expect={"feature_schema_hash": self.bank.schema.schema_hash()}
        )
        self.prior = None
        if raw["prior_id"] != "none":
            from rss_hpe.losses.source_prior import load_prior, prior_identity

            self.prior = load_prior(self.paths.prior_path)
            if prior_identity(self.prior) != raw["prior_id"]:
                raise RuntimeError("The frozen source prior on disk is not the one this checkpoint was trained with.")
        scales = None
        if raw["scales_id"] != "unit":
            from rss_hpe.losses.scales import LossScales

            scales = LossScales.load(self.paths.scales)
            if scales.scale_id != raw["scales_id"]:
                raise RuntimeError("Loss scales on disk differ from the ones this checkpoint was trained with.")
        runner_cfg = self.cfg.runner_config()
        if max_seconds is not None:
            runner_cfg = type(runner_cfg)(**{**runner_cfg.__dict__, "max_seconds": float(max_seconds)})
        self.runner = RSSRunner(runner_cfg, loss_scales=scales, prior=self.prior)
        self.scorer: QualityScorer | None = None
        if scorer_path is not None:
            state = torch.load(scorer_path, map_location="cpu", weights_only=False)
            if state["policy_hash"] != self.policy.action_schema_hash:
                raise RuntimeError("The quality scorer was trained for a different action schema.")
            self.scorer = QualityScorer(members=state["members"])
            self.scorer.load_state_dict(state["state_dict"])
            self.scorer.eval()
        self.generator = torch.Generator().manual_seed(0)

    # ---- pieces --------------------------------------------------------------------------------------------------------
    def features(self, observer: ObserverRecord) -> tuple[np.ndarray, CaseContext, dict[str, Any]]:
        started = time.perf_counter()
        raw = self.bank.extract(observer)
        x = policy_input(self.stats, raw.values, raw.available)
        ctx = CaseContext.from_observer(observer)
        norm, mask = self.stats.transform(raw.values, raw.available)
        info = {
            "time_features": time.perf_counter() - started,
            "unavailable_fraction": float(1.0 - np.asarray(mask).mean()),
            "ood_max_abs_feature": float(np.abs(norm).max()),
            "ood_fraction_clipped": float((np.abs(norm) >= self.stats.clip - 1e-6).mean()) if hasattr(self.stats, "clip") else float("nan"),
        }
        return x, ctx, info

    def configure(self, observer: ObserverRecord, *, top_k: int = 1) -> tuple[HPEConfig, dict[str, Any]]:
        x, ctx, info = self.features(observer)
        prior_loaded = self.prior is not None
        wu = int(self.cfg.budget.work_units_per_case)
        if top_k <= 1 or self.scorer is None:
            _, configs = act(self.policy, x, [ctx], self.generator, entries=self.entries, prior_loaded=prior_loaded, work_units=wu, deterministic=True)
            return configs[0], info
        # observable candidate selection: sample K configurations, rank them with the frozen quality scorer (no truth)
        xk = np.repeat(x, top_k, axis=0)
        _, configs = act(self.policy, xk, [ctx] * top_k, self.generator, entries=self.entries, prior_loaded=prior_loaded, work_units=wu, deterministic=False)
        with torch.no_grad():
            z = self.policy.embed(torch.as_tensor(xk))
            cfeat = torch.as_tensor(np.stack([config_features(c, ctx.n_samples) for c in configs]))
            mean, std = self.scorer.predict(z, cfeat)
        best = int(torch.argmax(mean))
        info.update({"scorer_predicted_reward": float(mean[best]), "scorer_ensemble_std": float(std[best]), "top_k": int(top_k)})
        return configs[best], info

    # ---- main entry ----------------------------------------------------------------------------------------------------
    def estimate(self, observer: ObserverRecord, *, solver_seed: int = 0, top_k: int = 1) -> dict[str, Any]:
        started = time.perf_counter()
        config, info = self.configure(observer, top_k=top_k)
        result = self.runner.run(observer, config, solver_seed)
        info["time_total"] = time.perf_counter() - started
        return {"config": config, "result": result, "diagnostics": info}


def infer_file(
    observer_path: str | Path,
    checkpoint: str | Path,
    output: str | Path,
    *,
    run_dir: str | Path | None = None,
    solver_seed: int = 0,
    top_k: int = 1,
    scorer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Command-line inference: observer ``.npz`` in, ``result.npz`` + ``config.json`` + ``diagnostics.json`` out."""

    estimator = Estimator(checkpoint, run_dir, scorer_path=scorer_path)
    observer = read_observer(observer_path)  # opens ONLY the observer file
    out = estimator.estimate(observer, solver_seed=solver_seed, top_k=top_k)
    result = out["result"]
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_write_json(destination / "config.json", out["config"].canonical())
    summary = {
        "status": result.status, "failure_reason": result.failure_reason, "cost": result.cost,
        "diagnostics": {**out["diagnostics"], **{k: v for k, v in result.diagnostics.items() if not isinstance(v, (np.ndarray, list)) or k == "omega_hat"}},
        "truth_used": False,
    }
    atomic_write_json(destination / "diagnostics.json", summary)
    if result.ok:
        np.savez_compressed(destination / "result.npz", theta_hat=result.theta_hat, a_hat=result.a_hat, q_r_preprocessed=result.q_r_preprocessed, t=observer.t)
    return summary
