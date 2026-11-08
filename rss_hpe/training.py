"""Outer-loop training: portfolio evaluation, supervised baselines / warm start, quality scorer and PPO for the bandit.

Inner RSS optimisation (PSO/DE/Adam/L-BFGS in :mod:`rss_hpe.solvers`) and outer policy optimisation (here) are kept
strictly separate: no gradient ever flows through an RSS run. The policy is trained by the score-function / PPO gradient
through the action likelihood only, and truth enters solely through the private reward in the worker.

Contextual bandit: one configuration decision per recording, one RSS run, a private reward, episode termination,
discount 0, so the value target is the reward itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rss_hpe.actions import ActionBatch, CaseContext, decode_action, default_bias_mode
from rss_hpe.archive import Archive, run_key
from rss_hpe.checkpoint import (
    atomic_write_json,
    load_checkpoint,
    restore_rng,
    rng_snapshot,
    save_checkpoint,
)
from rss_hpe.config import ExperimentConfig
from rss_hpe.featuretable import FeatureTable
from rss_hpe.networks import (
    CONFIG_FEATURE_DIM,
    PolicyModel,
    PortfolioAction,
    QualityScorer,
    config_features,
)
from rss_hpe.portfolio import PortfolioEntry
from rss_hpe.records import HPEConfig, canonical_json, sha256_hex
from rss_hpe.rng import derive_int_seed, solver_seed
from rss_hpe.worker import run_jobs


# --------------------------------------------------------------------------------------------------------------------
# job construction and archive keys
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalIdentity:
    """Everything (besides case, config and seed) that makes an archived result valid for reuse."""

    code_id: str
    scales_id: str
    prior_id: str
    reward_id: str
    dtype: str = "float64"


def make_job(
    case_id: str,
    content_hash: str,
    config: HPEConfig,
    seed_slot: int,
    seed: int,
    identity: EvalIdentity,
    *,
    tag: str,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    canonical = config.canonical()
    return {
        "key": run_key(
            content_hash, canonical, seed, code_id=identity.code_id, scales_id=identity.scales_id,
            prior_id=identity.prior_id, budget=config.work_units, dtype=identity.dtype, reward_id=identity.reward_id,
        ),
        "case_id": case_id,
        "config": canonical,
        "config_id": config.config_id(),
        "solver_seed": int(seed),
        "seed_slot": int(seed_slot),
        "tag": tag,
        **dict(meta or {}),
    }


def portfolio_configs(
    entries: Sequence[PortfolioEntry], contexts: Sequence[CaseContext], work_units: int, *, prior_loaded: bool
) -> list[list[HPEConfig | None]]:
    """``configs[case][entry]``; ``None`` marks entries invalid for the case (masked before any run)."""

    from rss_hpe.losses.registry import recipe_available

    out: list[list[HPEConfig | None]] = []
    for ctx in contexts:
        row: list[HPEConfig | None] = []
        for entry in entries:
            ok, _ = recipe_available(entry.recipe, prior_loaded=prior_loaded, calibration_available=False)
            row.append(entry.to_config(ctx, work_units=work_units, default_bias=default_bias_mode(ctx)) if ok else None)
        out.append(row)
    return out


def evaluate_portfolio(
    store,
    table: FeatureTable,
    case_ids: Sequence[str],
    entries: Sequence[PortfolioEntry],
    seed_slots: Sequence[int],
    archive: Archive,
    spec: Mapping[str, Any],
    identity: EvalIdentity,
    *,
    master_seed: int,
    work_units: int,
    prior_loaded: bool,
    workers: int,
    tag: str = "bank",
    max_runs: int | None = None,
    max_seconds: float | None = None,
    log: Callable[[str], None] | None = None,
    base_seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate every valid ``(case, entry, seed)`` not already archived. Resumable: completed keys are skipped.

    ``base_seeds`` (e.g. the validation seed list) makes seed slot ``i`` use ``derive(base_seeds[i], case)`` so every
    method is evaluated with the SAME predetermined seeds (paired comparisons); otherwise seeds derive from ``master_seed``.
    """

    _, contexts = table.rows(case_ids)
    configs = portfolio_configs(entries, contexts, work_units, prior_loaded=prior_loaded)
    case_index = {cid: i for i, cid in enumerate(store.case_ids_all())} if hasattr(store, "case_ids_all") else {}

    def job_stream():
        for ci, cid in enumerate(case_ids):
            content_hash = store.content_hash(cid)
            global_index = case_index.get(cid, ci)
            for ei, (entry, cfg) in enumerate(zip(entries, configs[ci])):
                if cfg is None:
                    continue
                for slot in seed_slots:
                    seed = derive_int_seed(int(base_seeds[slot]), global_index, stream="solver") if base_seeds is not None else solver_seed(master_seed, global_index, int(slot))
                    job = make_job(cid, content_hash, cfg, slot, seed, identity, tag=tag, meta={"entry": entry.name, "entry_idx": ei})
                    if job["key"] in archive:
                        continue
                    yield job

    total_new = 0
    started = time.perf_counter()
    for row in run_jobs(job_stream(), dict(spec), workers=workers, max_runs=max_runs, max_seconds=max_seconds):
        archive.add(row)
        total_new += 1
        if log and total_new % 200 == 0:
            log(f"  evaluated {total_new} runs ({time.perf_counter() - started:.0f}s)")
    archive.flush()
    return {"new_runs": total_new, "seconds": time.perf_counter() - started, "archive_size": len(archive)}


def reward_table(
    archive: Archive,
    case_ids: Sequence[str],
    entries: Sequence[PortfolioEntry],
    *,
    seed_slots: Sequence[int] | None = None,
    tag: str | None = None,
    reducer: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """``R[case, entry]`` reward (mean over seeds; NaN if the pair has no run) and ``N[case, entry]`` run counts."""

    index = {cid: i for i, cid in enumerate(case_ids)}
    ename = {e.name: j for j, e in enumerate(entries)}
    sums = np.zeros((len(case_ids), len(entries)))
    counts = np.zeros((len(case_ids), len(entries)), dtype=int)
    values: dict[tuple[int, int], list[float]] = {}
    for row in archive.rows():
        if tag is not None and row.get("tag") != tag:
            continue
        i = index.get(row["case_id"])
        j = ename.get(row.get("entry"))
        if i is None or j is None:
            continue
        if seed_slots is not None and row.get("seed_slot") not in seed_slots:
            continue
        values.setdefault((i, j), []).append(float(row["reward"]))
    table = np.full((len(case_ids), len(entries)), np.nan)
    for (i, j), v in values.items():
        table[i, j] = float(np.mean(v)) if reducer == "mean" else float(np.median(v))
        counts[i, j] = len(v)
    return table, counts


# --------------------------------------------------------------------------------------------------------------------
# supervised portfolio selectors (baselines and warm start)
# --------------------------------------------------------------------------------------------------------------------
def validity_matrix(contexts: Sequence[CaseContext], entries: Sequence[PortfolioEntry], work_units: int, prior_loaded: bool) -> np.ndarray:
    configs = portfolio_configs(entries, contexts, work_units, prior_loaded=prior_loaded)
    return np.asarray([[c is not None for c in row] for row in configs], dtype=bool)


def bc_targets(rewards: np.ndarray, valid: np.ndarray, temperature: float) -> np.ndarray:
    """Reward-weighted behavioural-cloning weights (design Eq. 10.7), restricted to valid, evaluated entries."""

    usable = valid & np.isfinite(rewards)
    r = np.where(usable, rewards, -np.inf)
    best = np.max(r, axis=1, keepdims=True)
    best = np.where(np.isfinite(best), best, 0.0)
    w = np.exp((r - best) / float(temperature))
    w = np.where(usable, w, 0.0)
    total = w.sum(axis=1, keepdims=True)
    return np.where(total > 0, w / np.maximum(total, 1e-300), 0.0)


@dataclass
class FitHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = -1


def warm_start_portfolio(
    policy: PolicyModel,
    x_train: np.ndarray,
    rewards_train: np.ndarray,
    valid_train: np.ndarray,
    x_val: np.ndarray | None,
    rewards_val: np.ndarray | None,
    valid_val: np.ndarray | None,
    *,
    temperature: float,
    epochs: int,
    lr: float,
    batch_size: int = 256,
    seed: int = 0,
    freeze_encoder: bool = False,
) -> FitHistory:
    """Reward-weighted likelihood of portfolio entries given the observer context (categorical warm start)."""

    torch.manual_seed(seed)
    params = [p for n, p in policy.named_parameters() if not (freeze_encoder and n.startswith("encoder")) and not n.startswith("critic")]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    targets = torch.as_tensor(bc_targets(rewards_train, valid_train, temperature), dtype=torch.float32)
    keep = targets.sum(dim=1) > 0
    x = torch.as_tensor(x_train)[keep]
    targets = targets[keep]
    valid = torch.as_tensor(valid_train)[keep]
    history = FitHistory()
    best_state = None
    best_val = math.inf
    rng = np.random.default_rng(seed)

    def logp(xb: torch.Tensor, vb: torch.Tensor) -> torch.Tensor:
        z = policy.embed(xb)
        logits = policy.actor.head(policy.actor.trunk(z)).masked_fill(~vb, float("-inf"))
        return torch.log_softmax(logits, dim=-1)

    def loss_of(xb, tb, vb) -> torch.Tensor:
        lp = logp(xb, vb)
        return -(tb * torch.where(vb, lp, torch.zeros_like(lp))).sum(dim=1).mean()

    if x_val is not None:
        tv = torch.as_tensor(bc_targets(rewards_val, valid_val, temperature), dtype=torch.float32)
        kv = tv.sum(dim=1) > 0
        xv, tv, vv = torch.as_tensor(x_val)[kv], tv[kv], torch.as_tensor(valid_val)[kv]
    for epoch in range(epochs):
        policy.train()
        order = rng.permutation(len(x))
        running = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start : start + batch_size])
            loss = loss_of(x[idx], targets[idx], valid[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(idx)
        history.train_loss.append(running / max(len(x), 1))
        if x_val is not None and len(xv):
            policy.eval()
            with torch.no_grad():
                val_loss = float(loss_of(xv, tv, vv))
            history.val_loss.append(val_loss)
            if val_loss < best_val:
                best_val, history.best_epoch = val_loss, epoch
                best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    if best_state is not None:
        policy.load_state_dict(best_state)
    policy.eval()
    return history


class SupervisedRanker(nn.Module):
    """Regression selector: predicts the reward of every portfolio entry from the observer context; picks the best valid one."""

    def __init__(self, input_dim: int, n_entries: int, hidden: Sequence[int] = (256, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        width = input_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.GELU()]
            width = h
        layers.append(nn.Linear(width, n_entries))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def select(self, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            pred = self.net(torch.as_tensor(x)).numpy()
        return np.argmax(np.where(valid, pred, -np.inf), axis=1)


def fit_ranker(
    x_train: np.ndarray, rewards_train: np.ndarray, x_val: np.ndarray | None, rewards_val: np.ndarray | None,
    *, epochs: int, lr: float, seed: int = 0, batch_size: int = 256,
) -> tuple[SupervisedRanker, FitHistory]:
    torch.manual_seed(seed)
    model = SupervisedRanker(x_train.shape[1], rewards_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x = torch.as_tensor(x_train)
    y = torch.as_tensor(np.nan_to_num(rewards_train, nan=0.0), dtype=torch.float32)
    mask = torch.as_tensor(np.isfinite(rewards_train))
    history = FitHistory()
    best_state, best_val = None, math.inf
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(x))
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start : start + batch_size])
            err = (model(x[idx]) - y[idx]) ** 2 * mask[idx]
            loss = err.sum() / mask[idx].sum().clamp_min(1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        history.train_loss.append(total / len(x))
        if x_val is not None:
            model.eval()
            with torch.no_grad():
                yv = torch.as_tensor(np.nan_to_num(rewards_val, nan=0.0), dtype=torch.float32)
                mv = torch.as_tensor(np.isfinite(rewards_val))
                val = float((((model(torch.as_tensor(x_val)) - yv) ** 2) * mv).sum() / mv.sum().clamp_min(1))
            history.val_loss.append(val)
            if val < best_val:
                best_val, history.best_epoch = val, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


# --------------------------------------------------------------------------------------------------------------------
# quality scorer (optional, trained on logged evaluations)
# --------------------------------------------------------------------------------------------------------------------
def train_quality_scorer(
    policy: PolicyModel,
    scorer: QualityScorer,
    train_rows: Sequence[tuple[np.ndarray, np.ndarray, float]],  # (x, config_features, reward)
    val_rows: Sequence[tuple[np.ndarray, np.ndarray, float]] | None,
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 512,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit ``Q_nu(x, h)`` on logged tuples. The encoder is frozen (embeddings detached): the scorer never alters the policy."""

    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    def pack(rows):
        x = torch.as_tensor(np.stack([r[0] for r in rows]))
        c = torch.as_tensor(np.stack([r[1] for r in rows]))
        y = torch.as_tensor(np.asarray([r[2] for r in rows], dtype=np.float32))
        with torch.no_grad():
            z = policy.embed(x)
        return z, c, y

    z, c, y = pack(train_rows)
    zv = cv = yv = None
    if val_rows:
        zv, cv, yv = pack(val_rows)
    history: dict[str, list[float]] = {"train": [], "val": []}
    best, best_state = math.inf, None
    for _ in range(epochs):
        scorer.train()
        order = rng.permutation(len(z))
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start : start + batch_size])
            pred = scorer(z[idx], c[idx])  # [M, B]
            loss = ((pred - y[idx][None, :]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        history["train"].append(total / len(z))
        if zv is not None:
            scorer.eval()
            with torch.no_grad():
                val = float(((scorer(zv, cv) - yv[None, :]) ** 2).mean())
            history["val"].append(val)
            if val < best:
                best, best_state = val, {k: v.detach().clone() for k, v in scorer.state_dict().items()}
    if best_state is not None:
        scorer.load_state_dict(best_state)
    scorer.eval()
    out: dict[str, Any] = {"history": history, "best_val_mse": None if best == math.inf else best}
    if zv is not None:
        with torch.no_grad():
            mean, std = scorer.predict(zv, cv)
        out["val_pearson"] = float(np.corrcoef(mean.numpy(), yv.numpy())[0, 1]) if len(yv) > 2 else float("nan")
    return out


# --------------------------------------------------------------------------------------------------------------------
# acting
# --------------------------------------------------------------------------------------------------------------------
def act(
    policy: PolicyModel,
    x: np.ndarray,
    contexts: Sequence[CaseContext],
    generator: torch.Generator,
    *,
    entries: Sequence[PortfolioEntry] | None,
    prior_loaded: bool,
    work_units: int,
    deterministic: bool = False,
) -> tuple[Any, list[HPEConfig | None]]:
    """Sample (or take the mode of) the policy for a batch of contexts. Returns the stored action and decoded configs."""

    xt = torch.as_tensor(x)
    with torch.no_grad():
        z = policy.embed(xt)
        if policy.kind == "portfolio":
            assert entries is not None
            valid = torch.as_tensor(validity_matrix(contexts, entries, work_units, prior_loaded))
            if not bool(valid.any(dim=1).all()):
                raise RuntimeError("A case has no valid portfolio entry.")
            action = policy.actor.sample(z, valid, generator, deterministic=deterministic)
            configs = portfolio_configs(entries, contexts, work_units, prior_loaded=prior_loaded)
            decoded = [configs[i][int(action.idx[i])] for i in range(len(contexts))]
        else:
            action = policy.actor.sample(z, contexts, generator, prior_loaded=prior_loaded, deterministic=deterministic)
            decoded = [
                decode_action(action, i, policy.schema, ctx, default_bias_mode=default_bias_mode(ctx))
                for i, ctx in enumerate(contexts)
            ]
    return action, decoded


# --------------------------------------------------------------------------------------------------------------------
# PPO for the contextual bandit
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class PPOState:
    update: int = 0
    total_runs: int = 0
    total_work_units: float = 0.0
    total_seconds: float = 0.0
    best_val_reward: float = -math.inf
    history: list[dict[str, Any]] = field(default_factory=list)


def ppo_update(
    policy: PolicyModel,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    action: Any,
    rewards: torch.Tensor,
    advantages: torch.Tensor,
    cfg: ExperimentConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    """PPO-clip epochs over one fresh on-policy batch. Current embeddings are recomputed from the ORIGINAL contexts ``x``;
    the stored old log-probabilities are detached constants (they belong to the old encoder and actor)."""

    t = cfg.training
    n = x.shape[0]
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0, "n_minibatches": 0}
    stop = False
    for _ in range(t.update_epochs):
        order = rng.permutation(n)
        for start in range(0, n, t.minibatch_size):
            idx = torch.as_tensor(order[start : start + t.minibatch_size])
            ev, value = policy.evaluate(x[idx], action.index(idx))
            logp_new = ev.logp
            logp_old = action.logp_old[idx].detach()
            ratio = torch.exp(logp_new - logp_old)
            adv = advantages[idx].detach()
            unclipped = ratio * adv
            clipped = ratio.clamp(1.0 - t.clip_ratio, 1.0 + t.clip_ratio) * adv
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = ((value - rewards[idx]) ** 2).mean()
            entropy = ev.entropy.mean()
            loss = policy_loss + t.value_coefficient * value_loss - t.entropy_coefficient * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), t.gradient_norm_cap)
            optimizer.step()
            with torch.no_grad():
                approx_kl = float((logp_old - logp_new).mean())
                stats["policy_loss"] += float(policy_loss)
                stats["value_loss"] += float(value_loss)
                stats["entropy"] += float(entropy)
                stats["approx_kl"] += approx_kl
                stats["clip_fraction"] += float(((ratio - 1.0).abs() > t.clip_ratio).float().mean())
                stats["n_minibatches"] += 1
            if t.target_kl and approx_kl > 1.5 * t.target_kl:
                stop = True
                break
        if stop:
            break
    k = max(stats.pop("n_minibatches"), 1)
    return {name: value / k for name, value in stats.items()} | {"early_stopped": float(stop)}


def action_to_rows(action: Any) -> dict[str, Any]:
    return action.to_numpy()


def validation_score(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    reward = np.asarray([r["reward"] for r in rows], dtype=float)
    status = [r.get("status", "success") for r in rows]
    work = np.asarray([r.get("c_work_units", 0.0) for r in rows], dtype=float)
    ok = np.asarray([s == "success" for s in status])
    rmse = np.asarray([r.get("m_rmse_mean", np.nan) for r in rows], dtype=float)
    return {
        "val_reward_mean": float(reward.mean()) if len(reward) else float("nan"),
        "val_reward_median": float(np.median(reward)) if len(reward) else float("nan"),
        "val_failure_rate": float(1.0 - ok.mean()) if len(ok) else float("nan"),
        "val_rmse_median": float(np.nanmedian(rmse)) if np.isfinite(rmse).any() else float("nan"),
        "val_work_units_mean": float(work.mean()) if len(work) else float("nan"),
    }


# --------------------------------------------------------------------------------------------------------------------
# policy construction, checkpoints, PPO driver
# --------------------------------------------------------------------------------------------------------------------
def build_policy(cfg: ExperimentConfig, input_dim: int, entries: Sequence[PortfolioEntry] | None) -> PolicyModel:
    if cfg.policy.initial_mode == "hybrid":
        return PolicyModel(
            input_dim, kind="hybrid", schema=cfg.action_schema(), hidden=cfg.policy.encoder_hidden,
            embed_dim=cfg.policy.embedding_dim, layer_norm=cfg.policy.layer_norm, raw_cnn=cfg.features.raw_cnn,
        )
    return PolicyModel(
        input_dim, kind="portfolio", entries=entries, hidden=cfg.policy.encoder_hidden,
        embed_dim=cfg.policy.embedding_dim, layer_norm=cfg.policy.layer_norm, raw_cnn=cfg.features.raw_cnn,
    )


def policy_checkpoint_payload(
    policy: PolicyModel,
    cfg: ExperimentConfig,
    *,
    feature_schema_hash: str,
    feature_stats_hash: str,
    prior_id: str,
    scales_id: str,
    entries: Sequence[PortfolioEntry] | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from rss_hpe.portfolio import portfolio_to_dicts

    return {
        "model_state": policy.state_dict(),
        "kind": policy.kind,
        "input_dim": policy.input_dim,
        "config_hash": cfg.config_hash(),
        "resume_hash": cfg.resume_hash(),
        "config": cfg.to_dict(),
        "action_schema_hash": policy.action_schema_hash,
        "action_schema": policy.schema.to_dict() if policy.kind == "hybrid" else None,
        "portfolio": portfolio_to_dicts(entries) if entries is not None else None,
        "feature_schema_hash": feature_schema_hash,
        "feature_stats_hash": feature_stats_hash,
        "prior_id": prior_id,
        "scales_id": scales_id,
        **dict(extra or {}),
    }


def load_policy(path: str | Path, *, expect: Mapping[str, Any] | None = None) -> tuple[PolicyModel, dict[str, Any], tuple[PortfolioEntry, ...] | None]:
    """Rebuild a policy from a checkpoint, rejecting incompatible schemas via ``expect`` (key -> required value)."""

    from rss_hpe.actions import ActionSchema
    from rss_hpe.portfolio import portfolio_from_dicts

    ckpt = load_checkpoint(path, expect=dict(expect or {}))
    cfg_dict = ckpt["config"]
    cfg = ExperimentConfig.from_dict(cfg_dict)
    entries = portfolio_from_dicts(ckpt["portfolio"]) if ckpt.get("portfolio") else None
    if ckpt["kind"] == "hybrid":
        policy = PolicyModel(
            ckpt["input_dim"], kind="hybrid", schema=ActionSchema.from_dict(ckpt["action_schema"]),
            hidden=cfg.policy.encoder_hidden, embed_dim=cfg.policy.embedding_dim, layer_norm=cfg.policy.layer_norm,
            raw_cnn=cfg.features.raw_cnn,
        )
    else:
        policy = PolicyModel(
            ckpt["input_dim"], kind="portfolio", entries=entries, hidden=cfg.policy.encoder_hidden,
            embed_dim=cfg.policy.embedding_dim, layer_norm=cfg.policy.layer_norm, raw_cnn=cfg.features.raw_cnn,
        )
    policy.load_state_dict(ckpt["model_state"])
    if policy.action_schema_hash != ckpt["action_schema_hash"]:
        raise RuntimeError("Action schema hash mismatch after rebuilding the policy from its checkpoint.")
    policy.eval()
    return policy, ckpt, entries


def evaluate_policy_rows(
    policy: PolicyModel,
    table: FeatureTable,
    case_ids: Sequence[str],
    store,
    spec: Mapping[str, Any],
    identity: EvalIdentity,
    *,
    entries: Sequence[PortfolioEntry] | None,
    prior_loaded: bool,
    work_units: int,
    master_seed: int,
    solver_seed_values: Sequence[int],
    workers: int,
    tag: str,
    archive: Archive | None = None,
    generator: torch.Generator | None = None,
    deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Run the policy (deterministic by default) on cases with FIXED solver seeds; return one row per (case, seed)."""

    x, contexts = table.rows(case_ids)
    generator = generator or torch.Generator().manual_seed(0)
    _, configs = act(policy, x, contexts, generator, entries=entries, prior_loaded=prior_loaded, work_units=work_units, deterministic=deterministic)
    jobs = []
    for i, (cid, cfg) in enumerate(zip(case_ids, configs)):
        ch = store.content_hash(cid)
        for slot, base in enumerate(solver_seed_values):
            seed = derive_int_seed(int(base), store.global_index(cid), stream="solver")  # paired with the bank evaluations
            jobs.append(make_job(cid, ch, cfg, slot, seed, identity, tag=tag, meta={"order": i * len(solver_seed_values) + slot}))
    rows: list[dict[str, Any]] = []
    todo = []
    for job in jobs:
        cached = archive.get(job["key"]) if archive is not None else None
        if cached is not None:
            rows.append(cached)
        else:
            todo.append(job)
    for row in run_jobs(todo, dict(spec), workers=workers):
        if archive is not None:
            archive.add(row)
        rows.append(row)
    if archive is not None:
        archive.flush()
    return rows


def ppo_train(
    cfg: ExperimentConfig,
    policy: PolicyModel,
    train_table: FeatureTable,
    train_ids: Sequence[str],
    val_table: FeatureTable,
    val_ids: Sequence[str],
    store,
    spec: Mapping[str, Any],
    identity: EvalIdentity,
    run_dir: str | Path,
    *,
    entries: Sequence[PortfolioEntry] | None,
    prior_loaded: bool,
    feature_schema_hash: str,
    feature_stats_hash: str,
    prior_id: str,
    scales_id: str,
    workers: int,
    training_seed: int = 0,
    resume: bool = True,
    stop_after_updates: int | None = None,
    log: Callable[[str], None] = print,
) -> PPOState:
    """On-policy PPO for the contextual bandit with atomic, resumable checkpoints (fresh rollouts every update)."""

    t = cfg.training
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "ckpt_last.pt", run_dir / "ckpt_best.pt"
    optimizer = torch.optim.Adam(policy.parameters(), lr=t.learning_rate)
    generator = torch.Generator().manual_seed(derive_int_seed(cfg.master_seed, training_seed, stream="policy"))
    np_rng = np.random.default_rng(derive_int_seed(cfg.master_seed, training_seed, 1, stream="policy"))
    state = PPOState()
    payload_kwargs = dict(
        feature_schema_hash=feature_schema_hash, feature_stats_hash=feature_stats_hash, prior_id=prior_id,
        scales_id=scales_id, entries=entries,
    )
    if resume and last_path.exists():
        ckpt = load_checkpoint(last_path, expect={"resume_hash": cfg.resume_hash(), "action_schema_hash": policy.action_schema_hash, "feature_schema_hash": feature_schema_hash})
        policy.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        restore_rng(ckpt["rng"], generator, {"cases": np_rng})
        saved = ckpt["ppo_state"]
        state = PPOState(**{**saved, "history": list(saved.get("history", []))})
        log(f"resumed from update {state.update} ({state.total_runs} runs so far)")
    rollout_archive = Archive(run_dir / "rollouts", "records.jsonl")
    started = time.perf_counter() - state.total_seconds
    val_subset = list(val_ids)[: t.validation_cases]
    final_update = t.max_updates if stop_after_updates is None else min(t.max_updates, state.update + stop_after_updates)
    train_ids = list(train_ids)

    def checkpoint(path: Path) -> None:
        state.total_seconds = time.perf_counter() - started
        payload = policy_checkpoint_payload(
            policy, cfg, extra={
                "optimizer_state": optimizer.state_dict(),
                "rng": rng_snapshot(generator, {"cases": np_rng}),
                "ppo_state": {k: getattr(state, k) for k in ("update", "total_runs", "total_work_units", "total_seconds", "best_val_reward", "history")},
                "training_seed": training_seed,
            }, **payload_kwargs,
        )
        save_checkpoint(path, payload)

    while state.update < final_update:
        if cfg.budget.max_total_runs is not None and state.total_runs >= cfg.budget.max_total_runs:
            log("stopping: max_total_runs reached")
            break
        if cfg.budget.max_total_hours is not None and (time.perf_counter() - started) / 3600.0 > cfg.budget.max_total_hours:
            log("stopping: max_total_hours reached")
            break
        tick = time.perf_counter()
        n = int(t.rollout_size)
        ids = [train_ids[i] for i in np_rng.choice(len(train_ids), size=n, replace=len(train_ids) < n)]
        x_np, contexts = train_table.rows(ids)
        policy.eval()
        action, configs = act(policy, x_np, contexts, generator, entries=entries, prior_loaded=prior_loaded, work_units=cfg.budget.work_units_per_case)
        jobs = []
        for i, (cid, config) in enumerate(zip(ids, configs)):
            seed = derive_int_seed(cfg.master_seed, training_seed, state.update, i, stream="solver")
            jobs.append(make_job(cid, store.content_hash(cid), config, i, seed, identity, tag="ppo", meta={"order": i, "update": state.update}))
        rows = list(run_jobs(jobs, dict(spec), workers=workers))
        rows.sort(key=lambda r: r["order"])
        for row in rows:
            rollout_archive.add({**row, "key": f"{row['key']}|u{state.update}"})
        rewards = torch.as_tensor([r["reward"] for r in rows], dtype=torch.float32)
        x = torch.as_tensor(x_np)
        with torch.no_grad():
            baseline = policy.value(x)
        advantages = rewards - baseline
        if t.advantage_normalization:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        policy.train()
        stats = ppo_update(policy, optimizer, x, action, rewards, advantages, cfg, np_rng)
        policy.eval()
        state.update += 1
        state.total_runs += n
        state.total_work_units += float(sum(r.get("c_work_units", 0.0) for r in rows))
        record = {
            "update": state.update, "rollout_reward_mean": float(rewards.mean()), "rollout_reward_median": float(rewards.median()),
            "rollout_failure_rate": float(np.mean([r["status"] != "success" for r in rows])),
            "total_runs": state.total_runs, "total_work_units": state.total_work_units,
            "seconds_update": time.perf_counter() - tick, "seconds_total": time.perf_counter() - started, **stats,
        }
        if state.update % t.validation_every == 0 or state.update == final_update:
            val_rows = evaluate_policy_rows(
                policy, val_table, val_subset, store, spec, identity, entries=entries, prior_loaded=prior_loaded,
                work_units=cfg.budget.work_units_per_case, master_seed=cfg.master_seed,
                solver_seed_values=cfg.evaluation.validation_solver_seeds[:1], workers=workers, tag="val_during_training",
            )
            score = validation_score(val_rows)
            record.update(score)
            if score["val_reward_mean"] > state.best_val_reward:
                state.best_val_reward = score["val_reward_mean"]
                checkpoint(best_path)
        state.history.append(record)
        log(
            f"update {state.update:4d} | rollout r={record['rollout_reward_mean']:+.3f} fail={record['rollout_failure_rate']:.2f} "
            f"H={stats['entropy']:.2f} kl={stats['approx_kl']:+.4f} | "
            + (f"val r={record['val_reward_mean']:+.3f} | " if "val_reward_mean" in record else "")
            + f"{record['seconds_update']:.1f}s"
        )
        if state.update % t.checkpoint_every == 0 or state.update == final_update:
            checkpoint(last_path)
            atomic_write_json(run_dir / "training_log.json", state.history)
    rollout_archive.close()
    checkpoint(last_path)
    atomic_write_json(run_dir / "training_log.json", state.history)
    return state


# --------------------------------------------------------------------------------------------------------------------
# hybrid warm start: distil the configuration bank (reward-weighted likelihood of the encoded portfolio entries)
# --------------------------------------------------------------------------------------------------------------------
_FLOAT_FIELDS = ("u", "cont_latent", "weights", "logp_old")


def bank_action_rows(
    policy: PolicyModel, entries: Sequence[PortfolioEntry], contexts: Sequence[CaseContext], valid: np.ndarray, work_units: int, prior_loaded: bool,
) -> tuple[ActionBatch, np.ndarray, np.ndarray]:
    """One stored hybrid action per valid ``(case, entry)`` pair; returns the batch plus the ``(case, entry)`` index arrays."""

    from rss_hpe.actions import encode_config_action

    configs = portfolio_configs(entries, contexts, work_units, prior_loaded=prior_loaded)
    batches, ci, ei = [], [], []
    for i, ctx in enumerate(contexts):
        for j in range(len(entries)):
            if valid[i, j] and configs[i][j] is not None:
                try:
                    batches.append(encode_config_action(policy.actor, configs[i][j], ctx, prior_loaded=prior_loaded))
                except ValueError:
                    continue  # an entry outside the hybrid menus is simply not distilled
                ci.append(i)
                ei.append(j)
    return ActionBatch.concatenate(batches), np.asarray(ci), np.asarray(ei)


def warm_start_hybrid_from_bank(
    policy: PolicyModel, x_train: np.ndarray, ctx_train: Sequence[CaseContext], rewards_train: np.ndarray, valid_train: np.ndarray,
    x_val: np.ndarray | None, ctx_val: Sequence[CaseContext] | None, rewards_val: np.ndarray | None, valid_val: np.ndarray | None, entries: Sequence[PortfolioEntry],
    *, work_units: int, prior_loaded: bool, temperature: float, epochs: int, lr: float, batch_size: int = 512, seed: int = 0,
) -> FitHistory:
    """Distil the bank into the hybrid actor: maximise ``sum_ij w_ij log pi(h_j | x_i)`` over the categorical heads (SSA,
    window, rank, optimizer, discrete parameters, recipe) with the reward weights of the BC target, and pull the MEANS of the
    omega0 / continuous-parameter latents to each entry's values (Gaussian log-std heads are not trained, so PPO keeps exploring).
    Logged RANDOM actions are not used: fitting random Gaussian latents memorises noise (validation NLL rises)."""

    from rss_hpe.actions import MAX_CONT

    actor = policy.actor

    def prepare(x, contexts, rewards, valid):
        batch, ci, ei = bank_action_rows(policy, entries, contexts, valid, work_units, prior_loaded)
        w_case = bc_targets(rewards, valid, temperature)
        w = torch.as_tensor(w_case[ci, ei], dtype=torch.float32)
        keep = w > 1e-6
        return torch.as_tensor(x[ci])[keep], batch.index(torch.nonzero(keep).squeeze(-1)), w[keep]

    def loss_of(xb, ab, wb):
        z = policy.embed(xb)
        ev = actor.evaluate(z, ab)
        cat_logp = sum(v for k, v in ev.parts.items() if k not in ("omega0", "opt_cont", "weights"))
        h = actor.trunk(z)
        mu_u = actor.head_u(h)[:, :3]
        ho = torch.cat((h, F.one_hot(ab.opt_idx, actor.n_opt).to(h.dtype)), dim=-1)
        mu_c = actor.head_cont(ho)[:, :MAX_CONT]
        _, _, cont_active = actor.optimizer_slot_tables()
        active = cont_active[ab.opt_idx].to(mu_c.dtype)
        mean_loss = 0.5 * ((mu_u - ab.u) ** 2).sum(-1) + 0.5 * (active * (mu_c - ab.cont_latent) ** 2).sum(-1)
        return (wb * (-cat_logp + mean_loss)).sum() / wb.sum().clamp_min(1e-8)

    torch.manual_seed(seed)
    x, actions, w = prepare(x_train, ctx_train, rewards_train, valid_train)
    xv = av = wv = None
    if x_val is not None:
        xv, av, wv = prepare(x_val, ctx_val, rewards_val, valid_val)
    params = [p for n, p in policy.named_parameters() if not n.startswith("critic")]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    history, best, best_state = FitHistory(), math.inf, None
    for epoch in range(epochs):
        policy.train()
        order = rng.permutation(len(x))
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start : start + batch_size])
            loss = loss_of(x[idx], actions.index(idx), w[idx])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        history.train_loss.append(total / len(x))
        if xv is not None:
            policy.eval()
            with torch.no_grad():
                val = float(loss_of(xv, av, wv))
            history.val_loss.append(val)
            if val < best:
                best, history.best_epoch = val, epoch
                best_state = {k_: v.detach().clone() for k_, v in policy.state_dict().items()}
    if best_state is not None:
        policy.load_state_dict(best_state)
    policy.eval()
    return history
