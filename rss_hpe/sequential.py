"""Optional multi-attempt sequential controller (milestone M4, behind ``--sequential``; default OFF).

Decision problem: after each RSS attempt the controller sees OBSERVABLE diagnostics and decides whether to stop or to try
another portfolio configuration, under the same total work-unit budget as the one-step selector (each attempt gets
``W / max_attempts``; stopping early leaves budget unused and is reflected in the cost).

Information discipline (design 12.2, brief Sec. 10):

* the state contains the recording's features, the attempt index, the remaining budget and, per previous attempt, the
  configuration choice and PUBLIC diagnostics (scaled objective value, share of invalid candidates, whether SSA was on,
  geodesic distance of the attempt's frame to the incumbent frame). It never contains rewards, truth-based errors, the
  true frame, or an incumbent chosen with truth;
* the incumbent (the result returned at deployment) is chosen by an OBSERVABLE rule: the consensus frame (minimal summed
  geodesic distance to the other attempts), with a quality-scorer / first-attempt tie-break. Losses of different recipes are
  never compared;
* training uses a TERMINAL reward (the private reward of the returned incumbent minus a cost penalty), so no truth history
  can leak into recurrent or per-step inputs.

The controller is only worthwhile if it beats the one-step selector at equal total budget; ``evaluate_sequential`` measures that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from rss_hpe import geometry as geo
from rss_hpe.actions import CaseContext, categorical_logp_entropy, default_bias_mode
from rss_hpe.networks import ObserverEncoder
from rss_hpe.portfolio import PortfolioEntry
from rss_hpe.records import HPEConfig

MAX_ATTEMPTS = 3
DIAG_DIM = 5
# Keys of a result row that the state is allowed to read. Anything truth-derived (reward, m_*, e_*) is excluded by construction.
OBSERVABLE_ROW_KEYS = ("status", "c_work_units", "c_forward_evals", "diag_objective", "diag_n_invalid", "diag_omega_hat", "entry_idx", "config")


@dataclass(frozen=True)
class SequentialConfig:
    max_attempts: int = MAX_ATTEMPTS
    cost_weight: float = 0.0
    cost_ref: float = 4000.0
    incumbent_rule: str = "consensus"  # "consensus" | "first" | "last"

    def __post_init__(self) -> None:
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS:
            raise ValueError(f"max_attempts must be in [1, {MAX_ATTEMPTS}].")
        if self.incumbent_rule not in ("consensus", "first", "last"):
            raise ValueError("incumbent_rule must be consensus, first or last.")


@dataclass
class Attempt:
    """One attempt as the controller may see it: configuration index and public diagnostics only."""

    entry_idx: int
    ok: bool
    objective: float  # scaled objective value of the executed recipe (not comparable across recipes)
    invalid_fraction: float
    ssa_on: bool
    omega_hat: np.ndarray  # [3] rotation-vector frame estimate
    work_units: float

    @property
    def frame(self) -> np.ndarray:
        return geo.exp_so3(self.omega_hat)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "Attempt":
        """Build from a worker row, reading ONLY the observable keys (a test perturbs every truth field to prove this)."""

        ok = row.get("status") == "success"
        forward = max(float(row.get("c_forward_evals", 1.0) or 1.0), 1.0)
        omega = row.get("diag_omega_hat") or [0.0, 0.0, 0.0]
        return cls(
            entry_idx=int(row["entry_idx"]), ok=bool(ok), objective=float(row.get("diag_objective") or 0.0) if ok else 0.0,
            invalid_fraction=float(row.get("diag_n_invalid") or 0.0) / forward, ssa_on=bool(row["config"]["ssa"].get("enabled", False)),
            omega_hat=np.asarray(omega, dtype=float), work_units=float(row.get("c_work_units", 0.0) or 0.0),
        )


def consensus_incumbent(attempts: Sequence[Attempt], tiebreak: Sequence[float] | None = None) -> int:
    """Index of the attempt returned at deployment, chosen by an OBSERVABLE rule.

    Only successful attempts compete. With >= 3 the frame with the smallest summed geodesic distance to the others wins;
    with fewer, ``tiebreak`` (e.g. a frozen quality-scorer prediction) or the earliest attempt decides. Ties go to the earlier attempt.
    """

    ok = [i for i, a in enumerate(attempts) if a.ok]
    if not ok:
        return 0
    if len(ok) == 1:
        return ok[0]
    scores = []
    for i in ok:
        if len(ok) >= 3:
            scores.append(-sum(geo.geodesic_distance(attempts[i].frame, attempts[k].frame) for k in ok if k != i))
        else:
            scores.append(float(tiebreak[i]) if tiebreak is not None else -float(i))
    return ok[int(np.argmax(scores))]


def attempt_features(attempt: Attempt, incumbent: Attempt | None, n_entries: int) -> np.ndarray:
    f = np.zeros(n_entries + DIAG_DIM, dtype=np.float32)
    f[attempt.entry_idx] = 1.0
    d = geo.geodesic_distance(attempt.frame, incumbent.frame) / math.pi if (incumbent is not None and attempt.ok) else 0.0
    f[n_entries:] = [float(attempt.ok), math.tanh(attempt.objective), attempt.invalid_fraction, d, float(attempt.ssa_on)]
    return f


def extras_vector(attempts: Sequence[Attempt], remaining_fraction: float, n_entries: int, max_attempts: int) -> np.ndarray:
    """Observable per-episode state besides the recording's features (fixed length)."""

    out = np.zeros(max_attempts + 1 + max_attempts * (n_entries + DIAG_DIM), dtype=np.float32)
    out[len(attempts) if len(attempts) < max_attempts else max_attempts - 1] = 1.0
    out[max_attempts] = remaining_fraction
    incumbent = attempts[consensus_incumbent(attempts)] if attempts else None
    for j, a in enumerate(attempts[:max_attempts]):
        start = max_attempts + 1 + j * (n_entries + DIAG_DIM)
        out[start : start + n_entries + DIAG_DIM] = attempt_features(a, incumbent if j > 0 else None, n_entries)
    return out


class SequentialPolicy(nn.Module):
    """Encoder of the recording + MLP over the observable episode state; actions are portfolio entries or STOP."""

    def __init__(self, input_dim: int, n_entries: int, max_attempts: int = MAX_ATTEMPTS, hidden: Sequence[int] = (256, 128), embed_dim: int = 128):
        super().__init__()
        self.n_entries, self.max_attempts = int(n_entries), int(max_attempts)
        self.extras_dim = max_attempts + 1 + max_attempts * (n_entries + DIAG_DIM)
        self.encoder = ObserverEncoder(input_dim, hidden, embed_dim)
        self.body = nn.Sequential(nn.Linear(embed_dim + self.extras_dim, 128), nn.GELU())
        self.head = nn.Linear(128, n_entries + 1)  # last logit = STOP
        self.value = nn.Linear(128, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, extras: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(torch.cat((self.encoder(x), extras), dim=-1))
        return self.head(h), self.value(h).squeeze(-1)

    def evaluate(self, x, extras, valid, action):
        logits, value = self(x, extras)
        always = torch.ones(logits.shape[0], dtype=torch.bool)
        logp, entropy = categorical_logp_entropy(logits, valid, action, always)
        return logp, entropy, value

    @torch.no_grad()
    def sample(self, x, extras, valid, generator: torch.Generator, deterministic: bool = False):
        logits, value = self(x, extras)
        masked = logits.masked_fill(~valid, float("-inf"))
        if deterministic:
            action = masked.argmax(-1)
        else:
            action = torch.multinomial(torch.softmax(masked, -1), 1, generator=generator).squeeze(-1)
        logp, _ = categorical_logp_entropy(logits, valid, action, torch.ones(len(action), dtype=torch.bool))
        return action, logp, value


def action_validity(contexts: Sequence[CaseContext], entries: Sequence[PortfolioEntry], episodes: Sequence[Sequence[Attempt]], work_units: int, prior_loaded: bool) -> torch.Tensor:
    """``[B, n_entries + 1]``: valid portfolio entries not yet tried, and STOP only after at least one attempt."""

    from rss_hpe.training import validity_matrix

    valid = validity_matrix(contexts, entries, work_units, prior_loaded)
    out = np.zeros((len(contexts), len(entries) + 1), dtype=bool)
    out[:, : len(entries)] = valid
    for i, attempts in enumerate(episodes):
        for a in attempts:
            out[i, a.entry_idx] = False
        out[i, len(entries)] = len(attempts) >= 1 or not out[i, : len(entries)].any()
    return torch.as_tensor(out)


def episode_result(attempts: Sequence[Attempt], rows: Sequence[Mapping[str, Any]], cfg: SequentialConfig, total_units: float, tiebreak: Sequence[float] | None = None) -> dict[str, float]:
    """Terminal outcome: the PRIVATE reward of the returned incumbent minus the cost penalty (evaluation / training only)."""

    chosen = {"consensus": consensus_incumbent(attempts, tiebreak), "first": 0, "last": len(attempts) - 1}[cfg.incumbent_rule]
    used = float(sum(a.work_units for a in attempts))
    from rss_hpe.evaluation import reward_tracks

    penalty = cfg.cost_weight * min(used / cfg.cost_ref, 10.0)
    strict, eq = reward_tracks(rows[chosen])
    reward = float(rows[chosen]["reward"]) - penalty
    return {
        "reward": reward, "reward_strict": strict - penalty, "reward_eq": eq - penalty, "chosen": float(chosen), "attempts": float(len(attempts)),
        "work_units": used, "incumbent_reward": float(rows[chosen]["reward"]), "total_budget": float(total_units),
    }


# --------------------------------------------------------------------------------------------------------------------
# episodes, PPO training and evaluation
# --------------------------------------------------------------------------------------------------------------------
def run_episodes(
    policy: SequentialPolicy, x: np.ndarray, contexts: Sequence[CaseContext], ids: Sequence[str], entries: Sequence[PortfolioEntry],
    seq: SequentialConfig, *, store, spec: Mapping[str, Any], identity, total_work_units: int, prior_loaded: bool, workers: int,
    generator: torch.Generator, deterministic: bool, base_seed: int, tag: str,
) -> dict[str, Any]:
    """Run one batch of episodes stage by stage (attempt ``j`` of every active episode runs in parallel)."""

    from rss_hpe.rng import derive_int_seed
    from rss_hpe.training import make_job
    from rss_hpe.worker import run_jobs

    n = len(ids)
    per_attempt = max(1, int(total_work_units) // seq.max_attempts)
    attempts: list[list[Attempt]] = [[] for _ in range(n)]
    rows: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    transitions: list[dict[str, Any]] = []
    active = list(range(n))
    xt = torch.as_tensor(x)
    for j in range(seq.max_attempts):
        if not active:
            break
        extras = np.stack([extras_vector(attempts[i], 1.0 - j / seq.max_attempts, len(entries), seq.max_attempts) for i in active])
        valid = action_validity([contexts[i] for i in active], entries, [attempts[i] for i in active], per_attempt, prior_loaded)
        action, logp, value = policy.sample(xt[active], torch.as_tensor(extras), valid, generator, deterministic)
        jobs, still = [], []
        for slot, i in enumerate(active):
            a = int(action[slot])
            transitions.append({"episode": i, "x": x[i], "extras": extras[slot], "valid": valid[slot].numpy(), "action": a, "logp": float(logp[slot]), "value": float(value[slot])})
            if a == len(entries):  # STOP: the episode ends with the incumbent so far
                continue
            ctx = contexts[i]
            config = entries[a].to_config(ctx, work_units=per_attempt, default_bias=default_bias_mode(ctx))
            seed = derive_int_seed(int(base_seed), store.global_index(ids[i]), j, stream="solver")
            jobs.append(make_job(ids[i], store.content_hash(ids[i]), config, j, seed, identity, tag=tag, meta={"entry_idx": a, "episode": i}))
            still.append(i)
        for row in run_jobs(jobs, dict(spec), workers=workers):
            i = row["episode"]
            rows[i].append(row)
            attempts[i].append(Attempt.from_row(row))  # observable keys only
        active = [i for i in still if len(attempts[i]) == j + 1]
    return {"attempts": attempts, "rows": rows, "transitions": transitions}


def finish_episodes(batch: Mapping[str, Any], seq: SequentialConfig, total_work_units: float) -> list[dict[str, float]]:
    out = []
    for attempts, rows in zip(batch["attempts"], batch["rows"]):
        if not attempts:
            out.append({"reward": -6.0, "reward_strict": -6.0, "reward_eq": -6.0, "chosen": 0.0, "attempts": 0.0, "work_units": 0.0, "incumbent_reward": -6.0, "total_budget": float(total_work_units)})
        else:
            out.append(episode_result(attempts, rows, seq, total_work_units))
    return out


def sequential_ppo_update(policy: SequentialPolicy, optimizer, transitions: Sequence[Mapping[str, Any]], returns: np.ndarray, cfg, rng: np.random.Generator) -> dict[str, float]:
    t = cfg.training
    x = torch.as_tensor(np.stack([tr["x"] for tr in transitions]))
    extras = torch.as_tensor(np.stack([tr["extras"] for tr in transitions]))
    valid = torch.as_tensor(np.stack([tr["valid"] for tr in transitions]))
    action = torch.as_tensor([tr["action"] for tr in transitions])
    logp_old = torch.as_tensor([tr["logp"] for tr in transitions], dtype=torch.float32)
    value_old = torch.as_tensor([tr["value"] for tr in transitions], dtype=torch.float32)
    ret = torch.as_tensor(returns, dtype=torch.float32)
    adv = ret - value_old
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    n = len(transitions)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "k": 0}
    for _ in range(t.update_epochs):
        order = rng.permutation(n)
        for start in range(0, n, t.minibatch_size):
            idx = torch.as_tensor(order[start : start + t.minibatch_size])
            logp, entropy, value = policy.evaluate(x[idx], extras[idx], valid[idx], action[idx])
            ratio = torch.exp(logp - logp_old[idx])
            policy_loss = -torch.minimum(ratio * adv[idx], ratio.clamp(1 - t.clip_ratio, 1 + t.clip_ratio) * adv[idx]).mean()
            value_loss = ((value - ret[idx]) ** 2).mean()
            loss = policy_loss + t.value_coefficient * value_loss - t.entropy_coefficient * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), t.gradient_norm_cap)
            optimizer.step()
            stats["policy_loss"] += float(policy_loss.detach())
            stats["value_loss"] += float(value_loss.detach())
            stats["entropy"] += float(entropy.mean().detach())
            stats["approx_kl"] += float((logp_old[idx] - logp).mean().detach())
            stats["k"] += 1
    k = max(stats.pop("k"), 1)
    return {name: v / k for name, v in stats.items()}
