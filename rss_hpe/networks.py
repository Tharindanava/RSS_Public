"""Encoder, actors, context-value critic and the optional action-quality scorer.

* :class:`ObserverEncoder` - MLP (256, 128) -> 128-d embedding of the normalised, masked observer features (optional
  masked-pooling 1-D CNN over the raw quaternion sequence behind a flag).
* :class:`PolicyModel` - encoder + actor + critic. The actor is either a categorical :class:`PortfolioActor` over a fixed
  configuration portfolio or the conditional :class:`~rss_hpe.actions.HybridActor`.
* :class:`QualityScorer` - ensemble regressor ``Q_nu(x, h) ~ E[reward | x, h]`` trained on logged archive evaluations.
  It can rank candidate configurations WITHOUT ground truth at inference; it is not the chosen inner loss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch
from torch import nn

from rss_hpe.actions import (
    ActionBatch,
    ActionEvaluation,
    ActionSchema,
    CaseContext,
    HybridActor,
    OPTIMIZER_SPECS,
    categorical_logp_entropy,
)
from rss_hpe.portfolio import PortfolioEntry
from rss_hpe.records import HPEConfig

ALL_RECIPES: tuple[str, ...] = (
    "legacy_corr", "lagged_corr", "ng_corr", "psd_prior", "hsic", "joint_prior", "joint_prior_smooth", "app_specific", "mi_ksg",
)
ALL_OPTIMIZERS: tuple[str, ...] = ("pso", "de", "adam", "lbfgs")


class RawCNN(nn.Module):
    """Small 1-D CNN over the sign-coherent raw quaternion sequence with masked temporal pooling (optional branch)."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, 32, 7, padding=3), nn.GELU(), nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(64, 64, 5, stride=2, padding=2), nn.GELU(),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, seq: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
        feats = self.net(seq)  # [B,64,L/4]
        length = feats.shape[-1]
        steps = torch.arange(length, device=seq.device)[None, :]
        limit = torch.clamp((valid_len.float() / seq.shape[-1] * length).ceil(), min=1)[:, None]
        mask = (steps < limit).float()[:, None, :]
        pooled = (feats * mask).sum(-1) / mask.sum(-1).clamp_min(1.0)
        return self.proj(pooled)


class ObserverEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: Sequence[int] = (256, 128), out_dim: int = 128, *, layer_norm: bool = False, raw_cnn: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        width = in_dim
        for h in hidden:
            layers.append(nn.Linear(width, h))
            if layer_norm:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            width = h
        layers.append(nn.Linear(width, out_dim))
        self.mlp = nn.Sequential(*layers)
        self.out_dim = out_dim
        self.cnn = RawCNN(64) if raw_cnn else None
        self.fuse = nn.Linear(out_dim + 64, out_dim) if raw_cnn else None

    def forward(self, x: torch.Tensor, raw: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        z = self.mlp(x)
        if self.cnn is not None:
            if raw is None:
                raise ValueError("The raw-CNN branch is enabled but no raw sequence was supplied.")
            z = self.fuse(torch.cat((z, self.cnn(*raw)), dim=-1))
        return z


class ValueCritic(nn.Module):
    """Context-value critic ``V_psi(x) ~ E_{h~pi}[r | x]`` (bandit baseline, trained against the raw reward)."""

    def __init__(self, embed_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


# --------------------------------------------------------------------------------------------------------------------
# categorical portfolio actor
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class PortfolioAction:
    idx: torch.Tensor  # [B] long
    valid: torch.Tensor  # [B,K] bool (validity mask at sampling time)
    logp_old: torch.Tensor  # [B]
    schema_hash: str = ""

    def __len__(self) -> int:
        return int(self.idx.shape[0])

    _FIELDS = ("idx", "valid", "logp_old")

    def index(self, rows) -> "PortfolioAction":
        sel = torch.as_tensor(rows, dtype=torch.long)
        return PortfolioAction(self.idx[sel], self.valid[sel], self.logp_old[sel], self.schema_hash)

    def to_numpy(self) -> dict[str, np.ndarray]:
        return {f: getattr(self, f).detach().cpu().numpy() for f in self._FIELDS}

    @classmethod
    def from_numpy(cls, data, schema_hash: str = "") -> "PortfolioAction":
        return cls(*(torch.as_tensor(np.asarray(data[f])) for f in cls._FIELDS), schema_hash=schema_hash)

    @staticmethod
    def concatenate(batches: Sequence["PortfolioAction"]) -> "PortfolioAction":
        hashes = {b.schema_hash for b in batches}
        if len(hashes) != 1:
            raise ValueError("Cannot concatenate actions from different portfolios.")
        return PortfolioAction(
            torch.cat([b.idx for b in batches]), torch.cat([b.valid for b in batches]),
            torch.cat([b.logp_old for b in batches]), hashes.pop(),
        )


class PortfolioActor(nn.Module):
    def __init__(self, entries: Sequence[PortfolioEntry], embed_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.entries = tuple(entries)
        self.trunk = nn.Sequential(nn.Linear(embed_dim, hidden), nn.GELU())
        self.head = nn.Linear(hidden, len(self.entries))
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def portfolio_hash(self) -> str:
        from rss_hpe.portfolio import portfolio_to_dicts
        from rss_hpe.records import canonical_json, sha256_hex

        return sha256_hex(canonical_json(portfolio_to_dicts(self.entries)))[:16]

    @torch.no_grad()
    def sample(self, z: torch.Tensor, valid: torch.Tensor, generator: torch.Generator, deterministic: bool = False) -> PortfolioAction:
        logits = self.head(self.trunk(z)).masked_fill(~valid.to(z.device), float("-inf"))
        if deterministic:
            idx = logits.argmax(dim=-1)
        else:
            idx = torch.multinomial(torch.softmax(logits, dim=-1).cpu(), 1, generator=generator).squeeze(-1).to(z.device)
        action = PortfolioAction(idx, valid.to(z.device), torch.zeros(len(idx), dtype=z.dtype, device=z.device), self.portfolio_hash())
        action.logp_old = self.evaluate(z, action).logp.detach()
        return action

    def evaluate(self, z: torch.Tensor, action: PortfolioAction) -> ActionEvaluation:
        if action.schema_hash != self.portfolio_hash():
            raise ValueError("Portfolio mismatch between the stored action and the actor.")
        logits = self.head(self.trunk(z))
        always = torch.ones(logits.shape[0], dtype=torch.bool, device=logits.device)
        logp, entropy = categorical_logp_entropy(logits, action.valid, action.idx, always)
        return ActionEvaluation(logp, entropy, {"portfolio": logp})


# --------------------------------------------------------------------------------------------------------------------
# policy bundle
# --------------------------------------------------------------------------------------------------------------------
class PolicyModel(nn.Module):
    """Encoder + actor + critic. ``kind`` is ``"portfolio"`` or ``"hybrid"``."""

    def __init__(
        self,
        input_dim: int,
        *,
        kind: str,
        schema: ActionSchema | None = None,
        entries: Sequence[PortfolioEntry] | None = None,
        hidden: Sequence[int] = (256, 128),
        embed_dim: int = 128,
        layer_norm: bool = False,
        raw_cnn: bool = False,
    ):
        super().__init__()
        if kind not in ("portfolio", "hybrid"):
            raise ValueError("kind must be 'portfolio' or 'hybrid'.")
        self.kind = kind
        self.input_dim = int(input_dim)
        self.encoder = ObserverEncoder(input_dim, hidden, embed_dim, layer_norm=layer_norm, raw_cnn=raw_cnn)
        self.critic = ValueCritic(embed_dim)
        if kind == "hybrid":
            if schema is None:
                raise ValueError("The hybrid policy needs an ActionSchema.")
            self.schema = schema
            self.actor = HybridActor(schema, embed_dim)
        else:
            if not entries:
                raise ValueError("The portfolio policy needs portfolio entries.")
            self.schema = None
            self.actor = PortfolioActor(entries, embed_dim)

    def embed(self, x: torch.Tensor, raw=None) -> torch.Tensor:
        return self.encoder(x, raw)

    def value(self, x: torch.Tensor, raw=None) -> torch.Tensor:
        return self.critic(self.embed(x, raw))

    def evaluate(self, x: torch.Tensor, action, raw=None) -> tuple[ActionEvaluation, torch.Tensor]:
        """Re-score stored actions with the CURRENT encoder (embeddings are recomputed from the original context)."""

        z = self.embed(x, raw)
        return self.actor.evaluate(z, action), self.critic(z)

    @property
    def action_schema_hash(self) -> str:
        return self.schema.schema_hash() if self.kind == "hybrid" else self.actor.portfolio_hash()


# --------------------------------------------------------------------------------------------------------------------
# action-quality scorer
# --------------------------------------------------------------------------------------------------------------------
CONFIG_FEATURE_DIM = 1 + 2 + 1 + 1 + 1 + 1 + 3 + len(ALL_OPTIMIZERS) + 4 + 3 + 1 + 1 + 1 + len(ALL_RECIPES) + 1


def config_features(config: HPEConfig, n_samples: int) -> np.ndarray:
    """Fixed-length numeric encoding of a decoded configuration (inactive branches are exact zeros)."""

    f = np.zeros(CONFIG_FEATURE_DIM, dtype=np.float32)
    i = 0
    ssa = config.ssa
    f[i] = 1.0 if ssa.enabled else 0.0
    i += 1
    if ssa.enabled:
        f[i + (0 if ssa.implementation == "legacy" else 1)] = 1.0
    i += 2
    f[i] = (math.log(ssa.window) / math.log(512.0)) if ssa.enabled else 0.0
    i += 1
    f[i] = (ssa.window / n_samples) if ssa.enabled else 0.0
    i += 1
    f[i] = (math.log2(max(ssa.rank, 1)) / 5.0) if (ssa.enabled and ssa.rank is not None) else 0.0
    i += 1
    f[i] = 1.0 if (ssa.enabled and ssa.rank is None) else 0.0
    i += 1
    f[i : i + 3] = np.asarray(config.omega0, dtype=np.float32) / math.pi
    i += 3
    if config.optimizer in ALL_OPTIMIZERS:
        f[i + ALL_OPTIMIZERS.index(config.optimizer)] = 1.0
    i += len(ALL_OPTIMIZERS)
    p = config.optimizer_params
    f[i] = float(p.get("particles", 0)) / 80.0
    f[i + 1] = float(p.get("inertia", 0.0))
    f[i + 2] = float(p.get("c1", 0.0)) / 2.0
    f[i + 3] = float(p.get("c2", 0.0)) / 2.0
    i += 4
    f[i] = float(p.get("popsize", 0)) / 64.0
    f[i + 1] = float(p.get("F", 0.0))
    f[i + 2] = float(p.get("CR", 0.0))
    i += 3
    f[i] = (math.log10(float(p["lr"])) / 5.0) if "lr" in p and float(p["lr"]) > 0 else 0.0
    i += 1
    f[i] = float(config.restarts or 0) / 4.0
    i += 1
    f[i] = float(p.get("history", 0)) / 50.0
    i += 1
    if config.loss_recipe in ALL_RECIPES:
        f[i + ALL_RECIPES.index(config.loss_recipe)] = 1.0
    i += len(ALL_RECIPES)
    f[i] = float(config.work_units) / 4000.0
    return f


class QualityScorer(nn.Module):
    """Ensemble ``Q_nu(x, h)``: predicts the reward of configuration ``h`` on context ``x`` (mean and member spread)."""

    def __init__(self, embed_dim: int = 128, members: int = 5, hidden: int = 128):
        super().__init__()
        self.members = nn.ModuleList(
            nn.Sequential(nn.Linear(embed_dim + CONFIG_FEATURE_DIM, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
            for _ in range(members)
        )

    def forward(self, z: torch.Tensor, cfg: torch.Tensor) -> torch.Tensor:
        """``[members, B]`` predictions."""

        inputs = torch.cat((z, cfg), dim=-1)
        return torch.stack([m(inputs).squeeze(-1) for m in self.members], dim=0)

    def predict(self, z: torch.Tensor, cfg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward(z, cfg)
        return out.mean(dim=0), out.std(dim=0)
