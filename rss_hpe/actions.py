"""Conditional hybrid action space, validity masks, decoding and exact policy likelihoods.

The action ``h`` is sampled head by head (design Eq. 7.2)::

    pi(h|z) = pi(b_ssa|z) pi(impl,L,r | z,b_ssa) pi(u|z) pi(o|z)
              pi(eta_o|z,o) pi(recipe|z,o) pi(lambda|z,recipe) [pi(b_mode|z,metadata)]

Design rules enforced here and tested in ``tests/hpe/test_hpe_actions.py``:

* validity / compatibility masks are applied BEFORE sampling (oversized windows or ranks, recipes whose frozen prior is
  missing, gradient solvers with non-differentiable objectives, unavailable calibration);
* inactive branches contribute exactly zero log-probability and zero entropy and are absent from the decoded
  configuration (hence from cache keys); categorical heads are evaluated on ACTIVE SUBBATCHES, never on all-invalid rows;
* the stored action is the unsquashed latent (``u ~ N(mu, sigma)``; ``omega0 = pi tanh(u)``; bounded optimizer
  parameters are decoded from Gaussian latents through an affine/log sigmoid). Its likelihood is the Gaussian density of
  the latent, never a Gaussian density of the squashed value;
* masks and the schema are stored with the action, so old log-probabilities can be re-scored by a new network exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rss_hpe.records import HPEConfig, SSASpec, canonical_json, sha256_hex

ACTION_VERSION = "rss_hpe_actions_v1"
MENU_VERSION = "menus_v1"  # bump when preprocessing.ssa window/rank menu rules change
NEG_INF = float("-inf")
LOGSTD_MIN, LOGSTD_MAX = -5.0, 2.0
IMPLEMENTATIONS: tuple[str, str] = ("legacy", "quaternion_mssa")
LEGACY_PITCH_MARGIN_RAD = 0.1  # legacy SSA works on observer Euler channels: ill-conditioned inside this margin


# --------------------------------------------------------------------------------------------------------------------
# optimizer menus
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ContinuousParam:
    name: str
    lo: float
    hi: float
    scale: str = "affine"  # "affine" | "log"

    def decode(self, u: float) -> float:
        s = 1.0 / (1.0 + math.exp(-float(u)))
        if self.scale == "log":
            return float(math.exp(math.log(self.lo) + (math.log(self.hi) - math.log(self.lo)) * s))
        return float(self.lo + (self.hi - self.lo) * s)


@dataclass(frozen=True)
class CategoricalParam:
    name: str
    options: tuple[float | int, ...]


@dataclass(frozen=True)
class OptimizerSpec:
    name: str
    categorical: tuple[CategoricalParam, ...] = ()
    continuous: tuple[ContinuousParam, ...] = ()
    needs_gradient: bool = False
    population: bool = False


OPTIMIZER_SPECS: dict[str, OptimizerSpec] = {
    "pso": OptimizerSpec(
        "pso",
        (CategoricalParam("particles", (16, 32, 64, 80)),),
        (ContinuousParam("inertia", 0.3, 0.9), ContinuousParam("c1", 0.5, 2.0), ContinuousParam("c2", 0.5, 2.0)),
        population=True,
    ),
    "de": OptimizerSpec(
        "de",
        (CategoricalParam("popsize", (16, 32, 48, 64)),),
        (ContinuousParam("F", 0.4, 0.9), ContinuousParam("CR", 0.1, 1.0)),
        population=True,
    ),
    "adam": OptimizerSpec(
        "adam",
        (CategoricalParam("restarts", (1, 2, 4)),),
        (ContinuousParam("lr", 1e-5, 1e-1, "log"),),
        needs_gradient=True,
    ),
    "lbfgs": OptimizerSpec(
        "lbfgs",
        (CategoricalParam("history", (10, 20, 50)), CategoricalParam("restarts", (1, 2, 4))),
        (ContinuousParam("lr", 0.1, 1.0),),
        needs_gradient=True,
    ),
}
MAX_CAT = 2
MAX_CONT = 3
MAX_CAT_OPTIONS = 4


# --------------------------------------------------------------------------------------------------------------------
# schema and per-case context
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ActionSchema:
    optimizers: tuple[str, ...] = ("pso", "de", "adam", "lbfgs")
    recipes: tuple[str, ...] = ("legacy_corr", "lagged_corr", "ng_corr", "psd_prior", "hsic", "joint_prior", "joint_prior_smooth")
    ssa_implementations: tuple[str, ...] = IMPLEMENTATIONS
    learn_ssa: bool = True
    learn_init: bool = True
    continuous_loss_weights: bool = False
    learn_bias_mode: bool = False
    work_units: int = 4000
    max_windows: int = 8
    max_ranks: int = 9
    max_terms: int = 3
    alpha_min: float = 0.5
    version: str = ACTION_VERSION
    menu_version: str = MENU_VERSION

    def __post_init__(self) -> None:
        for name in self.optimizers:
            if name not in OPTIMIZER_SPECS:
                raise ValueError(f"Unknown optimizer {name!r}; expected one of {sorted(OPTIMIZER_SPECS)}.")
        for name in self.ssa_implementations:
            if name not in IMPLEMENTATIONS:
                raise ValueError(f"Unknown SSA implementation {name!r}.")
        if not self.optimizers or not self.recipes:
            raise ValueError("The optimizer and recipe menus must be non-empty.")
        if int(self.work_units) < 1:
            raise ValueError("work_units must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimizers": list(self.optimizers),
            "recipes": list(self.recipes),
            "ssa_implementations": list(self.ssa_implementations),
            "learn_ssa": self.learn_ssa,
            "learn_init": self.learn_init,
            "continuous_loss_weights": self.continuous_loss_weights,
            "learn_bias_mode": self.learn_bias_mode,
            "work_units": self.work_units,
            "max_windows": self.max_windows,
            "max_ranks": self.max_ranks,
            "max_terms": self.max_terms,
            "alpha_min": self.alpha_min,
            "version": self.version,
            "menu_version": self.menu_version,
            "optimizer_specs": {
                name: {
                    "categorical": [(p.name, list(p.options)) for p in OPTIMIZER_SPECS[name].categorical],
                    "continuous": [(p.name, p.lo, p.hi, p.scale) for p in OPTIMIZER_SPECS[name].continuous],
                }
                for name in self.optimizers
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ActionSchema":
        allowed = {
            "optimizers", "recipes", "ssa_implementations", "learn_ssa", "learn_init", "continuous_loss_weights",
            "learn_bias_mode", "work_units", "max_windows", "max_ranks", "max_terms", "alpha_min", "version",
            "menu_version", "optimizer_specs",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown action-schema keys: {sorted(unknown)}")
        kwargs = {k: v for k, v in data.items() if k != "optimizer_specs"}
        for key in ("optimizers", "recipes", "ssa_implementations"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)

    def schema_hash(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))[:16]


@dataclass(frozen=True)
class CaseContext:
    """Public per-record facts needed to build validity masks (derived from the observer record only)."""

    n_samples: int
    fs: float
    window_menu: tuple[int, ...]
    legacy_ssa_ok: bool
    has_known_rest: bool

    @classmethod
    def from_observer(cls, observer: Any) -> "CaseContext":
        from rss_hpe.geometry import coherent_signs, pitch_margin
        from rss_hpe.preprocessing.ssa import window_menu

        margin = float(np.min(pitch_margin(coherent_signs(observer.q_r))))
        return cls(
            n_samples=int(observer.n_samples),
            fs=float(observer.fs),
            window_menu=tuple(int(v) for v in window_menu(observer.n_samples, observer.fs)),
            legacy_ssa_ok=bool(margin > LEGACY_PITCH_MARGIN_RAD),
            has_known_rest=bool(observer.has_known_rest and observer.bias_protocol == "known_rest"),
        )


def rank_options(implementation: str, window: int, n_samples: int) -> tuple[int, ...]:
    from rss_hpe.preprocessing.ssa import rank_menu

    return tuple(int(v) for v in rank_menu(implementation, int(window), int(n_samples)))


def recipe_table(schema: ActionSchema, *, prior_loaded: bool) -> dict[str, tuple[bool, bool, int]]:
    """``recipe -> (available, differentiable, n_terms)`` under the schema's availability rules."""

    from rss_hpe.losses.registry import RECIPES, recipe_available

    table: dict[str, tuple[bool, bool, int]] = {}
    for name in schema.recipes:
        ok, _ = recipe_available(name, prior_loaded=prior_loaded, calibration_available=False)
        recipe = RECIPES[name]
        table[name] = (bool(ok), bool(recipe.differentiable), len(recipe.terms))
    return table


# --------------------------------------------------------------------------------------------------------------------
# action batch
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class ActionBatch:
    """Latent actions, active flags, validity masks and old log-probabilities for ``B`` cases."""

    ssa_on: torch.Tensor  # [B] long (0/1)
    impl: torch.Tensor  # [B] long, -1 inactive
    window_idx: torch.Tensor  # [B] long, -1 inactive
    rank_idx: torch.Tensor  # [B] long, -1 inactive
    u: torch.Tensor  # [B,3] unsquashed Gaussian latent of omega0
    opt_idx: torch.Tensor  # [B] long
    cat_idx: torch.Tensor  # [B,2] long, -1 inactive
    cont_latent: torch.Tensor  # [B,3] Gaussian latents (0 where inactive)
    recipe_idx: torch.Tensor  # [B] long
    weights: torch.Tensor  # [B,T] simplex sample on the recipe's terms (0 where inactive)
    bias_idx: torch.Tensor  # [B] long, -1 inactive
    # masks (stored so the new network re-scores the same distribution exactly)
    ssa_valid: torch.Tensor  # [B,2] bool: [off, on] allowed
    impl_valid: torch.Tensor  # [B,2]
    window_valid: torch.Tensor  # [B,Mw]
    rank_valid: torch.Tensor  # [B,Mr]
    opt_valid: torch.Tensor  # [B,n_opt]
    recipe_valid: torch.Tensor  # [B,n_recipe]
    bias_valid: torch.Tensor  # [B,2]
    n_terms: torch.Tensor  # [B] long (number of terms in the chosen recipe)
    logp_old: torch.Tensor  # [B] detached
    schema_hash: str = ""

    def __len__(self) -> int:
        return int(self.ssa_on.shape[0])

    _TENSOR_FIELDS = (
        "ssa_on", "impl", "window_idx", "rank_idx", "u", "opt_idx", "cat_idx", "cont_latent", "recipe_idx", "weights",
        "bias_idx", "ssa_valid", "impl_valid", "window_valid", "rank_valid", "opt_valid", "recipe_valid", "bias_valid",
        "n_terms", "logp_old",
    )

    def index(self, rows: Sequence[int] | torch.Tensor) -> "ActionBatch":
        idx = torch.as_tensor(rows, dtype=torch.long)
        return ActionBatch(**{f: getattr(self, f)[idx] for f in self._TENSOR_FIELDS}, schema_hash=self.schema_hash)

    def to_numpy(self) -> dict[str, np.ndarray]:
        return {f: getattr(self, f).detach().cpu().numpy() for f in self._TENSOR_FIELDS}

    @classmethod
    def from_numpy(cls, data: Mapping[str, np.ndarray], schema_hash: str = "") -> "ActionBatch":
        tensors = {}
        for f in cls._TENSOR_FIELDS:
            arr = np.asarray(data[f])
            tensors[f] = torch.as_tensor(arr)
        return cls(**tensors, schema_hash=schema_hash)

    @staticmethod
    def concatenate(batches: Sequence["ActionBatch"]) -> "ActionBatch":
        hashes = {b.schema_hash for b in batches}
        if len(hashes) != 1:
            raise ValueError("Cannot concatenate action batches from different schemas.")
        return ActionBatch(
            **{f: torch.cat([getattr(b, f) for b in batches], dim=0) for f in ActionBatch._TENSOR_FIELDS},
            schema_hash=hashes.pop(),
        )

    def active_flags(self) -> dict[str, torch.Tensor]:
        ssa_active = self.ssa_on == 1
        return {
            "ssa_impl": ssa_active,
            "ssa_window": ssa_active,
            "ssa_rank": ssa_active,
            "cat0": self.cat_idx[:, 0] >= 0,
            "cat1": self.cat_idx[:, 1] >= 0,
            "weights": self.weights.sum(dim=1) > 0,
            "bias": self.bias_idx >= 0,
        }


@dataclass
class ActionEvaluation:
    logp: torch.Tensor  # [B]
    entropy: torch.Tensor  # [B]
    parts: dict[str, torch.Tensor] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------------------------------
# distribution helpers (active-subbatch evaluation)
# --------------------------------------------------------------------------------------------------------------------
def _masked_logits(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~valid, NEG_INF)


def categorical_logp_entropy(
    logits: torch.Tensor, valid: torch.Tensor, index: torch.Tensor, active: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row log-probability / entropy of a masked categorical on the ACTIVE rows only (exact zeros elsewhere)."""

    batch = logits.shape[0]
    logp = logits.new_zeros(batch)
    entropy = logits.new_zeros(batch)
    rows = torch.nonzero(active, as_tuple=False).squeeze(-1)
    if rows.numel() == 0:
        return logp, entropy
    sub_valid = valid[rows]
    if not bool(sub_valid.any(dim=-1).all()):
        raise ValueError("An active categorical head has no valid option (masks must leave >= 1 choice).")
    log_all = F.log_softmax(_masked_logits(logits[rows], sub_valid), dim=-1)
    chosen = index[rows]
    if bool((chosen < 0).any()) or not bool(sub_valid.gather(1, chosen[:, None]).all()):
        raise ValueError("A stored categorical action is inactive or masked out.")
    lp = log_all.gather(1, chosen[:, None]).squeeze(1)
    # Entropy from a SAFE log-probability: masked entries are exactly 0 * 0, never 0 * (-inf), whose gradient is NaN.
    safe_log = log_all.masked_fill(~sub_valid, 0.0)
    ent = -(log_all.exp() * safe_log).sum(dim=-1)
    return logp.index_add(0, rows, lp), entropy.index_add(0, rows, ent)


def gaussian_logp_entropy(
    mean: torch.Tensor, log_std: torch.Tensor, value: torch.Tensor, active: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagonal-Gaussian density OF THE UNSQUASHED LATENT, summed over (active) dimensions -> ``[B]``."""

    log_std = log_std.clamp(LOGSTD_MIN, LOGSTD_MAX)
    std = log_std.exp()
    logp = -0.5 * ((value - mean) / std) ** 2 - log_std - 0.5 * math.log(2.0 * math.pi)
    entropy = 0.5 + 0.5 * math.log(2.0 * math.pi) + log_std
    if active is not None:
        logp = torch.where(active, logp, torch.zeros_like(logp))
        entropy = torch.where(active, entropy, torch.zeros_like(entropy))
    return logp.sum(dim=-1), entropy.sum(dim=-1)


def _mlp(in_dim: int, out_dim: int, hidden: int | None = None) -> nn.Module:
    if hidden is None:
        layer = nn.Linear(in_dim, out_dim)
        nn.init.normal_(layer.weight, std=0.01)
        nn.init.zeros_(layer.bias)
        return layer
    out = nn.Linear(hidden, out_dim)
    nn.init.normal_(out.weight, std=0.01)
    nn.init.zeros_(out.bias)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), out)


# --------------------------------------------------------------------------------------------------------------------
# hybrid actor
# --------------------------------------------------------------------------------------------------------------------
class HybridActor(nn.Module):
    """Shared trunk followed by conditional heads (heads for later decisions see the earlier sampled choices)."""

    def __init__(self, schema: ActionSchema, embed_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.schema = schema
        self.n_opt = len(schema.optimizers)
        self.n_recipe = len(schema.recipes)
        self.trunk = nn.Sequential(nn.Linear(embed_dim, hidden), nn.GELU())
        mw, mr = schema.max_windows, schema.max_ranks
        self.head_ssa = _mlp(hidden, 2)
        self.head_impl = _mlp(hidden, 2)
        self.head_window = _mlp(hidden, mw)
        self.head_rank = _mlp(hidden + 2 + mw, mr)
        self.head_u = _mlp(hidden, 6)
        self.head_opt = _mlp(hidden, self.n_opt)
        self.head_cat = nn.ModuleList([_mlp(hidden + self.n_opt, MAX_CAT_OPTIONS) for _ in range(MAX_CAT)])
        self.head_cont = _mlp(hidden + self.n_opt, 2 * MAX_CONT)
        self.head_recipe = _mlp(hidden + self.n_opt, self.n_recipe)
        self.head_weights = _mlp(hidden + self.n_recipe, schema.max_terms)
        self.head_bias = _mlp(hidden, 2)
        with torch.no_grad():  # start with moderately wide Gaussians (log-std 0 -> sigma = 1)
            self.head_u.bias[3:] = 0.0
            self.head_cont.bias[MAX_CONT:] = 0.0

    # ---- static description of which optimizer slots exist ---------------------------------------------------------
    def optimizer_slot_tables(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``cat_valid[n_opt, MAX_CAT, MAX_CAT_OPTIONS]``, ``cat_active[n_opt, MAX_CAT]``, ``cont_active[n_opt, MAX_CONT]``."""

        cat_valid = torch.zeros(self.n_opt, MAX_CAT, MAX_CAT_OPTIONS, dtype=torch.bool)
        cat_active = torch.zeros(self.n_opt, MAX_CAT, dtype=torch.bool)
        cont_active = torch.zeros(self.n_opt, MAX_CONT, dtype=torch.bool)
        for o, name in enumerate(self.schema.optimizers):
            spec = OPTIMIZER_SPECS[name]
            for j, param in enumerate(spec.categorical):
                cat_valid[o, j, : len(param.options)] = True
                cat_active[o, j] = True
            for j in range(len(spec.continuous)):
                cont_active[o, j] = True
        return cat_valid, cat_active, cont_active

    # ---- masks -----------------------------------------------------------------------------------------------------
    def build_static_masks(
        self, contexts: Sequence[CaseContext], *, prior_loaded: bool
    ) -> dict[str, torch.Tensor]:
        schema = self.schema
        batch = len(contexts)
        ssa_valid = torch.zeros(batch, 2, dtype=torch.bool)
        impl_valid = torch.zeros(batch, 2, dtype=torch.bool)
        window_valid = torch.zeros(batch, schema.max_windows, dtype=torch.bool)
        bias_valid = torch.zeros(batch, 2, dtype=torch.bool)
        for i, ctx in enumerate(contexts):
            menu_ok = len(ctx.window_menu) > 0
            impl_valid[i, 0] = menu_ok and ("legacy" in schema.ssa_implementations) and ctx.legacy_ssa_ok
            impl_valid[i, 1] = menu_ok and ("quaternion_mssa" in schema.ssa_implementations)
            ssa_valid[i, 0] = True
            ssa_valid[i, 1] = bool(schema.learn_ssa and impl_valid[i].any())
            window_valid[i, : min(len(ctx.window_menu), schema.max_windows)] = True
            bias_valid[i, 0] = True
            bias_valid[i, 1] = bool(ctx.has_known_rest)
        table = recipe_table(schema, prior_loaded=prior_loaded)
        recipe_by_opt = torch.zeros(self.n_opt, self.n_recipe, dtype=torch.bool)
        for o, opt in enumerate(schema.optimizers):
            spec = OPTIMIZER_SPECS[opt]
            for r, name in enumerate(schema.recipes):
                available, differentiable, _ = table[name]
                recipe_by_opt[o, r] = available and (differentiable or not spec.needs_gradient)
        opt_ok = recipe_by_opt.any(dim=1)
        if not bool(opt_ok.any()):
            raise ValueError("No optimizer has a valid recipe under the current availability rules.")
        return {
            "ssa_valid": ssa_valid,
            "impl_valid": impl_valid,
            "window_valid": window_valid,
            "bias_valid": bias_valid,
            "recipe_by_opt": recipe_by_opt,
            "opt_valid": opt_ok.unsqueeze(0).expand(batch, -1).clone(),
            "n_terms": torch.tensor([table[name][2] for name in schema.recipes], dtype=torch.long),
        }

    def _rank_mask(self, impl: int, window_samples: int, n_samples: int) -> torch.Tensor:
        mask = torch.zeros(self.schema.max_ranks, dtype=torch.bool)
        options = rank_options(IMPLEMENTATIONS[impl], window_samples, n_samples)
        mask[: min(len(options), self.schema.max_ranks)] = True
        return mask

    # ---- sampling --------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        z: torch.Tensor,
        contexts: Sequence[CaseContext],
        generator: torch.Generator,
        *,
        prior_loaded: bool,
        deterministic: bool = False,
    ) -> ActionBatch:
        schema = self.schema
        batch = z.shape[0]
        if len(contexts) != batch:
            raise ValueError("One CaseContext per row is required.")
        masks = self.build_static_masks(contexts, prior_loaded=prior_loaded)
        h = self.trunk(z)
        dev = h.device

        def pick(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            masked = _masked_logits(logits, valid.to(dev))
            if deterministic:
                return masked.argmax(dim=-1)
            probs = F.softmax(masked, dim=-1).cpu()
            return torch.multinomial(probs, 1, generator=generator).squeeze(-1).to(dev)

        def gauss(mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
            if deterministic:
                return mean
            noise = torch.randn(mean.shape, generator=generator, dtype=mean.dtype).to(dev)
            return mean + log_std.clamp(LOGSTD_MIN, LOGSTD_MAX).exp() * noise

        long = dict(dtype=torch.long, device=dev)
        ssa_on = pick(self.head_ssa(h), masks["ssa_valid"])
        if not schema.learn_ssa:
            ssa_on = torch.zeros(batch, **long)
        impl_logits = self.head_impl(h)
        impl = torch.full((batch,), -1, **long)
        window_idx = torch.full((batch,), -1, **long)
        rank_idx = torch.full((batch,), -1, **long)
        rank_valid = torch.zeros(batch, schema.max_ranks, dtype=torch.bool)
        active_rows = torch.nonzero(ssa_on == 1, as_tuple=False).squeeze(-1)
        if active_rows.numel():
            impl[active_rows] = pick(impl_logits[active_rows], masks["impl_valid"][active_rows])
            window_idx[active_rows] = pick(self.head_window(h)[active_rows], masks["window_valid"][active_rows])
            for row in active_rows.tolist():
                ctx = contexts[row]
                samples = ctx.window_menu[int(window_idx[row])]
                rank_valid[row] = self._rank_mask(int(impl[row]), samples, ctx.n_samples)
            cond = torch.cat(
                (
                    h[active_rows],
                    F.one_hot(impl[active_rows], 2).to(h.dtype),
                    F.one_hot(window_idx[active_rows], schema.max_windows).to(h.dtype),
                ),
                dim=-1,
            )
            rank_idx[active_rows] = pick(self.head_rank(cond), rank_valid[active_rows])

        u_out = self.head_u(h)
        u = gauss(u_out[:, :3], u_out[:, 3:])
        if not schema.learn_init:
            u = torch.zeros_like(u)

        opt_idx = pick(self.head_opt(h), masks["opt_valid"])
        cat_valid_t, cat_active_t, cont_active_t = (t.to(dev) for t in self.optimizer_slot_tables())
        opt_onehot = F.one_hot(opt_idx, self.n_opt).to(h.dtype)
        ho = torch.cat((h, opt_onehot), dim=-1)
        cat_idx = torch.full((batch, MAX_CAT), -1, **long)
        for j in range(MAX_CAT):
            active = cat_active_t[opt_idx, j]
            rows = torch.nonzero(active, as_tuple=False).squeeze(-1)
            if rows.numel():
                cat_idx[rows, j] = pick(self.head_cat[j](ho)[rows], cat_valid_t[opt_idx[rows], j])
        cont_out = self.head_cont(ho)
        cont_active = cont_active_t[opt_idx]
        cont_latent = torch.where(cont_active, gauss(cont_out[:, :MAX_CONT], cont_out[:, MAX_CONT:]), torch.zeros_like(cont_out[:, :MAX_CONT]))

        recipe_valid = masks["recipe_by_opt"].to(dev)[opt_idx]
        recipe_idx = pick(self.head_recipe(ho), recipe_valid)
        n_terms_all = masks["n_terms"].to(dev)
        n_terms = n_terms_all[recipe_idx]
        weights = torch.zeros(batch, schema.max_terms, dtype=h.dtype, device=dev)
        if schema.continuous_loss_weights:
            hr = torch.cat((h, F.one_hot(recipe_idx, self.n_recipe).to(h.dtype)), dim=-1)
            alpha = F.softplus(self.head_weights(hr)) + schema.alpha_min
            for row in torch.nonzero(n_terms >= 2, as_tuple=False).squeeze(-1).tolist():
                k = int(n_terms[row])
                a = alpha[row, :k].double()
                if deterministic:
                    w = a / a.sum()
                else:
                    gamma = torch._standard_gamma(a.cpu(), generator=generator).to(dev)
                    w = gamma / gamma.sum()
                w = w.clamp_min(1e-6)
                weights[row, :k] = (w / w.sum()).to(weights.dtype)

        bias_idx = torch.full((batch,), -1, **long)
        if schema.learn_bias_mode:
            bias_idx = pick(self.head_bias(h), masks["bias_valid"])

        action = ActionBatch(
            ssa_on=ssa_on, impl=impl, window_idx=window_idx, rank_idx=rank_idx, u=u, opt_idx=opt_idx, cat_idx=cat_idx,
            cont_latent=cont_latent, recipe_idx=recipe_idx, weights=weights, bias_idx=bias_idx,
            ssa_valid=masks["ssa_valid"].to(dev), impl_valid=masks["impl_valid"].to(dev),
            window_valid=masks["window_valid"].to(dev), rank_valid=rank_valid.to(dev),
            opt_valid=masks["opt_valid"].to(dev), recipe_valid=recipe_valid,
            bias_valid=masks["bias_valid"].to(dev), n_terms=n_terms,
            logp_old=torch.zeros(batch, dtype=h.dtype, device=dev), schema_hash=schema.schema_hash(),
        )
        action.logp_old = self.evaluate(z, action).logp.detach()
        return action

    # ---- evaluation (used for old log-probs, PPO ratios, entropy and warm start) -----------------------------------
    def evaluate(self, z: torch.Tensor, action: ActionBatch) -> ActionEvaluation:
        schema = self.schema
        if action.schema_hash != schema.schema_hash():
            raise ValueError("Action schema mismatch: the stored action was produced under a different schema.")
        batch = z.shape[0]
        h = self.trunk(z)
        parts: dict[str, torch.Tensor] = {}
        ent_parts: dict[str, torch.Tensor] = {}

        def add(name: str, pair: tuple[torch.Tensor, torch.Tensor]) -> None:
            parts[name], ent_parts[name] = pair

        always = torch.ones(batch, dtype=torch.bool, device=h.device)
        ssa_active = action.ssa_on == 1
        if schema.learn_ssa:
            add("ssa", categorical_logp_entropy(self.head_ssa(h), action.ssa_valid, action.ssa_on, always))
        add("impl", categorical_logp_entropy(self.head_impl(h), action.impl_valid, action.impl, ssa_active))
        add("window", categorical_logp_entropy(self.head_window(h), action.window_valid, action.window_idx, ssa_active))
        window_oh = F.one_hot(action.window_idx.clamp_min(0), schema.max_windows).to(h.dtype)
        impl_oh = F.one_hot(action.impl.clamp_min(0), 2).to(h.dtype)
        rank_logits = self.head_rank(torch.cat((h, impl_oh, window_oh), dim=-1))
        add("rank", categorical_logp_entropy(rank_logits, action.rank_valid, action.rank_idx, ssa_active))

        if schema.learn_init:
            u_out = self.head_u(h)
            add("omega0", gaussian_logp_entropy(u_out[:, :3], u_out[:, 3:], action.u))

        add("opt", categorical_logp_entropy(self.head_opt(h), action.opt_valid, action.opt_idx, always))
        _, cat_active_t, cont_active_t = (t.to(h.device) for t in self.optimizer_slot_tables())
        cat_valid_t = self.optimizer_slot_tables()[0].to(h.device)
        ho = torch.cat((h, F.one_hot(action.opt_idx, self.n_opt).to(h.dtype)), dim=-1)
        for j in range(MAX_CAT):
            add(
                f"opt_cat{j}",
                categorical_logp_entropy(
                    self.head_cat[j](ho), cat_valid_t[action.opt_idx, j], action.cat_idx[:, j], cat_active_t[action.opt_idx, j]
                ),
            )
        cont_out = self.head_cont(ho)
        add(
            "opt_cont",
            gaussian_logp_entropy(cont_out[:, :MAX_CONT], cont_out[:, MAX_CONT:], action.cont_latent, cont_active_t[action.opt_idx]),
        )
        add("recipe", categorical_logp_entropy(self.head_recipe(ho), action.recipe_valid, action.recipe_idx, always))

        if schema.continuous_loss_weights:
            hr = torch.cat((h, F.one_hot(action.recipe_idx, self.n_recipe).to(h.dtype)), dim=-1)
            alpha = F.softplus(self.head_weights(hr)) + schema.alpha_min
            wlogp = h.new_zeros(batch)
            went = h.new_zeros(batch)
            for k in sorted({int(v) for v in action.n_terms.tolist() if int(v) >= 2}):
                rows = torch.nonzero(action.n_terms == k, as_tuple=False).squeeze(-1)
                dist = torch.distributions.Dirichlet(alpha[rows, :k].double())
                w = action.weights[rows, :k].double()
                wlogp = wlogp.index_add(0, rows, dist.log_prob(w).to(h.dtype))
                went = went.index_add(0, rows, dist.entropy().to(h.dtype))
            parts["weights"], ent_parts["weights"] = wlogp, went
        if schema.learn_bias_mode:
            add("bias", categorical_logp_entropy(self.head_bias(h), action.bias_valid, action.bias_idx, action.bias_idx >= 0))

        logp = torch.stack(list(parts.values()), dim=0).sum(dim=0)
        entropy = torch.stack(list(ent_parts.values()), dim=0).sum(dim=0)
        return ActionEvaluation(logp=logp, entropy=entropy, parts=parts)


# --------------------------------------------------------------------------------------------------------------------
# encoding (inverse of decoding): a configuration expressed as a stored latent action
# --------------------------------------------------------------------------------------------------------------------
def _inverse_scale(param: ContinuousParam, value: float) -> float:
    lo, hi = (math.log(param.lo), math.log(param.hi)) if param.scale == "log" else (param.lo, param.hi)
    v = math.log(float(value)) if param.scale == "log" else float(value)
    s = min(max((v - lo) / (hi - lo), 1e-3), 1.0 - 1e-3)
    return math.log(s / (1.0 - s))


def encode_config_action(actor: "HybridActor", config: HPEConfig, ctx: CaseContext, *, prior_loaded: bool) -> ActionBatch:
    """Express ``config`` as a one-row :class:`ActionBatch` (latents + the masks that were valid for ``ctx``).

    Used to distil a configuration bank into the hybrid policy: ``decode_action(encode_config_action(c)) == c`` up to the
    clamped logit at the edges of the continuous ranges. Raises ``ValueError`` if the configuration is not representable
    (unknown optimizer or recipe, window/rank/discrete parameter outside the menus)."""

    schema = actor.schema
    if config.optimizer not in schema.optimizers or config.loss_recipe not in schema.recipes:
        raise ValueError("Configuration uses an optimizer or recipe outside the action schema.")
    masks = actor.build_static_masks([ctx], prior_loaded=prior_loaded)
    long = dict(dtype=torch.long)
    ssa_on, impl, window_idx, rank_idx = 0, -1, -1, -1
    rank_valid = torch.zeros(1, schema.max_ranks, dtype=torch.bool)
    if config.ssa.enabled:
        ssa_on, impl = 1, IMPLEMENTATIONS.index(config.ssa.implementation)
        if config.ssa.window not in ctx.window_menu:
            raise ValueError("SSA window is not in this record's window menu.")
        window_idx = ctx.window_menu.index(config.ssa.window)
        options = rank_options(config.ssa.implementation, config.ssa.window, ctx.n_samples)
        rank_value = 0 if (config.ssa.implementation == "legacy" and config.ssa.rank is None) else int(config.ssa.rank)
        if rank_value not in options:
            raise ValueError("SSA rank is not a valid option for this window.")
        rank_idx = options.index(rank_value)
        rank_valid[0] = actor._rank_mask(impl, config.ssa.window, ctx.n_samples)
    spec = OPTIMIZER_SPECS[config.optimizer]
    opt_idx = schema.optimizers.index(config.optimizer)
    cat_idx = torch.full((1, MAX_CAT), -1, **long)
    for j, param in enumerate(spec.categorical):
        value = config.restarts if param.name == "restarts" else config.optimizer_params[param.name]
        if value not in param.options:
            raise ValueError(f"{param.name}={value} is not in the menu {param.options}.")
        cat_idx[0, j] = param.options.index(value)
    cont = torch.zeros(1, MAX_CONT)
    for j, param in enumerate(spec.continuous):
        cont[0, j] = _inverse_scale(param, config.optimizer_params[param.name])
    omega = torch.tensor(config.omega0, dtype=torch.float32)
    u = torch.atanh((omega / math.pi).clamp(-0.999, 0.999)).unsqueeze(0) if schema.learn_init else torch.zeros(1, 3)
    recipe_idx = schema.recipes.index(config.loss_recipe)
    from rss_hpe.losses.registry import RECIPES

    n_terms = len(RECIPES[config.loss_recipe].terms)
    weights = torch.zeros(1, schema.max_terms)
    if schema.continuous_loss_weights and n_terms >= 2:
        w = config.loss_weights or dict(RECIPES[config.loss_recipe].terms)
        for t, (name, _) in enumerate(RECIPES[config.loss_recipe].terms):
            weights[0, t] = float(w[name])
    return ActionBatch(
        ssa_on=torch.tensor([ssa_on], **long), impl=torch.tensor([impl], **long), window_idx=torch.tensor([window_idx], **long), rank_idx=torch.tensor([rank_idx], **long),
        u=u, opt_idx=torch.tensor([opt_idx], **long), cat_idx=cat_idx, cont_latent=cont, recipe_idx=torch.tensor([recipe_idx], **long), weights=weights,
        bias_idx=torch.tensor([-1], **long), ssa_valid=masks["ssa_valid"], impl_valid=masks["impl_valid"], window_valid=masks["window_valid"], rank_valid=rank_valid,
        opt_valid=masks["opt_valid"], recipe_valid=masks["recipe_by_opt"][opt_idx].unsqueeze(0), bias_valid=masks["bias_valid"], n_terms=torch.tensor([n_terms], **long),
        logp_old=torch.zeros(1), schema_hash=schema.schema_hash(),
    )


# --------------------------------------------------------------------------------------------------------------------
# decoding
# --------------------------------------------------------------------------------------------------------------------
def decode_action(
    action: ActionBatch,
    row: int,
    schema: ActionSchema,
    ctx: CaseContext,
    *,
    default_bias_mode: str = "none",
    backend: str = "auto",
) -> HPEConfig:
    """Deterministically decode one row into an :class:`HPEConfig`. Inactive branches become absent parameters."""

    from rss_hpe.losses.registry import RECIPES

    ssa = SSASpec(False)
    if int(action.ssa_on[row]) == 1:
        implementation = IMPLEMENTATIONS[int(action.impl[row])]
        window = ctx.window_menu[int(action.window_idx[row])]
        options = rank_options(implementation, window, ctx.n_samples)
        rank = options[int(action.rank_idx[row])]
        if implementation == "legacy" and rank == 0:
            rank_value: int | None = None  # legacy "all non-drift components"
        else:
            rank_value = int(rank)
        ssa = SSASpec(True, implementation, int(window), rank_value)
    omega0 = tuple(float(math.pi * math.tanh(float(v))) for v in action.u[row]) if schema.learn_init else (0.0, 0.0, 0.0)
    opt_name = schema.optimizers[int(action.opt_idx[row])]
    spec = OPTIMIZER_SPECS[opt_name]
    params: dict[str, float | int] = {}
    restarts: int | None = None
    for j, param in enumerate(spec.categorical):
        value = param.options[int(action.cat_idx[row, j])]
        if param.name == "restarts":
            restarts = int(value)
        else:
            params[param.name] = int(value) if float(value).is_integer() else float(value)
    for j, param in enumerate(spec.continuous):
        params[param.name] = param.decode(float(action.cont_latent[row, j]))
    recipe_name = schema.recipes[int(action.recipe_idx[row])]
    recipe = RECIPES[recipe_name]
    weights = None
    if schema.continuous_loss_weights and len(recipe.terms) >= 2:
        k = len(recipe.terms)
        weights = {recipe.terms[t][0]: float(action.weights[row, t]) for t in range(k)}
    bias_mode = default_bias_mode
    if int(action.bias_idx[row]) >= 0:
        bias_mode = ("none", "known_rest")[int(action.bias_idx[row])]
    return HPEConfig(
        ssa=ssa,
        omega0=omega0,
        optimizer=opt_name,
        optimizer_params=params,
        loss_recipe=recipe_name,
        work_units=int(schema.work_units),
        loss_weights=weights,
        bias_mode=bias_mode,
        backend=backend,
        restarts=restarts,
    )


def default_bias_mode(ctx: CaseContext) -> str:
    """Track A: the bias protocol is fixed by PUBLIC metadata, not chosen by the policy."""

    return "known_rest" if ctx.has_known_rest else "none"
