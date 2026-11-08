"""A small categorical RSS configuration portfolio (design Sec. 17: an 8-16-configuration bank covering SSA off/on,
several valid ranks/windows and several losses/solver settings).

Each entry is a *template*; :meth:`PortfolioEntry.to_config` resolves it for one observer (window seconds -> samples,
validity against the action-space menus) and returns ``None`` when the entry is not valid for that record, so masks are
applied before sampling exactly as in the hybrid action space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rss_hpe.actions import CaseContext, rank_options
from rss_hpe.records import HPEConfig, SSASpec

PSO_DEFAULTS = {"particles": 32, "inertia": 0.7298, "c1": 1.49618, "c2": 1.49618}


@dataclass(frozen=True)
class PortfolioEntry:
    name: str
    recipe: str = "legacy_corr"
    optimizer: str = "pso"
    optimizer_params: Mapping[str, float | int] = field(default_factory=lambda: dict(PSO_DEFAULTS))
    restarts: int | None = None
    ssa: str = "off"  # "off" | "legacy" | "quaternion_mssa"
    window_seconds: float | None = None
    rank: int | None = None  # legacy: 0 = all non-drift components

    def to_config(
        self, ctx: CaseContext, *, work_units: int, default_bias: str = "none", backend: str = "auto",
        omega0: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> HPEConfig | None:
        spec = SSASpec(False)
        if self.ssa != "off":
            if self.window_seconds is None or self.rank is None:
                raise ValueError(f"Portfolio entry {self.name} needs window_seconds and rank for SSA.")
            window = int(round(self.window_seconds * ctx.fs))
            if window not in ctx.window_menu:
                return None
            if self.ssa == "legacy" and not ctx.legacy_ssa_ok:
                return None
            options = rank_options(self.ssa, window, ctx.n_samples)
            if int(self.rank) not in options:
                return None
            rank = None if (self.ssa == "legacy" and int(self.rank) == 0) else int(self.rank)
            spec = SSASpec(True, self.ssa, window, rank)
        return HPEConfig(
            ssa=spec,
            omega0=tuple(float(v) for v in omega0),
            optimizer=self.optimizer,
            optimizer_params=dict(self.optimizer_params),
            loss_recipe=self.recipe,
            work_units=int(work_units),
            bias_mode=default_bias,
            backend=backend,
            restarts=self.restarts,
        )


def default_portfolio() -> tuple[PortfolioEntry, ...]:
    pso = dict(PSO_DEFAULTS)
    return (
        PortfolioEntry("pso_legacy_corr", "legacy_corr", "pso", pso),
        PortfolioEntry("pso_lagged_corr", "lagged_corr", "pso", pso),
        PortfolioEntry("pso_ng_corr", "ng_corr", "pso", pso),
        PortfolioEntry("pso_psd_prior", "psd_prior", "pso", pso),
        PortfolioEntry("pso_hsic", "hsic", "pso", pso),
        PortfolioEntry("pso_joint_prior", "joint_prior", "pso", pso),
        PortfolioEntry("adam4_legacy_corr", "legacy_corr", "adam", {"lr": 0.03}, restarts=4),
        PortfolioEntry("lbfgs4_legacy_corr", "legacy_corr", "lbfgs", {"lr": 1.0, "history": 20}, restarts=4),
        PortfolioEntry("pso_legacy_corr_mssa_0.25s_r4", "legacy_corr", "pso", pso, ssa="quaternion_mssa", window_seconds=0.25, rank=4),
        PortfolioEntry("pso_legacy_corr_mssa_0.5s_r6", "legacy_corr", "pso", pso, ssa="quaternion_mssa", window_seconds=0.5, rank=6),
        PortfolioEntry("pso_legacy_corr_mssa_1s_r8", "legacy_corr", "pso", pso, ssa="quaternion_mssa", window_seconds=1.0, rank=8),
        PortfolioEntry("pso_legacy_corr_mssa_1s_r16", "legacy_corr", "pso", pso, ssa="quaternion_mssa", window_seconds=1.0, rank=16),
        PortfolioEntry("pso_legacy_corr_legacyssa_1s_all", "legacy_corr", "pso", pso, ssa="legacy", window_seconds=1.0, rank=0),
        PortfolioEntry("pso_legacy_corr_legacyssa_1s_r4", "legacy_corr", "pso", pso, ssa="legacy", window_seconds=1.0, rank=4),
        PortfolioEntry("pso_joint_prior_mssa_0.5s_r6", "joint_prior", "pso", pso, ssa="quaternion_mssa", window_seconds=0.5, rank=6),
        PortfolioEntry("de32_legacy_corr", "legacy_corr", "de", {"popsize": 32, "F": 0.6, "CR": 0.7}),
    )


def extended_portfolio() -> tuple[PortfolioEntry, ...]:
    """The 16 pilot configurations plus 7 variants of the best pilot recipe (``psd_prior``), added after inspecting TRAINING
    archive results only: denoising (MSSA / legacy SSA), other solvers, a larger swarm. The tuned-fixed baseline is chosen
    from this whole list, so it gets exactly the same freedom as the learned selectors."""

    pso = dict(PSO_DEFAULTS)
    extra = (
        PortfolioEntry("pso_psd_prior_mssa_0.5s_r6", "psd_prior", "pso", pso, ssa="quaternion_mssa", window_seconds=0.5, rank=6),
        PortfolioEntry("pso_psd_prior_mssa_1s_r16", "psd_prior", "pso", pso, ssa="quaternion_mssa", window_seconds=1.0, rank=16),
        PortfolioEntry("pso_psd_prior_legacyssa_1s_r4", "psd_prior", "pso", pso, ssa="legacy", window_seconds=1.0, rank=4),
        PortfolioEntry("de32_psd_prior", "psd_prior", "de", {"popsize": 32, "F": 0.6, "CR": 0.7}),
        PortfolioEntry("lbfgs4_psd_prior", "psd_prior", "lbfgs", {"lr": 1.0, "history": 20}, restarts=4),
        PortfolioEntry("adam4_psd_prior", "psd_prior", "adam", {"lr": 0.03}, restarts=4),
        PortfolioEntry("pso64_psd_prior", "psd_prior", "pso", {"particles": 64, "inertia": 0.6, "c1": 1.8, "c2": 1.8}),
    )
    return default_portfolio() + extra


def portfolio_from_dicts(rows: Sequence[Mapping[str, Any]]) -> tuple[PortfolioEntry, ...]:
    allowed = set(PortfolioEntry.__dataclass_fields__)
    entries = []
    for row in rows:
        unknown = set(row) - allowed
        if unknown:
            raise ValueError(f"Unknown portfolio keys: {sorted(unknown)}")
        entries.append(PortfolioEntry(**dict(row)))
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("Portfolio entry names must be unique.")
    return tuple(entries)


def portfolio_to_dicts(entries: Sequence[PortfolioEntry]) -> list[dict[str, Any]]:
    return [
        {
            "name": e.name, "recipe": e.recipe, "optimizer": e.optimizer, "optimizer_params": dict(e.optimizer_params),
            "restarts": e.restarts, "ssa": e.ssa, "window_seconds": e.window_seconds, "rank": e.rank,
        }
        for e in entries
    ]
