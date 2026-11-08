"""Reconstruction and comparison plots (matplotlib, Agg backend). Truth appears only in these EVALUATION plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rss_hpe import geometry as geo


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_reconstruction(path: str | Path, t: np.ndarray, theta_true: np.ndarray, theta_hat: np.ndarray, title: str = "") -> Path:
    """True vs recovered source angles (strict labels: no matching, scaling or offset applied)."""

    plt = _pyplot()
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(t, theta_true[:, i], label="true", lw=1.4)
        ax.plot(t, geo.wrap_angle(theta_hat[:, i]), label="recovered", lw=1.0, ls="--")
        ax.set_ylabel(f"source {i + 1} [rad]")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(title)
    fig.tight_layout()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=110)
    plt.close(fig)
    return destination


def plot_method_rewards(path: str | Path, report: Mapping[str, Any], stratum: str = "supported") -> Path:
    plt = _pyplot()
    table = report["strata"][stratum]
    names = [n for n, s in table.items() if "reward_strict" in s]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(names) + 1.5), sharey=True)
    for ax, key, color, label in ((axes[0], "reward_strict", "#4c78a8", "strict labels"), (axes[1], "reward_eq", "#f58518", "equivalence-aware (signed permutations)")):
        means = [table[n][key] for n in names]
        lows = [table[n][key] - table[n][key + "_ci"][0] for n in names]
        highs = [table[n][key + "_ci"][1] - table[n][key] for n in names]
        ax.barh(names, means, xerr=[lows, highs], color=color)
        ax.set_xlabel(f"mean reward, {label} (95% parent-group CI)")
    axes[0].set_title(f"{report['split']} / {stratum}")
    ax = axes[0]
    fig.tight_layout()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=110)
    plt.close(fig)
    return destination


def plot_training(path: str | Path, history: list[Mapping[str, Any]]) -> Path:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 4))
    updates = [h["update"] for h in history]
    ax.plot(updates, [h["rollout_reward_mean"] for h in history], label="rollout reward (train)")
    val = [(h["update"], h["val_reward_mean"]) for h in history if "val_reward_mean" in h]
    if val:
        ax.plot(*zip(*val), "o-", label="validation reward")
    ax.set_xlabel("PPO update")
    ax.set_ylabel("reward")
    ax.legend()
    fig.tight_layout()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=110)
    plt.close(fig)
    return destination
