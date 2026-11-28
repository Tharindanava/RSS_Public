"""Figures for the final report (PNG + PDF in figures/).  Four conditions in a fixed colour order."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .paths import FIGURES, ORIG_MANIFESTS, RESULTS, activate, config  # noqa: E402

activate()
from rgv.reference import template  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COLORS = {"IK_RAW": "#2a78d6", "IK_SSA": "#eb6834", "IK_SSA_RSS": "#1baf7a", "DIRECT_SSA_RSS": "#6250d6"}
MARK = {"P01": "o", "P02": "s"}
COORDS = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 200, "lines.linewidth": 1.4})


def _labels():
    c = config()
    return c["order"], {k: v["short"] for k, v in c["conditions"].items()}


def _save(fig, name, tight=True):
    FIGURES.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight"} if tight else {}
    fig.savefig(FIGURES / f"{name}.png", **kw)
    fig.savefig(FIGURES / f"{name}.pdf", **kw)
    plt.close(fig)


def aggregate():
    order, short = _labels()
    a = pd.read_csv(RESULTS / "condition_aggregate.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=True)
    for k, (col, lab) in enumerate((("r", "aggregate r vs template"), ("rmse", "mean RMSE (deg)"),
                                    ("rmse_centered", "mean centred RMSE (deg)"))):
        x = ax[k]
        for i, c in enumerate(order):
            for p in sorted(a.participant.unique()):
                v = a[(a.condition == c) & (a.participant == p)][col]
                if len(v):
                    x.scatter(v.iloc[0], i, s=34, marker=MARK[p], color=COLORS[c], edgecolors="white", linewidths=1.0,
                              zorder=3, label=p if (k == 0 and i == 0) else None)
        x.set_xlabel(lab)
        x.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(order)), [short[c] for c in order])
    ax[0].invert_yaxis()
    h = [plt.Line2D([], [], marker=MARK[p], ls="", color=INK2, label=p) for p in MARK]
    ax[2].legend(handles=h, loc="lower right", fontsize=7)
    fig.tight_layout()
    _save(fig, "aggregate_by_condition")


def heatmaps():
    order, short = _labels()
    pm = pd.read_csv(RESULTS / "participant_metrics.csv")
    parts = sorted(pm.participant.unique())
    coords = [f"{c}_{s}" for s in ("l", "r") for c in COORDS]
    xt = [c.replace("hip_", "hip ").replace("_angle", "").replace("_", " ") for c in coords]
    div = LinearSegmentedColormap.from_list("div", ["#e34948", "#f2f1ee", "#2a78d6"])
    seq = LinearSegmentedColormap.from_list("seq", ["#f2f1ee", "#eb6834", "#7a2a0c"])
    fig, ax = plt.subplots(2, len(parts), figsize=(7.6, 4.8), gridspec_kw={"wspace": 0.08, "hspace": 0.95})
    for row, (col, cmap, vmin, vmax, fmt, ttl) in enumerate((("r", div, -1, 1, "{:.2f}", "r"),
                                                             ("rmse", seq, 0, 60, "{:.0f}", "RMSE (deg)"))):
        for k, p in enumerate(parts):
            M = np.full((len(order), len(coords)), np.nan)
            for i, c in enumerate(order):
                for j, co in enumerate(coords):
                    q = pm[(pm.participant == p) & (pm.condition == c) & (pm.coordinate == co)]
                    if len(q):
                        M[i, j] = q[col].iloc[0]
            a = ax[row, k]
            im = a.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            a.grid(False)
            a.set_xticks(range(len(coords)), xt, rotation=55, ha="right", fontsize=6)
            a.set_yticks(range(len(order)), [short[c] for c in order] if k == 0 else [], fontsize=7)
            a.axvline(4.5, color="white", lw=2)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isfinite(M[i, j]):
                        a.text(j, i, fmt.format(M[i, j]).replace("0.", ".") if col == "r" else fmt.format(M[i, j]),
                               ha="center", va="center", fontsize=5.5,
                               color="white" if (col == "rmse" and M[i, j] > 45) else INK)
            a.set_title(f"{p}: {ttl}   (left | right)", fontsize=8)
        fig.colorbar(im, ax=ax[row, :], shrink=0.85, pad=0.01)
    _save(fig, "per_coordinate_r_rmse")


def waveforms():
    order, short = _labels()
    wf = pd.read_csv(RESULTS / "waveforms.csv")
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    for p in sorted(wf.participant.unique()):
        fig, ax = plt.subplots(2, 5, figsize=(10, 4.3))
        for i, side in enumerate(["l", "r"]):
            for j, c in enumerate(COORDS):
                a = ax[i, j]
                g, sd = template(ref, f"{c}_{side}")
                x = np.arange(101)
                a.fill_between(x, g - sd, g + sd, color=GRID, lw=0, label="template $\\pm$1 SD")
                a.plot(x, g, color=INK, lw=1.0, ls="--", label="WBDS template")
                for cond in order:
                    q = wf[(wf.participant == p) & (wf.condition == cond) & (wf.coordinate == f"{c}_{side}")]
                    if len(q):
                        a.plot(q.phase_pct, q.mean_deg, color=COLORS[cond], label=short[cond])
                a.set_title(f"{c.replace('_', ' ')} ({'left' if side == 'l' else 'right'})", fontsize=8)
                if i == 1:
                    a.set_xlabel("% gait cycle")
                if j == 0:
                    a.set_ylabel("deg")
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=7)
        fig.suptitle(f"{p}: mean joint angles on identical cycles", fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 0.96))
        _save(fig, f"waveforms_{p}", tight=False)


def run() -> dict:
    done = []
    for f in (aggregate, heatmaps, waveforms):
        try:
            f()
            done.append(f.__name__)
        except Exception as exc:
            done.append(f"{f.__name__}: FAILED {exc}")
    return {"figures": done}
