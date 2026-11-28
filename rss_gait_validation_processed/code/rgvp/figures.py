"""Figures (PNG + PDF in figures/).  The three main figures reuse rgvf.figures (same style and colour order as the
previous final report) with this experiment's results; three figures are specific to the processed RSS modes."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .paths import FIGURES, PROCESSED, RESULTS, config  # noqa: E402

import rgvf.figures as F  # noqa: E402  (read-only import; module globals redirected below)

F.FIGURES, F.RESULTS, F.config = FIGURES, RESULTS, config
INK, INK2, GRID = F.INK, F.INK2, F.GRID
SENS_COL = {"IK_SSA_RSS": F.COLORS["IK_SSA_RSS"], "IK_SSA_RSS_CALSIGN": "#8fd7bb", "IK_SSA_RSS_OFFSET": "#0f6e4b",
            "DIRECT_SSA_RSS": F.COLORS["DIRECT_SSA_RSS"], "DIRECT_SSA_RSS_CALSIGN": "#b3aaf0"}
SENS_LAB = {"IK_SSA_RSS": "IK SSA+RSS (bout signs)", "IK_SSA_RSS_CALSIGN": "IK SSA+RSS (calibration-bout signs)",
            "IK_SSA_RSS_OFFSET": "IK SSA+RSS + GT base pose", "DIRECT_SSA_RSS": "Direct (bout signs + offsets)",
            "DIRECT_SSA_RSS_CALSIGN": "Direct (calibration-bout signs + offsets)"}


def amplitudes():
    a = pd.read_csv(PROCESSED / "assignment.csv")
    a = a[a.role == "evaluation"]
    bodies = ["pelvis", "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r"]
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    for i, b in enumerate(bodies):
        q = a[a.body == b]
        for k, sh in zip(range(3), (-0.22, 0, 0.22)):
            v = q[f"amp_mode{k + 1}_deg"].to_numpy()
            ax.scatter(np.full(len(v), i + sh) + np.random.default_rng(k).uniform(-0.05, 0.05, len(v)), v, s=9,
                       color=["#0b0b0b", "#7d7c78", "#bdbcb7"][k], label=f"mode {k + 1}" if i == 0 else None, zorder=3)
        axes = q[["axis_mode1", "axis_mode2", "axis_mode3"]].agg("".join, axis=1).value_counts()
        ax.text(i, -12, " / ".join(f"{s}:{n}" for s, n in axes.items()), ha="center", fontsize=6, color=INK2)
    ax.set_xticks(range(len(bodies)), bodies)
    ax.set_ylabel("median per-cycle amplitude (deg)")
    ax.set_ylim(-18, 105)
    ax.axhline(0, color=GRID, lw=0.6)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Mode amplitudes per segment (evaluation bouts); below: assigned axes of modes 1/2/3 : n bouts", fontsize=8)
    fig.tight_layout()
    F._save(fig, "mode_amplitudes")


def signs():
    s = pd.read_csv(PROCESSED / "signs.csv")
    s = s[s.how == "template"]
    s["key"] = s.body + " " + s.axis
    keys = [k for k in ["pelvis X", "pelvis Y", "pelvis Z"] + [f"{b}_{sd} {ax}" for sd in "lr" for b, ax in
            (("femur", "X"), ("femur", "Y"), ("femur", "Z"), ("tibia", "Z"), ("calcn", "Z"))] if k in set(s.key)]
    bouts = sorted(s.bout_id.unique())
    Mx = np.full((len(bouts), len(keys)), np.nan)
    for r in s.itertuples():
        Mx[bouts.index(r.bout_id), keys.index(r.key)] = r.sigma
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    from matplotlib.colors import ListedColormap

    ax.imshow(Mx, cmap=ListedColormap(["#e34948", "#2a78d6"]), vmin=-1, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(keys)), keys, rotation=50, ha="right", fontsize=6.5)
    role = pd.read_csv(PROCESSED / "bout_index.csv").set_index("bout_id").role.to_dict()
    ax.set_yticks(range(len(bouts)), [b + (" (cal)" if role[b] == "calibration" else "") for b in bouts], fontsize=5.5)
    for i in range(len(bouts)):
        for j in range(len(keys)):
            if np.isfinite(Mx[i, j]):
                ax.text(j, i, "+" if Mx[i, j] > 0 else "-", ha="center", va="center", fontsize=6, color="white")
    ax.set_title("Template-fitted sign per segment axis and bout (blue +1 = as stored, red -1 = flipped)", fontsize=8)
    fig.tight_layout()
    F._save(fig, "sign_table")


def sensitivity():
    a = pd.read_csv(RESULTS / "sensitivity_condition_aggregate.csv")
    order = list(SENS_LAB)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.2), sharey=True)
    for k, (col, lab) in enumerate((("r", "aggregate r vs template"), ("rmse", "mean RMSE (deg)"))):
        x = ax[k]
        for i, c in enumerate(order):
            for p in sorted(a.participant.unique()):
                v = a[(a.condition == c) & (a.participant == p)][col]
                if len(v):
                    x.scatter(v.iloc[0], i, s=34, marker=F.MARK[p], color=SENS_COL[c], edgecolors="white", linewidths=1.0, zorder=3)
        x.set_xlabel(lab)
        x.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(order)), [SENS_LAB[c] for c in order], fontsize=7)
    ax[0].invert_yaxis()
    h = [plt.Line2D([], [], marker=F.MARK[p], ls="", color=INK2, label=p) for p in F.MARK]
    ax[1].legend(handles=h, loc="lower right", fontsize=7)
    fig.tight_layout()
    F._save(fig, "sensitivity")


def run() -> dict:
    done = []
    for f in (F.aggregate, F.heatmaps, F.waveforms, amplitudes, signs, sensitivity):
        try:
            f()
            done.append(f.__name__)
        except Exception as exc:
            done.append(f"{f.__name__}: FAILED {exc}")
    return {"figures": done}
