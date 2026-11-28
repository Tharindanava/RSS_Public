"""Figures for the revision report (PNG + PDF in figures/)."""

from __future__ import annotations

import ast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .paths import DIAG, FIGURES, ORIG_MANIFESTS, RESULTS, activate  # noqa: E402

activate()
from rgv.reference import template  # noqa: E402

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BR_COLOR = {"P2": PAL[0], "P3": PAL[1], "P3pn": PAL[2], "F_AMP": PAL[3], "FAHG": PAL[6], "F_HG": PAL[5],
            "P3h": PAL[4], "P3hpn": PAL[7]}
BR_LABEL = {"P2": "P2 nominal", "P3": "P3 original RSS", "P3pn": "P3, pelvis nominal", "F_AMP": "foot from RSS only",
            "FAHG": "functional axes + foot gravity", "F_HG": "R1 revised (foot hinge+gravity)",
            "P3h": "P3h (zero heading)", "P3hpn": "P3h, pelvis nominal"}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 200, "lines.linewidth": 1.4})


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png")
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def symmetry():
    syn = pd.read_csv(DIAG / "symmetry_synthetic.csv")
    real = pd.read_csv(DIAG / "symmetry_real_all_restarts.csv", dtype={"sid": str})
    real = real[(real.variant == "ssa") & real.selected]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k, (name, d) in enumerate((("synthetic, independent sources", syn[syn.mixing == "random"]), ("real calibration fits (selected A)", real))):
        a = ax[k]
        for j, (lab, sub, col) in enumerate((("4 Klein elements (sign flips)", d[d.klein], PAL[0]),
                                             ("20 other signed permutations", d[~d.klein], PAL[1]))):
            y = np.log10(np.maximum(sub.loss.values, 1e-12))
            x = j + 0.25 * (np.random.default_rng(0).random(len(y)) - 0.5)
            a.scatter(x, y, s=6, color=col, alpha=0.6, linewidths=0)
        if k == 1:
            prim = real[real.is_primary_P]
            a.scatter(np.full(len(prim), 2.0) + 0.25 * (np.random.default_rng(1).random(len(prim)) - 0.5),
                      np.log10(np.maximum(prim.loss, 1e-12)), s=10, color=PAL[3], linewidths=0)
            a.set_xticks([0, 1, 2], ["Klein", "other 20", "P applied\nin P3"])
        else:
            a.set_xticks([0, 1], ["Klein", "other 20"])
        a.set_ylabel("log10 RSS loss L(PA)")
        a.set_title(name, fontsize=8)
    _save(fig, "symmetry_loss_by_permutation")


def restarts():
    d = pd.read_csv(DIAG / "restart_reanalysis.csv", dtype={"sid": str})
    d["kind"] = d.body.str.replace("_[lr]$", "", regex=True)
    kinds = ["pelvis", "femur", "tibia", "calcn"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, k in enumerate(kinds):
        s = d[d.kind == k]
        ax.scatter(np.full(len(s), i - 0.12), s.spread24_median_deg, s=10, color=PAL[0], label="modulo 24 (original)" if i == 0 else None)
        ax.scatter(np.full(len(s), i + 0.12), s.spreadKlein_median_deg, s=10, color=PAL[1], label="modulo exact Klein group" if i == 0 else None)
    ax.set_xticks(range(4), kinds)
    ax.set_ylabel("median restart distance to selected A (deg)")
    ax.legend(fontsize=7)
    _save(fig, "restart_spread_klein")


def heading():
    d = pd.read_csv(DIAG / "heading_vs_hip_rotation.csv")
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.scatter(d.pred_offset_deg, d.obs_P3_minus_P2_deg, s=12, color=PAL[1], label="P3 - P2")
    ax.scatter(d.pred_offset_deg, d.obs_P3h_minus_P2_deg, s=12, color=PAL[0], label="P3h - P2")
    lim = [-50, 50]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("relative femur-pelvis heading injected by P3 at t0 (deg)")
    ax.set_ylabel("change in hip-rotation bias (deg)")
    ax.legend(fontsize=7)
    _save(fig, "heading_vs_hip_rotation")


def duplicates():
    d = pd.read_csv(DIAG / "duplicate_imu_agreement.csv")
    d = d[d.role == "calibration"]
    meths = ["NOM", "AMP", "NOMR", "RSS_K", "RSS_FA", "RSS_FA_AMP", "FA_PCA", "FA_HINGE"]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    for i, m in enumerate(meths):
        v = d[f"err_{m}_deg"].dropna()
        ax.scatter(np.full(len(v), i) + 0.2 * (np.random.default_rng(i).random(len(v)) - 0.5), v, s=9, color=PAL[0] if m != "NOM" else INK2)
        ax.plot([i - 0.3, i + 0.3], [v.median()] * 2, color=PAL[1], lw=2)
    ax.set_xticks(range(len(meths)), meths, rotation=30, fontsize=7)
    ax.set_ylabel("error of implied C_a^T C_b vs gyro-measured (deg)")
    _save(fig, "duplicate_relative_rotation_error")


def known_offset():
    s = pd.read_csv(DIAG / "known_offset_summary.csv")
    meths = ["AMP", "RSS_K", "RSS_FA", "FA_PCA", "FA_HINGE", "FA_HINGE_G", "FOOT_G"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for k, axn in enumerate(["x", "z", "oblique"]):
        a = ax[k]
        for i, m in enumerate(meths):
            q = s[(s.method == m) & ((s.axis == axn) | (s.magnitude_deg == 0))].sort_values("magnitude_deg")
            if q.empty:
                continue
            a.plot(q.magnitude_deg, q.equiv_dev_median, marker="o", ms=3, color=PAL[i % 8], label=m)
        a.plot([0, 30], [0, 30], color=INK2, lw=0.8, ls="--")
        a.set_title(f"injected about body {axn}", fontsize=8)
        a.set_xlabel("injected offset (deg)")
    ax[0].set_ylabel("equivariance deviation (deg)\n0 = follows injection, diagonal = blind")
    ax[2].legend(fontsize=6)
    _save(fig, "known_offset_equivariance")


def waveforms():
    wf = pd.read_csv(RESULTS / "waveforms.csv")
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    show = ["P2", "P3", "P3pn", "F_AMP", "F_HG"]
    coords = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
    for p in sorted(wf.participant.unique()):
        fig, ax = plt.subplots(2, 5, figsize=(10, 4.2))
        for i, side in enumerate(["l", "r"]):
            for j, c in enumerate(coords):
                a = ax[i, j]
                g, sd = template(ref, f"{c}_{side}")
                x = np.arange(101)
                a.fill_between(x, g - sd, g + sd, color=GRID, lw=0)
                a.plot(x, g, color=INK, lw=1.0, ls="--", label="WBDS template")
                for br in show:
                    q = wf[(wf.participant == p) & (wf.branch == br) & (wf.coordinate == f"{c}_{side}")]
                    if len(q):
                        a.plot(q.phase_pct, q.mean_deg, color=BR_COLOR[br], label=BR_LABEL[br])
                a.set_title(f"{c}_{side}", fontsize=8)
                if i == 1:
                    a.set_xlabel("% gait cycle")
        h, l = ax[0, 3].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, fontsize=7)
        fig.suptitle(f"{p}: mean waveforms on identical cycles", fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
        fig.savefig(FIGURES / f"waveforms_{p}.png", dpi=200)
        fig.savefig(FIGURES / f"waveforms_{p}.pdf")
        plt.close(fig)


def effects():
    pc = pd.read_csv(RESULTS / "paired_summary.csv")
    pc = pc[pc.coordinate != "AGGREGATE"]
    cons = ["P3-P2", "P3pn-P3", "P3hpn-P3h", "P3pn-P3hpn", "F_AMP-P2", "F_G-P2", "F_HG-P2", "FAHG-P2", "FAP-P2",
            "RFA-P2", "RFAA-P2", "NOMRpn-P2", "P2std-P2"]
    coords = [f"{c}_{s}" for s in ("l", "r") for c in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle")]
    parts = sorted(pc.participant.unique())
    fig, ax = plt.subplots(1, len(parts), figsize=(5.0 * len(parts), 4.6), gridspec_kw={"wspace": 0.45})
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f2f1ee", "#2a78d6"])
    for k, p in enumerate(parts):
        M = np.full((len(cons), len(coords)), np.nan)
        for i, c in enumerate(cons):
            for j, co in enumerate(coords):
                q = pc[(pc.participant == p) & (pc.contrast == c) & (pc.coordinate == co)]
                if len(q):
                    M[i, j] = q.delta_r.iloc[0]
        a = ax[k] if len(parts) > 1 else ax
        im = a.imshow(M, cmap=cmap, vmin=-0.6, vmax=0.6, aspect="auto")
        a.set_xticks(range(len(coords)), [c.replace("hip_", "h.").replace("_angle", "") for c in coords], rotation=60, fontsize=6)
        a.set_yticks(range(len(cons)), cons, fontsize=6)
        a.grid(False)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    a.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=4.5, color=INK)
        a.set_title(f"{p}: delta r vs WBDS template", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.6, label="delta r")
    fig.savefig(FIGURES / "paired_effects.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURES / "paired_effects.pdf", bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    done = []
    for f in (symmetry, restarts, heading, duplicates, known_offset, waveforms, effects):
        try:
            f()
            done.append(f.__name__)
        except Exception as exc:  # report but continue
            done.append(f"{f.__name__}: FAILED {exc}")
    return {"figures": done}
