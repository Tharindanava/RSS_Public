"""Addendum figures: P3 vs new RSS (in-house) and the OpenSense frame-allocation check."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .figures import GRID, INK, INK2  # noqa: E402  (also applies the rcParams)
from .paths import FIGURES, ORIG_MANIFESTS, ROOT, activate  # noqa: E402

activate()
from rgv.reference import template  # noqa: E402

OUTF = FIGURES / "addendum"
P3C = {"P3": "#eb6834", "P3h": "#eda100", "IK_SSA_RSS": "#1baf7a", "DIRECT_SSA_RSS": "#6250d6", "P2": "#2a78d6"}
P3L = {"P3": "P3 regular RSS (amplitude rule, inherited heading)", "P3h": "P3h (amplitude rule, zero heading)",
       "IK_SSA_RSS": "IK SSA+RSS (Klein, zero heading)", "DIRECT_SSA_RSS": "Direct SSA+RSS", "P2": "P2 nominal"}
OSC = {"REF_TH": "#0b0b0b", "REF": "#52514e", "NOM": "#2a78d6", "RSS_AMP": "#eb6834", "RSS_K": "#1baf7a", "FHG": "#6250d6"}
COORDS = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]


def _save(fig, name):
    OUTF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTF / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUTF / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def p3_waveforms():
    wf = pd.read_csv(ROOT / "p3_comparison" / "waveforms.csv")
    ref = pd.read_csv(ORIG_MANIFESTS / "reference_template.csv")
    for p in sorted(wf.participant.unique()):
        fig, ax = plt.subplots(2, 5, figsize=(10, 4.3))
        for i, side in enumerate("lr"):
            for j, c in enumerate(COORDS):
                a = ax[i, j]
                g, sd = template(ref, f"{c}_{side}")
                x = np.arange(101)
                a.fill_between(x, g - sd, g + sd, color=GRID, lw=0)
                a.plot(x, g, color=INK, lw=1, ls="--", label="WBDS template")
                for br in ["P3", "P3h", "IK_SSA_RSS", "DIRECT_SSA_RSS"]:
                    q = wf[(wf.participant == p) & (wf.branch == br) & (wf.coordinate == f"{c}_{side}")]
                    a.plot(q.phase_pct, q.mean_deg, color=P3C[br], label=P3L[br])
                a.set_title(f"{c.replace('_', ' ')} ({'left' if side == 'l' else 'right'})", fontsize=8)
                if i == 1:
                    a.set_xlabel("% gait cycle")
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=7)
        fig.suptitle(f"{p}: regular RSS (P3) vs new RSS conditions, identical cycles", fontsize=9)
        fig.tight_layout(rect=(0, 0.09, 1, 0.96))
        _save(fig, f"p3_vs_new_{p}")


def os_angles():
    d = pd.read_csv(ROOT / "opensense_check" / "angle_metrics.csv")
    d["joint"] = d.coordinate.str.replace("_[lr]$", "", regex=True)
    d = d[d.solver == "ik"]
    conds = ["REF_TH", "REF", "NOM", "RSS_AMP", "RSS_K", "FHG"]
    fig, ax = plt.subplots(1, 5, figsize=(10, 2.6), sharey=False)
    for j, c in enumerate(COORDS):
        a = ax[j]
        for i, k in enumerate(conds):
            v = d[(d.joint == c) & (d.condition == k)].rmse.to_numpy()
            a.scatter(np.full(len(v), i) + 0.25 * (np.random.default_rng(i).random(len(v)) - 0.5), v, s=7, color=OSC[k], alpha=0.6, linewidths=0)
            if len(v):
                a.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=OSC[k], lw=2.2)
        a.set_xticks(range(len(conds)), conds, rotation=60, fontsize=6)
        a.set_title(c.replace("_", " "), fontsize=8)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("RMSE vs optical IK (deg)")
    fig.tight_layout()
    _save(fig, "opensense_rmse_by_condition")


def run() -> dict:
    out = []
    for f in (p3_waveforms, os_angles):
        try:
            f()
            out.append(f.__name__)
        except Exception as exc:
            out.append(f"{f.__name__}: FAILED {exc}")
    return {"figures": out}
