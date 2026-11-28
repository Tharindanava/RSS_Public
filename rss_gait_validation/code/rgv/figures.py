"""Figures (static PNG + PDF for the report).  Palette: validated reference categorical slots in fixed order."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import FIGURES, MANIFESTS, PROCESSED, RESULTS, read_json
from .reference import template

INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
REF = "#9a9890"
COLOR = {"P1": "#2a78d6", "P2": "#eb6834", "P3": "#1baf7a", "P3n": "#eda100", "P3h": "#e87ba4", "P4": "#008300",
         "P2g": "#6250d6", "P3g": "#e34948"}
STYLE = {"P1": ":", "P2": "--", "P3": "-", "P3n": "-.", "P3h": (0, (5, 1)), "P4": (0, (1, 1)), "P2g": (0, (3, 1, 1, 1)),
         "P3g": (0, (6, 2))}
LABEL = {"P1": "P1 integration, nominal", "P2": "P2 + SSA, nominal", "P3": "P3 + SSA + RSS (primary rule)",
         "P3n": "P3n RSS, nominal-only rule", "P3h": "P3h RSS, mount-consistent heading", "P4": "P4 RSS without SSA",
         "P2g": "P2g existing gyro-domain SSA", "P3g": "P3g RSS on gyro-domain SSA"}
COORDS = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
TITLE = {"hip_flexion": "Hip flexion(+)", "hip_adduction": "Hip adduction(+)", "hip_rotation": "Hip int. rotation(+)",
         "knee_angle": "Knee flexion(+)", "ankle_angle": "Ankle dorsiflexion(+)"}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def waveform_atlas(branches, tag):
    wf = pd.read_csv(RESULTS / "waveforms.csv")
    ref = pd.read_csv(MANIFESTS / "reference_template.csv")
    out = []
    for p in sorted(wf.participant.unique()):
        fig, axes = plt.subplots(2, 5, figsize=(13, 5.2), sharex=True)
        for i, side in enumerate(["l", "r"]):
            for j, c in enumerate(COORDS):
                ax = axes[i, j]
                coord = f"{c}_{side}"
                g, sd = template(ref, coord)
                x = np.arange(101)
                ax.fill_between(x, g - sd, g + sd, color=REF, alpha=0.25, lw=0)
                ax.plot(x, g, color=REF, lw=2, label="WBDS template mean ± SD")
                ncy = ""
                for br in branches:
                    d = wf[(wf.participant == p) & (wf.branch == br) & (wf.coordinate == coord)].sort_values("phase_pct")
                    if d.empty:
                        continue
                    ax.plot(d.phase_pct, d.mean_deg, color=COLOR[br], ls=STYLE[br], lw=1.6, label=LABEL[br])
                    ncy = f"n={int(d.n_cycles.iloc[0])} cyc / {int(d.n_trials.iloc[0])} tr"
                ax.set_title(f"{TITLE[c]} {'L' if side == 'l' else 'R'}  {ncy or 'unavailable'}", fontsize=7.5, color=INK)
                if j == 0:
                    ax.set_ylabel("deg")
                if i == 1:
                    ax.set_xlabel("% gait cycle (HS-HS)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=min(len(l), 5), bbox_to_anchor=(0.5, 1.04))
        fig.suptitle(f"{p}: participant-mean waveforms (paired-complete cycles, unshifted)", y=1.08, color=INK)
        name = f"waveform_atlas_{tag}_{p}"
        _save(fig, name)
        out.append(name)
    return out


def paired_effects():
    ps = pd.read_csv(RESULTS / "paired_summary.csv")
    out = []
    for subset, cons, name in (("paired_complete_primary", ["P3-P2", "P2-P1", "P3-P1"], "paired_effects_primary"),
                               ("paired_complete_all", ["P3n-P2", "P3h-P2", "P4-P1", "P2g-P1", "P3g-P2g"], "paired_effects_secondary")):
        d = ps[(ps.analysis_set == subset) & ps.contrast.isin(cons) & (ps.participant != "GROUP")]
        rows = [f"{c}_{s}" for s in "lr" for c in COORDS] + ["AGGREGATE"]
        fig, axes = plt.subplots(1, len(cons), figsize=(3.3 * len(cons), 5.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, con in zip(axes, cons):
            dc = d[d.contrast == con]
            for k, p in enumerate(sorted(dc.participant.unique())):
                dp = dc[dc.participant == p].set_index("coordinate")
                y = np.arange(len(rows))[::-1]
                vals = [dp.delta_z.get(r, np.nan) for r in rows]
                ax.scatter(vals, y + (0.15 if k else -0.15), s=26, marker="o" if k == 0 else "s",
                           color=["#2a78d6", "#eb6834"][k], edgecolor="#fcfcfb", linewidth=1, label=p, zorder=3)
                if k == 0:
                    for r, vv in zip(rows, vals):
                        pass
            ax.axvline(0, color=BASE, lw=1)
            ax.set_yticks(np.arange(len(rows))[::-1])
            ax.set_yticklabels(rows)
            ax.set_title(con, color=INK)
            ax.set_xlabel("participant-level delta Fisher z")
        axes[0].legend(loc="lower left")
        fig.suptitle("Paired participant-level contrasts of the unshifted template correlation (positive = higher r)", color=INK)
        _save(fig, name)
        out.append(name)
    return out


def r_distributions():
    cm = pd.read_csv(RESULTS / "cycle_metrics.csv")
    cm = cm[cm.valid & cm.paired_complete_primary & cm.branch.isin(["P1", "P2", "P3"])]
    coords = [f"{c}_{s}" for s in "lr" for c in COORDS]
    fig, axes = plt.subplots(2, 5, figsize=(13, 5), sharey=True)
    for ax, coord in zip(axes.ravel(), coords):
        data = [cm[(cm.coordinate == coord) & (cm.branch == b)].r.dropna().to_numpy() for b in ["P1", "P2", "P3"]]
        if not any(len(x) for x in data):
            ax.set_title(coord + " (unavailable)", fontsize=7.5)
            continue
        bp = ax.boxplot([x if len(x) else [np.nan] for x in data], widths=0.55, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2, "markeredgecolor": MUTED})
        for patch, b in zip(bp["boxes"], ["P1", "P2", "P3"]):
            patch.set_facecolor(COLOR[b]); patch.set_alpha(0.75); patch.set_edgecolor(INK2)
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["P1", "P2", "P3"])
        ax.set_title(f"{coord}  n={len(data[0])}", fontsize=7.5)
        ax.axhline(0, color=BASE, lw=0.8)
    axes[0, 0].set_ylabel("cycle r vs template"); axes[1, 0].set_ylabel("cycle r vs template")
    fig.suptitle("Cycle-level distribution of unshifted template correlation (both participants, paired-complete)", color=INK)
    _save(fig, "cycle_r_distributions")
    return ["cycle_r_distributions"]


def frame_diagnostics():
    rows = []
    for f in sorted((PROCESSED / "rss").glob("*.json")):
        r = read_json(f)
        rows.append({"session": r["session_id"], "sid": r["sid"], "variant": r["variant"],
                     "angle_primary": r["C_hat_primary_angle_from_nominal_deg"],
                     "angle_nominal_rule": r["C_hat_sensitivity_angle_from_nominal_deg"],
                     "spread_median": float(np.median(r["spread_deg"])), "spread": r["spread_deg"],
                     "losses": [x["best_loss"] for x in r["restarts"]], "flag": r["assignment_primary"]["flag"],
                     "stability": r["assignment_primary"].get("dominant_rank_stability")})
    d = pd.DataFrame(rows)
    d.drop(columns=["spread", "losses"]).to_csv(RESULTS / "frame_diagnostics.csv", index=False)
    s = d[d.variant == "ssa"].copy()
    s["key"] = s.session.str.replace("_2025-", " ") + " " + s.sid
    s = s.sort_values(["sid", "session"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 9), sharey=True)
    y = np.arange(len(s))
    axes[0].barh(y - 0.2, s.angle_primary, height=0.38, color=COLOR["P3"], label="primary (amplitude) rule")
    axes[0].barh(y + 0.2, s.angle_nominal_rule, height=0.38, color=COLOR["P3n"], label="nominal-only rule")
    axes[0].set_xlabel("angle(C_hat, C_nom) deg"); axes[0].legend(loc="lower right")
    axes[0].set_title("Size of the RSS mounting correction", color=INK)
    for i, sp in enumerate(s.spread):
        axes[1].scatter(sp, np.full(len(sp), i), s=10, color=COLOR["P1"], alpha=0.7)
    axes[1].set_xlabel("restart solution distance to selected A (deg, mod 24 signed perms)")
    axes[1].set_title("Restart spread (10 restarts)", color=INK)
    for i, ls in enumerate(s.losses):
        axes[2].scatter(np.maximum(ls, 1e-12), np.full(len(ls), i), s=10, color=COLOR["P2"], alpha=0.7)
    axes[2].set_xscale("log"); axes[2].set_xlabel("RSS loss at best epoch (log)")
    axes[2].set_title("Restart objective values", color=INK)
    axes[0].set_yticks(y); axes[0].set_yticklabels(s.key, fontsize=6.5)
    fig.suptitle("Frame / optimizer diagnostics (orientation-domain SSA calibration bouts)", color=INK)
    _save(fig, "frame_optimizer_diagnostics")
    return ["frame_optimizer_diagnostics"]


def ik_signal_diagnostics():
    out = []
    res = pd.read_csv(RESULTS / "ik_orientation_residuals.csv")
    res["body"] = res.imu.str.replace(r"_imu_.*", "", regex=True)
    bodies = ["pelvis", "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r"]
    brs = ["P1", "P2", "P3", "P3n", "P3h", "P4", "P2g", "P3g"]
    fig, ax = plt.subplots(figsize=(13, 4))
    w = 0.1
    for k, br in enumerate(brs):
        data = [res[(res.branch == br) & (res.body == b)].median_deg.to_numpy() for b in bodies]
        pos = np.arange(len(bodies)) + (k - 3.5) * w
        bp = ax.boxplot([x if len(x) else [np.nan] for x in data], positions=pos, widths=w * 0.9, patch_artist=True,
                        showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(COLOR[br]); patch.set_edgecolor(INK2); patch.set_linewidth(0.5)
        ax.plot([], [], color=COLOR[br], lw=6, label=br)
    ax.set_xticks(np.arange(len(bodies))); ax.set_xticklabels(bodies)
    ax.set_ylabel("median IMU orientation residual per bout (deg)")
    ax.legend(ncol=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    _save(fig, "ik_residuals_by_body")
    out.append("ik_residuals_by_body")
    sd = pd.read_csv(RESULTS / "signal_diagnostics.csv", dtype={"sid": str})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    order = sorted(sd.sid.unique(), key=lambda x: [int(v) for v in x.split(".")])
    for ax, (col, lab) in zip(axes, [("p1_angle_from_start_p95_deg", "P1 (no SSA)"), ("ssa_angle_from_start_p95_deg", "orientation-domain SSA (P2/P3)"),
                                     ("gssa_angle_from_start_p95_deg", "existing gyro-domain SSA (P2g/P3g)")]):
        data = [sd[sd.sid == s][col].to_numpy() for s in order]
        ax.boxplot(data, showfliers=True, flierprops={"markersize": 2})
        ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order)
        ax.set_title(lab, color=INK); ax.set_ylabel("P95 angle from bout start (deg)"); ax.set_ylim(0, 185)
    fig.suptitle("Orientation excursion per sensor and bout: drift / filter distortion diagnostic", color=INK)
    _save(fig, "ssa_drift_diagnostics")
    out.append("ssa_drift_diagnostics")
    ev = pd.read_csv(MANIFESTS / "gait_events.csv")
    ev["participant"] = ev.bout_id.str[:3]
    a = ev[ev.accepted]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, (p, g) in enumerate(a.groupby("participant")):
        for side, ls in (("l", "-"), ("r", "--")):
            x = g[g.side == side]
            axes[0].hist(x.duration_s, bins=30, histtype="step", color=["#2a78d6", "#eb6834"][k], ls=ls, lw=1.5, label=f"{p} {side.upper()}")
            axes[1].hist(x.stance_fraction.dropna(), bins=30, histtype="step", color=["#2a78d6", "#eb6834"][k], ls=ls, lw=1.5, label=f"{p} {side.upper()}")
    axes[0].set_xlabel("stride duration (s)"); axes[1].set_xlabel("stance fraction (TO estimate)")
    axes[0].legend(); fig.suptitle("Gait event consistency (accepted strides, IMU-only detector)", color=INK)
    _save(fig, "event_consistency")
    out.append("event_consistency")
    return out


def failure_case():
    """Largest primary-contrast decline: cycle curves for P2 and P3 against the template."""

    ps = pd.read_csv(RESULTS / "paired_summary.csv")
    d = ps[(ps.analysis_set == "paired_complete_primary") & (ps.contrast == "P3-P2") & (ps.coordinate != "AGGREGATE")
           & (ps.participant != "GROUP")].dropna(subset=["delta_z"])
    if d.empty:
        return []
    worst = d.sort_values("delta_z").iloc[0]
    cm = pd.read_csv(RESULTS / "cycle_metrics.csv")
    from . import opensense as os_

    ref = pd.read_csv(MANIFESTS / "reference_template.csv")
    g, sd = template(ref, worst.coordinate)
    sel = cm[(cm.participant == worst.participant) & (cm.coordinate == worst.coordinate) & cm.valid & cm.paired_complete_primary
             & (cm.branch == "P2")]
    bout = sel.bout_id.value_counts().index[0]
    ev = pd.read_csv(MANIFESTS / "gait_events.csv")
    side = worst.coordinate[-1]
    e = ev[(ev.bout_id == bout) & (ev.side == side) & ev.accepted]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, br in zip(axes, ["P2", "P3"]):
        mot = [p for p in sorted((RESULTS / "ik" / bout / br).glob("*.mot")) if "Errors" not in p.name][-1]
        y = os_.coordinate_deg(os_.read_mot(mot), worst.coordinate)
        for _, cy in e.iterrows():
            ax.plot(np.linspace(0, 100, 101), np.interp(np.linspace(cy.hs_start, cy.hs_end, 101), np.arange(len(y)), y),
                    color=COLOR[br], lw=0.9, alpha=0.8)
        ax.fill_between(np.arange(101), g - sd, g + sd, color=REF, alpha=0.25, lw=0)
        ax.plot(np.arange(101), g, color=REF, lw=2)
        ax.set_title(f"{LABEL[br]}", color=INK); ax.set_xlabel("% gait cycle")
    axes[0].set_ylabel(f"{worst.coordinate} (deg)")
    fig.suptitle(f"Failure case: {worst.participant} {worst.coordinate}, bout {bout} (largest P3-P2 decline, delta z = {worst.delta_z:.2f})", color=INK)
    _save(fig, "failure_case")
    return ["failure_case"]


def known_offset():
    f = RESULTS / "misalignment_sensitivity.csv"
    if not f.exists():
        return []
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, (ax_name, g) in enumerate(d.groupby("axis")):
        m = g.groupby("magnitude_deg").agg(e=("e_C_deg", "median"), q1=("e_C_deg", lambda s: s.quantile(.25)),
                                           q3=("e_C_deg", lambda s: s.quantile(.75)), dev=("equivariance_dev_deg", "median"))
        c = {"none": INK2, "x": "#2a78d6", "y": "#eb6834", "z": "#1baf7a", "oblique": "#6250d6"}[ax_name]
        axes[0].errorbar(m.index + k * 0.4, m.e, yerr=[m.e - m.q1, m.q3 - m.e], color=c, marker="o", ms=4, lw=1.5, capsize=2, label=f"axis {ax_name}")
        axes[1].plot(m.index, m.dev, color=c, marker="o", ms=4, lw=1.5, label=f"axis {ax_name}")
    mags = sorted(d.magnitude_deg.unique())
    axes[0].plot(mags, mags, color=REF, lw=2, ls="--", label="nominal (no correction)")
    axes[0].axhline(0, color=INK2, lw=0.8, ls=":")
    axes[0].set_xlabel("injected mounting rotation (deg)"); axes[0].set_ylabel("e_C = angle(C_hat C*^T) (deg)")
    axes[0].set_title("Mounting recovery (median, IQR over sensors/sessions)", color=INK); axes[0].legend(fontsize=6.5)
    axes[1].set_xlabel("injected mounting rotation (deg)"); axes[1].set_ylabel("angle(C_hat(m) C*^T, C_hat(0) C_nom^T) deg")
    axes[1].set_title("Deviation from equivariance", color=INK)
    _save(fig, "known_offset_sensitivity")
    return ["known_offset_sensitivity"]


def run() -> dict:
    out = []
    out += waveform_atlas(["P1", "P2", "P3"], "primary")
    out += waveform_atlas(["P2", "P3n", "P3h", "P4", "P2g", "P3g"], "secondary")
    out += paired_effects()
    out += r_distributions()
    out += frame_diagnostics()
    out += ik_signal_diagnostics()
    out += failure_case()
    out += known_offset()
    return {"figures": out}
