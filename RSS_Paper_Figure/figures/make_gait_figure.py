#!/usr/bin/env python
"""Hip-angle figure and joint-angle correlation table for participant P01 (in-house gait).

Reads only the saved outputs of rss_gait_validation_processed (and the WBDS reference template that
run scored against) and writes only into this directory. Nothing is recomputed except:
  * the table pools the left and right sides of each joint with the same Fisher-z mean that the
    report uses to aggregate coordinates (r = tanh(mean z)); the per-side z values are read as saved;
  * the "All" row is the saved participant aggregate (condition_aggregate.csv).

Run:  /conda_stuff/envs/wearable_env/bin/python RSS_Paper_Figure/figures/make_gait_figure.py [--side r|l]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (style, input hashing, save helpers)

plt = mf.plt
HERE = mf.HERE
REPO = Path(mf.CFG["repo"])
RUN = REPO / "rss_gait_validation_processed"
TEMPLATE = REPO / "rss_gait_validation" / "manifests" / "reference_template.csv"
PARTICIPANT = "P01"

ROWS = [("IK_RAW", "No SSA\nNo RSS"), ("IK_SSA", "SSA\nNo RSS"), ("IK_SSA_RSS", "SSA\nRSS")]
HIP_COLS = [("hip_flexion", "Flexion"), ("hip_adduction", "Adduction"), ("hip_rotation", "Rotation")]
TABLE_JOINTS = [("hip_flexion", "Hip flexion"), ("hip_adduction", "Hip adduction"),
                ("hip_rotation", "Hip rotation"), ("knee_angle", "Knee flexion"),
                ("ankle_angle", "Ankle dorsiflexion")]
TABLE_COLS = [("IK_RAW", "No SSA, no RSS"), ("IK_SSA", "SSA, no RSS"), ("IK_SSA_RSS", "SSA + RSS")]
EST_COLOR = "#d62728"


def load() -> dict:
    wf = mf.csv(mf.read_file(RUN / "results" / "waveforms.csv", "mean +- SD joint-angle waveforms per condition"))
    pm = mf.csv(mf.read_file(RUN / "results" / "participant_metrics.csv", "per-coordinate participant metrics (r, z)"))
    agg = mf.csv(mf.read_file(RUN / "results" / "condition_aggregate.csv", "participant aggregate r over coordinates"))
    ref = mf.csv(mf.read_file(TEMPLATE, "WBDS reference template (mean +- SD over 42 subjects)"))
    # the saved per-coordinate r is tanh(z); check that before pooling with z
    assert np.allclose(np.tanh(pm.z), pm.r, atol=1e-12)
    return dict(wf=wf[wf.participant == PARTICIPANT], pm=pm[pm.participant == PARTICIPANT],
                agg=agg[agg.participant == PARTICIPANT], ref=ref)


def figure(d: dict, side: str) -> dict:
    w = mf.CFG["column_width_in"]
    fig = plt.figure(figsize=(w, 3.35))
    gs = fig.add_gridspec(3, 3, left=0.215, right=0.965, top=0.875, bottom=0.115, hspace=0.32, wspace=0.42)
    axes = np.empty((3, 3), dtype=object)
    counts = {}
    x = np.arange(101)
    for j, (coord, title) in enumerate(HIP_COLS):
        name = f"{coord}_{side}"
        t = d["ref"][d["ref"].coordinate == name].sort_values("phase_pct")
        assert len(t) == 101, name
        g, gsd = t.mean_deg.to_numpy(), t.sd_deg.to_numpy()
        lo, hi = np.inf, -np.inf
        for i, (cond, _lab) in enumerate(ROWS):
            ax = fig.add_subplot(gs[i, j], sharey=axes[0, j] if i else None)
            axes[i, j] = ax
            q = d["wf"][(d["wf"].condition == cond) & (d["wf"].coordinate == name)].sort_values("phase_pct")
            assert len(q) == 101 and q.n_cycles.nunique() == 1, (cond, name)
            m, s = q.mean_deg.to_numpy(), q.sd_cycles_deg.to_numpy()
            ax.fill_between(x, g - gsd, g + gsd, color="0.55", alpha=0.30, lw=0)
            ax.plot(x, g, color="black", lw=1.0)
            ax.fill_between(x, m - s, m + s, color=EST_COLOR, alpha=0.20, lw=0)
            ax.plot(x, m, color=EST_COLOR, lw=0.9, ls=(0, (3.2, 1.6)))
            lo, hi = min(lo, (g - gsd).min(), (m - s).min()), max(hi, (g + gsd).max(), (m + s).max())
            counts[f"{cond}/{name}"] = int(q.n_cycles.iloc[0])
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            if i < 2:
                ax.tick_params(labelbottom=False)
            if i == 0:
                ax.set_title(title, pad=3)
            ax.yaxis.set_major_locator(mf.MaxNLocator(3))
            mf.style_ticks(ax)
        pad = 0.06 * (hi - lo)
        axes[0, j].set_ylim(lo - pad, hi + pad)
    fig.text((axes[2, 0].get_position().x0 + axes[2, 2].get_position().x1) / 2, 0.035,
             "Gait cycle (%)", ha="center", va="center", fontsize=8)
    x_left = mf.ytick_left_edge(fig, list(axes[:, 0]))
    for i, (_cond, lab) in enumerate(ROWS):
        pos = axes[i, 0].get_position()
        yc = (pos.y0 + pos.y1) / 2
        fig.text(x_left - 0.012, yc, "Angle (deg)", rotation=90, ha="right", va="center", fontsize=7.5)
        fig.text(0.03, yc, lab.replace("\n", " / "), rotation=90, ha="center", va="center", fontsize=8)
    handles = [mf.Patch(facecolor="0.55", alpha=0.45, edgecolor="none"),
               mf.Line2D([], [], color="black", lw=1.0),
               mf.Line2D([], [], color=EST_COLOR, lw=0.9, ls=(0, (3.2, 1.6)))]
    fig.legend(handles, ["Reference ±1 SD", "Reference mean", "IMU estimate ±1 SD"],
               loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=3, frameon=False,
               handlelength=1.5, columnspacing=0.7, handletextpad=0.3, fontsize=6.5)
    suffix = "" if side == "r" else "_left"
    mf.save(fig, f"fig_gait_hip_angles_P01{suffix}")
    return counts


def figure_both(d: dict) -> dict:
    """Text-width version: each hip angle is a pair of columns (left, right) sharing one y scale."""
    w = mf.CFG["text_width_in"]
    fig = plt.figure(figsize=(w, 3.55))
    outer = fig.add_gridspec(1, 3, left=0.105, right=0.978, top=0.87, bottom=0.175, wspace=0.17)
    axes = np.empty((3, 6), dtype=object)
    counts = {}
    x = np.arange(101)
    for j, (coord, title) in enumerate(HIP_COLS):
        inner = outer[0, j].subgridspec(3, 2, hspace=0.30, wspace=0.24)
        lo, hi = np.inf, -np.inf
        first = None
        for k, (side, side_lab) in enumerate((("l", "Left"), ("r", "Right"))):
            name = f"{coord}_{side}"
            t = d["ref"][d["ref"].coordinate == name].sort_values("phase_pct")
            assert len(t) == 101, name
            g, gsd = t.mean_deg.to_numpy(), t.sd_deg.to_numpy()
            for i, (cond, _lab) in enumerate(ROWS):
                ax = fig.add_subplot(inner[i, k], sharey=first)
                first = first or ax
                axes[i, 2 * j + k] = ax
                q = d["wf"][(d["wf"].condition == cond) & (d["wf"].coordinate == name)].sort_values("phase_pct")
                assert len(q) == 101 and q.n_cycles.nunique() == 1, (cond, name)
                m, s = q.mean_deg.to_numpy(), q.sd_cycles_deg.to_numpy()
                ax.fill_between(x, g - gsd, g + gsd, color="0.55", alpha=0.30, lw=0)
                ax.plot(x, g, color="black", lw=1.0)
                ax.fill_between(x, m - s, m + s, color=EST_COLOR, alpha=0.20, lw=0)
                ax.plot(x, m, color=EST_COLOR, lw=0.9, ls=(0, (3.2, 1.6)))
                lo, hi = min(lo, (g - gsd).min(), (m - s).min()), max(hi, (g + gsd).max(), (m + s).max())
                counts[f"{cond}/{name}"] = int(q.n_cycles.iloc[0])
                ax.set_xlim(0, 100)
                ax.set_xticks([0, 50, 100])
                if i < 2:
                    ax.tick_params(labelbottom=False)
                if k == 1:
                    ax.tick_params(labelleft=False)
                if i == 0:
                    ax.set_title(side_lab, pad=2, fontsize=7.5)
                ax.yaxis.set_major_locator(mf.MaxNLocator(3))
                mf.style_ticks(ax)
        pad = 0.06 * (hi - lo)
        first.set_ylim(lo - pad, hi + pad)
        # angle title centred over its left/right pair
        p0, p1 = axes[0, 2 * j].get_position(), axes[0, 2 * j + 1].get_position()
        fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.06, f"Hip {title.lower()}", ha="center", va="bottom", fontsize=9)
    p0, p1 = axes[2, 0].get_position(), axes[2, 5].get_position()
    xc = (p0.x0 + p1.x1) / 2
    fig.text(xc, 0.085, "Gait cycle (%)", ha="center", va="center", fontsize=8.5)
    x_left = mf.ytick_left_edge(fig, list(axes[:, 0]))
    for i, (_cond, lab) in enumerate(ROWS):
        pos = axes[i, 0].get_position()
        yc = (pos.y0 + pos.y1) / 2
        fig.text(x_left - 0.006, yc, "Angle (deg)", rotation=90, ha="right", va="center", fontsize=7.5)
        fig.text(0.016, yc, lab.replace("\n", " / "), rotation=90, ha="center", va="center", fontsize=8)
    handles = [mf.Patch(facecolor="0.55", alpha=0.45, edgecolor="none"),
               mf.Line2D([], [], color="black", lw=1.0),
               mf.Line2D([], [], color=EST_COLOR, lw=0.9, ls=(0, (3.2, 1.6)))]
    fig.legend(handles, ["Reference ±1 SD", "Reference mean", "IMU estimate ±1 SD"],
               loc="lower center", bbox_to_anchor=(xc, -0.01), ncol=3, frameon=False,
               handlelength=1.8, columnspacing=1.2, handletextpad=0.4, fontsize=7.5)
    mf.save(fig, "fig_gait_hip_angles_P01_both")
    return counts


ALL_COLS = [("hip_flexion", "Hip flexion"), ("hip_adduction", "Hip adduction"), ("hip_rotation", "Hip rotation"),
            ("knee_angle", "Knee flexion"), ("ankle_angle", "Ankle dorsiflexion")]


def figure_all(d: dict) -> dict:
    """Text-width figure with all five scored joint angles, each as a left/right pair sharing one y scale."""
    w = mf.CFG["text_width_in"]
    fs_tick = 6.3
    h = 2.75  # wide, short panels; margins are set in inches so the text keeps its size
    fig = plt.figure(figsize=(w, h))
    outer = fig.add_gridspec(1, len(ALL_COLS), left=0.098, right=0.988, top=1 - 0.47 / h, bottom=0.56 / h,
                             wspace=0.30)
    axes = np.empty((3, 2 * len(ALL_COLS)), dtype=object)
    counts = {}
    x = np.arange(101)
    for j, (coord, title) in enumerate(ALL_COLS):
        inner = outer[0, j].subgridspec(3, 2, hspace=0.28, wspace=0.10)
        lo, hi = np.inf, -np.inf
        first = None
        for k, (side, side_lab) in enumerate((("l", "Left"), ("r", "Right"))):
            name = f"{coord}_{side}"
            t = d["ref"][d["ref"].coordinate == name].sort_values("phase_pct")
            assert len(t) == 101, name
            g, gsd = t.mean_deg.to_numpy(), t.sd_deg.to_numpy()
            for i, (cond, _lab) in enumerate(ROWS):
                ax = fig.add_subplot(inner[i, k], sharey=first)
                first = first or ax
                axes[i, 2 * j + k] = ax
                q = d["wf"][(d["wf"].condition == cond) & (d["wf"].coordinate == name)].sort_values("phase_pct")
                assert len(q) == 101 and q.n_cycles.nunique() == 1, (cond, name)
                m, s = q.mean_deg.to_numpy(), q.sd_cycles_deg.to_numpy()
                ax.fill_between(x, g - gsd, g + gsd, color="0.55", alpha=0.30, lw=0)
                ax.plot(x, g, color="black", lw=0.9)
                ax.fill_between(x, m - s, m + s, color=EST_COLOR, alpha=0.20, lw=0)
                ax.plot(x, m, color=EST_COLOR, lw=0.8, ls=(0, (3.0, 1.5)))
                lo, hi = min(lo, (g - gsd).min(), (m - s).min()), max(hi, (g + gsd).max(), (m + s).max())
                counts[f"{cond}/{name}"] = int(q.n_cycles.iloc[0])
                ax.set_xlim(0, 100)
                # inner edges of each left/right pair carry no label, so "100" and "0" cannot collide
                ax.set_xticks([0, 50, 100], ["0", "50", ""] if k == 0 else ["", "50", "100"])
                ax.tick_params(labelsize=fs_tick)
                if i < 2:
                    ax.tick_params(labelbottom=False)
                if k == 1:
                    ax.tick_params(labelleft=False)
                if i == 0:
                    ax.set_title(side_lab, pad=2, fontsize=7)
                ax.yaxis.set_major_locator(mf.MaxNLocator(3))
                mf.style_ticks(ax)
        pad = 0.06 * (hi - lo)
        first.set_ylim(lo - pad, hi + pad)
        p0, p1 = axes[0, 2 * j].get_position(), axes[0, 2 * j + 1].get_position()
        fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.20 / h, title, ha="center", va="bottom", fontsize=8.5)
    p0, p1 = axes[2, 0].get_position(), axes[2, -1].get_position()
    xc = (p0.x0 + p1.x1) / 2
    fig.text(xc, 0.265 / h, "Gait cycle (%)", ha="center", va="center", fontsize=8.5)
    x_left = mf.ytick_left_edge(fig, list(axes[:, 0]))
    for i, (_cond, lab) in enumerate(ROWS):
        pos = axes[i, 0].get_position()
        yc = (pos.y0 + pos.y1) / 2
        fig.text(x_left - 0.004, yc, "Angle (deg)", rotation=90, ha="right", va="center", fontsize=7)
        # two short lines fit the row height of the wide panels
        fig.text(0.004, yc, lab, rotation=90, ha="left", va="center", fontsize=7.5, linespacing=1.1,
                 multialignment="center")
    handles = [mf.Patch(facecolor="0.55", alpha=0.45, edgecolor="none"),
               mf.Line2D([], [], color="black", lw=1.0),
               mf.Line2D([], [], color=EST_COLOR, lw=0.9, ls=(0, (3.2, 1.6)))]
    fig.legend(handles, ["Reference ±1 SD", "Reference mean", "IMU estimate ±1 SD"],
               loc="lower center", bbox_to_anchor=(xc, -0.01), ncol=3, frameon=False,
               handlelength=1.8, columnspacing=1.2, handletextpad=0.4, fontsize=7.5)
    mf.save(fig, "fig_gait_joint_angles_P01_both")
    return counts


def table(d: dict) -> list[list]:
    pm = d["pm"].set_index(["condition", "coordinate"])
    rows = []
    for joint, lab in TABLE_JOINTS:
        vals = []
        for cond, _ in TABLE_COLS:
            z = [pm.loc[(cond, f"{joint}_{s}"), "z"] for s in "lr"]
            vals.append(float(np.tanh(np.mean(z))))
        rows.append([lab] + vals)
    agg = d["agg"].set_index("condition")
    rows.append(["All coordinates"] + [float(agg.loc[c, "r"]) for c, _ in TABLE_COLS])
    return rows


def write_table(rows: list[list]) -> None:
    import csv as _csv
    with open(HERE / "table_gait_correlation_P01.csv", "w", newline="") as fh:
        wr = _csv.writer(fh)
        wr.writerow(["joint_angle"] + [c for c, _ in TABLE_COLS])
        for r in rows:
            wr.writerow([r[0]] + [f"{v:.4f}" for v in r[1:]])
    best = [int(np.argmax(r[1:])) for r in rows]
    body = []
    for k, (r, b) in enumerate(zip(rows, best)):
        cells = [(f"\\textbf{{{v:.2f}}}" if c == b else f"{v:.2f}") for c, v in enumerate(r[1:])]
        if k == len(rows) - 1:
            body.append("\\midrule")
        body.append(f"{r[0]} & " + " & ".join(cells) + r" \\")
    tex = "\n".join([
        "% Requires booktabs. Generated by make_gait_figure.py from rss_gait_validation_processed results.",
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{Pearson correlation between IMU-based and reference joint angles for participant P01 "
        "(5 walking trials; 65 left and 61 right gait cycles). Left and right sides are pooled by Fisher-$z$ "
        "averaging. The best value in each row is in bold.}",
        "\\label{tab:gait_corr_p01}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Joint angle & No SSA, no RSS & SSA, no RSS & SSA + RSS \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    (HERE / "table_gait_correlation_P01.tex").write_text(tex)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["r", "l"], default="r")
    side = ap.parse_args().side
    d = load()
    counts = figure(d, side)
    counts_both = figure_both(d)
    counts_all = figure_all(d)
    rows = table(d)
    write_table(rows)
    out = {"inputs": mf.MANIFEST["inputs"], "side_plotted": side, "cycles_per_panel": counts, "cycles_per_panel_both_sides_figure": counts_both,
           "cycles_per_panel_all_joints_figure": counts_all,
           "table": [[r[0]] + [round(v, 4) for v in r[1:]] for r in rows]}
    (HERE / f"provenance_gait_P01{'' if side == 'r' else '_left'}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["table"], indent=1))


if __name__ == "__main__":
    main()
