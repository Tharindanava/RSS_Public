#!/usr/bin/env python
"""Source/observer + geometry figure and correlation-sensitivity figure, in the paper figure style.

These two figures were Inkscape composites (Source_Observer.svg, Correlation_Sensitivity.svg) of raster
panels from RMD/paper_figures. They are rebuilt here with the same text style as make_figures.py:
  * plot panels are replotted from the saved data behind those rasters (nothing is rerun or recomputed
    except the equal-weight family average the original script used, which is checked against its
    saved table);
  * the rotation-geometry schematic is redrawn from the coordinates of the original Inkscape drawing.

Run:  /conda_stuff/envs/wearable_env/bin/python RSS_Paper_Figure/figures/make_schematic_figures.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (style, input hashing, save helpers)

plt = mf.plt
Line2D = mf.Line2D
HERE = mf.HERE
RMD_FIGS = Path("/marc-projects/Wearables/repos/RMD/paper_figures")
SENS = RMD_FIGS / "correlation_sensitivity_linear"
HARM_NPZ = RMD_FIGS / "harmonic_formal_harmonic_24" / "figure_data.npz"
CASE = ("harmonic", "formal_harmonic_24")
T_MAX = 6.0  # s shown in the source/observer panels (case is 10.8 s)

BLUE, RED, GOLD, GREY = "#0021ed", "#ed0002", "#c99f00", "#515151"


# ------------------------------------------------------------------ figure: correlation sensitivity
def family_average(df: pd.DataFrame, col: str, key: str) -> pd.Series:
    # same aggregation as make_linear_correlation_sensitivity_figure.py: per-family mean, then mean of families
    return df[df.method == key].groupby(["family", "rho"])[col].mean().groupby("rho").mean()


def figure_sensitivity() -> dict:
    nrmse = mf.csv(mf.read_file(SENS / "all_case_nrmse.csv", "linear-grid sensitivity sweep: per-case NRMSE"))
    corr = mf.csv(mf.read_file(SENS / "all_case_metrics.csv", "linear-grid sensitivity sweep: per-case |r|"))
    tab_n = mf.csv(mf.read_file(SENS / "nrmse_sensitivity_family_average_table.csv", "saved plotted NRMSE table"))
    tab_c = mf.csv(mf.read_file(SENS / "correlation_sensitivity_family_average_table.csv", "saved plotted |r| table"))
    panels = [
        ("Average RMSE vs Correlation Between Inputs", "Average NRMSE", nrmse, "nrmse", tab_n),
        ("Average Correlation vs Correlation Between Inputs", "Average GT Correlation", corr,
         "mean_abs_source_correlation", tab_c),
    ]
    w = mf.CFG["text_width_in"]
    fig = plt.figure(figsize=(w, 2.45))
    gs = fig.add_gridspec(1, 2, left=0.072, right=0.988, top=0.9, bottom=0.3, wspace=0.2)
    counts = {}
    for i, (title, ylabel, df, col, saved) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        for name, key, _k, color in mf.METHODS:
            s = family_average(df, col, key)
            assert np.allclose(s.values, saved.set_index("rho")[key].reindex(s.index).values, atol=5.1e-4), \
                f"{key} {col}: family average does not reproduce the saved table"
            ax.plot(s.index, s.values, color=color, lw=1.1, marker="o", ms=2.2, mew=0)
            counts[f"{col}/{key}"] = {"cases": int(len(df[df.method == key])), "rho_levels": int(len(s))}
        ax.set_xlim(-0.02, 0.97)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 0.95], ["0", "0.2", "0.4", "0.6", "0.8", "0.95"])
        if col == "nrmse":
            # original axis rule: 0 .. 1.05 x the largest per-family mean
            ax.set_ylim(0, 1.05 * df.groupby(["family", "method", "rho"])[col].mean().max())
        else:
            ax.set_ylim(0.3, 1.0)
        ax.set_title(title, pad=3)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Input Correlation", labelpad=2)
        mf.style_ticks(ax)
    handles = [Line2D([], [], color=c, lw=2.0, label=n) for n, *_r, c in mf.METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.53, -0.01),
               handlelength=2.6, columnspacing=2.4)
    mf.save(fig, "fig_correlation_sensitivity")
    mf.MANIFEST["panels"]["fig_correlation_sensitivity"] = {
        "inputs": [str(SENS / "all_case_nrmse.csv"), str(SENS / "all_case_metrics.csv")],
        "aggregation": "mean per (family, rho), then equal-weight mean over the 4 families; checked against the "
                       "saved *_family_average_table.csv (3 dp)",
        "note": "linear-grid NRMSE = mean RMSE / mean source range (approximation documented in "
                "RMD/paper_figures/make_nrmse_sensitivity_figures.py)",
        "counts": counts}
    return counts


# ------------------------------------------------------------------ geometry schematic (from the Inkscape drawing)
def _head(ax, p0, p1, color, length=4.2, half=1.9, tip=2.3):
    """Filled triangular arrowhead at p1 pointing away from p0 (data units, equal aspect)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-u[1], u[0]])
    t = p1 + tip * u
    base = t - length * u
    ax.add_patch(plt.Polygon([t, base + half * n, base - half * n], closed=True, fc=color, ec="none", zorder=4))


def _axis(ax, p0, p1, color, dashed=True, lw=0.9, head_at_start=False):
    ls = (0, (3.6, 1.2)) if dashed else "-"
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=3)
    if head_at_start:
        _head(ax, p1, p0, color)
    else:
        _head(ax, p0, p1, color)


def _arc(ax, m, color, lw=0.8):
    """Rotation arc: the drawing's circle (c=(26.68,198.12), r=7.40) with its upper-right quadrant clipped,
    mapped by the element's SVG matrix(a,b,c,d,e,f)."""
    cx, cy, r = 26.680855, 198.12331, 7.3966036
    th = np.linspace(0.0, 1.5 * np.pi, 120)          # SVG y points down: the clipped quadrant is (1.5pi, 2pi)
    x, y = cx + r * np.cos(th), cy + r * np.sin(th)
    a, b, c, d, e, f = m
    ax.plot(a * x + c * y + e, b * x + d * y + f, color=color, lw=lw, ls=(0, (2.4, 0.8)), zorder=3)


def draw_geometry(ax, sizes=(10, 9, 7.5), xlim=(-160, 2)) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)
    # sphere: circle + two ellipses (dashed black)
    t = np.linspace(0, 2 * np.pi, 400)
    for cx, cy, rx, ry in ((-84.716, -29.843, 39.787, 39.787), (-84.716, -29.546, 14.433, 40.083),
                           (-85.054, -29.843, 40.125, 11.919)):
        ax.plot(cx + rx * np.cos(t), cy + ry * np.sin(t), color="black", lw=0.7, ls=(0, (3.6, 1.0)), zorder=2)
    # source axes S1..S3 (blue dashed), observer axis Q (gold dashed)
    _axis(ax, (-155.094, -60.156), (-14.395, 0.588), BLUE)
    _axis(ax, (-156.398, -2.766), (-13.034, -56.919), BLUE)
    _axis(ax, (-94.788, 46.118), (-74.644, -105.803), BLUE)
    _axis(ax, (-140.482, 24.522), (-30.851, -82.562), GOLD)
    # right-angle marks at the origin (blue) and at the rotor point (red)
    for (x0, y0, x1, y1) in ((-79.946, -31.490, -79.242, -36.795), (-75.475, -29.644, -80.388, -31.765),
                             (-79.436, -36.516, -84.442, -34.625), (-75.227, -29.665, -80.233, -27.774)):
        ax.plot([x0, x1], [y0, y1], color=BLUE, lw=0.6, zorder=3)
    for (x0, y0, x1, y1) in ((-104.723, -57.886, -103.741, -61.420), (-103.760, -61.269, -102.612, -58.289),
                             (-107.016, -56.244, -107.980, -59.037), (-108.070, -58.918, -104.934, -58.318)):
        ax.plot([x0, x1], [y0, y1], color=RED, lw=0.4, zorder=3)
    # radius r (grey dashed) and rotor axes R1..R3 (red solid)
    ax.plot([-84.745, -103.770], [-29.784, -55.739], color=GREY, lw=0.45, ls=(0, (3.6, 0.9)), zorder=3)
    _axis(ax, (-106.786, -44.266), (-96.922, -79.756), RED, dashed=False, lw=0.8)
    _axis(ax, (-92.882, -53.103), (-128.709, -61.666), RED, dashed=False, lw=0.8)
    _axis(ax, (-112.284, -79.296), (-99.633, -44.700), RED, dashed=False, lw=0.8, head_at_start=True)
    # rotation arcs
    for m, col in (((-0.17670686, 0.60998903, -0.53140088, 0.02414739, 85.456173, -24.256167), BLUE),
                   ((0.02598929, 0.29076833, -0.65651724, -0.06095895, 52.934113, -86.389376), BLUE),
                   ((-0.02456157, 0.58747612, -0.26493493, -0.30800941, 21.450373, -4.0113874), BLUE),
                   ((-0.16332217, 0.23516146, -0.46911581, -0.48365864, 56.496143, 16.705043), GOLD),
                   ((-0.16211186, 0.18199076, -0.26959315, 0.02333203, -52.327927, -81.820805), RED),
                   ((-0.16719296, 0.02205292, -0.27804306, -0.15897746, -39.431087, -41.100192), RED),
                   ((0.0130356, 0.16813652, -0.17369056, 0.26909731, -86.260262, -117.57279), RED)):
        _arc(ax, m, col)
    ax.add_patch(plt.Circle((-103.770, -55.739), 1.585, color="#ff0505", zorder=5))
    ax.add_patch(plt.Circle((-84.755, -29.862), 1.585, color="black", zorder=5))
    # labels (SVG text anchors are left/baseline); maths in STIX as in the other figures
    big, mid, small = sizes
    lab = dict(ha="left", va="baseline", zorder=6)
    for x, y, s, c, fs in ((-8.517, 8.663, r"$S_1$", BLUE, big), (-8.124, -56.713, r"$S_2$", BLUE, big),
                           (-77.546, -112.317, r"$S_3$", BLUE, big), (-27.292, -81.463, r"$Q$", GOLD, big),
                           (-124.641, -85.990, r"$R_1$", RED, mid), (-140.780, -61.240, r"$R_2$", RED, mid),
                           (-95.971, -84.963, r"$R_3$", RED, mid),
                           (-40.5, 9.5, r"$\theta(t)_{S_1}$", BLUE, small), (-31.484, -38.5, r"$\theta(t)_{S_2}$", BLUE, small),
                           (-69.931, -91.062, r"$\theta(t)_{S_3}$", BLUE, small),
                           (-36.240, -69.496, r"$\theta(t)_{Q}$", GOLD, small),
                           (-133.0, -75.809, r"$\theta(t)_{R_1}$", RED, small),
                           (-137.5, -52.0, r"$\theta(t)_{R_2}$", RED, small),
                           (-93.0, -74.562, r"$\theta(t)_{R_3}$", RED, small),
                           (-94.044, -45.536, r"$r$", GREY, small)):
        ax.text(x, y, s, color=c, fontsize=fs, **lab)
    ax.set_xlim(*xlim)
    ax.set_ylim(52, -122)          # SVG y axis points down


# ------------------------------------------------------------------ figure: sources, observers, geometry
def figure_source_observer() -> dict:
    per_case = mf.load_sim_metrics()
    ex = mf.load_sim_case(*CASE, per_case)
    npz = np.load(io.BytesIO(mf.read_file(HARM_NPZ, "data behind the original 01/02 raster panels")))
    # the original panels were drawn from figure_data.npz; check the saved case CSVs are the same signals
    assert np.allclose(npz["time"], ex["t"], atol=1e-12)
    assert np.allclose(npz["sources"], ex["truth"], atol=1e-9), "sources differ from figure_data.npz"
    assert np.allclose(npz["observations"], ex["mixed"], atol=1e-9), "observations differ from figure_data.npz"

    # layout and aspect ratio of the original composite (Source_Observer.svg, 2000 x 1530 px), at column width
    w = mf.CFG["column_width_in"]
    fig = plt.figure(figsize=(w, w * 1530 / 2000))
    fs_title, fs_label, fs_tick = 6.5, 7, 6.5
    x_left = 0.29                     # titles centred over the left column (axes + y labels), as in the original
    gs = fig.add_gridspec(2, 1, left=0.125, right=0.545, top=0.915, bottom=0.215, hspace=0.8)
    keep = ex["t"] <= T_MAX + 1e-9
    t = ex["t"][keep]
    left_axes = []
    for i, (sig, title) in enumerate(((ex["truth"], "Three Orthogonal Rotation Source Signals"),
                                      (ex["mixed"], "Three Orthogonal Rotation Observer Signals"))):
        ax = fig.add_subplot(gs[i, 0])
        for k in range(3):
            ax.plot(t, sig[k][keep], color=mf.TRACE_COLORS[k], lw=0.8)
        ax.set_xlim(0, T_MAX)
        ax.set_xticks([0, 2, 4, 6])
        pos = ax.get_position()
        fig.text(x_left, pos.y1 + 0.018, title, ha="center", va="bottom", fontsize=fs_title)
        ax.set_xlabel("Time (s)", labelpad=1, fontsize=fs_label)
        ax.set_ylabel("Rotational Angle (rad)", fontsize=fs_label, labelpad=2)
        ax.tick_params(labelsize=fs_tick)
        mf.style_ticks(ax)
        left_axes.append(ax)
    fig.align_ylabels(left_axes)
    gax = fig.add_axes([0.565, 0.205, 0.435, 0.62])
    draw_geometry(gax, sizes=(8, 7.5, 6), xlim=(-158, 9))
    fig.text(0.7825, 0.99, "Rotation Source\nObserver Geometry",
             ha="center", va="top", fontsize=fs_title, linespacing=1.1)
    handles = [Line2D([], [], color=c, lw=1.4, label=f"Source / Observer {k + 1:02d}")
               for k, c in enumerate(mf.TRACE_COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.015),
               fontsize=fs_label, handlelength=1.5, handletextpad=0.45, columnspacing=1.0)
    mf.save(fig, "fig_source_observer")
    mf.MANIFEST["panels"]["fig_source_observer"] = {
        "inputs": [ex["root"] + "/source_comparison.csv", ex["root"] + "/observed_signals.csv"],
        "case": CASE[1], "frames": ex["frames"], "window_s": [0, T_MAX], "seed": ex["seed"],
        "check": "signals identical to RMD/paper_figures/harmonic_formal_harmonic_24/figure_data.npz",
        "geometry": "schematic redrawn from the coordinates of Source_Observer.svg (no data)"}
    return {"frames": ex["frames"]}


def main() -> None:
    mf.MANIFEST.update({"inputs": {}, "panels": {}})
    out = {"fig_source_observer": figure_source_observer(), "fig_correlation_sensitivity": figure_sensitivity()}
    (HERE / "provenance_schematic.json").write_text(json.dumps(mf.MANIFEST, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
