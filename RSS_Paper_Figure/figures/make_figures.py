#!/usr/bin/env python
"""Replot the three RSS paper figures from the saved paper results.

Reads only the allowlisted inputs named in config.json and writes only into this
directory. It never calls a solver, signal generator or experiment runner. Metric values
are plotted as saved; the only computations are boxplot summaries (quartiles, whiskers,
mean and SD) and the per-trial QArm aggregation over joints that the original paper
script (make_comparison_table_boxplot.py) used.

Run:  /conda_stuff/envs/wearable_env/bin/python RSS_Paper_Figure/figures/make_figures.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
FAMILIES = CFG["families"]
METHODS = CFG["methods"]
TRACE_COLORS = CFG["trace_colors"]
GT_STYLE = dict(color="black", lw=1.0, ls="-")
RSS_STYLE = dict(color="#d62728", lw=0.9, ls=(0, (3.2, 1.6)))
SOBI_STYLE = dict(color="#f5b21b", lw=1.0, ls=(0, (1.0, 1.1)))

# ---- reference-figure text style: bold serif titles/labels, bold DejaVu Sans ticks ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
})
TICK_FONT = "DejaVu Sans"

MANIFEST: dict = {"inputs": {}, "panels": {}}


# ------------------------------------------------------------------ input access
def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_file(path: Path, role: str) -> bytes:
    data = Path(path).read_bytes()
    MANIFEST["inputs"][str(path)] = {"sha256": _sha256(data), "bytes": len(data), "role": role}
    return data


def read_git_blob(rev_path: str, role: str) -> bytes:
    repo = CFG["repo"]
    commit = subprocess.run(["git", "-C", repo, "rev-parse", CFG["paper_figures_commit"]],
                            capture_output=True, text=True, check=True).stdout.strip()
    blob = subprocess.run(["git", "-C", repo, "rev-parse", f"{commit}:{rev_path}"],
                          capture_output=True, text=True, check=True).stdout.strip()
    data = subprocess.run(["git", "-C", repo, "show", f"{commit}:{rev_path}"],
                          capture_output=True, check=True).stdout
    key = f"git:{commit}:{rev_path}"
    MANIFEST["inputs"][key] = {"sha256": _sha256(data), "bytes": len(data), "git_blob": blob,
                               "role": role}
    return data


def csv(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


def load_sim_metrics() -> pd.DataFrame:
    path = Path(CFG["sim_artifacts"]) / CFG["sim_per_case_metrics"]
    return csv(read_file(path, "simulation per-case metrics (paper Table I / boxplots)"))


def load_sim_case(family: str, case_id: str, per_case: pd.DataFrame) -> dict:
    root = Path(CFG["sim_artifacts"]) / CFG["sim_case_dir"].format(family=family, case_id=case_id)
    comp = csv(read_file(root / "source_comparison.csv", f"{case_id}: ground truth + RSS sources"))
    obs = csv(read_file(root / "observed_signals.csv", f"{case_id}: observer angle channels"))
    meta = json.loads(read_file(root / "metrics.json", f"{case_id}: scenario + match metadata"))
    t = comp["time_seconds"].to_numpy(float)
    truth = comp[[f"true_source_{k}" for k in (1, 2, 3)]].to_numpy(float).T
    rss = comp[[f"rss_source_{k}" for k in (1, 2, 3)]].to_numpy(float).T
    mixed = obs[[f"observer_{k}" for k in (1, 2, 3)]].to_numpy(float).T
    # consistency checks (assertions only; nothing below is plotted or saved as a metric)
    assert np.allclose(obs["time_seconds"].to_numpy(float), t, atol=1e-12), "time bases differ"
    assert meta["scenario"]["case_id"] == case_id and meta["scenario"]["family"] == family
    assert np.allclose(np.abs(truth).max(axis=1), meta["scenario"]["realized_amplitudes_rad"], atol=1e-9), \
        "stored truth peaks do not equal realized_amplitudes_rad -> unit check failed"
    stored_r = np.asarray(meta["match"]["correlations"], float)
    col_r = np.array([np.corrcoef(truth[k], rss[k])[0, 1] for k in range(3)])
    assert np.allclose(col_r, stored_r, atol=1e-9), "rss_source_k is not the stored matched/sign-aligned output"
    row = per_case[(per_case.case_id == case_id) & (per_case.method_key == "rss_specialized")]
    assert len(row) == 1, f"{case_id} not in the paper per-case metrics"
    return dict(t=t, truth=truth, rss=rss, mixed=mixed, root=str(root),
                frames=int(meta["scenario"]["frame_count"]), tier=meta["scenario"]["amplitude_tier"],
                seed=int(meta["scenario"]["seed"]), permutation=meta["match"]["permutation"],
                signs=meta["match"]["signs"])


def load_qarm_metrics() -> pd.DataFrame:
    return csv(read_git_blob(CFG["qarm_metrics_git_path"], "QArm best-30 per-joint metrics (paper Table I / boxplots)"))


def load_qarm_example(qarm: pd.DataFrame) -> dict:
    ex = CFG["qarm_example"]
    folder = CFG["qarm_session_folders"][ex["session"]]
    path = Path(CFG["qarm_matched_root"]) / folder / "matched" / f"test_{ex['test_number']}.csv"
    m = csv(read_file(path, "QArm example trial: measured joint angles + matched RSS sources"))
    rows = qarm[(qarm.method == "rss") & (qarm.session == ex["session"]) & (qarm.test_number == ex["test_number"])]
    assert len(rows) == 3, "example trial is not in the paper QArm best-30 set"
    t = m["time_s"].to_numpy(float)
    truth, rss = [], []
    for joint in CFG["qarm_joints"]:
        tr = m[f"measured_{joint}_rad"].to_numpy(float)
        es = m[f"source_{joint}"].to_numpy(float)
        saved = rows[rows.joint == joint].iloc[0]
        # identity check against the paper's saved scores for this trial (assertion only)
        assert abs(abs(np.corrcoef(tr, es)[0, 1]) - saved.abs_correlation) < 1e-9
        assert abs(np.ptp(tr) - saved.truth_range_rad) < 1e-9
        truth.append(tr)
        rss.append(es)
    # SOBI trace: written by extract_qarm_sobi_trace.py, which verified it reproduces the paper's saved
    # SOBI scores for this trial. Read here as a file only.
    sobi_path = HERE / CFG["qarm_sobi_trace"]
    sobi_df = csv(read_file(sobi_path, "QArm example trial: SOBI reconstruction (paper refit, verified)"))
    sobi_meta = json.loads(read_file(sobi_path.with_suffix(".json"), "SOBI trace verification record"))
    assert sobi_meta["session"] == ex["session"] and sobi_meta["test_number"] == ex["test_number"]
    assert np.allclose(sobi_df["time_s"].to_numpy(float), t, atol=1e-12), "SOBI time base differs"
    for joint, tr in zip(CFG["qarm_joints"], truth):
        assert np.allclose(sobi_df[f"measured_{joint}_rad"].to_numpy(float), tr, atol=1e-12)
    sobi = np.array([sobi_df[f"sobi_{j}"].to_numpy(float) for j in CFG["qarm_joints"]])
    return dict(t=t, truth=np.array(truth), rss=np.array(rss), sobi=sobi, path=str(path),
                sobi_path=str(sobi_path), session=ex["session"], test=ex["test_number"])


# ------------------------------------------------------------------ drawing helpers
def style_ticks(ax) -> None:
    ax.tick_params(axis="both", labelfontfamily=TICK_FONT)


def draw_box(ax, values: np.ndarray, pos: float, color: str, width: float) -> None:
    bp = ax.boxplot(values, positions=[pos], widths=width, patch_artist=True, showfliers=True, whis=1.5,
                    manage_ticks=False,
                    medianprops=dict(color="black", lw=1.0),
                    flierprops=dict(marker="o", ms=1.8, mfc=color, mec=color, alpha=0.6, mew=0.4))
    bp["boxes"][0].set(facecolor=color, alpha=0.55, edgecolor=color, lw=0.8)
    for key in ("whiskers", "caps"):
        for line in bp[key]:
            line.set(color=color, lw=0.8)
    ax.errorbar(pos, values.mean(), yerr=values.std(ddof=1), fmt="D", color="black", ms=2.4,
                capsize=1.4, lw=0.7, capthick=0.7, zorder=5)


def grouped_boxplot(ax, data: dict, groups: list[str], ylabel: str, ylim=None) -> None:
    width, gap = 0.15, 0.45
    centers = []
    for gi, g in enumerate(groups):
        c0 = gi * (len(METHODS) * width + gap)
        centers.append(c0 + (len(METHODS) - 1) * width / 2)
        for mi, (name, *_rest, color) in enumerate(METHODS):
            draw_box(ax, data[(g, name)], c0 + mi * width, color, width * 0.8)
    ax.set_xticks(centers)
    ax.set_xlim(centers[0] - 0.5, centers[-1] + 0.5)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    lo, hi = ylim if ylim else (0.0, None)
    vals = np.concatenate([v for v in data.values()])
    top = hi if hi is not None else float(np.max(vals)) * 1.05
    assert np.all(vals >= lo) and np.all(vals <= top), "axis would clip saved values"
    ax.set_ylim(lo, top)
    style_ticks(ax)


def ytick_left_edge(fig, axes) -> float:
    """Left edge (figure fraction) of the y tick labels of the given axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return min(ax.yaxis.get_tightbbox(renderer).x0 for ax in axes) / fig.bbox.width


def method_handles():
    return [Patch(facecolor=c, edgecolor=c, alpha=0.7, label=n) for n, *_r, c in METHODS]


def save(fig, name: str) -> None:
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 600})):
        fig.savefig(HERE / f"{name}.{ext}", **kw)
    plt.close(fig)


# ------------------------------------------------------------------ figure 1
def figure_sources(examples: dict) -> None:
    w = CFG["column_width_in"]
    fig = plt.figure(figsize=(w, 3.05))
    gs = GridSpec(2, 2, figure=fig, left=0.135, right=0.985, top=0.93, bottom=0.215, wspace=0.32, hspace=0.62)
    letters = "abcd"
    for i, (fam, title) in enumerate(FAMILIES):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ex = examples[fam]
        for k in range(3):
            ax.plot(ex["t"], ex["truth"][k], color=TRACE_COLORS[k], lw=0.85)
        ax.set_xlim(ex["t"][0], ex["t"][-1])
        ax.set_title(f"({letters[i]}) {title}", loc="left", pad=2.5)
        ax.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        style_ticks(ax)
        MANIFEST["panels"][f"fig_simulation_sources ({letters[i]})"] = {
            "inputs": [ex["root"] + "/source_comparison.csv"],
            "columns": ["time_seconds", "true_source_1", "true_source_2", "true_source_3"],
            "case": ex["case_id"], "frames": ex["frames"], "amplitude_tier": ex["tier"], "seed": ex["seed"]}
    fig.text(0.5, 0.115, "Time (s)", ha="center", va="center", fontsize=8)
    fig.text(0.018, 0.575, "Angle (rad)", ha="center", va="center", rotation=90, fontsize=8)
    handles = [Line2D([], [], color=c, lw=1.6, label=rf"$\theta_{{S_{k + 1}}}$") for k, c in enumerate(TRACE_COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.56, -0.005),
               handlelength=2.2, columnspacing=1.8)
    save(fig, "fig_simulation_sources")


# ------------------------------------------------------------------ figure 2
def figure_simulation(per_case: pd.DataFrame, examples: dict) -> dict:
    groups = [t for _, t in FAMILIES]
    counts = {}
    data = {"rmse": {}, "corr": {}}
    for fam, title in FAMILIES:
        for name, skey, _q, _c in METHODS:
            rows = per_case[(per_case.family == fam) & (per_case.method_key == skey)]
            for metric, col in (("rmse", "mean_source_rmse"), ("corr", "mean_abs_source_correlation")):
                v = rows[col].to_numpy(float)
                assert np.isfinite(v).all(), f"non-finite {col} for {fam}/{skey}"
                data[metric][(title, name)] = v
            counts[f"{title} / {name}"] = int(len(rows))
    w = CFG["text_width_in"]
    # wide-format layout and larger titles (text-width figure)
    T_TITLE, T_LABEL, T_SUB, T_LEG, T_GROUP = 10.5, 9.5, 9.0, 8.5, 9.0
    fig = plt.figure(figsize=(w, 4.35))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[36, 64], left=0.07, right=0.995, top=0.885,
                     bottom=0.165, wspace=0.2)
    left = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.32)
    ax_r = fig.add_subplot(left[0])
    grouped_boxplot(ax_r, data["rmse"], groups, "RMSE (rad)")
    ax_c = fig.add_subplot(left[1])
    grouped_boxplot(ax_c, data["corr"], groups, "Mean |correlation|", ylim=(0.2, 1.05))
    for ax, lab in ((ax_r, "(a) RMSE"), (ax_c, "(b) Correlation")):
        ax.set_title(lab, loc="left", pad=3, fontsize=T_TITLE)
        ax.yaxis.label.set_size(T_LABEL)
        ax.set_xticklabels([g.replace(" ", "\n") for g in groups], fontfamily="serif", fontsize=T_GROUP)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    ax_r.tick_params(labelbottom=False)
    right = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], wspace=0.2, hspace=0.62)
    letters = "cdef"
    sub_titles = ["Mixed", r"$S_1$", r"$S_2$", r"$S_3$"]
    group_axes = []
    for i, (fam, title) in enumerate(FAMILIES):
        ex = examples[fam]
        inner = GridSpecFromSubplotSpec(2, 2, subplot_spec=right[i // 2, i % 2], wspace=0.6, hspace=0.6)
        axes = [fig.add_subplot(inner[j // 2, j % 2]) for j in range(4)]
        for k in range(3):
            axes[0].plot(ex["t"], ex["mixed"][k], color=TRACE_COLORS[k], lw=0.7)
        for k in range(3):
            ax = axes[k + 1]
            ax.plot(ex["t"], ex["truth"][k], **GT_STYLE)
            ax.plot(ex["t"], ex["rss"][k], **RSS_STYLE)
        for j, ax in enumerate(axes):
            ax.set_xlim(ex["t"][0], ex["t"][-1])
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            if j < 2:
                ax.tick_params(labelbottom=False)
            ax.set_title(sub_titles[j], loc="left", pad=1.5, fontsize=T_SUB)
            style_ticks(ax)
        group_axes.append((axes, f"({letters[i]}) {title}"))
        if i >= 2:
            p2 = axes[2].get_position(), axes[3].get_position()
            fig.text((p2[0].x0 + p2[1].x1) / 2, p2[0].y0 - 0.058, "Time (s)", ha="center", va="top",
                     fontsize=T_LABEL)
        MANIFEST["panels"][f"fig_simulation_results ({letters[i]})"] = {
            "inputs": [ex["root"] + "/observed_signals.csv", ex["root"] + "/source_comparison.csv"],
            "columns": {"Mixed": ["observer_1", "observer_2", "observer_3"],
                        "S_k + GT": ["true_source_k", "rss_source_k (stored matched + sign-aligned output)"]},
            "case": ex["case_id"], "frames": ex["frames"], "amplitude_tier": ex["tier"], "seed": ex["seed"],
            "stored_match_permutation": ex["permutation"], "stored_match_signs": ex["signs"]}
    for axes, label in group_axes:
        x0 = ytick_left_edge(fig, [axes[0], axes[2]])
        fig.text(x0, axes[0].get_position().y1 + 0.047, label, ha="left", va="bottom", fontsize=T_TITLE)
    rp = outer[1].get_position(fig)
    # one "Angle (rad)" per row of example groups, left of (c) and (e), like the per-column "Time (s)"
    x_left = ytick_left_edge(fig, [a for axes, _ in group_axes[0::2] for a in (axes[0], axes[2])])
    for axes, _label in group_axes[0::2]:
        y_mid = (axes[0].get_position().y1 + axes[2].get_position().y0) / 2
        fig.text(x_left - 0.016, y_mid, "Angle (rad)", rotation=90, ha="right", va="center", fontsize=T_LABEL)
    lp = outer[0].get_position(fig)
    fig.legend(handles=method_handles(), loc="lower center", ncol=5, frameon=False, fontsize=T_LEG,
               bbox_to_anchor=((lp.x0 + lp.x1) / 2, 0.0), handlelength=1.1, columnspacing=0.8, handletextpad=0.4)
    trace_handles = ([Line2D([], [], color=c, lw=1.4, label=rf"$\theta_{{R_{k + 1}}}$") for k, c in enumerate(TRACE_COLORS)]
                     + [Line2D([], [], label="Ground truth", **{**GT_STYLE, "lw": 1.4}),
                        Line2D([], [], label="RSS output", **{**RSS_STYLE, "lw": 1.4})])
    fig.legend(handles=trace_handles, loc="lower center", ncol=5, frameon=False, fontsize=T_LEG,
               bbox_to_anchor=((rp.x0 + rp.x1) / 2, 0.0), handlelength=1.7, columnspacing=0.9, handletextpad=0.5)
    per_case_path = str(Path(CFG["sim_artifacts"]) / CFG["sim_per_case_metrics"])
    for letter, col in (("a", "mean_source_rmse"), ("b", "mean_abs_source_correlation")):
        MANIFEST["panels"][f"fig_simulation_results ({letter})"] = {
            "inputs": [per_case_path], "column": col,
            "filter": "family in 4 families; method_key in rss_specialized, pca, jade_ica, fastica, sobi "
                      "(rss_corr_baseline excluded, as in the paper)",
            "unit": "one value per simulated case (mean over its three sources)", "n_per_box": counts}
    save(fig, "fig_simulation_results")
    return counts


# ------------------------------------------------------------------ figure 3
def figure_qarm(qarm: pd.DataFrame, ex: dict) -> dict:
    trial = qarm.groupby(["method", "session", "test_number"])[["nrmse_range", "abs_correlation"]].mean().reset_index()
    counts = {}
    w = CFG["column_width_in"]
    fig = plt.figure(figsize=(w, 3.3))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[42, 58], left=0.125, right=0.975, top=0.935, bottom=0.2,
                     wspace=0.42)
    left = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.38)
    for row, (col, ylabel, lab, ylim) in enumerate((("nrmse_range", "NRMSE", "(a) NRMSE", None),
                                                    ("abs_correlation", "Mean |correlation|", "(b) Correlation",
                                                     (0.4, 1.02)))):
        ax = fig.add_subplot(left[row])
        vals_all = []
        for mi, (name, _s, qkey, color) in enumerate(METHODS):
            v = trial[trial.method == qkey][col].to_numpy(float)
            assert np.isfinite(v).all()
            counts[f"{name}"] = int(len(v))
            vals_all.append(v)
            draw_box(ax, v, mi, color, 0.62)
        vals = np.concatenate(vals_all)
        lo, hi = ylim if ylim else (0.0, float(vals.max()) * 1.06)
        assert vals.min() >= lo and vals.max() <= hi, "axis would clip saved values"
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.6, len(METHODS) - 0.4)
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([])
        ax.set_ylabel(ylabel)
        ax.set_title(lab, loc="left", pad=2.5)
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
        style_ticks(ax)
        ax.tick_params(axis="x", length=0)
        MANIFEST["panels"][f"fig_qarm_results ({lab[1]})"] = {
            "inputs": [f"git:{CFG['paper_figures_commit']}:{CFG['qarm_metrics_git_path']}"], "column": col,
            "aggregation": "mean over base/elbow/wrist per (method, session, test_number), as in the paper script",
            "n_per_box": dict(counts)}
    right = GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.55)
    axes = []
    for k, joint in enumerate(CFG["qarm_joints"]):
        ax = fig.add_subplot(right[k], sharex=axes[0] if axes else None)
        ax.plot(ex["t"], ex["truth"][k], **GT_STYLE)
        ax.plot(ex["t"], ex["sobi"][k], **SOBI_STYLE)
        ax.plot(ex["t"], ex["rss"][k], **RSS_STYLE)
        ax.set_xlim(ex["t"][0], ex["t"][-1])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(f"({'cde'[k]}) Source {k + 1}: {joint}", loc="left", pad=2.0)
        if k < 2:
            ax.tick_params(labelbottom=False)
        style_ticks(ax)
        axes.append(ax)
        MANIFEST["panels"][f"fig_qarm_results ({'cde'[k]})"] = {
            "inputs": [ex["path"], ex["sobi_path"]],
            "columns": ["time_s", f"measured_{joint}_rad", f"source_{joint} (RSS)", f"sobi_{joint} (SOBI)"],
            "trial": f"{ex['session']} test {ex['test']}",
            "note": "RSS plotted as stored (joint assignment + sign by build_matched_rss_sources.py; no offset). "
                    "SOBI = paper's deterministic refit, reproduces saved paper SOBI scores; assignment + sign "
                    "from match_and_score, no offset (see qarm_sobi_example_trace.json)"}
    axes[-1].set_xlabel("Time (s)", labelpad=1.5)
    axes[1].set_ylabel("Angle (rad)", labelpad=2)
    fig.legend(handles=method_handles(), loc="lower center", ncol=5, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.055), handlelength=1.0, columnspacing=0.7, handletextpad=0.35)
    fig.legend(handles=[Line2D([], [], label="Ground truth", **{**GT_STYLE, "lw": 1.4}),
                        Line2D([], [], label="RSS output", **{**RSS_STYLE, "lw": 1.4}),
                        Line2D([], [], label="SOBI output", **{**SOBI_STYLE, "lw": 1.6})],
               loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.2, columnspacing=1.2, handletextpad=0.5)
    save(fig, "fig_qarm_results")
    return counts


def main() -> None:
    per_case = load_sim_metrics()
    examples = {}
    for fam, _title in FAMILIES:
        cid = CFG["simulation_examples"][fam]
        examples[fam] = {**load_sim_case(fam, cid, per_case), "case_id": cid}
    qarm = load_qarm_metrics()
    qex = load_qarm_example(qarm)
    figure_sources(examples)
    sim_counts = figure_simulation(per_case, examples)
    q_counts = figure_qarm(qarm, qex)
    MANIFEST["sample_counts"] = {"simulation": sim_counts, "qarm": q_counts}
    MANIFEST["examples"] = {fam: {k: v for k, v in ex.items() if k in ("case_id", "frames", "tier", "seed", "root")}
                            for fam, ex in examples.items()}
    MANIFEST["examples"]["qarm"] = {"session": qex["session"], "test_number": qex["test"], "path": qex["path"],
                                    "duration_s": float(qex["t"][-1] - qex["t"][0]), "samples": int(len(qex["t"]))}
    (HERE / "provenance_manifest.json").write_text(json.dumps(MANIFEST, indent=2))
    print(json.dumps(MANIFEST["sample_counts"], indent=1))


if __name__ == "__main__":
    main()
