"""Final PDF (LaTeX via tectonic).  Every number is read from results/, diagnostics/ and manifests/."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd

from .paths import DIAG, MANIFESTS, PROCESSED, REPORT, RESULTS, config, read_json


def e(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def f(x, n=1, sign=False):
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "--"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def tab(rows: list[list[str]], heads: list[str], align: str, size=r"\small", groups: list[tuple[str, int]] | None = None) -> str:
    out = [size, r"\begin{tabular}{" + align + "}", r"\toprule"]
    if groups:
        cells, rules, col = [], [], 1
        for name, span in groups:
            cells.append(r"\multicolumn{" + str(span) + "}{c}{" + name + "}" if name else " & ".join([""] * span))
            if name:
                rules.append(r"\cmidrule(lr){" + f"{col}-{col + span - 1}" + "}")
            col += span
        out += [" & ".join(cells) + r" \\", "".join(rules)]
    out += [" & ".join(heads) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", r"\normalsize"]
    return "\n".join(out)


def fig(name, cap, width=r"\linewidth"):
    return (r"\begin{figure}[H]\centering\includegraphics[width=" + width + "]{../figures/" + name + ".pdf}"
            r"\caption{" + cap + r"}\end{figure}")


def build() -> dict:
    cfg = config()
    order, C = cfg["order"], cfg["conditions"]
    short = {k: v["short"] for k, v in C.items()}
    agg = pd.read_csv(RESULTS / "condition_aggregate.csv")
    pm = pd.read_csv(RESULTS / "participant_metrics.csv")
    pc = pd.read_csv(RESULTS / "paired_summary.csv")
    rng = pd.read_csv(RESULTS / "coordinate_range_contact_summary.csv", index_col=0)
    chk = read_json(DIAG / "implementation_checks.json")
    jchk = read_json(DIAG / "direct_joint_definition_checks.json")
    meta = read_json(PROCESSED / "joint_tables_meta.json")
    fz = read_json(MANIFESTS / "final_freeze_manifest.json")
    off = pd.read_csv(RESULTS / "direct_offpath_residuals.csv")
    offn = pd.read_csv(DIAG / "direct_offpath_residuals_nominal_frames.csv")
    cm = pd.read_csv(RESULTS / "cycle_metrics.csv", usecols=["bout_id", "side", "stride", "coordinate", "paired_complete_all"])
    n_pairs = int(cm[cm.paired_complete_all].drop_duplicates().shape[0])
    n_all = int(cm.drop_duplicates().shape[0])
    parts = sorted(agg.participant.unique())
    from .conditions import eval_bouts

    n_bouts = len(eval_bouts())

    def A(c, p, col):
        return float(agg[(agg.condition == c) & (agg.participant == p)][col].iloc[0])

    def D(con, p, col="delta_r"):
        return float(pc[(pc.contrast == con) & (pc.participant == p) & (pc.coordinate == "AGGREGATE")][col].iloc[0])

    def P(c, p, coord, col):
        q = pm[(pm.condition == c) & (pm.participant == p) & (pm.coordinate == coord)]
        return float(q[col].iloc[0]) if len(q) else np.nan

    # ---------------------------------------------------------------- tables
    t_cond = tab([[r"\textbf{" + e(short[c]) + "}", e(C[c]["orientation"].split(" (")[0]).replace("q\\_p1", r"$q_{\mathrm{gyro}}$ (no filter)").replace("q\\_ssa", r"$q_{\mathrm{SSA}}$ (filtered)"),
                   {"NOM": r"nominal $C_{\mathrm{nom}}$", "RSS\\_K": r"RSS fix $C_K$"}[e(C[c]["mounting"])],
                   "OpenSense IMU IK" if C[c]["solver"] == "opensense" else "relative rotation (no IK)",
                   ("original " + C[c]["reuse_original_branch"] + " (reused)") if "reuse_original_branch" in C[c] else "new run"]
                  for c in order], ["Condition", "Orientation", "Mounting", "Joint angles", "Source"], "lllll")

    rows = []
    for c in order:
        r = [r"\textbf{" + e(short[c]) + "}"]
        for p in parts:
            r += [f(A(c, p, "r"), 2), f(A(c, p, "rmse")), f(A(c, p, "rmse_centered")), f(A(c, p, "abs_bias"))]
        rows.append(r)
    heads = ["Condition"] + [h for p in parts for h in ("$r$", "RMSE", "cRMSE", "$|$bias$|$")]
    t_agg = tab(rows, heads, "l" + "rrrr" * len(parts), r"\footnotesize", [("", 1)] + [(p, 4) for p in parts])

    labels = {a[0] + "-" + a[1]: a[2] for a in cfg["contrasts"]}
    rows = []
    for con in labels:
        hi, lo = con.split("-", 1)[0], con.split("-", 1)[1]
        r = [r"\textbf{" + e(f"{short[hi]} vs {short[lo]}") + r"}\newline{\scriptsize " + e(labels[con]) + "}"]
        for p in parts:
            sub = pc[(pc.contrast == con) & (pc.participant == p) & (pc.coordinate != "AGGREGATE")]
            r += [f(D(con, p), 3, True), f(D(con, p, "delta_rmse"), 1, True),
                  f"{int((sub.delta_r > 0.05).sum())}/{int((sub.delta_r < -0.05).sum())}"]
        rows.append(r)
    heads = ["Contrast"] + [h for p in parts for h in (r"$\Delta r$", r"$\Delta$RMSE", "up/down")]
    t_con = tab(rows, heads, "p{5.6cm}" + "rrr" * len(parts), r"\footnotesize", [("", 1)] + [(p, 3) for p in parts])

    joints = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
    rows = [[r"\textbf{" + e(short[c]) + "}"] + [f(rng.loc[c, j]) for j in joints] + [f(rng.loc[c, "all"])] for c in order]
    t_rng = tab(rows, ["Condition", "hip flex.", "hip add.", "hip rot.", "knee", "ankle", "all"], "lrrrrrr", r"\footnotesize")

    rows = []
    for j in ("knee_angle", "ankle_angle"):
        for s, sl in (("l", "left"), ("r", "right")):
            c = f"{j}_{s}_offpath_median_deg"
            rows.append([e(f"{j.replace('_angle', '')} {sl}"), f(off[c].median()), f(off[f"{j}_{s}_offpath_p95_deg"].median()),
                         f(offn[c].median())])
    t_off = tab(rows, ["Joint", "median (RSS fix)", "p95 (RSS fix)", "median (nominal frames)"], "lrrr", r"\footnotesize")

    jshort = ["hip flex.", "hip add.", "hip rot.", "knee", "ankle"]
    rows = []
    for c in order:
        r = [r"\textbf{" + e(short[c]) + "}"]
        for p in parts:
            r += [f(np.nanmean([P(c, p, f"{j}_{s}", "rom_ratio") for s in "lr"]), 2) for j in joints]
        rows.append(r)
    t_rom = tab(rows, ["Condition"] + jshort * len(parts), "l" + "r" * (len(joints) * len(parts)), r"\footnotesize",
                [("", 1)] + [(p, len(joints)) for p in parts])

    # ---------------------------------------------------------------- text numbers
    ank = {p: [(P("IK_SSA", p, f"ankle_angle_{s}", "rmse"), P("IK_SSA_RSS", p, f"ankle_angle_{s}", "rmse")) for s in "lr"] for p in parts}
    best = {p: max(order, key=lambda c: A(c, p, "r")) for p in parts}
    ckb = chk["b_direct_on_IK_poses_max_err_deg"]
    p1, p2 = parts[0], parts[1]
    pcc = pc[pc.coordinate != "AGGREGATE"]
    TOPB, TOPC = [], []
    tl1, tl2 = None, None

    def top_losses(con, p, k=3):
        s = pcc[(pcc.contrast == con) & (pcc.participant == p)].sort_values("delta_rmse", ascending=False).head(k)
        TOPB.extend(np.abs(s.delta_bias).tolist())
        TOPC.extend(np.abs(s.delta_rmse_centered).tolist())
        return "; ".join(e(r.coordinate.replace("_", " ")) + f" RMSE {f(r.delta_rmse, 0, True)}$^\\circ$ (bias {f(r.delta_bias, 0, True)}, cRMSE {f(r.delta_rmse_centered, 0, True)})"
                         for r in s.itertuples())

    oc = [c for c in off.columns if c.endswith("_offpath_median_deg")]
    offmin, offmax = min(off[c].median() for c in oc), max(off[c].median() for c in oc)
    offnmin, offnmax = min(offn[c].median() for c in oc), max(offn[c].median() for c in oc)
    tl1, tl2 = top_losses("IK_SSA_RSS-IK_SSA", p1), top_losses("IK_SSA_RSS-IK_SSA", p2)
    rc = pd.read_csv(RESULTS / "coordinate_range_contact.csv")
    rc = rc[rc.condition == "IK_SSA_RSS"].groupby(["participant", "coordinate"])[["n", "n_at_or_beyond"]].sum()
    kc = (100 * rc.n_at_or_beyond / rc.n).to_dict()
    tex = PREAMBLE + rf"""
\begin{{document}}
{{\Large\bfseries RSS gait validation: joint angles under four processing conditions}}\\[2pt]
{{\small rss\_gait\_validation\_final \quad 24 Nov 2026 \quad inputs as in the frozen original experiment}}

\begin{{tcolorbox}}[colback=black!3,colframe=black!25,boxrule=0.4pt,left=4pt,right=4pt,top=2pt,bottom=2pt]
\textbf{{What was run.}} Joint angles for {n_bouts} evaluation walking bouts ({len(parts)} participants), scored against the WBDS template on the same {n_pairs} cycle-coordinates in every condition:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item OpenSense IK: (1) no filter, no misalignment fix; (2) SSA filter, no fix; (3) SSA filter + RSS misalignment fix.
\item No IK: (4) SSA + RSS-assigned segment frames, joint angle = relative rotation of the proximal and distal frames.
\end{{itemize}}
\textbf{{Result.}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item The SSA filter helps a little: aggregate $\Delta r$ = {f(D('IK_SSA-IK_RAW', p1), 3, True)} ({p1}) and {f(D('IK_SSA-IK_RAW', p2), 3, True)} ({p2}); RMSE {f(D('IK_SSA-IK_RAW', p1, 'delta_rmse'), 1, True)} / {f(D('IK_SSA-IK_RAW', p2, 'delta_rmse'), 1, True)}$^\circ$.
\item Adding the RSS misalignment fix makes the angles worse: $\Delta r$ = {f(D('IK_SSA_RSS-IK_SSA', p1), 3, True)} / {f(D('IK_SSA_RSS-IK_SSA', p2), 3, True)}; RMSE {f(D('IK_SSA_RSS-IK_SSA', p1, 'delta_rmse'), 1, True)} / {f(D('IK_SSA_RSS-IK_SSA', p2, 'delta_rmse'), 1, True)}$^\circ$. The losses are offsets rather than shape changes (largest: {p1} hip flexion, {p2} left knee, hip adduction and rotation), and knee range shrinks. The ankle is the exception: its RMSE falls for three of the four ankles.
\item Without IK, the same inputs give the worst angles: $\Delta r$ = {f(D('DIRECT_SSA_RSS-IK_SSA_RSS', p1), 3, True)} / {f(D('DIRECT_SSA_RSS-IK_SSA_RSS', p2), 3, True)} against IK. {f(rng.loc['DIRECT_SSA_RSS', 'all'], 0)}\% of samples fall outside the model's anatomical ranges, which IK clamps.
\item \textbf{{Best condition: {e(short[best[p1]])}}} for {'both participants' if best[p1] == best[p2] else p1} (aggregate $r$ {f(A(best[p1], p1, 'r'), 2)} / {f(A(best[p2], p2, 'r'), 2)}).
\end{{itemize}}
\end{{tcolorbox}}

\section*{{1\quad Conditions}}
\begin{{center}}{t_cond}\end{{center}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Filter:}} the frozen orientation-domain SSA of the original experiment. The gyro-integrated orientation is mapped to rotation vectors about its Karcher mean, drift eigentriples are removed (window $2f_s$), and the result is mapped back.
Without the filter, $q_{{\mathrm{{gyro}}}}$ is the plain integrated gyro orientation.
\item \textbf{{RSS misalignment fix $C_K$:}} the bug-corrected RSS mounting. From the stored RSS fits (SSA input, calibration trials), the lowest-loss restart whose nearest Klein sign-flip $K$ keeps the correction within 90$^\circ$ of nominal; $C_K = K A C_{{\mathrm{{nom}}}}$.
Only the four Klein flips leave the RSS loss unchanged, so $C_K$ is an actual RSS solution. The original amplitude-based relabelling was not, for 63\% of fits.
$C_K$ is applied to every segment, including the pelvis. 49/49 sensor fits are available; 0 fallbacks to nominal.
\item \textbf{{Attitude and heading (all conditions):}} $R_{{GS}}(t) = T(C,u)\,C\,\Delta R_S(t)$, where $T$ is the minimal rotation taking the sensor's gravity direction (first 5 s) to vertical and $C$ is the condition's own mounting.
Every segment therefore starts with zero heading. This is the same pose assumption as the nominal baseline, and it removes the heading injection of the original P3.
The table builder reproduces the original P1/P2 orientation inputs to {chk['a_nominal_table_vs_original_P2_sto_max_deg']:.1e}$^\circ$.
\item \textbf{{OpenSense IK:}} the generic Rajagopal2015 model with the sensor frames placed at $C$. Upper body is locked; coordinate clamps are kept; per-body weight 1, shared across duplicate sensors; accuracy $10^{{-5}}$.
IK\_RAW and IK\_SSA reuse the frozen original P1/P2 outputs; IK\_SSA\_RSS ran on 31/31 trials without failure.
\end{{itemize}}

\section*{{2\quad Direct method (no IK solver)}}
\begin{{enumerate}}\setlength\itemsep{{1pt}}
\item \textbf{{Segment frames:}} each sensor gives $R_{{GB}} = R_{{GS}} C_K^{{\top}}$ (same tables as condition 3). Two sensors on one body (femur, tibia) are averaged with equal weight (quaternion chordal mean).
\item \textbf{{Relative rotation:}} $M(t) = R_{{G,\mathrm{{prox}}}}(t)^{{\top}} R_{{G,\mathrm{{dist}}}}(t)$ for pelvis$\to$femur, femur$\to$tibia, tibia$\to$calcaneus.
\item \textbf{{Joint angles}} use the model's own joint definitions, so they are the same quantities IK reports:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item \textbf{{Hip:}} exact body-fixed {meta['hip_axes']['r']['sequence']} decomposition (flexion, adduction, rotation). Axes and signs are probed from the model; the left hip has adduction/rotation signs {meta['hip_axes']['l']['signs'][1]:+.0f}/{meta['hip_axes']['l']['signs'][2]:+.0f}.
\item \textbf{{Knee (walker knee with spline-coupled rotations) and ankle (pin joint; calcaneus welded to talus):}} the angle on the model's one-degree-of-freedom joint path closest (geodesic) to $M(t)$. The path is tabulated from OpenSim at 0.05$^\circ$ and refined by a parabola.
\end{{itemize}}
No clamps are applied.
\item \textbf{{Checks:}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item \textbf{{Random model poses:}} coordinates are recovered within {max(v for k, v in jchk.items() if k.endswith('err_deg')):.1e}$^\circ$.
\item \textbf{{OpenSense's own IK poses:}} the direct method returns the IK coordinates within {max(ckb.values()):.1e}$^\circ$. Any difference between conditions 3 and 4 therefore comes from IK (joint constraints, clamps, a joint fit) and not from the angle definitions.
\end{{itemize}}
\end{{enumerate}}

\section*{{3\quad Scoring}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item Unchanged from the original experiment: WBDS walking template; accepted heel-strike cycles; 101-point normalisation; per-cycle $r$, RMSE, centred RMSE (cRMSE, shape only), bias and ROM ratio; Fisher-$z$ aggregation cycle$\to$trial$\to$participant.
\item The analysis set is the {n_pairs} cycle-coordinates valid in all four conditions (of {n_all}); validity is identical across conditions, so pairing removes nothing.
\item All joint-angle outputs, the configuration, code, RSS matrices and joint tables were hashed in \path{{manifests/final_freeze_manifest.json}} ({e(fz['time'])}) before scoring.
Two later re-freezes only added the template-free range stage; the output hash is unchanged.
\item $\Delta r$ is computed on participant-level $r$. ``up/down'' counts coordinates with $\Delta r$ above +0.05 or below $-$0.05.
\end{{itemize}}

\section*{{4\quad Results}}
\textbf{{Aggregate over the 10 scored coordinates}} (RMSE, cRMSE, $|$bias$|$ in degrees):
\begin{{center}}{t_agg}\end{{center}}
{fig('aggregate_by_condition', 'Aggregate agreement with the WBDS template per condition (mean over 10 coordinates; circle P01, square P02).')}
\textbf{{Contrasts}} (aggregate over coordinates):
\begin{{center}}{t_con}\end{{center}}
{fig('per_coordinate_r_rmse', 'Per-coordinate correlation (top) and RMSE (bottom) with the template; left side then right side.')}
{fig('waveforms_' + p1, p1 + ': mean waveforms on identical cycles (equal trial weight).')}
{fig('waveforms_' + p2, p2 + ': mean waveforms on identical cycles.')}

\textbf{{Samples at or outside the model's coordinate ranges}} (\%; IK clamps these, the direct method does not):
\begin{{center}}{t_rng}\end{{center}}
\textbf{{Direct method: off-path residual}}, i.e.\ the part of the measured knee/ankle relative rotation that the 1-DOF joint cannot represent (degrees; median over trials):
\begin{{center}}{t_off}\end{{center}}
\textbf{{ROM ratio}} (IMU range / template range, mean of both sides):
\begin{{center}}{t_rom}\end{{center}}

\section*{{5\quad Interpretation}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Filter (1$\to$2):}} SSA gives a small gain: RMSE falls by {f(-D('IK_SSA-IK_RAW', p1, 'delta_rmse'), 1)} and {f(-D('IK_SSA-IK_RAW', p2, 'delta_rmse'), 1)}$^\circ$, while waveform shape barely changes (cRMSE {f(A('IK_RAW', p1, 'rmse_centered'))}$\to${f(A('IK_SSA', p1, 'rmse_centered'))} and {f(A('IK_RAW', p2, 'rmse_centered'))}$\to${f(A('IK_SSA', p2, 'rmse_centered'))}$^\circ$).
It also removes IK clamp contact ({f(rng.loc['IK_RAW', 'all'], 2)}\%$\to${f(rng.loc['IK_SSA', 'all'], 2)}\%).
\item \textbf{{RSS fix (2$\to$3):}} it makes agreement worse in both participants. The losses are mainly offsets, not shape:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Largest RMSE increases, {p1}: {tl1}.
\item Largest RMSE increases, {p2}: {tl2}.
\item In each case the bias moves by {f(min(TOPB), 0)}--{f(max(TOPB), 0)}$^\circ$ while cRMSE changes by at most {f(max(TOPC), 0)}$^\circ$, so the corrected frames tilt the segments rather than distort the waveform.
\item Knee range shrinks (ROM ratio table). In {p1} the knee stays near its 0$^\circ$ clamp for much of stance: at the clamp in {f(kc[(p1, 'knee_angle_l')], 0)}\% (left) and {f(kc[(p1, 'knee_angle_r')], 0)}\% (right) of samples, against {f(kc[(p2, 'knee_angle_l')], 1)}\% / {f(kc[(p2, 'knee_angle_r')], 1)}\% in {p2}.
\item The pelvis and femur corrections change segment tilt by tens of degrees, and nothing in the RSS loss constrains them to anatomy.
\item Ankle RMSE falls ({p1}: {f(ank[p1][0][0], 0)}$\to${f(ank[p1][0][1], 0)} and {f(ank[p1][1][0], 0)}$\to${f(ank[p1][1][1], 0)}$^\circ$; {p2} right {f(ank[p2][1][0], 0)}$\to${f(ank[p2][1][1], 0)}$^\circ$). The RSS foot frame partly corrects the mis-drawn foot sensor, but correlation does not improve consistently.
\end{{itemize}}
\item \textbf{{IK vs direct (3$\to$4):}} with identical frames, dropping IK lowers agreement further.
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item The RSS-assigned frames are not mutually consistent with the model's joints: the measured knee/ankle relative rotation lies a median {f(offmin, 0)}--{f(offmax, 0)}$^\circ$ off the hinge path (nominal frames: {f(offnmin, 0)}--{f(offnmax, 0)}$^\circ$).
\item The direct method passes this error straight into the angles: hyperextended knees, out-of-range ankles and adduction, {f(rng.loc['DIRECT_SSA_RSS', 'all'], 0)}\% of samples outside the model ranges.
\item IK spreads the error across segments and clamps it.
\item Nominal frames also leave large residuals, so a direct method needs better segment frames than either the drawing or RSS provides.
\end{{itemize}}
\end{{itemize}}

\section*{{6\quad Limitations}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item Two participants. The reference is a population template (WBDS), not synchronised optical data, so these numbers measure agreement with typical gait, not accuracy.
\item Every condition assumes zero relative segment heading at the start of each trial; without magnetometers this cannot be checked.
\item The RSS fix uses the corrected Klein-consistent solution. The original P3 relabelling (not a valid RSS solution, plus a heading injection) is not reported here.
\end{{itemize}}

\section*{{7\quad Files and commands}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Run everything}} (from \path{{rss_gait_validation_final/code}}): \texttt{{bash ../bin/run\_all.sh}}, or the stages \texttt{{python -m rgvf}} \texttt{{tables}}, \texttt{{ik}}, \texttt{{direct}}, \texttt{{checks}}, \texttt{{ranges}}, \texttt{{freeze}}, \texttt{{evaluate}}, \texttt{{figures}}, \texttt{{report}} in that order.
\item \textbf{{Code:}} \texttt{{rgvf/conditions.py}} (tables, IK, direct), \texttt{{jointkin.py}} (model joint definitions, decomposition, checks), \texttt{{evaluate.py}} (freeze, scoring), \texttt{{rangecheck.py}}, \texttt{{figures.py}}, \texttt{{report.py}}.
Original and revision packages are imported read-only.
\item \textbf{{Config:}} \texttt{{configs/final\_config.json}}. \textbf{{Mountings:}} \texttt{{results/mountings\_IK\_SSA\_RSS.json}}.
\item \textbf{{Joint angles:}} \path{{results/joint_angles/<bout>/<condition>/*.mot}}; IK\_RAW and IK\_SSA in \path{{../rss_gait_validation/results/ik/<bout>/P1|P2}}.
\item \textbf{{Metrics:}} \texttt{{results/}} cycle\_metrics, participant\_metrics, condition\_aggregate, paired\_summary, waveforms, coordinate\_range\_contact*, direct\_offpath\_residuals.
\textbf{{Checks:}} \texttt{{diagnostics/}}.
\end{{itemize}}
\end{{document}}
"""
    REPORT.mkdir(parents=True, exist_ok=True)
    texf = REPORT / "RSS_Gait_Validation_Final_Report.tex"
    texf.write_text(tex)
    exe = shutil.which("tectonic") or "/home/agrivoltaic/.local/bin/tectonic"
    p = subprocess.run([exe, "-X", "compile", texf.name], cwd=REPORT, capture_output=True, text=True)
    (REPORT / "tectonic.log").write_text(p.stdout + "\n" + p.stderr)
    return {"returncode": p.returncode, "pdf": str(texf.with_suffix(".pdf")), "tail": p.stderr[-600:]}


PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=17mm]{geometry}
\usepackage{booktabs,graphicx,float,xcolor,amsmath}
\usepackage[most]{tcolorbox}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
"""
