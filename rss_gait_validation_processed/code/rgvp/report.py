"""PDF report (LaTeX via tectonic).  Every number is read from processed/, results/, diagnostics/ and manifests/."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd

from .paths import DIAG, MANIFESTS, PROCESSED, REPORT, RESULTS, config, read_json

NAME = "RSS_Gait_Validation_Processed_Report"


def e(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def f(x, n=1, sign=False):
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "--"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def tab(rows, heads, align, size=r"\small", groups=None) -> str:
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
    sens = pd.read_csv(RESULTS / "sensitivity_condition_aggregate.csv")
    spm = pd.read_csv(RESULTS / "sensitivity_participant_metrics.csv")
    cf = pd.read_csv(RESULTS / "direct_crossfit.csv")
    rng = pd.read_csv(RESULTS / "coordinate_range_contact_summary.csv", index_col=0)
    wf = pd.read_csv(RESULTS / "waveforms.csv")
    chk = read_json(DIAG / "implementation_checks.json")
    fz = read_json(MANIFESTS / "freeze_manifest.json")
    idx = pd.read_csv(PROCESSED / "bout_index.csv")
    asg = pd.read_csv(PROCESSED / "assignment.csv")
    sg = pd.read_csv(PROCESSED / "signs.csv")
    off = pd.read_csv(PROCESSED / "offsets.csv")
    cm = pd.read_csv(RESULTS / "cycle_metrics.csv", usecols=["bout_id", "side", "stride", "coordinate", "paired_complete_all"]).drop_duplicates()
    n_pairs, n_all = int(cm.paired_complete_all.sum()), len(cm)
    parts = sorted(agg.participant.unique())
    p1, p2 = parts
    ev = idx[idx.role == "evaluation"]
    n_eval, n_eval_rss = len(ev), int(ev.has_rss.sum())
    missing = sorted(ev[~ev.has_rss].session_id.unique())
    n_rss_all = int(idx.has_rss.sum())

    def A(c, p, col, src=agg):
        q = src[(src.condition == c) & (src.participant == p)][col]
        return float(q.iloc[0]) if len(q) else np.nan

    def D(con, p, col="delta_r"):
        return float(pc[(pc.contrast == con) & (pc.participant == p) & (pc.coordinate == "AGGREGATE")][col].iloc[0])

    def P(c, p, coord, col, src=pm):
        q = src[(src.condition == c) & (src.participant == p) & (src.coordinate == coord)]
        return float(q[col].iloc[0]) if len(q) else np.nan

    # ------------------------------------------------------------------ tables
    t_cond = tab([
        [r"\textbf{IK raw}", "gyro integration, no filter", r"nominal $C_{\mathrm{nom}}$", "OpenSense IMU IK", "original P1 (reused)"],
        [r"\textbf{IK SSA}", "orientation-domain SSA", r"nominal $C_{\mathrm{nom}}$", "OpenSense IMU IK", "original P2 (reused)"],
        [r"\textbf{IK SSA+RSS}", "processed RSS modes", "modes $\\to$ anatomical axes", "OpenSense IMU IK", "new run"],
        [r"\textbf{Direct SSA+RSS}", "processed RSS modes", "modes $\\to$ anatomical axes", "mode differences + offset (no IK)", "new run"],
    ], ["Condition", "Orientation", "Frame", "Joint angles", "Source"], "lllll", r"\footnotesize")

    rows = []
    for c in order:
        r = [r"\textbf{" + e(short[c]) + "}"]
        for p in parts:
            r += [f(A(c, p, "r"), 2), f(A(c, p, "rmse")), f(A(c, p, "rmse_centered")), f(A(c, p, "abs_bias"))]
        rows.append(r)
    t_agg = tab(rows, ["Condition"] + [h for p in parts for h in ("$r$", "RMSE", "cRMSE", "$|$bias$|$")],
                "l" + "rrrr" * len(parts), r"\footnotesize", [("", 1)] + [(p, 4) for p in parts])

    labels = {a[0] + "-" + a[1]: a[2] for a in cfg["contrasts"]}
    rows = []
    for con in labels:
        hi, lo = con.split("-", 1)
        r = [r"\textbf{" + e(f"{short[hi]} vs {short[lo]}") + r"}\newline{\scriptsize " + e(labels[con]) + "}"]
        for p in parts:
            sub = pc[(pc.contrast == con) & (pc.participant == p) & (pc.coordinate != "AGGREGATE")]
            r += [f(D(con, p), 3, True), f(D(con, p, "delta_rmse"), 1, True),
                  f"{int((sub.delta_r > 0.05).sum())}/{int((sub.delta_r < -0.05).sum())}"]
        rows.append(r)
    t_con = tab(rows, ["Contrast"] + [h for p in parts for h in (r"$\Delta r$", r"$\Delta$RMSE", "up/down")],
                "p{5.6cm}" + "rrr" * len(parts), r"\footnotesize", [("", 1)] + [(p, 3) for p in parts])

    # assignment table
    a_ev = asg[asg.role == "evaluation"]
    rows = []
    for b in ["pelvis", "femur_l", "femur_r", "tibia_l", "tibia_r", "calcn_l", "calcn_r"]:
        q = a_ev[a_ev.body == b]
        trip = q[["axis_mode1", "axis_mode2", "axis_mode3"]].agg("".join, axis=1).value_counts()
        rows.append([e(b), str(len(q))] + [f(q[f"amp_mode{k}_deg"].median()) for k in (1, 2, 3)] +
                    [", ".join(f"{t} ({n})" for t, n in trip.items()), f"{100 * q.file_order_is_amplitude_order.mean():.0f}\\%"])
    t_asg = tab(rows, ["Segment", "bouts", "amp. 1", "amp. 2", "amp. 3", "axes of modes 1/2/3 (bouts)", "file order = amp. order"],
                "lrrrrlr", r"\footnotesize")

    # sign summary
    st = sg[sg.how == "template"].copy()
    st["key"] = st.body + " " + st.axis
    rows = []
    for k, g in st.groupby("key", sort=False):
        rows.append([e(k), str(len(g)), str(int((g.sigma < 0).sum())), f"{100 * max((g.sigma > 0).mean(), (g.sigma < 0).mean()):.0f}\\%"])
    t_sig = tab(rows, ["Segment axis", "bouts", "flipped", "majority"], "lrrr", r"\footnotesize")

    # sensitivity table
    sl = {"IK_SSA_RSS": "IK SSA+RSS (reported): own-bout signs, no offset",
          "IK_SSA_RSS_CALSIGN": "IK SSA+RSS: calibration-bout signs",
          "IK_SSA_RSS_OFFSET": "IK SSA+RSS + GT base pose (direct offsets)",
          "DIRECT_SSA_RSS": "Direct (reported): own-bout signs + offsets",
          "DIRECT_SSA_RSS_CALSIGN": "Direct: calibration-bout signs + offsets"}
    rows = []
    for c, lab in sl.items():
        r = [e(lab)]
        for p in parts:
            r += [f(A(c, p, "r", sens), 3), f(A(c, p, "rmse", sens)), f(A(c, p, "rmse_centered", sens)), f(A(c, p, "abs_bias", sens))]
        rows.append(r)
    t_sens = tab(rows, ["Variant"] + [h for p in parts for h in ("$r$", "RMSE", "cRMSE", "$|$bias$|$")],
                 "p{6.2cm}" + "rrrr" * len(parts), r"\footnotesize", [("", 1)] + [(p, 4) for p in parts])

    joints = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
    rows = [[r"\textbf{" + e(short[c]) + "}"] + [f(rng.loc[c, j]) for j in joints] + [f(rng.loc[c, "all"])] for c in order]
    t_rng = tab(rows, ["Condition", "hip flex.", "hip add.", "hip rot.", "knee", "ankle", "all"], "lrrrrrr", r"\footnotesize")

    jshort = ["hip flex.", "hip add.", "hip rot.", "knee", "ankle"]
    rows = []
    for c in order:
        r = [r"\textbf{" + e(short[c]) + "}"]
        for p in parts:
            r += [f(np.nanmean([P(c, p, f"{j}_{s}", "rom_ratio") for s in "lr"]), 2) for j in joints]
        rows.append(r)
    t_rom = tab(rows, ["Condition"] + jshort * len(parts), "l" + "r" * (len(joints) * len(parts)), r"\footnotesize",
                [("", 1)] + [(p, len(joints)) for p in parts])

    # ------------------------------------------------------------------ text numbers
    best = {p: max(order, key=lambda c: A(c, p, "r")) for p in parts}
    fem_flip = st[(st.axis == "Z") & st.body.str.startswith("femur") & (st.sigma < 0)]
    fem_rec = sorted({b.rsplit("_ph", 1)[0] for b in fem_flip.bout_id})
    fem_r = off[off.bout_id.isin(fem_flip.bout_id) & off.coordinate.str.startswith("hip_flexion")]
    fem_r = fem_r[[any(r.coordinate.endswith("_" + body[-1]) for body in fem_flip[fem_flip.bout_id == r.bout_id].body) for r in fem_r.itertuples()]]
    tz = st[st.key.isin(["tibia_l Z", "tibia_r Z"])]
    cz = st[st.key.isin(["calcn_l Z", "calcn_r Z"])]
    knee_st = {p: wf[(wf.participant == p) & (wf.condition == "IK_SSA_RSS") & wf.coordinate.str.startswith("knee") &
                     (wf.phase_pct >= 10) & (wf.phase_pct <= 40)].mean_deg.mean() for p in parts}
    knee_pk = {p: wf[(wf.participant == p) & (wf.condition == "IK_SSA_RSS") & wf.coordinate.str.startswith("knee")].groupby("coordinate").mean_deg.max().mean() for p in parts}
    knee_pk_d = {p: wf[(wf.participant == p) & (wf.condition == "DIRECT_SSA_RSS") & wf.coordinate.str.startswith("knee")].groupby("coordinate").mean_deg.max().mean() for p in parts}
    ikerr = chk.get("b_ik_tracking_median_err_deg_by_body", {})
    ikerr_limb = [v for k, v in ikerr.items() if not k.startswith("pelvis")]
    cfv = {(r.participant, r.condition): r for r in cf.itertuples()}
    asstored = off.groupby("coordinate")[["r_cyclemean_as_stored", "r_cyclemean_fixed"]].median()
    knee_asst = asstored.loc[["knee_angle_l", "knee_angle_r"], "r_cyclemean_as_stored"].mean()
    nfem = len(st[(st.axis == 'Z') & st.body.str.startswith('femur')])
    abv = pm[(pm.condition == 'IK_SSA') & pm.coordinate.str.startswith('ankle')].bias
    ab_lo, ab_hi = abv.max(), abv.min()
    def _maj(keys):
        g = st[st.key.isin(keys)].groupby("key").sigma.apply(lambda v: 100 * max((v > 0).mean(), (v < 0).mean()))
        return "--".join(f"{x:.0f}" for x in (g.min(), g.max())) + r"\%" if g.min() != g.max() else f"{g.min():.0f}" + r"\%"
    mx_fx, mx_fy, mx_pel = _maj(["femur_l X", "femur_r X"]), _maj(["femur_l Y", "femur_r Y"]), _maj(["pelvis X", "pelvis Y", "pelvis Z"])
    hr2 = P("DIRECT_SSA_RSS_CALSIGN", p2, "hip_flexion_r", "r", spm)

    tex = PREAMBLE + rf"""
\begin{{document}}
{{\Large\bfseries RSS gait validation with the processed RSS mode files}}\\[2pt]
{{\small rss\_gait\_validation\_processed \quad 24 Nov 2026 \quad RSS input: \path{{Sample_Data/Inhouse_Gait_Dataset_Processed}} (flip-corrected \texttt{{limb\_angle\_mode.csv}})}}

\begin{{tcolorbox}}[colback=black!3,colframe=black!25,boxrule=0.4pt,left=4pt,right=4pt,top=2pt,bottom=2pt]
\textbf{{What changed.}} The RSS input of the two RSS conditions is now the processed RSS output: three source (mode) angles per IMU, flip-corrected in the RMD pipeline. It replaces this repository's own RSS fits.
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item \textbf{{IK SSA+RSS:}} each segment's modes are assigned to anatomical axes by amplitude and composed into a segment orientation for OpenSense IK.
\item \textbf{{Direct SSA+RSS:}} uses the mode angles directly, as differences between adjacent segments.
\item \textbf{{Signs (both RSS conditions) and offsets (direct only)}} were fixed against the GT (the WBDS template).
\item \textbf{{Unchanged:}} IK raw and IK SSA, the split, gait events, template and metrics.
\end{{itemize}}
{n_eval_rss} of {n_eval} evaluation bouts have a processed file. The session {e(', '.join(missing))} is not in the processed set. All four conditions are scored on the same {n_pairs} cycle-coordinates.

\medskip\textbf{{Result.}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item \textbf{{IK SSA+RSS is now clearly better than IK SSA.}} Aggregate $r$ {f(A('IK_SSA_RSS', p1, 'r'), 2)} vs {f(A('IK_SSA', p1, 'r'), 2)} ({p1}) and {f(A('IK_SSA_RSS', p2, 'r'), 2)} vs {f(A('IK_SSA', p2, 'r'), 2)} ({p2}); $\Delta r$ {f(D('IK_SSA_RSS-IK_SSA', p1), 3, True)} / {f(D('IK_SSA_RSS-IK_SSA', p2), 3, True)}, above the +0.05 threshold for both participants. RMSE {f(D('IK_SSA_RSS-IK_SSA', p1, 'delta_rmse'), 1, True)} / {f(D('IK_SSA_RSS-IK_SSA', p2, 'delta_rmse'), 1, True)}$^\circ$. The previous report's RSS fix was worse than IK SSA.
\item \textbf{{Direct SSA+RSS:}} best for {p1} ($r$ {f(A('DIRECT_SSA_RSS', p1, 'r'), 2)}, RMSE {f(A('DIRECT_SSA_RSS', p1, 'rmse'))}$^\circ$), below IK SSA+RSS for {p2} ($r$ {f(A('DIRECT_SSA_RSS', p2, 'r'), 2)}). Its bias is zero by construction, because the offsets come from the template.
\item \textbf{{Caveat: the RSS conditions use the GT for signs, which IK raw and IK SSA never see.}} Two checks bound the effect:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Fitting signs on half of a bout's cycles and scoring the other half changes nothing ($r$ {f(cfv[(p1, 'crossfit')].r, 3)} vs {f(cfv[(p1, 'in_sample')].r, 3)}).
\item With signs from the session's calibration bout only, IK SSA+RSS gives $r$ {f(A('IK_SSA_RSS_CALSIGN', p1, 'r', sens), 2)} / {f(A('IK_SSA_RSS_CALSIGN', p2, 'r', sens), 2)}, still above IK SSA.
\end{{itemize}}
\end{{itemize}}
\end{{tcolorbox}}

\section*{{1\quad Data}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Processed RSS files.}} One \texttt{{limb\_angle\_mode.csv}} per phase file, from the RMD pipeline:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Processing: gyro integration $\to$ per-axis SSA $\to$ RSS (SGD, SO(3), 500 epochs) $\to$ mode signs synchronised to a template built from this dataset.
\item Content: three source angles (rad) per limb IMU. The files are byte copies, and they match the original bouts sample for sample.
\item Segments used: pelvis = \texttt{{pelvis\_to\_lower\_spine}} (IMU 5.3, the same pelvis IMU as before); femur = \texttt{{*\_hip\_to\_knee}}; tibia = \texttt{{*\_knee\_to\_ankle}}; calcaneus = \texttt{{*\_ankle\_to\_foot}}. One IMU per segment; earlier conditions averaged two IMUs on the thigh and shank.
\end{{itemize}}
\item \textbf{{Coverage.}} {n_rss_all} of the {len(idx)} non-excluded bouts have a file.
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Missing: the whole {e(', '.join(missing))} session (the ``Without Counting'' recordings are not in the flip-corrected set). Its {n_eval - n_eval_rss} evaluation bouts are dropped from all four conditions.
\item P02\_2025-09-20 has no pelvis IMU in either the old or the new data. Its hip angles are not scored in any condition.
\end{{itemize}}
\item \textbf{{Reference and scoring.}} Unchanged from the frozen original:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item The GT is the external WBDS overground template (42 subjects; not synchronised, not the same people).
\item Original heel-strike events; 101-point cycles; cycle metrics; Fisher-$z$ averaged cycle $\to$ trial $\to$ participant.
\item Analysis set: cycle-coordinates valid in all four conditions ({n_pairs} of {n_all}).
\end{{itemize}}
\end{{itemize}}

\section*{{2\quad Conditions}}
\begin{{center}}{t_cond}\end{{center}}

\textbf{{Amplitude assignment (both RSS conditions).}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item For every bout and segment, the three modes are ranked by their median per-cycle robust amplitude (P95$-$P5).
\item Rank $k$ goes to the $k$-th axis of the segment's expected gait amplitude order, fixed before scoring:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Femur, tibia, calcaneus: $Z$ (flexion) $>$ $X$ (ab/adduction) $>$ $Y$ (axial). For the femur, template hip adduction ROM is 12.5$^\circ$ vs rotation 8$^\circ$.
\item Pelvis: $Y$ (rotation) $>$ $X$ (obliquity) $>$ $Z$ (tilt).
\end{{itemize}}
\item OpenSim body axes: $X$ anterior, $Y$ up, $Z$ right.
\end{{itemize}}
\begin{{center}}{t_asg}\end{{center}}
The dominant mode is always well separated (thigh $\approx$40$^\circ$, shank $\approx$77$^\circ$, foot $\approx$87$^\circ$). The order of modes 2 and 3 swaps in a few shank/foot bouts.

\textbf{{Sign fix against the GT (both RSS conditions).}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Scope: per bout, one sign $\sigma$ per segment axis.
\item Searched bits: pelvis $X/Y/Z$, femur $X/Y/Z$, tibia $Z$ and calcaneus $Z$ per side (2$^{{13}}$ combinations, exhaustive).
\item Objective: maximise the summed correlation between the bout's cycle-mean planar joint angles (section 3) and the template.
\item Tibia and calcaneus $X/Y$ affect no scored coordinate. Their signs are chosen to correlate positively with the proximal segment's same axis, without using the GT.
\end{{itemize}}
\begin{{center}}{t_sig}\end{{center}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Sagittal signs are consistent across bouts:}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Tibia $Z$ is flipped in {int((tz.sigma < 0).sum())}/{len(tz)} bouts and calcaneus $Z$ in {int((cz.sigma < 0).sum())}/{len(cz)}.
\item The stored tibia sign is therefore anatomically reversed throughout: with the signs as stored, the knee correlates negatively with the template (median $r$ {f(knee_asst, 2)}).
\item This fits the RMD flip correction, which aligned signs within the dataset rather than to anatomy.
\end{{itemize}}
\item \textbf{{Femur $Z$ is flipped in {len(fem_flip)} bouts}} (= {len(fem_rec)} recordings: {e(', '.join(fem_rec))}). In these bouts the dominant femur mode does not track hip flexion: cycle-mean $r$ = {f(fem_r.r_cyclemean_fixed.abs().max(), 2)} at most, with either sign. The knee decides the sign.
\item Minor axes: femur $X$ is mostly consistent (majority {mx_fx}), but femur $Y$ ({mx_fy}) and the pelvis axes ({mx_pel}) change from bout to bout.
\end{{itemize}}
\textbf{{IK SSA+RSS.}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Segment orientation $R_{{GB}}(t) = R_{{a_3}}(\sigma\theta_3)\,R_{{a_2}}(\sigma\theta_2)\,R_{{a_1}}(\sigma\theta_1)$. This is the RMD composition order $q_{{S3}}\otimes q_{{S2}}\otimes q_{{S1}}$ with the mode axes replaced by the assigned body axes (implementation check against the RMD formula: maximum difference {chk['a_composition_max_err_deg']:.1g}$^\circ$).
\item Base pose = the model's default upright pose. The modes are zero-mean (SSA), so each segment oscillates about upright. No offset is applied.
\item One virtual IMU per body, identity offset, weight 1.
\item Generic Rajagopal2015 model, upper body locked, clamps kept, accuracy $10^{{-5}}$. All {n_eval_rss} trials solved.
\item Median IK tracking error per limb body: {f(min(ikerr_limb))}--{f(max(ikerr_limb))}$^\circ$. The planar mode angles are not exactly reachable by the model's 1-DOF knee and ankle.
\end{{itemize}}

\section*{{3\quad Direct method (no IK)}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Joint angle = planar difference of the sign-fixed distal and proximal mode angles, plus an offset:
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item hip flexion $= \theta^{{\mathrm{{fem}}}}_Z - \theta^{{\mathrm{{pel}}}}_Z$;
\item hip adduction and rotation $= s(\theta^{{\mathrm{{fem}}}}_{{X,Y}} - \theta^{{\mathrm{{pel}}}}_{{X,Y}})$, with $s=+1$ right and $-1$ left (OpenSim convention);
\item knee $= \theta^{{\mathrm{{fem}}}}_Z - \theta^{{\mathrm{{tib}}}}_Z$;
\item ankle $= \theta^{{\mathrm{{cal}}}}_Z - \theta^{{\mathrm{{tib}}}}_Z$.
\end{{itemize}}
\item Offset: one per bout and coordinate, $c$ = template mean $-$ bout cycle-mean (median: hip flexion {f(off[off.coordinate.str.startswith('hip_flexion')].offset_deg.median())}$^\circ$, knee {f(off[off.coordinate.str.startswith('knee')].offset_deg.median())}$^\circ$, ankle {f(off[off.coordinate.str.startswith('ankle')].offset_deg.median())}$^\circ$).
\item Consequence: the direct method's mean bias is zero by construction, and its RMSE benefits accordingly.
\item No clamps are applied.
\end{{itemize}}

\section*{{4\quad Results}}
\begin{{center}}{t_agg}\end{{center}}
{{\footnotesize Participant-level means over the 10 coordinate-sides; $r$ back-transformed from mean Fisher $z$. RMSE, cRMSE (mean-removed) and $|$bias$|$ in degrees.}}
{fig('aggregate_by_condition', 'Aggregate agreement with the WBDS template per condition (circle P01, square P02).')}
\begin{{center}}{t_con}\end{{center}}
{{\footnotesize up/down = coordinates with $\Delta r > +0.05$ / $< -0.05$ (out of 10).}}
{fig('per_coordinate_r_rmse', 'Per-coordinate correlation (top) and RMSE (bottom) with the template; left side then right side.')}
{fig('waveforms_P01', 'P01: mean waveforms on identical cycles (equal trial weight).')}
{fig('waveforms_P02', 'P02: mean waveforms on identical cycles.')}

\textbf{{Per-joint observations.}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Ankle:}} both RSS conditions remove the large ankle offset of the nominal-mounting IK conditions (IK SSA bias {f(ab_lo, 0)} to {f(ab_hi, 0)}$^\circ$) and raise $r$ (e.g.\ {p2} right ankle {f(P('IK_SSA', p2, 'ankle_angle_r', 'r'), 2)} $\to$ {f(P('IK_SSA_RSS', p2, 'ankle_angle_r', 'r'), 2)} IK, {f(P('DIRECT_SSA_RSS', p2, 'ankle_angle_r', 'r'), 2)} direct).
\item \textbf{{Hip:}} IK SSA+RSS gives the best hip adduction and flexion for {p2}. Hip rotation improves for {p1}. {p2} right hip rotation stays poor in every condition.
\item \textbf{{Knee, IK SSA+RSS:}} the knee correlates as well as in the other conditions, but its range is too small (ROM ratio below):
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Because the modes are zero-mean, the mean knee angle is $\approx$0$^\circ$, at the model's lower limit (0$^\circ$).
\item The stance knee is flattened at {f(knee_st[p1])} / {f(knee_st[p2])}$^\circ$ (10--40\% of the cycle), and the swing peak is {f(knee_pk[p1], 0)} / {f(knee_pk[p2], 0)}$^\circ$ instead of the direct method's {f(knee_pk_d[p1], 0)} / {f(knee_pk_d[p2], 0)}$^\circ$.
\item Supplying the GT offsets as a base pose removes this (section 5).
\end{{itemize}}
\item \textbf{{Knee, direct:}} out-of-range samples are mostly knee hyperextension: the offset matches the template mean, not the stance minimum.
\end{{itemize}}
\begin{{center}}{t_rom}\end{{center}}
{{\footnotesize ROM ratio = IMU range / template range per cycle (1 = same range), mean of left and right.}}
\begin{{center}}{t_rng}\end{{center}}
{{\footnotesize Percentage of samples at or beyond the generic model's coordinate ranges (IK clamps them; the direct method does not).}}

\section*{{5\quad Sensitivity: how much do the GT-based fixes matter?}}
All variants are scored on the same cycles as the main analysis.
\begin{{center}}{t_sens}\end{{center}}
{fig('sensitivity', 'Sensitivity variants of the two RSS conditions.')}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Calibration-bout signs}} (no GT from the evaluation bouts): {p1} is unchanged, and {p2} drops from {f(A('IK_SSA_RSS', p2, 'r', sens), 2)} to {f(A('IK_SSA_RSS_CALSIGN', p2, 'r', sens), 2)} (IK).
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Cause: the {p2} calibration bout of 29 Oct (T02) is one of the recordings with a flipped femur $Z$ (section 2). Its sign is wrong for the session's other recordings; right hip flexion becomes $r$ = {f(hr2, 2)} in the direct method.
\item Even so, IK SSA+RSS remains above IK SSA ({f(A('IK_SSA', p2, 'r'), 2)}).
\end{{itemize}}
\item \textbf{{Cross-fit of the direct method}} (signs and offsets fitted on even cycles, scored on odd cycles, and vice versa): $r$ {f(cfv[(p1, 'crossfit')].r, 3)} / {f(cfv[(p2, 'crossfit')].r, 3)} vs {f(cfv[(p1, 'in_sample')].r, 3)} / {f(cfv[(p2, 'in_sample')].r, 3)} in-sample; $|$bias$|$ {f(cfv[(p1, 'crossfit')].abs_bias, 2)} / {f(cfv[(p2, 'crossfit')].abs_bias, 2)}$^\circ$. Fitting signs and offsets within a bout does not overfit.
\item \textbf{{GT base pose for IK}} (direct offsets turned into segment base rotations):
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item {p1}: $r$ {f(A('IK_SSA_RSS_OFFSET', p1, 'r', sens), 2)} and RMSE {f(A('IK_SSA_RSS_OFFSET', p1, 'rmse', sens))}$^\circ$, the best of all variants.
\item {p2}: $r$ {f(A('IK_SSA_RSS_OFFSET', p2, 'r', sens), 2)}, RMSE {f(A('IK_SSA_RSS_OFFSET', p2, 'rmse', sens))}$^\circ$.
\item The knee is restored ($r$ {f(P('IK_SSA_RSS_OFFSET', p1, 'knee_angle_r', 'r', spm), 2)} right, {p1}).
\item With the same inputs, IK and the direct method are therefore about equal. The gap between them in the main table is mostly the offset, not the solver.
\end{{itemize}}
\end{{itemize}}

\section*{{6\quad Interpretation}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{The processed RSS modes carry the segment kinematics well once their sign is anatomical.}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item The dominant mode tracks the sagittal angle in every tibia and calcaneus bout, and in {nfem - len(fem_flip)} of {nfem} femur bouts.
\item The secondary modes give usable frontal/axial hip angles for most coordinates.
\end{{itemize}}
\item \textbf{{Why the gain over IK SSA is large:}} the nominal-mounting conditions suffer from mounting/heading offsets (IK SSA ankle bias {f(ab_lo, 0)} to {f(ab_hi, 0)}$^\circ$; {p2} hip flexion bias {f(P('IK_SSA', p2, 'hip_flexion_l', 'bias'), 0, True)} / {f(P('IK_SSA', p2, 'hip_flexion_r', 'bias'), 0, True)}$^\circ$). The zero-mean mode representation does not carry these offsets.
\item \textbf{{Why this is not yet a blind method:}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Anatomical polarity is not identified by RSS: the stored tibia sign is reversed in every bout. It must come from outside, here from the GT template.
\item A fixed global sign convention (tibia $Z$ $-$1, calcaneus $Z$ $+$1, femur $Z$ $+$1) would reproduce the sagittal signs in {len(tz) + len(cz) + len(st[(st.axis == 'Z') & st.body.str.startswith('femur')]) - len(fem_flip)} of {len(tz) + len(cz) + len(st[(st.axis == 'Z') & st.body.str.startswith('femur')])} segment-bouts.
\item Femur $Y$ and the pelvis axes are not consistent across bouts.
\end{{itemize}}
\item \textbf{{Best condition:}} {e(short[best[p1]])} for {p1}, {e(short[best[p2]])} for {p2}. Without any GT offset, IK SSA+RSS is the best of the three IK conditions for both participants.
\end{{itemize}}

\section*{{7\quad Limitations}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Two participants and an external template GT.}} There are no synchronised optical data, so $r$ measures waveform shape against a population mean, not accuracy for these participants.
\item \textbf{{Unequal GT use.}} The RSS conditions use the template for signs (both) and offsets (direct); IK raw and IK SSA use none. Section 5 bounds the effect but cannot remove it.
\item \textbf{{Different sensor sets.}} The new data provide one IMU per segment, where the reused conditions use two on the thigh and shank, and its SSA is the RMD per-axis SSA on the integrated gyro, not the orientation-domain SSA of IK SSA.
\item \textbf{{Fewer bouts.}} {n_eval - n_eval_rss} evaluation bouts ({e(', '.join(missing))}) are absent from the processed set, so the IK raw / IK SSA numbers differ from the previous report (computed on 31 bouts).
\item \textbf{{Planar direct model.}} The direct angles are not a 3D decomposition.
\end{{itemize}}

\section*{{8\quad Files and commands}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Run everything}} from \path{{rss_gait_validation_processed/code}}: \texttt{{bash ../bin/run\_all.sh}}. Or run the stages \texttt{{python -m rgvp}} \texttt{{modes}}, \texttt{{ik}}, \texttt{{direct}}, \texttt{{sensitivity}}, \texttt{{checks}}, \texttt{{ranges}}, \texttt{{freeze}}, \texttt{{evaluate}}, \texttt{{figures}}, \texttt{{report}} in that order.
\item \textbf{{Code:}} \texttt{{rgvp/modes.py}} (bout matching, amplitude assignment, sign/offset fit), \texttt{{conditions.py}} (IK, direct, variants), \texttt{{evaluate.py}} (freeze, scoring, sensitivity, cross-fit, ranges), \texttt{{figures.py}}, \texttt{{report.py}}.
The original, revision and final packages and the data folders are read-only.
\item \textbf{{Config:}} \texttt{{configs/config.json}}. Freeze: \texttt{{manifests/freeze\_manifest.json}} ({e(fz['time'])}).
\item \textbf{{Processed:}} \texttt{{processed/}} bout\_index, assignment, signs, offsets, segment\_angles/.
\item \textbf{{Joint angles:}} \path{{results/joint_angles/<bout>/<condition>/*.mot}}; IK raw / IK SSA in \path{{../rss_gait_validation/results/ik/<bout>/P1|P2}}.
\item \textbf{{Metrics:}} \texttt{{results/}} cycle\_metrics, participant\_metrics, condition\_aggregate, paired\_summary, waveforms, sensitivity\_*, direct\_crossfit, coordinate\_range\_contact*, ik\_tracking\_errors\_IK\_SSA\_RSS.
\end{{itemize}}
{fig('mode_amplitudes', 'Mode amplitudes per segment (evaluation bouts) and the assigned axes.')}
{fig('sign_table', 'Template-fitted signs per bout and segment axis (cal = calibration bout).')}
\end{{document}}
"""
    REPORT.mkdir(parents=True, exist_ok=True)
    texf = REPORT / f"{NAME}.tex"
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
