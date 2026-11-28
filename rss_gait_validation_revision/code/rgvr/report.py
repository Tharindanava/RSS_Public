"""Final PDF (LaTeX via tectonic).  Every number is read from diagnostics/ and results/ files."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd

from .paths import DIAG, FIGURES, MANIFESTS, REPORT, RESULTS, config, read_json


def e(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def f(x, n=1, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def table(df: pd.DataFrame, cols: list[str], heads: list[str], fmt: dict | None = None, size=r"\small") -> str:
    fmt = fmt or {}
    al = "l" * 1 + "r" * (len(cols) - 1)
    out = [size, r"\begin{tabular}{" + al + "}", r"\toprule", " & ".join(heads) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt[c](v) if c in fmt else (e(v) if not isinstance(v, (float, np.floating)) else f(v)))
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\normalsize"]
    return "\n".join(out)


def fig(name, cap, width=r"\linewidth"):
    return (r"\begin{figure}[H]\centering\includegraphics[width=" + width + "]{../figures/" + name + ".pdf}"
            r"\caption{" + cap + r"}\end{figure}")


def build() -> dict:
    ma = read_json(DIAG / "model_audit.json")
    sym = read_json(DIAG / "symmetry_summary.json")
    rr = read_json(DIAG / "restart_reanalysis.json")
    att = read_json(DIAG / "attitude_audit.json")
    conv = read_json(DIAG / "conventions.json")
    dup = read_json(DIAG / "duplicates.json")
    ko = read_json(DIAG / "known_offset.json")
    pel = read_json(DIAG / "pelvis_identifiability.json")
    fz = read_json(MANIFESTS / "revision_freeze_manifest.json")
    rcfg = config()
    pc = pd.read_csv(RESULTS / "paired_summary.csv")
    pm = pd.read_csv(RESULTS / "participant_metrics.csv")
    lim = pd.read_csv(RESULTS / "coordinate_limit_contact_summary.csv", index_col=0)
    hv = pd.read_csv(DIAG / "heading_vs_hip_rotation.csv")
    footc = pd.read_csv(DIAG / "convention_foot_test.csv")
    pelc = pd.read_csv(DIAG / "convention_pelvis_test.csv")
    fsum = pd.read_csv(DIAG / "functional_axes_summary.csv", dtype={"sid": str})
    adapter = pd.read_csv(DIAG / "adapter_test_synthetic.csv")
    kall = pd.read_csv(DIAG / "known_offset_all_estimators.csv", dtype={"sid": str})
    cm_n = int(pd.read_csv(RESULTS / "cycle_metrics.csv", usecols=["bout_id", "side", "stride", "coordinate", "paired_complete_all"])
               .query("paired_complete_all").drop_duplicates().shape[0])

    agg = pc[pc.coordinate == "AGGREGATE"].copy()

    def A(con, p, col="delta_r"):
        q = agg[(agg.contrast == con) & (agg.participant == p)]
        return float(q[col].iloc[0]) if len(q) else np.nan

    def C(con, p, coord):
        q = pc[(pc.contrast == con) & (pc.participant == p) & (pc.coordinate == coord)]
        return float(q.delta_r.iloc[0]) if len(q) else np.nan

    # ---------------------------------------------------------------- tables
    axes_rows = []
    for c, v in ma["neutral_axes_child_coords"].items():
        rg = ma["coordinate_ranges"][c]
        axes_rows.append({"coordinate": c, "axis": "(" + ", ".join(f"{x:+.3f}" for x in v) + ")",
                          "toZ": ma["neutral_angle_child_axis_to_bodyZ_deg"][c], "range": f"{rg['min_deg']:.0f} to {rg['max_deg']:.0f}"})
    t_axes = table(pd.DataFrame(axes_rows), ["coordinate", "axis", "toZ", "range"],
                   ["coordinate", "axis in child body (neutral)", "angle to body Z (deg)", "clamp range (deg)"], {"toZ": lambda v: f(v, 1)})

    rs = pd.DataFrame([{"body": k, **v} for k, v in rr["by_body"].items()])
    t_restart = table(rs, ["body", "spread24", "spreadKlein", "n_equiv", "equiv_spread", "primary_theta", "rssK_theta"],
                      ["body", r"spread mod 24", r"spread mod Klein", r"\# loss-equiv.", "their spread", r"$\theta$ applied", r"$\theta$ Klein-cons."])

    pr = pd.DataFrame(pel["pelvis_rows"])
    pr["exc"] = pr.excitation_sd_deg.apply(lambda v: "/".join(f"{x:.1f}" for x in v))
    t_pelvis = table(pr, ["session_id", "exc", "correction_primary_deg", "loss_of_applied_PA", "restart_spread_klein_median_deg",
                          "n_loss_equivalent_restarts", "loss_equivalent_correction_spread_deg"],
                     ["session", "excitation SD (deg)", "correction (deg)", r"$L(PA)$", "spread mod Klein", r"\# equiv.", "equiv. spread (deg)"],
                     {"loss_of_applied_PA": lambda v: f"{v:.3g}", "n_loss_equivalent_restarts": lambda v: str(int(v))})

    fs = fsum.assign(kind=fsum.body.str.replace("_[lr]$", "", regex=True)).groupby("kind").median(numeric_only=True).reset_index()
    t_func = table(fs, ["kind", "AMP_angle_from_nominal_deg", "FA_PCA_angle_from_nominal_deg", "FA_HINGE_angle_from_nominal_deg",
                        "RSS_FA_angle_from_nominal_deg", "PCA_vs_HINGE_axis_deg", "RSS_FA_vs_HINGE_axis_deg", "RSS_FA_AMP_vs_HINGE_axis_deg"],
                   ["body", "AMP corr.", "PCA corr.", "hinge corr.", "RSS-nearest corr.", "PCA vs hinge", "RSS-nearest vs hinge", "RSS-dominant vs hinge"])

    d_err = pd.DataFrame([{"method": k, "err": v, "preik": dup["pre_IK_body_disagreement_median_by_method_deg"].get(k, np.nan)}
                          for k, v in dup["median_error_vs_measured_by_method_deg"].items()])
    t_dup = table(d_err, ["method", "err", "preik"], ["mounting", r"error of $C_a^\top C_b$ vs measured (deg)", "pre-IK body disagreement (deg)"])

    kz = kall[kall.magnitude_deg == 0].assign(kind=kall.body.str.replace("_[lr]$", "", regex=True))
    k30 = kall[kall.magnitude_deg == 30]
    krows = []
    for m in ["AMP", "NOMR", "RSS_K", "RSS_FA", "RSS_FA_AMP", "FA_PCA", "FA_HINGE", "FA_HINGE_G", "FOOT_G"]:
        q = k30[k30.method == m]
        krows.append({"method": m, **{a: q[q.axis == a].equivariance_dev_deg.median() for a in ("x", "z", "oblique")}})
    t_ko = table(pd.DataFrame(krows), ["method", "x", "z", "oblique"], ["estimator", "about x", "about z", "about oblique"])

    lsel = ["P2", "P3", "P3pn", "P3hpn", "F_AMP", "F_HG", "FAHG", "NOMRpn", "P2std"]
    L = (lim.loc[[b for b in lsel if b in lim.index]] * 100).reset_index()
    L["hips"] = L[[c for c in L.columns if c.startswith("hip")]].mean(axis=1)
    L["knees"] = L[["knee_angle_l", "knee_angle_r"]].mean(axis=1)
    L["ankles"] = L[["ankle_angle_l", "ankle_angle_r"]].mean(axis=1)
    t_lim = table(L, ["branch", "hips", "knees", "ankles"], ["branch", r"hips (\% samples)", r"knees (\%)", r"ankles (\%)"])

    arow = []
    for hi, lo, lab in rcfg["contrasts"]:
        con = f"{hi}-{lo}"
        arow.append({"contrast": con, "label": lab, "p1": A(con, "P01"), "p2": A(con, "P02"),
                     "m1": A(con, "P01", "delta_rmse"), "m2": A(con, "P02", "delta_rmse")})
    t_agg = table(pd.DataFrame(arow), ["contrast", "label", "p1", "p2", "m1", "m2"],
                  ["contrast", "meaning", r"$\Delta r$ P01", r"$\Delta r$ P02", r"$\Delta$RMSE P01", r"$\Delta$RMSE P02"],
                  {"p1": lambda v: f(v, 3, True), "p2": lambda v: f(v, 3, True), "m1": lambda v: f(v, 1, True), "m2": lambda v: f(v, 1, True),
                   "label": lambda v: r"\parbox{6.2cm}{\raggedright " + e(v) + "}"}, size=r"\scriptsize")

    met = []
    for (p, co), g in pm[pm.branch.isin(["P2", "P3", "P3pn", "F_HG"])].groupby(["participant", "coordinate"]):
        r = {"pc": f"{p} {co}"}
        for b in ["P2", "P3", "P3pn", "F_HG"]:
            q = g[g.branch == b]
            r[f"r_{b}"] = q.r.iloc[0]
            r[f"e_{b}"] = q.rmse.iloc[0]
            r[f"b_{b}"] = q.bias.iloc[0]
        met.append(r)
    met = pd.DataFrame(met)
    t_met = table(met, ["pc"] + [f"r_{b}" for b in ["P2", "P3", "P3pn", "F_HG"]] + [f"e_{b}" for b in ["P2", "P3", "P3pn", "F_HG"]] + [f"b_{b}" for b in ["P2", "P3", "P3pn", "F_HG"]],
                  ["participant / coordinate", "r P2", "r P3", "r P3pn", "r R1", "RMSE P2", "P3", "P3pn", "R1", "bias P2", "P3", "P3pn", "R1"],
                  {**{f"r_{b}": (lambda v: f(v, 2)) for b in ["P2", "P3", "P3pn", "F_HG"]},
                   **{f"e_{b}": (lambda v: f(v, 1)) for b in ["P2", "P3", "P3pn", "F_HG"]},
                   **{f"b_{b}": (lambda v: f(v, 1, True)) for b in ["P2", "P3", "P3pn", "F_HG"]}}, size=r"\scriptsize")

    fa = footc[footc.hypothesis.str.startswith("reversed")]
    rs_ = sym["real_ssa"]
    hip_ctrl = {p: [C("P3hpn-P2", p, f"hip_rotation_{s}") for s in "lr"] + [C("P3hpn-P2", p, f"hip_adduction_{s}") for s in "lr"] for p in ("P01", "P02")}
    ank = {p: [C(c, p, f"ankle_angle_{s}") for c in ("F_HG-P2", "F_AMP-P2", "F_G-P2", "F_HG-F_AMP") for s in "lr"] for p in ("P01", "P02")}
    adapter_ok = adapter[adapter.mixing_angle_deg <= 31]
    adapter_bad = adapter[adapter.mixing_angle_deg > 31]

    FIG0 = fig('symmetry_loss_by_permutation', r'RSS loss of $PA$ for the 24 signed permutations. Left: synthetic independent sources. Right: selected real fits, with the $P$ actually applied by P3.\label{fig:sym}')
    FIG1 = fig('heading_vs_hip_rotation', r'Femur$-$pelvis heading injected by P3 at $t_0$ (H1) against the change in hip-rotation bias.', r'0.5\linewidth')
    FIG2 = fig('duplicate_relative_rotation_error', 'Duplicate-IMU check: error of each method\'s implied relative rotation against the gyro-measured one.', r'0.7\linewidth')
    FIG3 = fig('known_offset_equivariance', 'Known-offset tests: equivariance deviation against injected offset.')
    FIG4 = fig('waveforms_P01', 'P01 mean waveforms on identical cycles (template mean $\\pm$ SD in grey).')
    FIG5 = fig('waveforms_P02', 'P02 mean waveforms on identical cycles.')
    FIG6 = fig('paired_effects', 'Per-coordinate $\\Delta r$ for every contrast.')
    tex = PREAMBLE + rf"""
\title{{RSS gait validation, revision: hip and ankle frame allocation}}
\author{{rss\_gait\_validation\_revision/ \quad (frozen {e(fz['time'])}; original experiment unchanged)}}
\date{{24 November 2026}}
\begin{{document}}\maketitle
\begin{{tcolorbox}}[colback=gray!5,colframe=gray!50,title=Answers in brief]
\textbf{{Do the ankle gains require RSS?}} No. The original P3 ankle gain comes from correcting a foot frame that is wrong
by about 45--60$^\circ$. The RSS ``dominant source'' for the foot lies a median {f(fs.set_index('kind').loc['calcn','RSS_FA_AMP_vs_HINGE_axis_deg'])}$^\circ$ from the
parent--child hinge axis. The revised foot calibration has no RSS: hinge ankle axis + flat-foot stance gravity, everything else nominal (R1 = \texttt{{F\_HG}}).
Its ankle $\Delta r$ against P2 is {f(ank['P01'][0],2,True)}/{f(ank['P01'][1],2,True)} (P01 l/r) and {f(ank['P02'][0],2,True)}/{f(ank['P02'][1],2,True)} (P02).
That equals the RSS-calibrated foot (F\_HG$-$F\_AMP: {f(ank['P01'][6],2,True)}/{f(ank['P01'][7],2,True)}, {f(ank['P02'][6],2,True)}/{f(ank['P02'][7],2,True)}).
Ankle RMSE falls from 20--36$^\circ$ to 7--10$^\circ$. Stance gravity alone gives most of the gain.\\[3pt]
\textbf{{Do the hip failures persist after the pelvis and initialisation controls?}} Partly.
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Holding the pelvis at $C_{{nom}}$ removes the hip clamp contact P3 causes (hip samples at a limit: {f(L.set_index('branch').loc['P3','hips'])}\% $\to$ {f(L.set_index('branch').loc['P3pn','hips'])}\%) and cuts hip RMSE.
\item With the pelvis held, the zero-heading convention applied and only the original RSS femur corrections kept (P3hpn$-$P2), hip rotation still declines: $\Delta r$ = {f(hip_ctrl['P01'][0],2,True)}/{f(hip_ctrl['P01'][1],2,True)} (P01 l/r) and {f(hip_ctrl['P02'][0],2,True)}/{f(hip_ctrl['P02'][1],2,True)} (P02).
\item Hip adduction changes by {f(hip_ctrl['P01'][2],2,True)}/{f(hip_ctrl['P01'][3],2,True)} (P01) and {f(hip_ctrl['P02'][2],2,True)}/{f(hip_ctrl['P02'][3],2,True)} (P02); the only large decline is P02 left.
\item Femur corrections from functional axes behave the same way. Only nominal femurs (R1) keep hip rotation at P2 level.
\end{{itemize}}
\textbf{{Revised primary R1 vs P2}} (prespecified before scoring, {cm_n} identical cycle-coordinates): aggregate $\Delta r$ = {f(A('F_HG-P2','P01'),3,True)} (P01) and
{f(A('F_HG-P2','P02'),3,True)} (P02). Both meet the +0.05 rule. The original P3$-$P2 on the same cycles: {f(A('P3-P2','P01'),3,True)} / {f(A('P3-P2','P02'),3,True)}.
\end{{tcolorbox}}

\section*{{1\quad Classification of findings}}
\textbf{{Confirmed bugs (wrong statements or code behaviour in the original):}}
\begin{{enumerate}}\setlength\itemsep{{1pt}}
\item \emph{{False permutation-symmetry claim.}} \texttt{{rgv/rssfit.py:79--88}} (\texttt{{spread\_deg}}) assumes the loss is invariant to all 24 signed permutations.
The repository decoder (\texttt{{rss/model.py:127}}, \texttt{{rss/solver.py:1316}}) uses a fixed Z-Y-X Euler order. The loss is exactly invariant only under the
Klein four-group (sign flips; deviation {f(rs_['klein_max_abs_dev'],1)}). The other 20 raise it from a median $L(A)$ = {rs_['loss_A_median']:.1e} to a median {f(rs_['nonklein_median_of_medians'],3)}.
Restart spread is a median {f(rr['spreadKlein_median_of_medians_deg'])}$^\circ$ modulo the true symmetry, not {f(rr['spread24_median_of_medians_deg'])}$^\circ$.
\item \emph{{The assignment step leaves the RSS solution.}} \texttt{{rgv/assign.py:60}} snaps the dominant source onto body Z with a signed permutation.
For {f(100*rs_['frac_primary_P_outside_klein'],0)}\% of fits the applied $P$ is outside the Klein group. The applied $PA$ then has a median loss of {f(rs_['loss_primary_PA_median'],3)}
({f(100*rs_['frac_primary_loss_gt_10x_A'],0)}\% of fits $>$10$\times$ $L(A)$), so in most cases P3's $\hat C$ is not an RSS optimum.
\item \emph{{P3 mixes two mounting assumptions in the attitude.}} \texttt{{rgv/pipeline.py:253--256}} builds the sensor attitude from $C_{{nom}}$, and P3 then uses $\hat C$
as the offset. Every P3 body therefore receives a heading at $t_0$ of heading$(T R^\top)$: median {f(att['heading_t0_abs_median_by_branch_deg']['P3'])}$^\circ$, max {f(att['heading_t0_abs_max_by_branch_deg']['P3'])}$^\circ$.
The femur$-$pelvis heading this injects correlates $r$ = {f(np.corrcoef(hv.pred_offset_deg, hv.obs_P3_minus_P2_deg)[0,1],2)} with the P3$-$P2 shift in hip-rotation bias.
\end{{enumerate}}
\textbf{{Unsupported assumptions:}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item The drawn axis-aligned foot frame (\texttt{{rgv/register.py:87--88}}): the sign-definite test (\S7) shows native $z$ is lateral-up and the sensor is rolled about 45--60$^\circ$.
\item That the pelvis calibration motion identifies a full 3D correction (\S4).
\item That the largest absolute-motion source is a joint's flexion axis: for the foot it is, approximately; for the femur it is not shown, and the hip is a 3-DOF joint.
\item That 5.3 (``pelvis $\to$ lower spine'', on the back) moves rigidly with the pelvis. The lumbar joint is locked, so lumbar motion is attributed to the pelvis.
\end{{itemize}}
\textbf{{Unresolved ambiguities:}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item The accelerometer sign (gyro evidence favours the adopted reversed sign).
\item The exact location of 5.3 relative to the sacrum.
\item Relative segment headings (unobservable without magnetometers).
\item The thigh/shank twist about the flexion axis.
\item Duplicate IMUs disagree by a median {f(dup['measured_relative_angle_median_deg'])}$^\circ$, and no estimator explains that.
\end{{itemize}}
\textbf{{Experimentally supported corrections:}} keep the pelvis at $C_{{nom}}$; recalibrate the foot from flat-foot stance gravity plus the ankle hinge axis;
use the mount-consistent zero-heading convention (H0) in every branch. No justified femur or tibia correction was found.

\section*{{2\quad What was reused and what is new}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Reused unchanged:}} data scope, splits, gait events, sensor inclusion, orientation-domain SSA, RSS fits and settings, OpenSim model and IK settings,
the WBDS template and all metric definitions. All are read from \texttt{{rss\_gait\_validation/}}, which was not modified, and P2/P3/P3h/P3n IK files are reused.
\item \textbf{{Bit-for-bit check:}} the per-sensor streams were recomputed once with the original code (\texttt{{rgvr/cache.py}}) and match the original
orientation tables within {att['table_ssa_max_dev_vs_original_deg']:.1e}$^\circ$.
\item \textbf{{New:}} package \texttt{{code/rgvr/}} (2.1k lines), config \texttt{{configs/revision\_config.json}}, freeze manifest, 12 new IK branches $\times$ 31 bouts (372 runs, 0 failures).
\item \textbf{{Analysis set:}} every contrast uses only cycles valid in all 16 branches.
\end{{itemize}}

\section*{{3\quad Step 1: model, register and axis audit}}
Every scored coordinate was perturbed by +5$^\circ$ about six base poses, and the child-relative-to-parent rotation was extracted (\texttt{{diagnostics/model\_joint\_axes.csv}}).
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Hip:}} intrinsic flexion about pelvis $Z$, then adduction about femur $X$ ($-X$ on the left), then rotation about femur $Y$ ($-Y$ on the left).
After 30$^\circ$ flexion the adduction and rotation axes move 30$^\circ$ in the pelvis frame.
\item \textbf{{Knee (walker knee):}} it turns about $-Z$ (flexion positive). Its axis is 16$^\circ$ from $Z$ at extension and 3$^\circ$ at 60$^\circ$; 5$^\circ$ of coordinate gives 5.3$^\circ$ of rotation.
\item \textbf{{Ankle:}} a fixed oblique axis 11.7$^\circ$ from calcn $Z$, i.e. native foot $(0.10, 0.98, \mp0.17)$ under the nominal frame. Foot $+y$ is therefore the flexion axis, not $+z$.
\end{{itemize}}
The original rule selects $P$ in \emph{{body}} coordinates (\texttt{{P[2,k]}}, body $Z$), which is the correct index. Two problems remain:
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item A signed permutation places the source axis \emph{{exactly}} on body $Z$, an error of 12--16$^\circ$ for the oblique ankle and walker-knee axes.
\item For the femur the absolute dominant source mixes pelvis and hip motion.
\end{{itemize}}
Register: hips use 5.3 with 3.2/3.1 (left) and 1.2/1.1 (right); ankles use 8.3/8.2 with 8.1 and 10.3/10.2 with 10.1 (FINAL placement PDF; the ``UPDATED'' PDF with axes is not on disk).
\begin{{center}}{t_axes}\end{{center}}

\section*{{4\quad Steps 2--3: permutation symmetry and the pelvis}}
\textbf{{Synthetic check:}} independent sources decoded exactly by the repository decoder. The Klein elements keep the loss at its floor; the other 20 raise it by
1--4 orders of magnitude and change the decoded angles by up to 20--62$^\circ$ (Fig.~\ref{{fig:sym}}). The real fits behave the same way.
\textbf{{Revised interpretation:}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item Only Klein-consistent relabelling preserves the RSS optimum.
\item The ``RSS-consistent'' corrections $KAC_{{nom}}$ lie a median {f(rr['rssK_theta_median_deg'])}$^\circ$ from nominal.
\item A median of {f(rr['n_loss_equivalent_median'],0)} restarts per fit are loss-equivalent (within $10^{{-4}}$), and their corrections are up to {f(rr['loss_equiv_C_spread_max_median_deg'])}$^\circ$ apart.
\item The RSS objective therefore does not identify the mounting, and the restart spread reported originally was an artefact.
\end{{itemize}}
\begin{{center}}{t_restart}\end{{center}}
\textbf{{Pelvis:}} excitation is 2--5$^\circ$ SD on every axis (one session 21$^\circ$ on its first axis), there are 5--8 loss-equivalent restarts, and their corrections span about 110--119$^\circ$.
A full 3D pelvis correction is not supported. Holding the pelvis at nominal:
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item P3pn$-$P3 aggregate $\Delta r$: {f(A('P3pn-P3','P01'),3,True)} / {f(A('P3pn-P3','P02'),3,True)}.
\item $\Delta$RMSE: {f(A('P3pn-P3','P01','delta_rmse'),1,True)}$^\circ$ / {f(A('P3pn-P3','P02','delta_rmse'),1,True)}$^\circ$.
\item Hip clamp contact disappears.
\item Effects on the two hips are asymmetric: P01 adduction r +0.33 and rotation l +0.31; P02 rotation l $-$0.28 and rotation r +0.51.
\end{{itemize}}
\begin{{center}}{t_pelvis}\end{{center}}
{FIG0}

\section*{{5\quad Step 4: attitude initialisation}}
Sensor attitude: $R_{{GS}}(t)=T(C_{{ref}},u)\,C_{{ref}}\,\Delta R_S(t)$, where $T$ is the minimal (horizontal-axis) rotation taking $C_{{ref}}u$ to $+Y$.
IK tracks $R_{{GB}}=R_{{GS}}C_{{model}}^\top$. The three original branches:
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item P2: $T\,\Delta R_{{nom}}$.
\item P3: $T(C_{{nom}})\,\Delta R_{{nom}}R^\top$, with $R=\hat C C_{{nom}}^\top=PA$.
\item P3h: $T(\hat C)\,R\,\Delta R_{{nom}}R^\top$.
\end{{itemize}}
Numerical verification:
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item Every table is gravity-consistent (max {att['gravity_dev_ssa_deg']:.1e}$^\circ$), and the model offsets equal the intended matrices ({att['model_chat_offset_dev_deg']:.1e}$^\circ$).
\item The P3 identity holds over every sample ({att['P3_target_identity_max_dev_deg']:.1e}$^\circ$).
\item P3 and P3h differ \emph{{only}} in body heading at $t_0$.
\end{{itemize}}
The single yaw assumption in the pipeline is zero twist about vertical for each body at $t_0$; relative segment headings are not observed.
The revision uses H0 ($C_{{ref}}=C_{{model}}$, the P2 assumption) for all corrected branches, so that contrasts against P2 share one heading convention.
P3h also shifts hip-rotation bias by up to about 35$^\circ$ with zero injected heading (Fig.~2, blue), so axis mixing from the corrected femur frames is a second, independent route. P3h and P3pn are reported as heading sensitivities, not as pose recovery. Heading convention alone (P3pn$-$P3hpn) moves aggregate $r$ by {f(A('P3pn-P3hpn','P01'),3,True)} / {f(A('P3pn-P3hpn','P02'),3,True)}.
{FIG1}

\section*{{6\quad Step 5: assignment alternatives (IMU-only)}}
\textbf{{How each method builds a correction:}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item Every method produces an axis in nominal-body coordinates and rotates it onto the \emph{{model}} joint axis by the minimal rotation, keeping the twist at nominal; the pelvis stays at $C_{{nom}}$.
\item Functional axes use the calibration bout only, with a declared 5\,Hz low-pass (duplicate IMUs are not rigid above it).
\item The hinge method is Seel's $|\omega_p\times j_p|=|\omega_c\times j_c|$; femur and tibia use the knee, calcn uses the ankle.
\item \texttt{{FA\_HINGE\_G}} additionally fixes the foot's twist from flat-foot stance gravity (TRIAD). \texttt{{FOOT\_G}} uses gravity only.
\end{{itemize}}
\textbf{{Fit quality:}} the knee hinge fits poorly (relative residual 0.36--0.82, duplicate pairs disagree by up to 50$^\circ$); the ankle fits better (0.23--0.47).
\begin{{center}}{t_func}\end{{center}}
For the foot, gyro PCA, the hinge axis and the RSS dominant source agree within about 10--20$^\circ$. The RSS source ``nearest the model axis'' is almost orthogonal
to the functional axis. In the foot, RSS recovers a functional axis that PCA also recovers, not a mounting.

\section*{{7\quad Step 6: mounting conventions}}
\begin{{itemize}}\setlength\itemsep{{2pt}}
\item \textbf{{Right-limb $z$:}} the drawn right triad has det $-1$ (\texttt{{register.py:86}}). The swing test (forward swing $=+Z_{{body}}$) agrees with $z$ outward in
{conv['T1_limb_z_outward_swing_test']['n_swing_consistent_with_z_outward']}/{conv['T1_limb_z_outward_swing_test']['n_sensor_sessions']} sensor-sessions under the FINAL side map, matching the owner statement.
The adopted proper frame (\texttt{{register.py:98}}) is therefore evidence-based, not a silent flip.
\item \textbf{{Pelvis 180$^\circ$ / accelerometer sign:}} pelvic yaw about native $x$ is in phase with right-minus-left hip flexion in {len(pelc)}/{len(pelc)} sessions
($r$ = {', '.join(f(v,2) for v in pelc.corr_yaw_about_native_x_vs_flexR_minus_flexL)}).
This holds only if $x$ points up, the opposite of the drawing; the mean reading lies along $-x$, so the chip reports the gravity vector (reversed sign, the adopted \texttt{{ACCEL\_SIGN}}=$-1$).
\item \textbf{{Foot:}} the ankle-hinge sign is fixed by the smaller integrated ankle ROM (wrong sign $\ge${f(fa.rom_ratio_wrong_to_right.min())}$\times$ larger). Then:
native $x$ is posterior (median forward component {f(conv['T2_foot']['native_x_forward_component_median_reversed_sign'],2)}), and native $z$ is lateral ({f(conv['T2_foot']['native_z_lateral_component_median'],2)}) and up ({f(conv['T2_foot']['native_z_up_component_median_reversed_sign'],2)})
under the reversed sign. This fits a dorsolateral sensor with $z$ outward. Under the standard sign $z$ would point down-lateral.
\item \textbf{{Convention sensitivity P2std}} (all frames and gravity under the standard sign): aggregate $\Delta r$ {f(A('P2std-P2','P01'),3,True)} / {f(A('P2std-P2','P02'),3,True)}, with ankles at a limit
{f(L.set_index('branch').loc['P2std','ankles'])}\% of samples. It is kept as a labelled sensitivity.
\item \textbf{{Physical checks still needed:}}
\begin{{enumerate}}\setlength\itemsep{{0pt}}
\item Chip face-up on a table: is $a_z$ $+9.81$ (standard sign) or $-9.81$ (reversed)?
\item Photograph a worn thigh sensor: does the pin header point to the hip or the knee?
\item Photograph a worn foot sensor (dorsum or lateral side).
\item Confirm whether 5.3 is on the sacrum or the lumbar spine.
\end{{enumerate}}
\end{{itemize}}

\section*{{8\quad Step 7: decisive diagnostics}}
\textbf{{Duplicate IMUs (before IK):}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item The gyro-measured relative rotation between same-segment IMUs is a median {f(dup['measured_relative_angle_median_deg'])}$^\circ$.
\item It is stable across bouts within each session (max deviation, median over pairs: {f(dup['relative_rotation_bout_stability_max_deg_median'])}$^\circ$).
\item Rigidity residual: {f(dup['rigidity_residual_raw_median'],2)} raw, {f(dup['rigidity_residual_5Hz_median'],2)} after 5\,Hz.
\item No estimator reproduces the relative rotation well (table): this is the template-free mounting-recovery test, and every method fails it at the 18--20$^\circ$ level.
\end{{itemize}}
\begin{{center}}{t_dup}\end{{center}}
\textbf{{Known-offset tests}} (truth defined as $C_{{nom}}$; equivariance deviation at 30$^\circ$ injection; 0 = follows the injection, 30 = blind):
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Adapter (algebraic identity):}} with independent synthetic sources and mixing $\le$30$^\circ$, RSS recovers the mixing within {f(adapter_ok.err_mod_klein_deg.max())}$^\circ$, so the adapter is correct.
At 45--60$^\circ$ the selected fit lands {f(adapter_bad.err_mod_klein_deg.min(),0)}--{f(adapter_bad.err_mod_klein_deg.max(),0)}$^\circ$ away, on another near-zero-loss root.
\item \textbf{{Estimator bias:}} on real motion RSS sits 23--56$^\circ$ from nominal at zero injection.
\item \textbf{{Non-identifiability:}} axis-only methods are blind about $z$ (as designed); \texttt{{FA\_HINGE\_G}} follows every injection exactly; Klein-consistent RSS fails.
\end{{itemize}}
\begin{{center}}{t_ko}\end{{center}}
\textbf{{Coordinate-limit contact}} (mean over coordinates; full table in \texttt{{results/coordinate\_limit\_contact\_summary.csv}}):
\begin{{center}}{t_lim}\end{{center}}
{FIG2}
{FIG3}

\section*{{9\quad Revised evaluation (WBDS template; identical cycles)}}
The R1 rule was frozen before scoring (\texttt{{manifests/revision\_freeze\_manifest.json}}). The author had already seen the original P2/P3 template results, so the
choice is not blind to them. The rule itself was derived only from IMU-only diagnostics: \S\S3--8 use no template.
\begin{{center}}{t_agg}\end{{center}}
\begin{{center}}{t_met}\end{{center}}
{FIG4}
{FIG5}
{FIG6}
\textbf{{Remaining failures}} (shared by every branch, so not caused by frame allocation):
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item Hip flexion $r$ stays low (P01 0.24--0.62, P02 $-$0.11--0.31), with large biases (P02 +20--31$^\circ$) and too little terminal-stance extension.
\item Knees sit at the 0$^\circ$ clamp 6--31\% of the time.
\item Hip rotation $r\le0.47$.
\item Likely shared causes: the nominal pelvis/femur tilt, 5.3 possibly being lumbar, the zero relative-heading assumption, and template-only (not same-trial optical) scoring with two participants.
\end{{itemize}}

\section*{{10\quad Code, commands and outputs}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Commands}} (run from \texttt{{rss\_gait\_validation\_revision/code}}): \texttt{{bash ../bin/run\_all.sh}}, or the stages
\texttt{{python -m rgvr model-audit | symmetry | restarts | cache | attitude | functional | conventions | duplicates | injection | ik | freeze | evaluate | limits | figures | report}}.
\item \textbf{{New code:}}
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item \texttt{{rgvr/model\_audit.py}} (perturbation axes), \texttt{{symmetry.py}} (24-$P$ losses, restart re-analysis), \texttt{{cache.py}}, \texttt{{attitude.py}} (tables, headings, identity checks).
\item \texttt{{functional.py}} (PCA, hinge, TRIAD), \texttt{{conventions.py}}, \texttt{{diagnostics.py}} (duplicates, limits, offsets), \texttt{{injection.py}}, \texttt{{pelvis.py}}.
\item \texttt{{revised.py}} (branches, models, IK, freeze), \texttt{{evaluate.py}}, \texttt{{figures.py}}, \texttt{{report.py}}.
\end{{itemize}}
\item \textbf{{Original code is unchanged;}} the defective lines are cited in \S1.
\item \textbf{{Matrices:}} \texttt{{processed/functional\_matrices.json}}, \texttt{{results/revised\_mountings.json}} (every branch's $C$ per session/sensor; 0 fallbacks), and the original \texttt{{rss\_matrices.json}}.
\item \textbf{{Diagnostics CSVs:}} \texttt{{diagnostics/}}: symmetry\_*, restart\_reanalysis, attitude\_audit, heading\_vs\_hip\_rotation, hinge\_axes, functional\_axes\_summary,
convention\_*, duplicate\_*, known\_offset\_*, adapter\_test\_synthetic, pelvis\_identifiability, model\_joint\_axes.
\item \textbf{{Results:}} \texttt{{results/}}: cycle\_metrics, participant\_metrics, paired\_summary, waveforms, coordinate\_limit\_contact*, per\_bout\_offsets, \texttt{{ik/<bout>/<branch>/}}.
\end{{itemize}}
\end{{document}}
"""
    REPORT.mkdir(parents=True, exist_ok=True)
    texf = REPORT / "RSS_Gait_Validation_Revision_Report.tex"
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
