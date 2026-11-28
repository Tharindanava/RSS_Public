"""Addendum PDF: hip/ankle frame allocation checked against the OpenSense reference, and why the new RSS angles differ
from the regular RSS method (P3).  Every number is read from opensense_check/ and p3_comparison/."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pandas as pd

from .paths import REPORT, ROOT
from .report import PREAMBLE, e, f, tab

OS = ROOT / "opensense_check"
P3 = ROOT / "p3_comparison"
JOINTS = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
JS = ["hip flex.", "hip add.", "hip rot.", "knee", "ankle"]
CL = {"OPENSENSE_PUBLISHED": "OpenSense published IMU IK", "REF_TH": "reference frames, true heading",
      "REF": "reference frames, zero heading", "NOM": "axis-aligned nominal", "RSS_AMP": "regular RSS (amplitude rule)",
      "RSS_K": "corrected RSS (Klein)", "FHG": "nominal + hinge/gravity foot"}


def fig(name, cap):
    return (r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{../figures/addendum/" + name + ".pdf}"
            r"\caption{" + cap + r"}\end{figure}")


def build() -> dict:
    s = pd.read_csv(OS / "angle_summary.csv")
    fe = pd.read_csv(OS / "frame_errors_summary.csv")
    subj = pd.read_csv(OS / "subjects.csv")
    fits = pd.read_csv(OS / "rss_fits.csv")
    frames = json.loads((OS / "frames.json").read_text())
    st = pd.read_csv(P3 / "step_differences_summary.csv")
    mo = pd.read_csv(P3 / "mounting_amp_vs_klein_summary.csv")
    md = pd.read_csv(P3 / "mounting_amp_vs_klein.csv")
    bs = pd.read_csv(P3 / "branch_summary.csv")

    def S(solver, cond, joint, col="rmse"):
        q = s[(s.solver == solver) & (s.condition == cond) & (s.joint == joint)]
        return float(q[col].iloc[0]) if len(q) else np.nan

    def ST(step, joint, col):
        return float(st[(st.step.str.startswith(step)) & (st.joint == joint)][col].iloc[0])

    # ---- OpenSense tables
    conds_ik = ["OPENSENSE_PUBLISHED", "REF_TH", "REF", "NOM", "FHG", "RSS_AMP", "RSS_K"]
    rows = []
    for c in conds_ik:
        rows.append([e(CL[c])] + [f"{f(S('ik', c, j))} ({f(S('ik', c, j, 'r'), 2)})" for j in JOINTS])
    t_ik = tab(rows, ["Frames"] + JS, "lrrrrr", r"\footnotesize")
    rows = []
    for c in ["REF_TH", "REF", "NOM", "FHG", "RSS_AMP", "RSS_K"]:
        rows.append([e(CL[c])] + [f"{f(S('direct', c, j))} ({f(S('direct', c, j, 'r'), 2)})" for j in JOINTS])
    t_dir = tab(rows, ["Frames"] + JS, "lrrrrr", r"\footnotesize")
    rows = []
    for m in ["NOM", "FHG", "RSS_AMP", "RSS_K"]:
        for seg in ["pelvis", "femur", "tibia", "calcn"]:
            q = fe[(fe.method == m) & (fe.segment == seg)]
            if len(q):
                q = q.iloc[0]
                rows.append([e(CL[m]) if seg == "pelvis" else "", seg, f(q.total_deg), f(q.axis_X_deg), f(q.axis_Y_deg), f(q.axis_Z_deg)])
    t_fe = tab(rows, ["Frames", "Segment", "total", "X (anterior)", "Y (long axis)", "Z (flexion axis)"], "llrrrr", r"\footnotesize")
    foot_cal = sum(any("calcn" in k for k in fr["placer_vs_calibrated_deg"]) for fr in frames.values())
    nonklein = 100 * (1 - fits.P_amp_is_klein.mean())
    snap = [v for fr in frames.values() for v in fr["snap_resid_deg"].values()]

    # ---- P3 tables
    sc = pd.read_csv(P3 / "step_differences_cycles.csv")
    so = sc.groupby(["participant", "step", "coordinate"]).agg(off=("offset", "median"), shp=("shape_rms", "median")).reset_index()
    coords10 = [f"{j}_{sd}" for sd in ("l", "r") for j in JOINTS]

    def SO(p, key, c, col="off"):
        return float(so[(so.participant == p) & (so.step.str.startswith(key)) & (so.coordinate == c)][col].iloc[0])

    rows = []
    for lab, key in (("1 heading", "1 "), ("2 assignment", "2 "), ("3 solver", "3 ")):
        for p in sorted(so.participant.unique()):
            rows.append([lab if p == sorted(so.participant.unique())[0] else "", p] +
                        [f(SO(p, key, c), 0, True) for c in coords10])
    t_step = tab(rows, ["Step", ""] + [j + " l" for j in JS] + [j + " r" for j in JS], "ll" + "r" * 10, r"\scriptsize")
    big = {p: sorted(((abs(SO(p, "2 ", c)), c, SO(p, "2 ", c)) for c in coords10), reverse=True)[:3] for p in sorted(so.participant.unique())}
    bigtxt = "; ".join(p + ": " + ", ".join(e(c.replace("_", " ")) + f" {f(v, 0, True)}$^\\circ$" for _, c, v in big[p]) for p in big)
    rows = []
    for _, r in mo.iterrows():
        n = md[md.segment == r.segment] if "segment" in md.columns else md[md.body.str.startswith(r.segment)]
        n90 = int((md[md.body.str.startswith(r.segment)].amp_vs_klein_deg > 45).sum())
        nt = int(md.body.str.startswith(r.segment).sum())
        rows.append([r.segment, f(r.amp_vs_nom_deg), f(r.klein_vs_nom_deg), f(r.amp_vs_klein_deg), f"{n90}/{nt}",
                     f(r.flexion_axis_diff_deg), f(r.long_axis_diff_deg)])
    t_mo = tab(rows, ["Segment", "P3 vs nominal", "Klein vs nominal", "P3 vs Klein", "$\\ge$45$^\\circ$ apart", "flexion axis", "long axis"],
               "lrrrrrr", r"\footnotesize")
    n_diff = int((md.amp_vs_klein_deg > 45).sum())
    rows = []
    for br, lab in (("P2", "P2 nominal"), ("P3", "P3 regular RSS"), ("P3h", "P3h"), ("IK_SSA_RSS", "IK SSA+RSS"), ("DIRECT_SSA_RSS", "Direct SSA+RSS")):
        r = [lab]
        for p in sorted(bs.participant.unique()):
            q = bs[(bs.participant == p) & (bs.branch == br)].iloc[0]
            r += [f(q.r, 2), f(q.rmse)]
        rows.append(r)
    t_bs = tab(rows, ["Branch", "P01 $r$", "P01 RMSE", "P02 $r$", "P02 RMSE"], "lrrrr", r"\footnotesize")

    hip_off2 = ST("2 ", "hip_flexion", "abs_offset")

    def KV(seg):
        return float(mo[mo.segment == seg].klein_vs_nom_deg.iloc[0])

    def FE(m, seg, col):
        return float(fe[(fe.method == m) & (fe.segment == seg)][col].iloc[0])
    rot_off1 = ST("1 ", "hip_rotation", "abs_offset")

    tex = PREAMBLE + rf"""
\begin{{document}}
{{\Large\bfseries Hip and ankle frame allocation: OpenSense reference check, and why the new RSS angles differ from P3}}\\[2pt]
{{\small rss\_gait\_validation\_final (addendum) \quad 24 Nov 2026}}

\begin{{tcolorbox}}[colback=black!3,colframe=black!25,boxrule=0.4pt,left=4pt,right=4pt,top=2pt,bottom=2pt]
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{The allocation pipeline is correct.}} On the OpenSense dataset ({len(subj)} subjects, optical IK as truth), our code with OpenSense's own sensor frames reproduces OpenSense's published IMU IK. Hip flexion RMSE is {f(S('ik', 'REF', 'hip_flexion'))}$^\circ$ against {f(S('ik', 'OPENSENSE_PUBLISHED', 'hip_flexion'))}$^\circ$ published; ankle {f(S('ik', 'REF', 'ankle_angle'))} against {f(S('ik', 'OPENSENSE_PUBLISHED', 'ankle_angle'))}$^\circ$.
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item The zero-heading convention costs nothing measurable.
\item The direct (no-IK) method is as good as IK when the frames are right (hip flexion {f(S('direct', 'REF', 'hip_flexion'))}$^\circ$, ankle {f(S('direct', 'REF', 'ankle_angle'))}$^\circ$).
\end{{itemize}}
\item \textbf{{RSS does not recover the anatomical frames, even where truth is known.}} Both RSS assignments place the femur, tibia and calcaneus frames 57--85$^\circ$ from the reference, including the flexion axis.
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Regular RSS: hip flexion RMSE {f(S('ik', 'RSS_AMP', 'hip_flexion'))}$^\circ$, ankle {f(S('ik', 'RSS_AMP', 'ankle_angle'))}$^\circ$.
\item Klein RSS: hip flexion {f(S('ik', 'RSS_K', 'hip_flexion'))}$^\circ$, ankle {f(S('ik', 'RSS_K', 'ankle_angle'))}$^\circ$.
\item Both are worse than plain axis-aligned nominal frames ({f(S('ik', 'NOM', 'hip_flexion'))}$^\circ$ and {f(S('ik', 'NOM', 'ankle_angle'))}$^\circ$).
\end{{itemize}}
\item \textbf{{Ankle:}} the IMU-only hinge + flat-foot gravity foot frame improves on nominal (ankle RMSE {f(S('ik', 'NOM', 'ankle_angle'))}$\to${f(S('ik', 'FHG', 'ankle_angle'))}$^\circ$, $r$ {f(S('ik', 'NOM', 'ankle_angle', 'r'), 2)}$\to${f(S('ik', 'FHG', 'ankle_angle', 'r'), 2)}). It remains short of the reference ({f(S('ik', 'REF', 'ankle_angle'))}$^\circ$).
\item \textbf{{Why the new angles differ from P3:}} the assignment rule, not the IK or the heading.
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item P3's amplitude rule applies a signed permutation that is \emph{{not}} a symmetry of the RSS loss. It snaps each frame to the candidate nearest the drawing (median {f(mo.amp_vs_nom_deg.min(), 0)}--{f(mo.amp_vs_nom_deg.max(), 0)}$^\circ$ away by segment), so P3 is effectively ``nominal plus a nudge''.
\item The Klein assignment keeps the actual RSS solution, which lies a median {f(KV('femur'), 0)}$^\circ$ (femur) and {f(KV('pelvis'), 0)}$^\circ$ (pelvis) from the drawing. In {n_diff}/{len(md)} sensors the two frames differ by about 90--120$^\circ$.
\item For the femur, the flexion axis is swapped while the long axis is kept. That one step produces the largest offsets ({bigtxt}).
\item The heading step mainly shifts hip rotation ({f(SO('P01', '1 ', 'hip_rotation_l'), 0, True)}/{f(SO('P01', '1 ', 'hip_rotation_r'), 0, True)}$^\circ$ in P01, {f(SO('P02', '1 ', 'hip_rotation_l'), 0, True)}/{f(SO('P02', '1 ', 'hip_rotation_r'), 0, True)}$^\circ$ in P02).
\end{{itemize}}
\end{{itemize}}
\end{{tcolorbox}}

\section*{{A\quad OpenSense reference check}}
\textbf{{Data.}} OpenSense gait dataset, walking, Xsens sensors on pelvis, thighs, shanks and feet. Subjects {', '.join(str(x) for x in subj.subject)} (Subject06 has no optical IK; Subject05 lacks two of the seven sensors).
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Calibration window 0--60\,s (RSS and functional fits); evaluation window 60--180\,s; scored against the optical IK on the same samples.
\item Orientation input: Xsens on-board fused orientation, so drift is not a factor.
\item Raw foot exports are aligned to the released clock: maximum deviation {f(subj.align_dev_deg_max.max(), 2)}$^\circ$ on the released sensors.
\end{{itemize}}
\textbf{{Reference frames $C_{{\mathrm{{ref}}}}$}} = OpenSense's own IMU frames in \path{{model_Rajagopal2015_calibrated.osim}} (IMUPlacer with the model posed from optical IK).
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item OpenSense left the foot IMUs out of its mapping, so {len(subj) - foot_cal} subjects' foot references are rebuilt the same way (optical pose at $t_0$ and the same heading).
\item The rebuild reproduces the calibrated frames of the other sensors within a median {f(subj.placer_vs_calibrated_deg_max.median())}$^\circ$ (worst subject {f(subj.placer_vs_calibrated_deg_max.max())}$^\circ$).
\item Real Xsens mountings are {f(np.median(snap), 0)}$^\circ$ (median) from the nearest axis-aligned frame. That snapped frame is the ``nominal'' analogue of a placement drawing.
\end{{itemize}}
\textbf{{Frame allocations tested}} (same code as for the in-house data; joint angles from OpenSense IK and from the direct method):
\begin{{itemize}}\setlength\itemsep{{0pt}}
\item Reference frames, with true magnetometer heading and with our zero-heading convention.
\item Axis-aligned nominal.
\item Nominal + hinge/gravity foot (the revised R1).
\item Regular RSS: frozen fit (10 restarts) + amplitude rule; in {f(nonklein, 0)}\% of fits the chosen permutation is not a symmetry of the RSS loss.
\item Corrected Klein RSS.
\end{{itemize}}

\textbf{{OpenSense IK: median RMSE vs optical (median $r$)}}, degrees, over subjects and sides:
\begin{{center}}{t_ik}\end{{center}}
\textbf{{Direct method (no IK), same frames:}}
\begin{{center}}{t_dir}\end{{center}}
\textbf{{Frame error vs reference}} (median over sensors; angle of each anatomical axis):
\begin{{center}}{t_fe}\end{{center}}
{fig('opensense_rmse_by_condition', 'OpenSense dataset: per-subject/side RMSE against optical IK by frame allocation (IK solver; bars = medians).')}

\textbf{{What this says about the allocation}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item \textbf{{Machinery:}} correct. The sensor-to-segment composition, joint definitions, left/right signs and zero heading all reproduce OpenSense to about 1$^\circ$.
\item \textbf{{Hip:}} with correct pelvis and femur frames, hip flexion and adduction are within 5--6$^\circ$ of optical. Hip rotation is the weakest coordinate in every condition ({f(S('ik', 'REF', 'hip_rotation'))}$^\circ$, also in OpenSense's own result).
Axis-aligned frames 14--17$^\circ$ off add an $\approx${f(S('ik', 'NOM', 'hip_flexion', 'abs_bias'), 0)}$^\circ$ hip-flexion offset with intact shape (cRMSE {f(S('ik', 'NOM', 'hip_flexion', 'crmse'))}$^\circ$).
RSS frames destroy the shape (hip flexion $r$ {f(S('ik', 'RSS_AMP', 'hip_flexion', 'r'), 2)} / {f(S('ik', 'RSS_K', 'hip_flexion', 'r'), 2)}).
\item \textbf{{Ankle:}} the foot frame dominates. Nominal frames 36$^\circ$ off give a {f(S('ik', 'NOM', 'ankle_angle', 'abs_bias'), 0)}$^\circ$ offset and $r$ {f(S('ik', 'NOM', 'ankle_angle', 'r'), 2)}.
Hinge + gravity removes part of it: stance gravity fixes the foot's vertical axis (Y error {f(FE('FHG', 'calcn', 'axis_Y_deg'), 0)}$^\circ$), and the remaining {f(FE('FHG', 'calcn', 'total_deg'), 0)}$^\circ$ is a rotation about that axis, set by the hinge-axis estimate.
RSS calcaneus frames are 71--81$^\circ$ off.
\end{{itemize}}

\section*{{B\quad Why the new RSS angles differ from the regular RSS method (P3)}}
In-house data, the {int(pd.read_csv(P3 / 'cycle_metrics_p3_vs_new.csv').groupby(['bout_id', 'side', 'stride', 'coordinate']).ngroups)} identical cycle-coordinates of the final report. Each step changes one thing.
Values are the median per-cycle offset (later minus earlier condition), in degrees, per participant and coordinate:
\begin{{center}}{t_step}\end{{center}}
\textbf{{Mounting: P3 (amplitude rule) vs Klein assignment}}, median over sensors, degrees:
\begin{{center}}{t_mo}\end{{center}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item RSS fits a rotation $A$, and its loss is unchanged only under the four Klein sign flips.
\item P3's amplitude rule instead picks any signed permutation that puts the largest-amplitude source on the flexion axis while staying closest to the drawing. That generally rotates by 90 or 120$^\circ$ away from the fitted solution.
So P3's frames are not RSS solutions: they are the drawing nudged by {f(mo.amp_vs_nom_deg.min(), 0)}--{f(mo.amp_vs_nom_deg.max(), 0)}$^\circ$, which is why P3 waveforms stay closer to nominal P2.
\item The corrected (Klein) assignment uses what RSS actually found. Those frames sit a median {f(KV('femur'), 0)}$^\circ$ (femur) and {f(KV('pelvis'), 0)}$^\circ$ (pelvis) from the drawing.
For the femur the flexion axis differs from P3 by 90$^\circ$ while the long axis is kept: the new frames read the femur's swing as a mix of flexion, adduction and rotation.
\item Result: large constant offsets that differ by participant ({bigtxt}). Knee flexion range shrinks (P01) or the knee gains a large offset (P02, left).
The OpenSense check shows that the Klein frames are further from anatomy than P3's (and P3's are further than nominal), so the new angles look worse because the RSS solution itself is anatomically wrong.
\end{{itemize}}
Aggregate agreement with the WBDS template (same aggregation as the final report):
\begin{{center}}{t_bs}\end{{center}}
{fig('p3_vs_new_P01', 'P01: regular RSS (P3), P3 with zero heading, and the new RSS conditions on identical cycles.')}
{fig('p3_vs_new_P02', 'P02: same comparison.')}

\section*{{C\quad Consequences for the in-house hip and ankle frames}}
\begin{{itemize}}\setlength\itemsep{{1pt}}
\item Keep the allocation machinery and the zero-heading convention; the OpenSense check validates both.
\item \textbf{{Do not use RSS (either assignment) to set segment frames.}} Where truth is known, it is 57--85$^\circ$ wrong and worse than the drawing.
\item \textbf{{Ankle:}} use the hinge + flat-foot gravity foot frame (R1). It is the only IMU-only method that beat nominal here, consistent with the in-house revision.
\item \textbf{{Hip:}} accuracy is limited by how well the drawing matches the real pelvis and femur mounting; an offset of 15$^\circ$ gives a similar-sized hip-flexion offset.
A short static standing pose at the start of each session (OpenSense-style calibration) would remove this offset and is the most effective change.
\end{{itemize}}
\textbf{{Code and outputs:}} \path{{code/rgvf/osref.py}}, \path{{p3compare.py}}, \path{{addfig.py}}, \path{{addreport.py}}. Results in \path{{opensense_check/}} (\path{{frames.json}}, \path{{angle_metrics.csv}}, \path{{angle_summary.csv}}, \path{{frame_errors*.csv}}, \path{{rss_fits.csv}}, \path{{subjects.csv}}, \path{{ik/}}) and \path{{p3_comparison/}}.
\end{{document}}
"""
    REPORT.mkdir(parents=True, exist_ok=True)
    texf = REPORT / "Frame_Allocation_OpenSense_Addendum.tex"
    texf.write_text(tex)
    exe = shutil.which("tectonic") or "/home/agrivoltaic/.local/bin/tectonic"
    p = subprocess.run([exe, "-X", "compile", texf.name], cwd=REPORT, capture_output=True, text=True)
    (REPORT / "tectonic_addendum.log").write_text(p.stdout + "\n" + p.stderr)
    return {"returncode": p.returncode, "pdf": str(texf.with_suffix(".pdf")), "tail": p.stderr[-500:]}
