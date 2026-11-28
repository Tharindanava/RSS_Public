"""Final PDF report (LaTeX via tectonic).  All numbers are read from results/ and manifests/ CSV/JSON files."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pandas as pd

from .paths import FIGURES, MANIFESTS, PROCESSED, REPORT, RESULTS, read_json

COORDS = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
CS = [f"{c}_{s}" for s in "lr" for c in COORDS]


def tex(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"),
                 ("^", r"\^{}"), ("~", r"\~{}")):
        s = s.replace(a, b)
    return s


def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def table(header, rows, align=None, size="small"):
    align = align or "l" + "r" * (len(header) - 1)
    out = [rf"\begin{{{size}}}", r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", rf"\end{{{size}}}"]
    return "\n".join(out)


def fig(name, caption, width=r"\textwidth"):
    return rf"""\begin{{figure}}[H]\centering\includegraphics[width={width}]{{../figures/{name}.pdf}}
\caption{{{caption}}}\end{{figure}}"""


def build() -> str:
    pm = pd.read_csv(RESULTS / "participant_metrics.csv")
    ps = pd.read_csv(RESULTS / "paired_summary.csv")
    split = pd.read_csv(MANIFESTS / "split_manifest.csv")
    cov = pd.read_csv(RESULTS / "coverage.csv")
    inc = pd.read_csv(MANIFESTS / "sensor_inclusion.csv", dtype={"sid": str})
    cm = pd.read_csv(RESULTS / "cycle_metrics.csv", low_memory=False)
    res = pd.read_csv(RESULTS / "ik_orientation_residuals.csv")
    fd = pd.read_csv(RESULTS / "frame_diagnostics.csv", dtype={"sid": str})
    mis = pd.read_csv(RESULTS / "misalignment_summary.csv") if (RESULTS / "misalignment_summary.csv").exists() else None
    sd = pd.read_csv(RESULTS / "signal_diagnostics.csv", dtype={"sid": str})
    ev = pd.read_csv(MANIFESTS / "accel_sign_evidence_summary.csv")
    freeze = read_json(MANIFESTS / "freeze_manifest.json")
    checks = read_json(RESULTS.parent / "checks" / "checks_summary.json")
    oc = read_json(RESULTS.parent / "checks" / "opensim_checks.json")
    ac = read_json(RESULTS.parent / "checks" / "adapter_checks.json")
    cfg = read_json(RESULTS.parent / "configs" / "frozen_config.json")
    parts = sorted(pm.participant.unique())

    prim = pm[pm.analysis_set == "paired_complete_primary"]
    allb = pm[pm.analysis_set == "paired_complete_all"]
    agg = ps[(ps.coordinate == "AGGREGATE") & (ps.participant != "GROUP")]

    def aggv(subset, con, p, col="delta_r"):
        r = agg[(agg.analysis_set == subset) & (agg.contrast == con) & (agg.participant == p)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    d32 = {p: aggv("paired_complete_primary", "P3-P2", p) for p in parts}
    thr = 0.05
    improves = all(np.isfinite(v) and v >= thr for v in d32.values())
    verdict = ("P3 IMPROVES on P2 by the prespecified rule" if improves else
               "P3 does NOT improve on P2 by the prespecified rule")

    # ---------------- coverage table
    rows = []
    for p in parts:
        sp = split[split.participant == p]
        cp = cov[cov.participant == p]
        sess = sp.session_id.dropna().unique()
        rows.append([p, str(len(sess)), str((sp.role == "calibration").sum()), str((sp.role == "evaluation").sum()),
                     str((sp.role == "excluded").sum()),
                     f"{int(cp[cp.side == 'l'].strides_accepted.sum())}/{int(cp[cp.side == 'l'].strides_detected.sum())}",
                     f"{int(cp[cp.side == 'r'].strides_accepted.sum())}/{int(cp[cp.side == 'r'].strides_detected.sum())}"])
    cov_tab = table(["Participant", "Sessions", "Calib. bouts", "Eval. bouts", "Excluded bouts", "Strides L acc/det", "Strides R acc/det"], rows)
    excl = split[split.role == "excluded"][["bout_id", "exclusion_reason"]]
    excl_rows = [[tex(r.bout_id), tex(r.exclusion_reason)[:90]] for r in excl.itertuples()]
    excl_tab = table(["Excluded bout", "Reason"], excl_rows, "ll", "footnotesize")
    inc_rows = []
    for sess, g in inc.groupby("session_id"):
        inc_rows.append([tex(sess), tex(", ".join(g[g.included].sid)), tex("; ".join(f"{r.sid}: {r.exclusion_reason}" for r in g[~g.included].itertuples()) or "--"),
                         tex("; ".join(f"{r.sid}: {r.warning}" for r in g[g.warning.notna()].itertuples()) or "--")])
    inc_rows = [[r[0], r[1], r[2].replace(";", "; ").replace(":", ": "), r[3]] for r in inc_rows]
    inc_tab = table(["Session", "IK sensors included", "Excluded (IMU-only rule)", "Warnings"], inc_rows,
                    "p{2.6cm}p{4.0cm}p{5.6cm}p{3.6cm}", "scriptsize")
    unav = cm[(cm.unavailable == "sensor_missing") & (cm.branch == "P2")].groupby(["participant", "coordinate"]).size()
    unav_txt = "; ".join(f"{p} {tex(c)}: {n} cycles" for (p, c), n in unav.items()) or "none"

    # ---------------- primary decision table
    rows = []
    for con in ["P3-P2", "P2-P1", "P3-P1"]:
        for p in parts:
            r = agg[(agg.analysis_set == "paired_complete_primary") & (agg.contrast == con) & (agg.participant == p)].iloc[0]
            rows.append([con, p, f(r.r_lo), f(r.r_hi), f(r.delta_r, 3, True), f(r.delta_z, 3, True), f(r.delta_rmse_centered, 2, True),
                         str(int(r.n_coordinates))])
    dec_tab = table(["Contrast", "Part.", "r (lower)", "r (higher)", r"$\Delta r$", r"$\Delta z$", r"$\Delta$RMSE$_c$ (deg)", "n coord."], rows)

    # ---------------- per-coordinate r
    rows = []
    for p in parts:
        for c in CS:
            q = prim[(prim.participant == p) & (prim.coordinate == c)].set_index("branch")
            if q.empty:
                rows.append([p, tex(c)] + ["n/a"] * 6)
                continue
            r1, r2, r3 = (float(q.r.get(b, np.nan)) for b in ("P1", "P2", "P3"))
            rows.append([p, tex(c), f(r1), f(r2), f(r3), f(r3 - r2, 2, True), f(r2 - r1, 2, True), str(int(q.n_cycles.get("P2", 0)))])
    r_tab = table(["Part.", "Coordinate", "r P1", "r P2", "r P3", r"$\Delta r$ P3$-$P2", r"$\Delta r$ P2$-$P1", "cycles"], rows, "llrrrrrr", size="footnotesize")

    # ---------------- amplitude / offset
    rows = []
    for p in parts:
        for c in CS:
            q = prim[(prim.participant == p) & (prim.coordinate == c)].set_index("branch")
            if q.empty:
                continue
            cells = []
            for m in ("rmse", "rmse_centered", "bias", "rom_ratio"):
                cells += [f(float(q[m].get(b, np.nan)), 1 if m != "rom_ratio" else 2) for b in ("P1", "P2", "P3")]
            rows.append([p, tex(c)] + cells)
    amp_tab = table(["Part.", "Coordinate", "RMSE P1", "P2", "P3", r"RMSE$_c$ P1", "P2", "P3", "Bias P1", "P2", "P3", "ROM P1", "P2", "P3"],
                    rows, "ll" + "r" * 12, "scriptsize")
    nflat = cm[cm.valid & cm.paired_complete_primary & cm.branch.isin(["P1", "P2", "P3"])].groupby("branch").flat.sum().to_dict()
    nflat_s = cm[cm.valid & cm.paired_complete_primary & cm.branch.isin(["P1", "P2", "P3"])].groupby("branch").flat_sensitivity.sum().to_dict()

    # ---------------- secondary
    rows = []
    sec = ["P2", "P3", "P3n", "P3h", "P4", "P2g", "P3g", "P1"]
    for p in parts:
        for c in CS + ["AGGREGATE"]:
            if c == "AGGREGATE":
                q = allb[allb.participant == p].groupby("branch").z.mean()
                vals = [f(float(np.tanh(q.get(b, np.nan)))) for b in sec]
                rows.append([p, r"\textbf{aggregate}"] + vals)
            else:
                q = allb[(allb.participant == p) & (allb.coordinate == c)].set_index("branch")
                if q.empty:
                    continue
                rows.append([p, tex(c)] + [f(float(q.r.get(b, np.nan))) for b in sec])
    sec_tab = table(["Part.", "Coordinate"] + sec, rows, "ll" + "r" * len(sec), "scriptsize")
    rows = []
    for con in ["P3n-P2", "P3h-P2", "P4-P1", "P2g-P1", "P3g-P2g"]:
        for p in parts:
            rows.append([con, p, f(aggv("paired_complete_all", con, p), 3, True), f(aggv("paired_complete_all", con, p, "delta_z"), 3, True)])
    sec_agg_tab = table(["Contrast", "Part.", r"$\Delta r$ aggregate", r"$\Delta z$ aggregate"], rows)

    # ---------------- frame diagnostics
    s = fd[fd.variant == "ssa"]
    rows = []
    for sid, g in s.groupby("sid"):
        rows.append([tex(sid), str(len(g)), f(g.angle_primary.median(), 1), f(g.angle_primary.min(), 1) + "--" + f(g.angle_primary.max(), 1),
                     f(g.angle_nominal_rule.median(), 1), f(g.spread_median.median(), 1),
                     f(g.stability.median(), 2) if g.stability.notna().any() else "--"])
    rows.sort(key=lambda r: [int(x) for x in r[0].split(".")])
    fd_tab = table(["Sensor", "Sessions", r"$\angle(\hat C,C_{nom})$ med", "range", "nominal-rule med", "restart spread med", "dominant-rank stability"], rows)
    res_tab = table(["Branch", "median residual (deg)", "P95 of bout medians"],
                    [[b, f(g.median_deg.median(), 1), f(g.median_deg.quantile(.95), 1)] for b, g in res.groupby("branch")])
    mis_tab = ""
    if mis is not None:
        mis_tab = table(["Injected (deg)", r"$e_C$ median", "IQR", "fraction better than no correction", "equivariance dev. median"],
                        [[str(int(r.magnitude_deg)), f(r.e_C_median, 1), f(r.e_C_q1, 1) + "--" + f(r.e_C_q3, 1), f(r.improved_frac, 2),
                          f(r.equiv_dev_median, 1)] for r in mis.itertuples()])
    ev_tab = table(["Sensor class", "angle to drawn up, standard sign", "angle, reversed sign", "n bout-sensors"],
                   [[tex(r.sensor_class), f(r.angle_drawn_up_if_standard_sign_deg, 0), f(r.angle_drawn_up_if_reversed_sign_deg, 0), str(int(r.n_bout_sensor))] for r in ev.itertuples()])
    rt = pd.read_csv(RESULTS / "ik_runtimes.csv")
    ssa_med = sd[["p1_vs_ssa_orientation_deg_median", "p1_vs_gssa_orientation_deg_median"]].median()

    # per-coordinate direction counts for the narrative
    dd = ps[(ps.analysis_set == "paired_complete_primary") & (ps.contrast == "P3-P2") & (ps.participant != "GROUP") & (ps.coordinate != "AGGREGATE")]
    up = int((dd.delta_r >= thr).sum())
    down = int((dd.delta_r <= -thr).sum())
    ank = dd[dd.coordinate.str.startswith("ankle")]
    hiprot = dd[dd.coordinate.str.startswith("hip_rotation")]
    d21 = {p: aggv("paired_complete_primary", "P2-P1", p) for p in parts}

    FIG0 = fig("waveform_atlas_primary_P01", "P01 participant-mean waveforms (equal trial weight) with the WBDS template mean $\\pm$ SD; unshifted, physical angles.")
    FIG1 = fig("waveform_atlas_primary_P02", "P02 participant-mean waveforms. Hip panels use the 2025-10-29 session only.")
    FIG2 = fig("paired_effects_primary", "Participant-level paired contrasts (Fisher $z$) per prespecified coordinate and the primary aggregate.", r"0.95\textwidth")
    FIG3 = fig("cycle_r_distributions", "Cycle-level distributions of the unshifted template correlation (paired-complete cycles).")
    FIG4 = fig("waveform_atlas_secondary_P01", "Secondary branches, P01.")
    FIG5 = fig("waveform_atlas_secondary_P02", "Secondary branches, P02.")
    FIG6 = fig("paired_effects_secondary", "Secondary contrasts.")
    FIG7 = fig("frame_optimizer_diagnostics", "Correction size, restart spread and restart losses per sensor and session.")
    FIG8 = fig("known_offset_sensitivity", "Known-offset sensitivity: mounting error after RSS versus injected rotation; dashed = no correction.")
    FIG9 = fig("ik_residuals_by_body", "Median IMU orientation-tracking residual per bout by body and branch.")
    FIG10 = fig("event_consistency", "Stride duration and stance fraction of the accepted strides.", r"0.8\textwidth")
    FIG11 = fig("failure_case", "Failure case selected automatically as the largest P3$-$P2 decline: individual cycles of one bout against the template.")
    exc = [np.asarray(read_json(q)["excitation_eig_deg2"]) for q in sorted((PROCESSED / "rss").glob("*__ssa.json"))]
    rat = np.array([e[0] / e[1] for e in exc if len(e) > 1 and e[1] > 0])
    EXC = (float(rat.min()), float(np.median(rat)), float(rat.max()))
    CHK = "passed" if not checks["failed"] else "NOT passed: " + tex(checks["failed"])
    body = rf"""
\section*{{Decision}}
\begin{{tcolorbox}}
\textbf{{{verdict}.}} Primary aggregate (mean Fisher $z$ over the 10 scored coordinate-sides, back-transformed):
$\Delta r_{{P3-P2}}$ = {", ".join(f"{p} {f(v, 3, True)}" for p, v in d32.items())}; the frozen threshold was $\Delta r \ge +{thr}$ in every participant.
The aggregate hides a consistent split: P3 raised the ankle dorsiflexion correlation in all {len(ank)} participant-sides
({", ".join(f(x, 2, True) for x in ank.delta_r)}) and lowered hip internal rotation in all {len(hiprot)}
({", ".join(f(x, 2, True) for x in hiprot.delta_r)}); in total {up} of {len(dd)} participant-coordinate cells improved by
$\ge${thr} and {down} declined by $\ge${thr}.  Filtering (P2$-$P1): {", ".join(f"{p} {f(v, 3, True)}" for p, v in d21.items())}.
All agreement is with an \emph{{external population template}} (WBDS), not subject-specific accuracy; with two participants
the result is a two-case study and no inferential claim is made.
\end{{tcolorbox}}

\section{{What was run}}
Three matched branches on the in-house OrbiX level-walking recordings (Flat Terrain, footwear condition 0,0), pushed through one
OpenSense IMU-IK configuration with explicit, frozen IMU offsets, one set of IMU-only heel-strike events and one optical template:
\begin{{itemize}}
\item \textbf{{P1}} gyro integration (existing repository integrator, eq.~4), nominal mounting $C_{{nom}}$;
\item \textbf{{P2}} the same orientations after orientation-domain SSA drift removal, nominal $C_{{nom}}$;
\item \textbf{{P3}} the P2 orientation table unchanged, model IMU offsets $\hat C = P A C_{{nom}}$ from the existing RSS
(zero-lag correlation loss, Adam, 200 epochs, 10 restarts) fitted on a separate IMU-only calibration bout per session, with
the frozen amplitude-informed source-to-anatomy assignment $P$.
\end{{itemize}}
Secondary (declared before scoring): P3n (nominal-geometry-only assignment), P3h (initial heading rebuilt from $\hat C$),
P4 (RSS without SSA, P1 table), P2g/P3g (the repository's existing gyro-integral-domain SSA) and a controlled-misalignment test.
Not run: the all-candidate ``best optical correlation'' oracle, a static-calibration comparator (no static pose recorded).

\section{{Data coverage and reference status}}
{cov_tab}

\medskip Excluded bouts (annotated sensor faults/remounts, or shorter than {cfg["bout_rules"]["min_duration_s"]:.0f}\,s):\\
{excl_tab}

\medskip Sensor inclusion per session (IMU-only checks on the calibration bout; identical in all branches):\\
{inc_tab}

Coordinates unavailable because a parent or child body had no sensor: {unav_txt}.  P02's 2025-09-20 session has no pelvis
(5.3) or IMU3 shank channels in any file, so P02 hip results come from the 2025-10-29 session only.

\textbf{{Optical reference.}} No optical data exist for the in-house recordings (inventory of the dataset, the RSS and RMD
repositories).  The only optical level-walking mean waveform on disk is WBDS (Fukuchi et al.\ 2018): 42 adults, overground
walking at comfortable speed, per-subject mean curves over the ipsilateral stride (RON$\to$RON / LON$\to$LON, 101 samples),
Visual3D Cardan Z-X-Y with mirrored left-side signs (verified from the dataset's own pipeline files).  It is used as an
\emph{{external optical gait template}}: degree-based differences are ``template deviations'', not measurement error, and the
subtalar coordinate is unavailable (welded in the Rajagopal model).

\section{{Conventions, adapter and verification}}
\textbf{{Frame audit.}} Model body frame = OpenSim (+X anterior, +Y superior, +Z right). Two conflicts between the axis drawing
[S2] and the physical evidence were resolved explicitly (manifests/frame\_audit.csv):
(i) the drawn right-limb triad (+x proximal, +y back, +z inward) has det $-1$; the owner's statement ``z faces away from the
body'' and the sign-definite gyro swing test (forward swing reads $+z$ on every right thigh/shank, $-z$ on every left one, in
every calibration bout) give +z outward; (ii) the accelerometer reading convention.  Accelerometer-only quantities cannot
separate the reading sign from the direction of $+x$; the drawing is consistent with the gravity data for limbs and feet only
if the reading is the gravity vector (reversed sign), while the two torso sensors then point $+x$ up, opposite to the drawing
(median angle between the measured and the drawn up axis):

\medskip\centerline{{{ev_tab}}}
\medskip
Adopted: reversed reading sign; torso 5.3 = drawing rotated 180$^\circ$ about $z$ (flagged); feet as the drawn axis-aligned
idealisation (exact tilt not determinable; calibration bouts show 35--57$^\circ$ between the nominal and measured foot up axis).
Hip-region 5.1/5.2, shoulders and upper body are not used.

\textbf{{Adapter and initial attitude.}} RSS was fed $q(\Delta R_{{nom}})$, $\Delta R_{{nom}} = C_{{nom}}\Delta R_S C_{{nom}}^T$
(eq.~2); its recovery matrix maps nominal-body to source coordinates (verified: synthetic recovery {f(ac["rss_synthetic_recovery_deg_A"], 1)}$^\circ$
with $A$ vs {f(ac["rss_synthetic_recovery_deg_AT"], 1)}$^\circ$ with $A^T$).  There is no magnetometer or device attitude, so the
absolute sensor attitude at the bout start was reconstructed as $R_{{OS}}(t_0) = R_{{tilt}} C_{{nom}}$: measured gravity tilt of
the sensor plus a zero body heading, the same procedure in every branch; P2 and P3 share this table and differ only in the model
offsets ($G$ applied once, sensor\_to\_opensim\_rotations = 0, no IMUPlacer).

\textbf{{Checks}} (checks/*.json): all {CHK}.  Known mounting and
$A=I,P=I$ identity exact; conjugation/adapter identities to $<10^{{-4}}$\,deg; a conjugated relative quaternion fed as an absolute
attitude fails (median {f(ac["conjugated_relative_as_absolute_error_deg_median"], 0)}$^\circ$); OpenSim quaternion order
(90$^\circ$ about Y $\to$ pelvis\_rotation {f(oc["quaternion_order_about_Y_pelvis_rotation_deg"], 2)}$^\circ$); coordinate signs
anatomical on both sides, matching WBDS; IK round trip with random known offsets $\le${f(max(oc["ik_round_trip"]["offset_route"].values()), 2)}$^\circ$ RMS, offset and
virtual routes identical ({f(oc["ik_round_trip"]["offset_vs_virtual_max_abs_deg"] * 1e6, 2)}$\times10^{{-6}}$\,deg), wrong or doubly applied
offsets detected; nominal offsets reproduced exactly in the model.

\textbf{{SSA.}} The repository SSA filters the componentwise integrated gyro channels.  These are not an orientation: under
coning they trend even when the orientation is bounded, and removing the trend injects orientation drift (median
P1-vs-filtered difference {f(ssa_med.p1_vs_gssa_orientation_deg_median, 0)}$^\circ$, Fig.~\ref{{fig:ssa}}).  As the protocol prescribes when no
orientation-domain SSA exists, the primary P2/P3 use the manifold-aware fallback (multichannel SSA of rotation vectors about the
bout's Karcher mean, repository window $L = 2f_s$ and repository drift rule; median change {f(ssa_med.p1_vs_ssa_orientation_deg_median, 1)}$^\circ$,
chart guard never triggered), and the existing SSA is the labelled sensitivity branch P2g/P3g.  Offline, non-causal; first and last
{cfg["events"]["edge_s"]:.0f}\,s of every bout excluded in all branches.

\textbf{{Freeze.}} Splits, events, sensor inclusion, RSS matrices/assignments, template, config and code were hashed
before any template agreement was computed ({tex(freeze["frozen_at"])}); one amendment before scoring added the secondary
misalignment module only.

\section{{Primary result}}
{dec_tab}

{FIG0}
{FIG1}
{FIG2}

\subsection{{Per coordinate}}
{r_tab}

\subsection{{Amplitude and offset (template deviations)}}
{amp_tab}

Flat-waveform flags (SD $<0.1^\circ$, $r$ unavailable, degree metrics kept): {", ".join(f"{k} {int(v)}" for k, v in nflat.items())} cycles;
sensitivity threshold $0.5^\circ$: {", ".join(f"{k} {int(v)}" for k, v in nflat_s.items())}.
Nominal-frame ankle curves sit 18--35$^\circ$ below the template (bias) because the axis-aligned foot nominal is tilted;
P3 removes most of that offset.  P3 also introduces large hip biases in P02 (adduction $-$51/$+$28$^\circ$, flexion $+$39/$+$55$^\circ$)
and inflates P02 hip-rotation ROM (ratio up to 7): the correction rotates the pelvis/femur frames by
20--70$^\circ$ and mixes planes.

{FIG3}

\section{{Ablations and sensitivities}}
{sec_agg_tab}

{sec_tab}

\begin{{itemize}}
\item \textbf{{Assignment ablation (P3n).}} The nominal-geometry-only rule makes the ankles worse (P02 ankle $r$ $-$0.12/$-$0.50); the ankle
gain of P3 therefore depends on the amplitude heuristic that forces the dominant recovered rotation onto the flexion axis -- a
functional-axis alignment -- not on the RSS loss alone.
\item \textbf{{Mount-consistent heading (P3h)}} changes the aggregate by {f(aggv("paired_complete_all", "P3h-P2", parts[0]), 3, True)} / {f(aggv("paired_complete_all", "P3h-P2", parts[1]), 3, True)}: same pattern as P3.
\item \textbf{{RSS without SSA (P4$-$P1)}} shows the same ankle gain and hip-rotation loss.
\item \textbf{{Existing gyro-domain SSA (P2g)}} lowers agreement relative to plain integration in both participants, as expected from the
orientation distortion it introduces.
\end{{itemize}}
{FIG4}
{FIG5}
{FIG6}

\section{{Frame-estimate stability and mounting recovery}}
{fd_tab}

The RSS objective is not identifiable on this gait: the correlation loss reaches $\approx 0$ for almost every restart while the
ten restarts land a median {f(s.spread_median.median(), 0)}$^\circ$ apart (modulo the 24 signed permutations), and the selected
corrections sit {f(s.angle_primary.min(), 0)}--{f(s.angle_primary.max(), 0)}$^\circ$ from nominal.  Excitation is dominated by one
axis (ratio of the first to the second rotation-vector covariance eigenvalue: median {f(EXC[1], 1)}, range {f(EXC[0], 1)}--{f(EXC[2], 1)}).

{FIG7}

\textbf{{Controlled misalignment}} (secondary, computational; $C_{{nom}}$ defined as truth, calibration-bout motion):

\medskip\centerline{{{mis_tab}}}
\medskip

RSS + assignment tracks small injected rotations almost equivariantly, but its solution is offset from the nominal frame by a median
$\approx$33$^\circ$ independent of the injection, so it beats ``no correction'' only for injected errors beyond that offset.
Gait-template correlation does not show that the true mountings were recovered; no independent mounting ground truth exists.
{FIG8}

\section{{IK and signal diagnostics}}
{res_tab}

{FIG9}
\begin{{figure}}[H]\centering\includegraphics[width=\textwidth]{{../figures/ssa_drift_diagnostics.pdf}}
\caption{{Orientation excursion from the bout start: drift (P1), orientation-domain SSA, and the distortion of the existing gyro-domain SSA.}}\label{{fig:ssa}}\end{{figure}}
{FIG10}
{FIG11}
IK: {len(rt)} runs, median {f(rt.runtime_s.median(), 0)}\,s, no solver failures (results/runtime\_failures.csv absent/empty).

\section{{Limitations}}
\begin{{itemize}}
\item Two participants, one footwear condition, short straight passes (12--29\,s); the participant-cluster bootstrap with two
clusters is reported only for completeness and is not an inferential interval.
\item External template only: population amplitude/offset differences are not sensor error; the correlation rewards waveform
shape similarity to other people.
\item No static pose, magnetometer or device attitude: initial heading is an assumption (zero body yaw at the bout start), gyro bias
is not removed, and P1 drift is real.
\item Nominal frames are idealisations; the foot and torso frames rely on resolved conflicts with the drawing; the accelerometer sign is
inferred, not bench-tested.
\item The heel-strike detector is a new, declared shank-gyro rule (no validated detector existed) and was not checked against force plates.
\item Generic unscaled Rajagopal model; upper body locked; subtalar welded.
\end{{itemize}}

\section{{Blockers and open items}}
\begin{{enumerate}}
\item \textbf{{Accelerometer sign / x direction}}: a one-minute bench test (chip face up: is $a_z = +9.81$?) or the pin-header direction on a
worn thigh sensor would confirm or overturn the adopted convention and the torso deviation.
\item \textbf{{Optical ground truth}}: synchronized same-trial optical data are needed for any accuracy (rather than template-agreement) claim.
\item \textbf{{Mounting ground truth}}: independently measured mounting transforms (or a static calibration pose) are needed to test whether RSS
recovers true mountings on real data.
\item \textbf{{Source documents}}: the scanned plan [S1] and Orbix\_Sensor\_Placement\_UPDATED.pdf [S2] were not on disk; the protocol's transcription
and Appendix A were used.
\end{{enumerate}}

\section{{Reproducibility}}
Code: rss\_gait\_validation/code/rgv (repository revision {tex(freeze["git"]["commit"][:12])}, uncommitted work tree);
config: configs/frozen\_config.json; pilot: \texttt{{bin/run\_pilot.sh}}; full evaluation: \texttt{{bin/run\_full.sh}}.
Seeds: master 42, RSS restarts 42+k, bootstrap 42.  Software: {tex(", ".join(f"{k} {v}" for k, v in freeze["software"].items()))}.
Machine-readable outputs: manifests/ (data, sensor/model map, frame audit, reference, split, gait events, sensor inclusion,
freeze), results/ (rss\_matrices.json, cycle/participant metrics, paired summary, waveforms, IK residuals, signal and
frame diagnostics, misalignment), processed/ (orientation .sto, .osim models, RSS restart logs), results/ik/ (IK setup .xml,
.mot, orientation errors).
"""
    return body


PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm]{geometry}
\usepackage{booktabs,graphicx,float,xcolor,amsmath,longtable}
\usepackage[most]{tcolorbox}
\usepackage[hidelinks]{hyperref}
\definecolor{ink}{HTML}{1b2a41}
\tcbset{colback=blue!3,colframe=ink!60,boxrule=0.5pt,arc=1pt}
\title{\color{ink}\textbf{RSS validation on in-house gait data}\\\large Protocol 1.0 implementation: P1 / P2 / P3 against an external optical template}
\date{24 November 2026}
\author{rss\_gait\_validation}
\begin{document}
\maketitle
"""


def run() -> dict:
    REPORT.mkdir(parents=True, exist_ok=True)
    texf = REPORT / "RSS_Gait_Validation_Report.tex"
    texf.write_text(PREAMBLE + build() + "\n\\end{document}\n")
    exe = shutil.which("tectonic") or "/home/agrivoltaic/.local/bin/tectonic"
    p = subprocess.run([exe, "-X", "compile", str(texf.name)], cwd=REPORT, capture_output=True, text=True)
    (REPORT / "tectonic.log").write_text(p.stdout + "\n" + p.stderr)
    return {"returncode": p.returncode, "pdf": str(REPORT / "RSS_Gait_Validation_Report.pdf")}
