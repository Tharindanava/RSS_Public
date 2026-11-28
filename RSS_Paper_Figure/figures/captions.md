# Figure captions (verified against the saved results)

## fig_simulation_sources — one column (3.5 in)

Examples of the three ground-truth source angles $\theta_{S_1}$, $\theta_{S_2}$ and $\theta_{S_3}$ in the
simulated signal families: (a) harmonic, (b) filtered noise, (c) chirp modulated and (d) piecewise transient.
Each panel shows one fixed case from the 200-case simulation study (a: formal_harmonic_24, 1080 frames,
10.8 s; b–d: formal_*_01, 720 frames, 7.2 s; 100 Hz). Angles are in radians. The panels use separate time and
angle scales because the case durations and amplitude tiers differ.

## fig_simulation_results — full text width (7.16 × 4.35 in)

Simulation results across the four signal families. (a) RMSE (rad) and (b) mean absolute Pearson correlation
between each method's matched recovered sources and the ground-truth sources. Each value is one simulated case
(the mean over its three sources), giving n = 50 cases per family and method. RSS denotes the family-matched
specialized-loss variant reported in Table I. ICA denotes JADE-ICA. Boxes show the median and interquartile
range, whiskers extend to 1.5 × IQR, circles are outliers, and the diamond and bar show the mean ± 1 SD.
(c)–(f) Fixed examples (the same cases as Fig. X): the mixed observer angle channels
$\theta_{R_1}$–$\theta_{R_3}$ (integrated body-frame rotation), and the three RSS-recovered sources (red dashed)
overlaid on the ground truth (black). Recovered sources are shown after the stored permutation and sign matching.

## fig_qarm_results — one column (3.5 in)

QArm evaluation results. (a) NRMSE, defined as the RMSE divided by the range (max − min) of the measured joint
angle and expressed as a fraction. (b) Mean absolute Pearson correlation. Each value is one trial (the mean over
the base, elbow and wrist joints), giving n = 30 trials per method (the best 30 of 65 trials ranked by RSS's own
score). The box convention is the same as in Fig. Y. (c)–(e) The three RSS-recovered sources (red dashed) and,
for reference, the SOBI-recovered sources (yellow dotted), compared with the measured joint angles (black) for
trial 1 of the 2026-09-09 session. Both are assigned to joints and sign-corrected. The constant offset that the
scoring removes before computing RMSE is not removed in these plots.
