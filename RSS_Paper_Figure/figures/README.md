# RSS paper figures: replotted from the saved paper results

Run commands (from the repository root). `make_figures.py` only reads files. `extract_qarm_sobi_trace.py`
is a one-off step that already ran; its output is checked in this folder. It refits the paper's SOBI baseline for
the QArm example trial, and only needs rerunning if the example trial changes.

```bash
/conda_stuff/envs/wearable_env/bin/python RSS_Paper_Figure/figures/extract_qarm_sobi_trace.py   # one-off
/conda_stuff/envs/wearable_env/bin/python RSS_Paper_Figure/figures/make_figures.py
```

| Output | Size | Formats |
| --- | --- | --- |
| `fig_simulation_sources` | 3.5 × 3.05 in (column) | PDF, SVG, PNG (600 dpi) |
| `fig_simulation_results` | 7.16 × 4.35 in (text width) | PDF, SVG, PNG (600 dpi) |
| `fig_qarm_results` | 3.5 × 3.3 in (column) | PDF, SVG, PNG (600 dpi) |

The widths are **provisional** IEEE values, because no manuscript `.tex` file was found. Change
`column_width_in`/`text_width_in` in `config.json` if your template differs. Captions are in `captions.md`.
Every plotted input, with its SHA-256 hash, columns, filters and box counts, is listed in
`provenance_manifest.json`.

## Input allowlist and how membership was verified

The paper figure scripts were deleted from this repository in commit `8f70377`. They were read from the
commit before it (`2d12cbc`), at `paper_figures/README.md` and `make_comparison_table_boxplot.py`, which name
these inputs:

| Input | Location used | Verification |
| --- | --- | --- |
| Simulation per-case metrics (`…/bss_baselines/comparisons/formal_experiments/summary/per_case_metrics.csv`) | sibling repo `RMD/notebooks/artifacts/rss_validation_specialized_losses/` (the `notebooks/artifacts` path the paper scripts read) | Means and SDs per family and method reproduce the deleted `correlation_table_full.csv` and `rmse_table_full.csv` exactly, e.g. ICA harmonic 0.655 ± 0.164 and 0.452 ± 0.294 rad |
| Simulation example cases (`rss_specialized/formal_experiments/cases/<family>/<case>/source_comparison.csv`, plus `observed_signals.csv` and `metrics.json` from the same run folder) | same RMD artifact tree | `formal_harmonic_24` matches the paper's own `figure_data.npz` (git `2d12cbc`) to within 1e-15. Each `rss_source_k` column reproduces the stored `match.correlations`, so it is the stored matched and sign-aligned output. Truth peaks equal `realized_amplitudes_rad`, confirming the unit is rad |
| QArm per-joint metrics `paper_figures/correlation_comparison/qarm_best30_rmse.csv` | read directly from git commit `2d12cbc` | the source of the paper's QArm boxplots and Table I. Recomputed means are RSS 0.961 correlation and 0.071 NRMSE |
| QArm example trace (`<run>/<session>/matched/test_1.csv`) | `RMD/outputs/rss/RobotArm_Adam_NoSSA_Piecewise/09_09_2026_Qarmexperiments/` | This folder's `best_30_ranking.csv` is value-identical to the paper run (`QArm_Adam_NoSSA_Piecewise`); only the session labels are formatted differently. The per-joint \|r\| and truth range of trial 1 equal the saved paper rows |

| QArm example SOBI trace (`qarm_sobi_example_trace.csv` + `.json`, in this folder) | written once by `extract_qarm_sobi_trace.py` | The paper never saved baseline traces; its score script refit them. The extraction script repeats that exact deterministic SOBI fit (`fit_bss`, `random_state=0`, the same observation window). It writes the trace only if the refit reproduces the paper's saved SOBI \|r\|, RMSE and truth range for every joint; the largest difference was 6e-17. A separately saved SOBI fit in `RMD/outputs/qarm_rss_validation/fits/` does **not** match the paper's scores, so it is not used |

The script asserts all of these identities on every run. It computes only boxplot summaries and the per-trial
QArm mean over joints that the paper script used. It recomputes no metrics.

## Example selection

* **Harmonic** uses `formal_harmonic_24`, the case designated by the paper figure script (the default in
  `make_harmonic_figures.py`, used for the current paper Figs. 1–2).
* **Other families** use `formal_<family>_01`. The paper designates no case for these families, so the first case
  by stable identifier was taken, without looking at performance.
* **QArm** uses `session_2026-09-09` test 1, the first best-30 trial by (session, numeric test number).

## Style

The figures follow the reference figures rather than the brief's colour list, as requested:
* bold serif titles and labels (Liberation Serif, metric-compatible with Times)
* bold DejaVu Sans tick labels
* sources and observers: 1 red, 2 yellow, 3 blue
* ground truth: solid black; RSS output: red dashed
* method order RSS, SOBI, PCA, ICA, FastICA (boxes and legends); colours as in the paper boxplots: RSS red, SOBI yellow, PCA blue, ICA green, FastICA purple
* SOBI trace in the QArm examples: dotted yellow
* boxes drawn as in the paper: median, IQR, 1.5 IQR whiskers, outliers, and mean ± SD diamonds
* no method tick labels; a shared colour key instead

The PDFs are vector with embedded TrueType fonts. The SVGs are vector, with text converted to paths.

## Items for the author

1. **Which RSS the simulation results show.** The simulation results (and Table I) use the *specialized-loss*
   RSS variant (`rss_specialized`). The manuscript text describes the zero-lag cross-correlation loss, which is
   the `rss_corr_baseline` arm, also stored in the same metrics file. The figure keeps the paper's choice; align
   the text or ask for the other arm.
2. **Example consistency.** `formal_harmonic_24` was originally picked as the *best* harmonic case. The other
   families use case 01, which is unselected. Setting `"harmonic": "formal_harmonic_01"` in `config.json` would
   make all four examples unselected.
3. **QArm offsets.** Both the RSS and the SOBI example traces are shown with joint assignment and sign only. The
   scoring also removes a constant mean offset before computing RMSE and NRMSE, so some joints look shifted. The
   SOBI offsets are recorded in `qarm_sobi_example_trace.json`. Applying the offset for display would need your
   approval; it is not applied.
4. **Metric names.** Fig. 2(a) is RMSE in rad, as in the sketch. Table I and the text report simulation NRMSE,
   which is not stored per case (the paper script derived it), so it was not substituted.

## Rebuilt Inkscape composites (`make_schematic_figures.py`)

`Source_Observer.svg` and `Correlation_Sensitivity.svg` were Inkscape composites of raster panels from
`RMD/paper_figures`. They are rebuilt in the style above:

```bash
/conda_stuff/envs/wearable_env/bin/python RSS_Paper_Figure/figures/make_schematic_figures.py
```

| Output | Size | Data |
| --- | --- | --- |
| `fig_source_observer` | 3.5 × 2.68 in (column; layout and aspect ratio of the original composite) | `formal_harmonic_24` sources/observers, first 6 s of 10.8 s (asserted identical to `harmonic_formal_harmonic_24/figure_data.npz`); geometry schematic redrawn from the SVG's coordinates |
| `fig_correlation_sensitivity` | 7.16 × 2.45 in | `RMD/paper_figures/correlation_sensitivity_linear/all_case_{nrmse,metrics}.csv`, family-averaged as the original script did (asserted equal to the saved tables) |

Provenance with input hashes is in `provenance_schematic.json`. Trace colours follow the legend (1 red, 2 yellow, 3 blue). The original raster panels had sources 1 and 3 the other way round, so they disagreed with their own legend.
