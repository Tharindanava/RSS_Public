# RSS v0.1.0: first public release

**Rotation Source Separation (RSS)** is a method for recovering latent rotations that were compounded about mutually orthogonal axes and observed through an unknown, misaligned sensor frame. This is the situation of a body-worn or robot-mounted IMU whose axes don't line up with the motion. Instead of fitting the nine free entries of a generic BSS mixing matrix, RSS fits a direction-cosine matrix constrained to SO(3). That takes **three rotation parameters**. This release is the reference implementation that accompanies the IEEE Signal Processing Letters paper *"RSS: Rotation Source Separation"*.

## Highlights

- **RSS solver** (`rss/`). It has a unit-quaternion model and an SO(3) unmixing matrix built with Rodrigues' formula, so orthonormality holds by construction.
  - Optimisers: Adam, SGD with momentum, and PSO.
  - Objectives: lagged cross-correlation, mutual information (GCMI, B-spline, KSG and soft-histogram estimators), and torsional rotational action.
  - Adaptive specialized regularizers: harmonic, chirp, filtered multi-lag and piecewise-sparse.
  - Optional SSA drift/noise preprocessing and proper-axis flip search.
- **CLI.** `python -m rss {validate, run-config, process-imu}` covers single synthetic cases, a single rigidly mounted IMU, and multi-segment, 18-segment human-motion recordings.
- **Reproducible validation.**
  - A synthetic study of 4 signal families × 50 seeded cases, compared against PCA, JADE-ICA, FastICA and SOBI baselines (`bss_baselines/`).
  - A correlation-sensitivity sweep over ρ from 0 to 0.95.
  - A **QArm** practical validation with encoder ground truth, which reproduces in about 2 minutes with `python -m qarm_rss_experiments.reproduce_recommended_pipeline`. It uses 65 usable tests from 2 sessions, and the data is included.
- **Analysis toolkit for RSS outputs.**
  - Hilbert analysis: instantaneous phase and frequency, and a left/right pair test.
  - Transfer entropy between limbs.
  - Rotating Poincaré section analysis.
  - Classic gait features.
  - An interactive **HMA Dashboard** (`python -m HMA_Dashboard`).
- **`rss_hpe`: hyperparameter-estimator research package.** This is an additive package that leaves the legacy `rss` untouched. It includes a simulator, a configuration portfolio, learned selectors (BC, ranker, PPO) and a locked-evaluation protocol. It is **experimental**, and its results are a negative result for learned selection (see "Known limitations").
- **Tests:** 666 passing and 6 skipped (340 legacy, 326 HPE).

## Headline results (paper Table I, mean |correlation| with ground-truth sources)

|                      |             RSS |   PCA |   ICA | FastICA |  SOBI |
| -------------------- | --------------: | ----: | ----: | ------: | ----: |
| Harmonic             | **0.889** | 0.683 | 0.655 |   0.649 | 0.641 |
| Filtered noise       | **0.891** | 0.712 | 0.682 |   0.679 | 0.708 |
| Chirp modulated      | **0.865** | 0.608 | 0.575 |   0.559 | 0.603 |
| Piecewise transient  | **0.928** | 0.759 | 0.748 |   0.751 | 0.743 |
| QArm (best 30 of 65) | **0.961** | 0.656 | 0.666 |   0.656 | 0.653 |

## Known limitations

- The RSS entries for the four simulated families use the **family-matched specialized-loss** variant, not plain zero-lag cross-correlation.
- The QArm figure is the **best 30 of 65 trials**, selected by RSS's own correlation with the encoder ground truth. Over all 65 trials, mean |r| is **0.807**: 0.942 on the 2026-09-09 session and 0.651 on the 2026-09-18 session.
- In the 2026-09-09 QArm session, which supplies 29 of the best 30 trials, the joint angles are strongly correlated. The median per-test maximum pairwise |ρ| is 0.59 and goes up to 0.94, so the uncorrelated-sources assumption does not hold there. RSS's advantage shrinks as source correlation grows.
- The QArm recipe (Adam, SSA off, piecewise-sparse regularizer) differs from the PSO plus plain cross-correlation recipe in the letter's algorithm section.
- The signs of the recovered modes are a free gauge and are not canonicalised. Correctness is a property of a left/right pair, not of a single signal.
- **`rss_hpe` findings:**
  - A single tuned fixed configuration (`psd_prior`) beats the legacy defaults and the manuscript's PSO on the main synthetic distribution, but **no learned selector beats that fixed configuration**.
  - On the decorrelated paper-style suite, the legacy defaults win.
  - Exact per-record source recovery isn't identifiable, so the equivalence-aware metric is the meaningful one.
  - Not done: a conditional BO baseline, QArm and hardware transfer, a raw-CNN branch, and full-scale PPO.

## Getting started

```bash
pip install -r requirements.txt          # Python ≥ 3.10; PyTorch is the only heavy dependency
python -m rss validate --output-root outputs/rss_validation --epochs 500
```

## Citation

Please cite the letter. See [CITATION.cff](CITATION.cff). MIT licensed.
