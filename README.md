# RSS — Rotation Source Separation

Reference implementation of **Rotation Source Separation (RSS)**: recovering the latent rotations that were
compounded about mutually orthogonal axes and observed through an unknown, misaligned orthonormal frame — the
situation of a body-worn or robot-mounted IMU whose axes do not line up with the axes of the motion.

RSS keeps the geometry of rotations in the model. The resultant rotation is a unit quaternion; expressing its vector
part in the source and in the observer basis gives a *linear change of basis constrained to SO(3)*, parameterised by
**three rotation parameters** instead of the nine free entries of a generic BSS mixing matrix. The recovery matrix is
fitted with an objective built from a distinguishing property of the sources — in the paper, mutual uncorrelatedness
(zero-lag cross-correlation). This repository contains exactly what is needed to reproduce the results of the manuscript
*RSS: Rotation Source Separation* (IEEE Transactions on Instrumentation and Measurement): the solver, the synthetic
validation and BSS baselines, the robot-arm (Quanser QArm) validation with its data, the human-gait study pipeline and the
paper-figure scripts.

<p align="center"><img src="docs/images/Source_Observer.png" width="760" alt="Three rotation sources, the misaligned observer frame, and the signals they generate"></p>

## Contents

| Paper | Component | Where | Entry point |
| --- | --- | --- | --- |
| Sec. IV | **RSS algorithm** (solver, quaternion model, losses, SSA preprocessing, real-data pipeline) | [`rss/`](rss) | `python -m rss {validate,run-config,process-imu}` |
| Sec. V, Figs. 2–3 | **Synthetic study** (200 cases) and the PCA / ICA / FastICA / SOBI baselines | [`notebooks/`](notebooks), [`bss_baselines/`](bss_baselines), [`scripts/run_formal_loss_comparison.py`](scripts) | `notebooks/rss_validation_specialized_losses.ipynb` |
| Sec. V-C, Fig. 4 | **Correlation sensitivity** (800 cases, linear ρ grid) | [`scripts/run_linear_correlation_sweep.py`](scripts/run_linear_correlation_sweep.py) | `python scripts/run_linear_correlation_sweep.py [workers]` |
| Sec. VI, Fig. 5 | **QArm practical validation** with the recordings | [`qarm_rss_experiments/`](qarm_rss_experiments), [`Sample_Data/QArm/`](Sample_Data) | `python -m qarm_rss_experiments.reproduce_recommended_pipeline` |
| Sec. VII, Table I, Fig. 6 | **Human gait study** (IK raw / SSA / SSA + RSS vs. the WBDS template) | [`rss_gait_validation/`](rss_gait_validation) → [`_revision/`](rss_gait_validation_revision) → [`_final/`](rss_gait_validation_final) → [`_processed/`](rss_gait_validation_processed) | `bin/run_*.sh` in each folder, in that order |
| Figs. 1–6 | **Paper figures** replotted from the saved results | [`RSS_Paper_Figure/figures/`](RSS_Paper_Figure/figures) | `make_figures.py`, `make_schematic_figures.py`, `make_gait_figure.py` |

Each folder has its own README with the details.

## Installation

Python ≥ 3.10 (developed and tested on 3.11, Linux). From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate     # or a conda environment
pip install -r requirements.txt
```

PyTorch is the only heavy dependency; install the build that matches your hardware from <https://pytorch.org> first if
you want a GPU (`compute_device` is `auto` / `cpu` / `cuda` / `cuda:<n>`).
Tested with PyTorch 2.11, NumPy 2.4, pandas 2.3, SciPy 1.17, scikit-learn 1.8.

The gait study (Section VII) additionally needs **OpenSim 4.6** with its Python bindings
(`conda install -c opensim-org opensim=4.6`).

Run every command from the repository root; the packages are imported from the working directory.

## Quick start

### Synthetic validation

```bash
python -m rss validate --output-root outputs/rss_validation --epochs 500
```

generates one deterministic synthetic case (three sources with pairwise |ρ| < 0.01 composed as rotations, expressed in
random right-handed source and observer frames, and converted to body-fixed integrated-gyro observations), fits RSS, and
writes metrics (`metrics.json`), recovered-versus-true source plots, axis geometry and the loss history.

The same from Python:

```python
from rss import RSSConfig, SimulationConfig, generate_validation_scenario, run_validation_for_scenario

scenario = generate_validation_scenario(SimulationConfig(seed=0, T=2000))
config = RSSConfig(optimizer="adam", epochs=500, observer_signal_model="integrated_body_rotation")
result = run_validation_for_scenario(scenario, config)

print(result.metrics["mean_abs_source_correlation"])   # recovered vs. true sources (matched, sign-corrected)
print(result.rss_result.recovery_matrix)               # the fitted 3x3 SO(3) direction-cosine matrix
print(result.rss_result.source_angles.shape)           # (3, T) recovered source angles in radians
```

To fit your own three observer-angle signals directly, call `rss.fit_rss(observer_angles, RSSConfig(...))` with an array of
shape `(3, T)`.

### One rigidly mounted IMU (robot arm, single sensor)

```bash
python -m rss process-imu \
  --csv path/to/combined_log_wide_<timestamp>.csv \
  --node-prefix OrbiX-Node-10_IMU1 --gyro-units deg \
  --sample-rate-hz 100 --bias-window-seconds 1.0 \
  --rss-optimizer adam --disable-ssa-preprocessing --epochs 400
```

reads `<prefix>_GX/_GY/_GZ`, averages the first `--bias-window-seconds` (sensor stationary) as a static gyro bias,
integrates to three body-rotation channels, fits RSS and writes `source_1/2/3` to `<csv stem>_rss_sources.csv`. The full
recipe used for the QArm validation is in [`qarm_rss_experiments/README.md`](qarm_rss_experiments/README.md).

### Multi-segment human-motion recordings

```bash
python -m rss run-config --config config.example.json \
  --output-root outputs/rss --sample-rate-hz 100 --include-time-seconds \
  --rss-optimizer adam --rss-loss-type lagged_cross_correlation --rss-lags 0 --epochs 500
```

processes every file listed in the JSON config (`[{"csv_path": ..., "compute_device": "auto"}]`) — wide-format logs of the
multi-node IMU platform with columns `<device>_<IMU>_{AX,AY,AZ,GX,GY,GZ}`, mapped to the 18 body segments in
`rss/sensor_layout.py` — and writes, per recording, `limb_angle_mode.csv` (three RSS modes per segment plus
`*_original_angle`), `limb_axes_mode.csv`, `limb_quaternion.csv` and `limb_quaternion_axis_angle.csv`. Use
`--allow-partial-limbs` for incomplete sensor sets and repeatable `--enable-output` / `--disable-output` for extra
diagnostics. See [`rss/README.md`](rss/README.md) for every option.

## The method in brief

Three independent rotations about orthogonal source axes $S_1,S_2,S_3$ with angles $\theta_{S_i}(t)$ compound into one
rotation, $q_Q = q_{S_3}\otimes q_{S_2}\otimes q_{S_1}$, which the sensor reports as three angles
$\theta_{R_j}(t)$ about its own misaligned orthonormal axes $R_1,R_2,R_3$. The scalar part of the quaternion is the same in
both frames and the vector parts are related by

$$\begin{bmatrix}x_S\\y_S\\z_S\end{bmatrix}=A\begin{bmatrix}x_R\\y_R\\z_R\end{bmatrix},\qquad A_{ij}=\hat S_i\cdot\hat R_j,\qquad A\in SO(3),$$

so $A$ is a direction-cosine matrix: its entries are source/observer axis dot products. RSS parameterises it with a rotation
vector, $A(\boldsymbol\omega)=\exp([\boldsymbol\omega]_\times)$, $\boldsymbol\omega\in[-\pi,\pi]^3$ (Rodrigues' formula),
so $A^\top A=I$ and $\det A=1$ by construction. For a candidate $A$ the source angles are recovered from the quaternion
components $(w,x_S,y_S,z_S)$ and the optimiser minimises a separation objective. The paper uses mutually uncorrelated sources,

$$\mathcal L(A)=\tfrac13\bigl\|\operatorname{offdiag}(R_s(A))\bigr\|_F^2 ,$$

with $R_s$ the correlation matrix of the three recovered source angles (the code's default: lagged cross-correlation with
`lags=(0,)`). The implementation offers more than the paper describes:

* **Optimisers** — Adam (default), momentum SGD, or particle swarm (`--rss-optimizer {adam,sgd,pso}`), with an exponential learning-rate schedule.
* **Objectives** — lagged cross-correlation (multi-lag, SOBI-like); mutual information with GCMI, B-spline, KSG or soft-histogram estimators; torsional rotational action.
* **Adaptive specialized regularizers** — harmonic spectral overlap, filtered multi-lag cross-correlation, chirp time-frequency overlap and piecewise sparse innovation, ramped on and off after loss plateaus (`--rss-adaptive-regularizer`; formulation in [`docs/RSS_Specialized_Losses_Formulation.pdf`](docs/RSS_Specialized_Losses_Formulation.pdf)).
* **Optional** quaternion-reconstruction constraint, periodic proper-axis flip search, SSA drift/noise preprocessing for real recordings, and the legacy six-parameter symmetric mixing matrix.

The solver code is `rss/solver.py` (fit, losses, optimisers) on top of `rss/model.py` (quaternion composition and basis change).

## Reproducing the paper

All synthetic scenarios are generated from fixed seeds, so the experiments are exactly repeatable.

**Synthetic study (Section V, Figs. 2–3)** — four signal families (harmonic, filtered noise, chirp-modulated, piecewise transient), 50 cases each
(200 total), three sources per case, 720–1080 samples at 100 Hz, three amplitude tiers (0.22–1.30 rad), pairwise |ρ| < 0.01.
[`notebooks/rss_validation_specialized_losses.ipynb`](notebooks/rss_validation_specialized_losses.ipynb) runs RSS and the
PCA / JADE-ICA / FastICA / SOBI baselines in [`bss_baselines/`](bss_baselines) and writes
`notebooks/artifacts/rss_validation_specialized_losses/` (about 4.9 GB, many hours of compute; not distributed).
[`notebooks/rss_validation.ipynb`](notebooks/rss_validation.ipynb) is the plain zero-lag cross-correlation version of the same study.
Set `QUICK_MODE = True` for a smoke run.

**Correlation sensitivity (Section V-C, Fig. 4)** — the same study with the decorrelation replaced by an exact equicorrelation
ρ ∈ {0, 0.05, …, 0.95} (20 levels × 4 families × 10 replicates = 800 cases):

```bash
python scripts/run_linear_correlation_sweep.py 40      # resumable; writes outputs/correlation_sensitivity_linear/case_metrics/
```

The notebooks sweep a 10-level logarithmic grid instead. RSS depends on source independence, and its advantage over
the baselines shrinks as ρ grows.

<p align="center"><img src="docs/images/Correlation_Sensitivity.png" width="760" alt="NRMSE and ground-truth correlation of RSS and the baselines versus inter-source correlation"></p>

**QArm practical validation (Section VI, Fig. 5)** — a gripper-mounted IMU on a Quanser QArm following random multisine joint
trajectories, with encoder ground truth (`Sample_Data/QArm`, 65 usable tests from two sessions). Reproduce the whole analysis in about two minutes:

```bash
python -m qarm_rss_experiments.reproduce_recommended_pipeline     # writes outputs/rss/QArm_Adam_NoSSA_Piecewise/
```

**Human gait study (Section VII, Table I, Fig. 6)** — four chained pipelines; each reads the previous ones read-only:

```bash
bash rss_gait_validation/bin/run_pilot.sh && bash rss_gait_validation/bin/run_full.sh   # inventory, split, events, IK raw (P1) and IK SSA (P2)
bash rss_gait_validation_revision/bin/run_all.sh                                         # imported by the final stage
bash rss_gait_validation_final/bin/run_all.sh                                            # figure helpers, joint definitions
bash rss_gait_validation_processed/bin/run_all.sh                                        # IK SSA + RSS; Table I (participant P01)
```

The scripts default to `PY=/conda_stuff/envs/wearable_env/bin/python`; set `PY` to your interpreter.
The in-house gait data of the study's scope are **included** (pseudonymised participants P01 and P02, flat terrain,
0,0 footwear, 45 walking bouts): the raw recordings in `Sample_Data/Inhouse_Gait_Dataset/` and the processed RSS mode files
in `Sample_Data/Inhouse_Gait_Dataset_Processed/` (`limb_angle_mode.csv` from `python -m rss run-config` with axis-flip
correction, see [`docs/adaptive_axis_flip_report.md`](docs/adaptive_axis_flip_report.md)). The frozen split
(`rss_gait_validation/manifests/split_manifest.csv`) is included too. Download separately: the public WBDS dataset
(Fukuchi et al., 2018) and the Rajagopal model from the OpenSense gait dataset, both under `Sample_Data/Public_Datasets/`
(paths in [`rss_gait_validation/code/rgv/paths.py`](rss_gait_validation/code/rgv/paths.py)).

**Figures** — [`RSS_Paper_Figure/figures/`](RSS_Paper_Figure/figures) replots Figs. 1–6 from the saved results above
(`make_schematic_figures.py`: Figs. 1 and 4; `make_figures.py`: Figs. 2, 3 and 5; `make_gait_figure.py`: Fig. 6 and Table I).
Point the input paths in `RSS_Paper_Figure/figures/config.json` (and `RMD_FIGS` in `make_schematic_figures.py`) at your
regenerated `notebooks/artifacts/…`, `outputs/…` folders before running them; the QArm per-joint metrics are read from git
commit `2d12cbc`. Every input is listed with its SHA-256 in the `provenance_*.json` files.

**Summary numbers** (mean absolute correlation with the ground-truth sources):

| | n | RSS | PCA | ICA | FastICA | SOBI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Harmonic | 50 | **0.889** | 0.683 | 0.655 | 0.649 | 0.641 |
| Filtered noise | 50 | **0.891** | 0.712 | 0.682 | 0.679 | 0.708 |
| Chirp modulated | 50 | **0.865** | 0.608 | 0.575 | 0.559 | 0.603 |
| Piecewise transient | 50 | **0.928** | 0.759 | 0.748 | 0.751 | 0.743 |
| QArm (best 30 of 65) | 30 | **0.961** | 0.656 | 0.666 | 0.656 | 0.653 |

Four things to know when you use or quote these numbers:

* The RSS entries of the four simulated families are the **family-matched specialized-loss** variant
  (`rss_specialized`), not plain zero-lag cross-correlation.
* The QArm entry is the **best 30 of 65 trials**, selected by RSS's own correlation with the encoder ground truth; over
  all 65 trials RSS reaches a mean |r| of **0.807** (0.942 on the 2026-09-09 session, 0.651 on the 2026-09-18 session). The baselines
  were scored on the same 30 windows. See [`qarm_rss_experiments/README.md`](qarm_rss_experiments/README.md).
* The QArm recipe is Adam with SSA preprocessing off and the `piecewise_sparse_innovation` adaptive regularizer, not the
  PSO + plain cross-correlation objective described in the paper's algorithm section.
* Only the 2026-09-18 QArm session used decorrelated joint trajectories. In the 2026-09-09 session — 29 of the 30 best trials — the
  measured joint angles are strongly correlated (median per-test maximum pairwise |ρ| 0.59, up to 0.94), so the "sources
  kept uncorrelated" condition does not hold for most of the QArm column. Details in the QArm README.

Tests: `python -m pytest tests` (see [Tests](#tests)).

<p align="center"><img src="docs/images/RSS_Results.png" width="760" alt="RSS-recovered source angles and axes overlaid on the ground truth"></p>

## Repository layout

```text
rss/                            the RSS algorithm: solver, quaternion model, losses, SSA, simulation, evaluation,
                                recorded-IMU pipeline (sensor layout, CSV input, exporters), CLI
bss_baselines/                  PCA, JADE-ICA, FastICA, SOBI baselines and the correlation-sensitivity study
notebooks/                      validation notebooks (zero-lag and specialized losses)
scripts/                        formal loss-comparison job and the linear correlation-sensitivity sweep (Fig. 4)
qarm_rss_experiments/           QArm practical validation: analysis code, hardware runners, signal bank, reference results
Sample_Data/                    raw recordings: QArm/ and the pseudonymised gait recordings of the paper's scope
rss_gait_validation*/           human gait study (four chained pipelines: code, configs, run scripts, frozen manifests)
RSS_Paper_Figure/figures/       scripts that replot the paper's figures from the saved results
tests/                          unit tests for rss, bss_baselines and the QArm tooling
docs/                           README images, specialized-loss formulation, axis-flip report
config.example.json             template for `python -m rss run-config`
```

## Tests

```bash
python -m pytest tests
```

The suite covers the solver, simulation and notebook (an end-to-end quick-mode execution of `rss_validation.ipynb`), baselines, the
correlation-sensitivity study and the QArm tooling. None needs hardware or the QUARC API.

## Data and privacy

The repository includes the QArm recordings (no human participants) and the human gait recordings used in the paper's
gait study: two participants, pseudonymised as P01 and P02, flat-terrain walking in the 0,0 footwear condition only. They
contain IMU signals only (no video, optical or personal data). The gait data were collected under Ethical Clearance
ERC/FoE/2025/001 (Faculty of Engineering, University of Peradeniya) with informed consent. Other terrains and footwear
conditions of the in-house dataset are not distributed. Layout: [`Sample_Data/README.md`](Sample_Data/README.md).

## Known limitations

* **Source independence is an assumption.** With the zero-lag cross-correlation objective, accuracy degrades as the true
  sources become correlated (see the sensitivity study); the objective should be matched to the property that actually
  distinguishes the sources in your application — that is what the specialized losses and MI/action objectives are for.
* **Sign and ordering are not identifiable.** Signs are whatever the optimiser converged to and modes keep the optimiser's
  order unless `--rss-mode-order amplitude` is given; use pair tests or a reference to fix signs.
* **Axes are in the sensor frame.** Recovered axes are expressed in the raw IMU frame; no anatomical calibration is applied.
* **Geometry matters.** A rank-deficient rig (e.g. two parallel joints seen by one IMU) is not an identifiable three-source separation.
* Mode 1 of an RSS segment is a latent motion proxy, not a validated anatomical joint angle.

## Citation

If you use this code, please cite the paper (GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{navarathne_rss,
  title   = {{RSS}: Rotation Source Separation},
  author  = {Navarathne, Tharinda and Adhikari, Sachintha and Meghapathirana, Nadeera and Godaliyadda, Roshan and Ekanayake, Parakrama},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {TODO},
  note    = {TODO: volume, pages, DOI}
}
```

## License

Released under the [MIT License](LICENSE).
