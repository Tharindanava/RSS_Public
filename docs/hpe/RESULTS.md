# RSS hyperparameter estimator: results, evidence and limitations

Status: all experiments listed below are **finished**; nothing is running; nothing is committed to git.
Every number comes from files under `outputs/hpe/` (git-ignored). Report files: `outputs/hpe/pilot/reports/*`.
Companion documents: `docs/hpe/CONVENTIONS.md` (conventions, 8 legacy inconsistencies), `docs/hpe/PROGRESS.md` (history / resume
guide), `rss_hpe/README.md` (usage).

## 0. Summary (read this first)

1. **The pipeline is complete, tested and was run at full dataset scale** (10,000-case core dataset, 70/15/15 parent-group split,
   frozen source prior, loss scales, ~197k RSS runs in configuration archives, 13 PPO runs, locked test, replication and OOD suites).
   Legacy RSS is untouched (full suite: **666 passed, 6 skipped** = 340 legacy + 326 HPE).
2. **Exact (strict-label) source recovery is not achieved by any method, including the truth-assisted per-case oracle** on this
   dataset (best strict success 5.7% for the oracle, 1-3% for deployable methods). Strict labels are not identifiable per record
   (Sec. 3). The equivalence-aware track (best of the 24 signed permutations) is the meaningful accuracy measure; median frame
   error of the best deployable method is ~9.7 degrees (oracle 5.1 degrees).
3. **A single tuned fixed configuration beats the legacy RSS defaults and the manuscript's 80,000-unit PSO on the main test
   distribution** (paired, parent-group bootstrap CI excludes 0): +0.31 strict reward and +0.74 equivalence reward at the same
   4,000-unit budget as the legacy baseline (the cheapest equivalence-track entry needs only ~333 units). The gain comes from the *loss/prior choice* (`psd_prior`: spectral overlap under the frozen source prior)
   and cheaper optimizers (L-BFGS x4), **not** from learning.
4. **No learned selector (supervised BC, regression ranker, categorical PPO, hybrid PPO, sequential PPO, scorer re-ranking) beats the
   tuned fixed configuration**; all are within bootstrap noise of it (or worse). PPO policies converge to the fixed configuration.
   The oracle headroom (+0.49 eq / +0.68 strict) is largely selection on seed noise and is not captured by any predictor of the
   observable features. **This is a negative result for the learned-HPE hypothesis at the trained scale.**
5. **Distribution shift reverses the ranking:** on the 200-case paper-style replication suite (exactly decorrelated sources) the
   legacy correlation defaults beat the tuned fixed configuration (eq reward 1.67/1.87 vs 1.00), and no learned selector noticed.
   On the OOD stress suite nothing recovers strict labels (0/300) and learned selectors are indistinguishable from the fixed
   configuration.
6. Not done: conditional Bayesian-optimisation baseline, QArm / hardware transfer, raw-CNN feature branch, a PPO run at the
   full-data scale of the YAML `main` budget beyond what is listed (the `main.yaml` config is the pilot config with a different
   run name; training used 1,500 of the supported training groups and 40 PPO updates of 256 rollouts).

## 1. Implemented vs tested vs trained

| Component | Implemented | Tested (pytest) | Trained / executed at scale |
|---|---|---|---|
| Legacy audit, regression fixture, adapter backend (`backend="legacy"`) | yes | yes (`test_hpe_legacy_regression`) | used as baseline (defaults, equal-budget, manuscript PSO) |
| Geometry (numpy + torch), rotation vectors, conventions | yes | yes | yes |
| Solvers PSO/DE/Adam/L-BFGS + work-unit budget | yes | yes (PSO reproduces legacy PSO to 1e-9) | yes |
| Preprocessing: known-reference bias, legacy-SSA adapter, quaternion MSSA, cache | yes | yes | yes (portfolio entries) |
| Loss registry + joint AR source prior (frozen) | yes | yes | prior trained (5,582 clean sources), scales fitted (train only) |
| Simulator, dataset I/O, integrity checks, 70/15/15 parent split | yes | yes | 10,000 core + 200 replication + 1,000 OOD cases |
| Features (Fourier, Chebyshev, wavelet, covariance/PCA, masks, train-only norm.) | yes | yes | D = 518, all 11,200 cases |
| EDMD features | yes (flag, off) | partly | **not** used in any trained policy |
| Raw-CNN branch | flag only | no | **not trained** |
| Categorical portfolio policy + masks | yes | yes | PPO 3 seeds (strict), 3 seeds (eq), random-init ablation |
| Hybrid conditional policy (exact latent likelihoods, masks) | yes | yes (incl. NaN-gradient regression) | PPO 2 seeds per track, bank-distillation warm start |
| Supervised baselines (BC, ranker, quality scorer) | yes | yes | trained on the 1,500-group bank |
| Sequential controller M4 (opt-in) | yes | yes | 1 seed per track (25 updates x 64 episodes) |
| Rewards (strict, equivalence, failure -6), truth isolation | yes | yes | yes |
| Checkpoint/resume, archive resume, budget accounting | yes | yes (interrupted-run resume in smoke) | used across repeated pauses and restarts |
| Inference without truth (`infer`) | yes | yes (smoke + tests) | exercised on a test record without a truth file |
| Locked evaluation | yes | yes | test (strict, eq), replication, OOD: each spent once |
| Conditional BO / SMAC baseline | **no** | -- | -- |
| QArm physical calibration / hardware transfer | **no** | -- | -- (unresolved, Sec. 8) |

## 2. Dataset coverage

`outputs/hpe/datasets/main` (generator `rss_hpe_sim_v1`, master seed 42, labelling mechanism `axis_specific_prior`, 1.5 GB):
11,200 cases = 11,200 parent groups; integrity checks (hashes, split isolation, public-only observer files, clean known-frame
round trip < 1e-10) pass.

| regime | support class | train | val | test |
|---|---|---|---|---|
| clean_independent | supported | 836 | 179 | 179 |
| noisy_independent | supported | 1266 | 271 | 271 |
| correlated_clean | supported | 732 | 157 | 157 |
| correlated_noisy | supported | 929 | 199 | 199 |
| known_rest_bias | supported | 824 | 177 | 176 |
| true_offset_slow_motion | supported | 563 | 121 | 121 |
| hybrid_hard | supported | 432 | 92 | 93 |
| exchangeable | ambiguous control | 357 | 76 | 76 |
| symmetric_near_identical | ambiguous control | 278 | 60 | 60 |
| unanchored_bias | unsupported control | 374 | 80 | 80 |
| geometry_violation | unsupported control | 330 | 71 | 71 |
| singular_pitch | unsupported control | 79 | 17 | 17 |
| **core total** | | **7000** | **1500** | **1500** |

Plus `replication` (200 paper-style decorrelated cases, regime `paper_replication`) and `ood` (1,000 stress cases, regime
`ood_stress`). Support classes over all 11,200 cases: supported 8,174, unsupported 2,119, ambiguous 907. Locked evaluations used a
parent-group subsample of 800 test groups (630 supported), all 200 replication cases, 300 OOD groups.

## 3. Identifiability findings (why strict-label recovery fails)

* Zero-lag decorrelation has spurious exact solutions (3 rotation parameters, 3 pairwise correlations): PSO reaches loss ~1e-11 at
  frames 90-135 degrees from the truth (encoded in `test_zero_lag_decorrelation_has_spurious_exact_solutions`).
* Diagnostics (scripts in `docs/hpe/experiments/`): the PCA frame of the quaternion-vector covariance is ~20 degrees from the truth
  *up to relabelling* (90% < 45 degrees) but ~54 degrees with variance-order labels; best-of-24 relabelling chosen by the psd,
  prior or correlation objective, and a trained discriminative label resolver (top-1 14% vs 4% chance), all FAIL to pick the
  physical labelling; an MLP frame regressor from features overfits (val 133-138 degrees). Conclusion: sign/permutation labels are not
  identifiable per record in this distribution, so strict success is bounded far below 1 for every method.
* Even the true frame on the *noisy* observer only scores strict 3.15 / 57% success (corruption floor); the clean ceiling is 6.0.
* Frozen source prior (200 epochs, train 5,582 / val 1,196 sources; best val NLL -14.48 at epoch 194 from -8.89, 278 s; the run
  did not early-stop): ranking true vs wrong frames is strong only on clean independent sources (AUC vs Haar frames ~0.95; 0.72
  correlated; 0.79 after MSSA denoising). On the *actual* validation observer records (supported, n = 150) the AUC is only
  0.62 (vs Haar frames), 0.57 (vs axis permutations), 0.58 (vs 0.05 rad perturbations); ambiguous 0.61/0.60/0.59; OOD
  0.60/0.57/0.53. The prior is therefore a weak discriminator on noisy data.

## 4. Pilot, profiling and compute

* Profile (serial, 1 thread, p50 s/run at 4,000 work units): PSO / DE 0.5-0.9 s; Adam x4 2.1 s; L-BFGS x4 0.14 s (converges in
  ~273 units); HSIC 1.9 s (m_max 128); joint prior 4.1 s (384 AR steps); manuscript PSO (80 x 1000) 28 s; legacy defaults 0.6 s;
  features 3.4 ms/record. Throughput with 48-50 workers on 56 logical cores: ~12 runs/s. Everything ran on CPU float64
  (`run.device: cpu`); the GPU was not used.
* Pilot: 256 supported train groups x 16 configurations x 2 seeds = 8,192 runs (8,010 valid), 703 s at 48 workers. It led to the
  extended 23-entry portfolio around `psd_prior` and to the equivalence reward track.
* Configuration archives (run counts are unique cache keys; time = summed per-run wall time; budget = summed work units):

| archive | runs | solver CPU-hours | work units |
|---|---|---|---|
| bank_train (1,500 supported groups x 23 configs x 2 seeds) | 67,960 | 76.5 | 249.7 M |
| bank_val (600 groups x 23 x 3 paired seeds) | 40,731 | 52.7 | 149.8 M |
| bank_test (800 groups x 23 x 3) | 54,345 | 59.9 | 199.8 M |
| bank_ood (300 groups) | 20,373 | 26.9 | 74.9 M |
| bank_replication (200 cases) | 13,782 | 11.8 | 50.6 M |
| **total** | **197,191** | **227.9** | **724.9 M** |

  plus a few thousand additional runs per split for legacy / manuscript PSO / hybrid-policy / scorer evaluations.
* PPO: 13 runs, each 40 updates x 256 rollouts = 10,240 RSS runs (~31 s/update, ~21 min/run at 50 workers); sequential: 25
  updates x 64 episodes. Runs: categorical warm-started x3 seeds per track (strict, equivalence), random-init x1, hybrid x2 per
  track, sequential x1 per track. These are *pilot-scale* training budgets, far below an exhaustive search.

## 5. Validation (600 parent groups; 476 supported; 3 paired solver seeds)

Strict-selection tuned fixed entry `de32_psd_prior` (4,000 units); equivalence-selection fixed entry `lbfgs4_psd_prior` (~378
units). Supported stratum (strict reward / eq reward; CIs in `reports/val_comparison.md`, `val_eq_comparison.md`):

| method | strict | eq | work units |
|---|---|---|---|
| tuned fixed (strict track, de32_psd_prior) | -0.442 | 1.140 | 4000 |
| tuned fixed (eq track, lbfgs4_psd_prior) | -0.453 | 1.302 | 378 |
| legacy defaults | -0.735 | 0.580 | 600 |
| legacy, equal budget (Adam stretched to 4,000 units) | -0.734 | 0.604 | 3992 |
| manuscript PSO (119 cases) | -0.681 | 0.664 | 80,001 |
| supervised BC | -0.444 | 1.142 | 3716 |
| supervised ranker | -0.480 | 1.171 | 3221 |
| scorer re-rank of 4 random entries | -0.561 | 0.940 | 3268 |
| PPO categorical s0 / s1 / s2 | -0.442 / -0.453 / -0.442 | 1.140 / 1.302 / 1.140 | 4000 / 378 / 3992 |
| PPO hybrid (2 seeds) | -0.391 / -0.488 | 1.041 / 1.194 | 3985 / 3266 |
| sequential M4 | -0.453 | 1.291 | 1182 |
| oracle bank (truth-assisted, not deployable) | 0.208 | 1.178 | 3463 |

The fixed entry, the selections `reports/selection.json` / `selection_eq.json` and all checkpoints (`ckpt_best`) were frozen
from validation before any test evaluation. No seed selection on test (all seeds of every family are reported).

## 6. Locked test (800 parent groups; 630 supported; 3 paired solver seeds; 95% parent-group bootstrap CIs)

Lock files: `reports/test.lock.json` (strict), `reports/test_eq.lock.json` (equivalence). Both tracks are two scorings/selections
on the same test cases and the shared 54,345-run test bank; each lock forbids a second run without `--allow-rerun`.
Supported stratum:

| method | strict reward [CI] | strict succ. | eq reward [CI] | eq succ. | eq frame deg (median) | work units |
|---|---|---|---|---|---|---|
| **fixed_tuned** (strict-track entry `de32_psd_prior`) | -0.376 [-0.423, -0.326] | 0.011 | 1.248 [1.168, 1.325] | 0.057 | 8.7 | 4000 |
| **fixed_tuned** (eq-track entry `lbfgs4_psd_prior`) | -0.374 [-0.434, -0.308] | 0.029 | 1.377 [1.284, 1.472] | 0.120 | 9.7 | 333 |
| legacy defaults | -0.686 [-0.720, -0.653] | 0.000 | 0.604 [0.56, 0.65] | 0.006 | 27.0 | 601 |
| legacy, equal budget | -0.686 [-0.720, -0.652] | 0.000 | 0.642 [0.60, 0.69] | 0.013 | 24.8 | 4000 |
| manuscript PSO (157 cases) | -0.691 [-0.754, -0.631] | 0.000 | 0.731 [0.63, 0.83] | 0.006 | 24.5 | 80,001 |
| random entry (mean) | -0.580 | 0.005 | 0.723 | 0.025 | 25.0 | 3672 |
| supervised BC (strict-trained / eq-trained) | -0.379 / -0.398 | 0.011 / 0.029 | 1.247 / 1.365 | 0.058 / 0.116 | 8.8 / 10.4 | 3749 / 948 |
| supervised ranker (strict-trained / eq-trained) | -0.356 / -0.395 | 0.018 / 0.026 | 1.297 / 1.369 | 0.079 / 0.114 | 9.1 / 10.1 | 3268 / 1879 |
| scorer re-rank (4 random; strict-trained / eq-trained) | -0.454 / -0.489 | 0.012 / 0.013 | 1.008 / 1.127 | 0.063 / 0.066 | 16.3 / 13.9 | 3290 / 3263 |
| PPO categorical s0 / s1 / s2 (strict-trained) | -0.376 / -0.375 / -0.375 | 0.011 / 0.029 / 0.011 | 1.248 / 1.377 / 1.249 | 0.057 / 0.120 / 0.057 | 8.7 / 9.7 / 8.7 | 4000 / 337 / 3994 |
| PPO categorical random-init (strict-trained) | -0.374 | 0.029 | 1.377 | 0.120 | 9.7 | 333 |
| PPO categorical s0 / s1 / s2 (eq-trained) | -0.375 / -0.376 / -0.378 | 0.029 | 1.378 / 1.378 / 1.381 | 0.120 | 9.7 / 9.8 / 9.9 | 349 / 354 / 430 |
| PPO hybrid s0 / s1 (strict-trained) | -0.365 / -0.380 | 0.017 / 0.021 | 1.199 / 1.314 | 0.074 / 0.101 | 9.4 / 9.8 | 4000 / 3308 |
| PPO hybrid s0 / s1 (eq-trained) | -0.405 / -0.451 | 0.023 / 0.022 | 1.344 / 1.358 | 0.102 / 0.115 | 10.3 / 10.9 | 2369 / 2162 |
| sequential M4 (strict-trained / eq-trained) | -0.374 / -0.585 | 0.029 / 0.007 | 1.374 / 0.889 | 0.119 / 0.038 | 9.7 / 21.4 | 1141 / 2948 |
| oracle bank (truth-assisted) | 0.303 / -0.316 | 0.057 / 0.036 | 1.281 / 1.862 | 0.099 / 0.169 | 10.5 / 5.1 | 3471 / 3411 |
| true frame, clean observer (ceiling) | 6.000 | 1.000 | 6.000 | 1.000 | 0 | 0 |
| true frame, noisy observer (corruption floor) | 3.148 | 0.571 | 3.149 | 0.571 | 0 | 0 |

(Where two numbers are given, they come from the strict-track and the equivalence-track locked runs respectively; the "strict" and
"eq" columns score the same selected runs under both rewards.)

Paired differences on the supported test cases (reward of the primary track of each run; parent-group bootstrap, 2,000 draws;
computed from `test_per_case.csv` / `test_eq_per_case.csv`):

| comparison | strict track: diff [CI] | equivalence track: diff [CI] |
|---|---|---|
| tuned fixed - legacy defaults | +0.311 [+0.259, +0.363] | +0.773 [+0.674, +0.873] |
| tuned fixed - legacy equal budget | +0.311 [+0.258, +0.366] | +0.735 [+0.638, +0.825] |
| tuned fixed - manuscript PSO (157 cases) | +0.402 [+0.295, +0.518] | +0.709 [+0.533, +0.895] |
| tuned fixed - supervised BC | +0.004 [-0.007, +0.015] | +0.012 [-0.010, +0.036] |
| tuned fixed - supervised ranker | -0.020 [-0.063, +0.023] | +0.008 [-0.014, +0.030] |
| tuned fixed - PPO hybrid s0 | -0.010 [-0.059, +0.044] | +0.033 [-0.006, +0.074] |
| tuned fixed - sequential | -- | +0.488 [+0.416, +0.562] |
| PPO categorical s1 - tuned fixed | +0.001 [-0.063, +0.072] | -- |

Reading: only the comparisons with the legacy baselines and the sequential controller have CIs excluding zero. Every learned
selector is statistically indistinguishable from the best fixed configuration (and PPO s1 / random-init match the strict-track
reward of `de32_psd_prior` at ~12x fewer work units by selecting `lbfgs4_psd_prior`).

Per-regime (equivalence-track run; eq reward of tuned fixed `lbfgs4_psd_prior` / median eq frame deg / legacy defaults / oracle):

| regime (n test groups) | tuned fixed eq | eq frame deg | legacy | oracle |
|---|---|---|---|---|
| clean_independent (98) | 2.18 | 4.0 | 0.98 | 2.73 |
| noisy_independent (141) | 1.46 | 4.9 | 0.76 | 1.87 |
| true_offset_slow_motion (68) | 1.94 | 7.0 | 0.25 | 2.37 |
| known_rest_bias (87) | 1.19 | 13.7 | 0.35 | 1.79 |
| correlated_clean (82) | 1.15 | 15.9 | 0.66 | 1.67 |
| correlated_noisy (107) | 0.80 | 17.0 | 0.59 | 1.31 |
| hybrid_hard (47) | 0.66 | 14.6 | 0.28 | 1.03 |
| exchangeable (46, ambiguous) | 1.50 | 13.4 | 0.61 | 2.19 |
| symmetric_near_identical (33, ambiguous) | 0.21 | 57.2 | 0.21 | 0.70 |
| unanchored_bias (43, unsupported) | 0.62 | 8.0 | 0.33 | 0.85 |
| geometry_violation (39, unsupported) | 1.17 | 7.8 | 0.74 | 1.65 |
| singular_pitch (9, unsupported) | 1.55 | 6.1 | 0.78 | 2.23 |

Strict-label reward is negative in every regime for every deployable method; the ambiguous symmetric regime is unrecoverable
(57 degrees) as designed, and unsupported controls are reported descriptively only (no recovery claim is made for them).

## 7. Replication and OOD suites (locked, one run each)

Replication (200 paper-style decorrelated cases, `reports/replication_comparison.md`):

| method | strict | eq | eq frame deg (median) | work units |
|---|---|---|---|---|
| legacy defaults | -0.170 | 1.674 | 12.8 | 598 |
| legacy, equal budget | -0.120 | 1.874 | 13.3 | 3980 |
| tuned fixed (`de32_psd_prior`) | -0.230 | 1.002 | 29.7 | 4000 |
| PPO / BC / ranker / sequential / hybrid | -0.219 ... -0.234 | 0.974 ... 1.059 | 28.5 ... 29.7 | 251 ... 4000 |
| oracle bank | 0.750 | 1.781 | 15.1 | 3603 |

On data that exactly satisfies the legacy decorrelation assumption, the legacy loss is better by ~0.7-0.9 eq reward than the
configuration tuned on the main distribution, and **none of the learned selectors detected the shift** (the training banks do not
contain this regime). The oracle's strict reward (0.75) shows that entries that would have won are in the bank.

OOD stress (300 groups, `reports/ood_comparison.md`): tuned fixed -0.523 strict / 0.564 eq; legacy -0.687 / 0.373 (equal budget
-0.682 / 0.368); PPO categorical -0.523...-0.535 / 0.564...0.580; hybrid -0.546, -0.540 / 0.567, 0.581; sequential -0.537 / 0.566; BC
-0.526; ranker -0.534; scorer re-rank -0.558 / 0.490; oracle -0.062 / 0.601. **Strict success is 0/300 for every method**; even the
true frame on the noisy OOD observer only reaches strict success 1.3% (floor 0.968), i.e. OOD corruption largely removes the
information needed.

## 8. Limitations and unresolved items

* **Strict labels are not identifiable per record** (Sec. 3). All accuracy claims should be read on the equivalence track.
* **No evidence that learned hyperparameter selection helps** at the tested scale (1,500 training groups, 23-entry portfolio, 40 PPO
  updates x 256 rollouts, <= 3 seeds). A larger or richer search space, other features or more training might change this; the
  oracle headroom shown here is not evidence for it (selection on seed noise; within-(case, config) reward std ~0.21).
* **Policies are not robust to distribution shift** (replication, OOD): they behave like the fixed configuration. The headline gain
  over legacy defaults is specific to the main synthetic distribution and its `axis_specific_prior` labelling mechanism.
* **Choices made after seeing results:** the equivalence reward track and the 23-entry extended portfolio were added after the pilot
  showed strict failure. They were fixed and validated before the locked test, but they are post-hoc relative to the original plan. The
  tuned fixed entry per track was chosen on the training bank and confirmed on validation.
* **Weak source prior on noisy data** (Sec. 3); prior-based entries are unmasked only because the prior exists; they are no better than
  `psd_prior` on the strict track.
* **Not implemented / not trained:** conditional Bayesian optimisation (SMAC) baseline; raw-CNN feature branch; EDMD features exist
  but no trained policy uses them; no training at the full `main` scale; no hardware transfer.
* **QArm physical calibration is unresolved.** `Sample_Data/QArm/*/Ground_Truth` contains joint commands/encoder angles, not the
  orthogonal sensor-to-sensor transform, and the command-to-encoder lag and orientation reference are unknown
  (`docs/hpe/CONVENTIONS.md`, item 7). QArm data were therefore **not** used for supervision or evaluation, and no claim is made
  about real-hardware performance.
* Throughput numbers are CPU-only (no GPU use).
* Nothing has been committed; the working tree contains new untracked `rss_hpe/`, `tests/hpe/`, `tests/fixtures/hpe/`, `configs/`,
  `docs/hpe/`, and the supplied design documents.

## 9. Exact commands

```bash
cd /marc-projects/Wearables/repos/RSS
PY=/conda_stuff/envs/wearable_env/bin/python
C="--config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main"

# tests (legacy + HPE): 666 passed, 6 skipped (~3 min)
$PY -m pytest tests -q -p no:cacheprovider
$PY -m pytest tests/hpe -q -p no:cacheprovider                      # 326 HPE tests only

# audit of legacy conventions + 16-case end-to-end smoke (all stages, ~1 min)
$PY -m rss_hpe audit
$PY -m rss_hpe smoke --config configs/hpe/smoke.yaml --cases 16 --output outputs/hpe/smoke

# data
$PY -m rss_hpe generate --config configs/hpe/pilot.yaml --output outputs/hpe/datasets/main --suite all --workers 24   # 10,000 core + 200 + 1,000
$PY -m rss_hpe check-data --dataset outputs/hpe/datasets/main

# stages (all resumable; run dir = outputs/hpe/pilot)
$PY -m rss_hpe fit-features     $C --workers 24
$PY -m rss_hpe fit-source-prior $C
$PY -m rss_hpe fit-loss-scales  $C
$PY -m rss_hpe profile          $C --cases 12
$PY -m rss_hpe evaluate-portfolio $C --split train --pilot --workers 48     # optional 256-group pilot
$PY -m rss_hpe evaluate-portfolio $C --split train --groups 1500 --workers 50
$PY -m rss_hpe evaluate-portfolio $C --split val   --groups 600  --workers 50
$PY -m rss_hpe warm-start         $C                              # add --track equivalence for the eq track
$PY -m rss_hpe hybrid-warm-start  $C --policy hybrid              # add --track equivalence
bash outputs/hpe/pilot/run_ppo_batch.sh                           # 13 PPO runs, idempotent / resumable

# validation (freezes selections), locked test, suites  (checkpoint names as in outputs/hpe/pilot/run_suites.sh)
P=outputs/hpe/pilot/ppo
CK="--checkpoint ppo_cat_s0=$P/categorical_portfolio_warm_seed0/ckpt_best.pt --checkpoint ppo_cat_s1=$P/categorical_portfolio_warm_seed1/ckpt_best.pt \
    --checkpoint ppo_cat_s2=$P/categorical_portfolio_warm_seed2/ckpt_best.pt --checkpoint ppo_hybrid_s0=$P/hybrid_warm_seed0/ckpt_best.pt \
    --checkpoint ppo_hybrid_s1=$P/hybrid_warm_seed1/ckpt_best.pt --checkpoint sequential=$P/sequential_seed0/ckpt_best.pt"
$PY -m rss_hpe validate $C --workers 50 --manuscript-cases 300 $CK
$PY -m rss_hpe evaluate $C --workers 50 --split test --locked --groups 800 --manuscript-cases 300 $CK
bash outputs/hpe/pilot/run_suites.sh                              # replication + OOD (locked)
# equivalence track: same commands with `--track equivalence` and the categorical_portfolio_eq_warm_*, hybrid_eq_warm_*,
# sequential_eq_seed0 checkpoints

# resume after an interruption: re-run the same command (archives and PPO checkpoints resume; a locked evaluation refuses a
# second run unless --allow-rerun is given)

# inference with ONLY an observer file (no truth)
$PY -m rss_hpe infer --observer <observer.npz> --checkpoint $P/categorical_portfolio_eq_warm_seed0/ckpt_best.pt \
    --run-dir outputs/hpe/pilot --output <out_dir>
```

Reports and per-case tables: `outputs/hpe/pilot/reports/{val,val_eq,test,test_eq,replication,ood}_comparison.{md,json}`,
`*_per_case.csv`, `*_rewards.png`, `selection{,_eq}.json`, `*.lock.json`, `profile.json`.
