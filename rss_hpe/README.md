# RSS hyperparameter estimator (`rss_hpe`)

A learned configuration selector for Rotation Source Separation. For each observer recording it chooses

* whether to use SSA, and its implementation (legacy per-channel SSA or shared quaternion MSSA), window and retained rank;
* the three rotation-vector initialisation parameters `omega0` of the proper-orthogonal unmixing matrix `A(omega0) = Exp([omega0]_x)`;
* the inner optimiser (PSO, differential evolution, Adam, L-BFGS) and its parameters, including restarts;
* the loss recipe (legacy correlation, lagged correlation, non-Gaussianity+correlation, spectral overlap, HSIC, frozen joint
  source prior, prior+smoothness) and, optionally, simplex weights over the recipe's terms;

and then runs the **existing RSS algorithm** with that configuration. The package is additive: the legacy `rss` package and
`python -m rss ...` are untouched (a frozen regression fixture and a "legacy files unmodified" test guard that).

It is a *distribution-dependent algorithm configurator*, not a guarantee of source recovery. See "Assumptions and limits".

Mathematical specification: `docs/RSS_Hyperparameter_Estimator_Design.pdf`. Conventions and the repository audit:
`docs/hpe/CONVENTIONS.md`. Status, findings and results: `docs/hpe/PROGRESS.md`, `docs/hpe/RESULTS.md`.

## Commands

All commands take a validated YAML (`configs/hpe/{smoke,pilot,main}.yaml`, schema `rss_hpe_v1`) and are resumable.
Use `/conda_stuff/envs/wearable_env/bin/python` on this machine (the system Python has no NumPy).

```bash
python -m rss_hpe audit                                         # legacy conventions as executed checks + fixture comparison
python -m rss_hpe smoke --cases 16 --output outputs/hpe/smoke   # 16-case end-to-end run (a plumbing check, not a result)

python -m rss_hpe generate --config configs/hpe/pilot.yaml --output outputs/hpe/datasets/main --suite all --workers 24
python -m rss_hpe check-data --dataset outputs/hpe/datasets/main
python -m rss_hpe fit-features   --config configs/hpe/pilot.yaml --dataset DS          # statistics fit on TRAIN only
python -m rss_hpe fit-source-prior --config configs/hpe/pilot.yaml --dataset DS        # clean TRAIN sources; frozen afterwards
python -m rss_hpe fit-loss-scales  --config configs/hpe/pilot.yaml --dataset DS        # training-derived fixed term scales
python -m rss_hpe profile        --config configs/hpe/pilot.yaml --dataset DS          # serial timing of every configuration
python -m rss_hpe evaluate-portfolio --config configs/hpe/pilot.yaml --dataset DS --split train --pilot   # 256 groups x 16 configs x 2 seeds
python -m rss_hpe evaluate-portfolio --config configs/hpe/pilot.yaml --dataset DS --split val
python -m rss_hpe warm-start --config configs/hpe/pilot.yaml --dataset DS               # BC policy, ranker, quality scorer
python -m rss_hpe train      --config configs/hpe/pilot.yaml --dataset DS --seed 0 --init warm   # PPO bandit (resumes automatically)
python -m rss_hpe validate   --config configs/hpe/pilot.yaml --dataset DS --checkpoint ppo=<ckpt>
python -m rss_hpe infer --observer observer/<case>.npz --checkpoint <ckpt> --output out/    # observer + saved state only
python -m rss_hpe evaluate   --config configs/hpe/pilot.yaml --dataset DS --checkpoint ppo=<ckpt> --split test --locked
```

`evaluate --locked` freezes every choice (tuned fixed configuration, checkpoints) from training/validation data, writes a
lock file and refuses a second run unless `--allow-rerun` is given (re-runs are recorded). The test split cannot be reached
through any other command.

## Layout

| Module | Purpose |
| --- | --- |
| `records.py`, `geometry.py`, `geometry_torch.py`, `rng.py` | typed `ObserverRecord` / `CaseTruth` / `HPEConfig`; convention-checked quaternion & SO(3) helpers (NumPy reference + differentiable torch); independent `SeedSequence` streams |
| `simulator/` | three-source rotational cases (quaternion composition, Haar frame, left-tangent corruption), regimes, parent-group splits, dataset I/O and integrity checks |
| `preprocessing/` | known-reference bias correction (never mean subtraction), legacy-SSA adapter, shared quaternion MSSA, window/rank menus, preprocessing cache, optional learned nuisance estimator |
| `features/` | Fourier + signed cross-spectral, least-squares Chebyshev, wavelet, covariance, optional EDMD, geometry/raw/metadata, availability masks, train-only normalisation / PCA |
| `losses/` | term registry with metadata, recipes, fixed training-derived scales, the frozen joint AR source prior, `RSSObjective` |
| `solvers.py`, `runner.py` | PSO / DE / Adam / L-BFGS with explicit work-unit accounting; the runner adapter (HPE backend + unmodified legacy `fit_rss` backend); no truth argument |
| `actions.py`, `networks.py`, `portfolio.py` | conditional hybrid action space with validity masks and exact latent likelihoods; encoder / actors / critic / quality scorer; the 16-configuration portfolio |
| `rewards.py` | private evaluator: strict-label source error, frame and clean-observer error, reward, equivalence-aware track |
| `archive.py`, `worker.py`, `datastore.py`, `checkpoint.py` | keyed evaluation cache, spawn process pool, public/private dataset access, atomic checkpoints |
| `pipeline.py`, `experiments.py`, `training.py`, `evaluation.py`, `inference.py`, `cli.py`, `smoke.py` | stages, baselines, PPO, paired comparison with parent-group bootstrap, truth-free inference |

## Contracts worth knowing

* **Geometry:** internal quaternions `[N,4]` wxyz, angles `[N,3]` radians, `q_S = qz(t3) (x) qy(t2) (x) qx(t1)` (SciPy extrinsic `xyz`),
  `v_s = A_true @ v_r`; with row arrays `v_r = v_s @ A_true`. The legacy `recovery_matrix` is the same `A`.
* **Truth isolation:** observer files contain only public fields; `RSSRunner.run(observer, config, solver_seed)` has no truth
  parameter; the worker opens truth only after the runner finishes; features, actions and runner outputs are identical when
  all truth is replaced (tested), only the reward changes.
* **Reward:** `e = E_theta + 0.1 E_A + 0.1 E_q`, `reward = clip(-log10(1e-6 + e), -4, 6) - lambda_C min(C/C_ref, 10)`;
  failures (`invalid`, `timeout`, `numerical_failure`) get `-6` with a logged reason; no affine/offset/sign/permutation/time alignment.
* **Work units:** forward evaluation 1, backward 2 (`n_f + 2 n_g`); restarts share one case budget; the budget object raises on overspend.
* **Cache identity:** observer content hash, canonical ACTIVE configuration, solver seed, code fingerprint of the run-relevant modules,
  loss-scale id, source-prior identity, dtype, budget. Inactive branches never enter it.

## Assumptions and limits

* Source labels are declared through `axis_specific_prior` (per-axis amplitude/frequency priors). Labels are statistically
  distinguishable, not identifiable per record; `exchangeable` and `symmetric_near_identical` are explicit ambiguous controls.
* Zero-lag decorrelation has generically several exact solutions with three parameters, so strict-label recovery is not guaranteed
  even for clean uncorrelated sources (test: `test_zero_lag_decorrelation_has_spurious_exact_solutions`).
* The source prior is trained on clean sources; on noisy observations it only helps after denoising. Sign flips of zero-mean
  sources are unidentifiable by a sign-symmetric prior.
* Legacy SSA removes constant offsets and slow genuine motion; MSSA is an extrinsic smoother and can reject low ranks.
* QArm hardware data are not used for training or testing: joint-encoder ground truth is not the fixed-orthogonal source model
  and the IMU mounting / forward kinematics are not in the repository (see `docs/hpe/CONVENTIONS.md`).
