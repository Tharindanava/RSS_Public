# RSS hyperparameter estimator: Claude Code implementation brief

Use `RSS_Hyperparameter_Estimator_Design.pdf` (or its standalone LaTeX source) as the detailed mathematical specification. Implement this project in the existing RSS repository after inspecting its real APIs. The repository was not available when this brief was written; proposed paths and commands below are new interfaces to create, not existing interfaces to assume.

The LaTeX source is self-contained. Rebuild the reference with `latexmk -pdf RSS_Hyperparameter_Estimator_Design.tex` using a standard TeX Live installation. During preparation, the geometry/MSSA reference checks were executed successfully and the YAML parsed successfully. The PyTorch helper was syntax-checked only because PyTorch was unavailable; run its likelihood/gradient tests in the repository environment. No estimator training was run when this design was prepared.

## Goal and scientific scope

Build a reproducible system that generates approximately 10,000 three-source rotational cases, extracts observer-only features, trains an encoder and reinforcement learning configuration policy, runs the existing RSS algorithm with predicted settings, and evaluates source recovery against private synthetic truth.

Predict SSA on/off, valid SSA window and retained rank, three initialization rotation-vector parameters, optimizer choice and parameters, and loss recipe or mixture. Include explicit bias calibration/preprocessing. Preserve the existing RSS path and defaults behind an adapter.

This is distribution-dependent configuration learning. Do not promise perfect source recovery for arbitrary correlated motion, unknown offsets, stochastic noise or invalid geometry. Include unsupported/ambiguous cases as negative controls. Correlation, MI and frequency-disjointness losses each make assumptions; combining them does not establish general identifiability. A frozen joint source prior is the principal proposed extension for correlated-source regimes. Denoising/bias correction is a distinct part of the pipeline.

## 1. Audit the repository and freeze legacy behavior

1. Read applicable `AGENTS.md`, inspect `git status`, and preserve unrelated changes.
2. Find the actual geometry, source simulator, SSA, losses, solver, configurations, data readers, evaluation code and public entry points.
3. Record quaternion ordering, Euler order, active/passive convention, radians/degrees, row/column layout, orientation reference, body/world definition, branch/unwrap behavior and target labeling. Identify the exact current SSA rank/grouping rule and placement.
4. Verify what the QArm ground truth actually represents. Joint commands need not equal the fixed orthogonal source factors assumed by RSS; inspect forward kinematics and IMU/tool/reference transforms.
5. Save a legacy regression fixture. Keep current CLI behavior unchanged; add the HPE path separately.

The supplied manuscript uses `A = Exp([omega]_x)` and a correlation objective. Its PSO replication settings are 80 particles, 1,000 iterations, inertia 0.9, and c1=c2=1.5. Recover the actual fixed A0 from code rather than inventing it. The manuscript does not specify the current SSA implementation.

## 2. Enforce the rotational contracts

- Internal quaternions: `[N,4]` in `wxyz`; angles `[N,3]` in radians.
- Default composition: `q_s = q_z(theta3) * q_y(theta2) * q_x(theta1)`, equivalent to SciPy lower-case extrinsic `xyz`.
- True unmixing matrix: `v_s = A_true @ v_r`, `A_true` in SO(3).
- With row arrays, generate `v_r = v_s @ A_true`; recover `v_s_hat = v_r @ A_hat.T`.
- Compose clean source angles into quaternions and rotate quaternion vectors. Do not linearly mix Euler-angle columns to create the main dataset.
- Normalize and make quaternion signs temporally coherent. Use `atan2` for roll/yaw, clipped `asin` for pitch, and explicit singularity/branch diagnostics.
- Restrict initial supported pitch to absolute value at most 1.25 rad. Keep singular cases in separate stress evaluation.
- Parameterize initialization by three rotation-vector components, not three unrelated matrix entries. Use stable SO(3) exponential limits and matrix/geodesic comparisons.
- Appendix A of the design includes a reference geometry/MSSA implementation. A torch gradient-solver implementation needs separate autograd verification.

## 3. Build the simulator and private data boundaries

Create parent-group cases containing clean source trajectories, a fixed Haar-random proper frame, clean observer quaternions and corrupted observer measurements. Define deterministic independent RNG streams for waveforms, frame, corruption, solver and outer policy. Use `SeedSequence`; do not use process-dependent Python hashes for seeds.

Implement a waveform registry: harmonics/quasiperiodic motion, chirps, colored stochastic trajectories, bursts, spline/minimum-jerk movements, coupled dynamics, regime switches and hybrids. Add shared latent processes, valid correlated innovations, negative/positive coupling, lagged dependence and nonlinear dependence. Do not whiten the main dataset. Provide a separate decorrelated legacy replication subset.

Declare a concrete labeling/identifiability mechanism. Axis-specific generating/dynamics priors or permitted calibration can distinguish physical labels. Exchangeable random source labels cannot be inferred from observations. Include exchangeable and rotationally symmetric cases as explicit ambiguous controls.

Use unit-quaternion tangent corruption, initially left multiplication by `Q(b(t)+eta(t))`; record this convention. Include no-noise cases, colored noise, outliers and supported known-reference offsets. Keep additive Euler noise, gyro integration, scale error, time-varying misalignment and nonorthogonal axes as distinct configured experiments. Include genuine slow motion and true source offsets to detect harmful bias correction.

Store observations and truth separately. The observer object contains timestamps, measured quaternions, sampling rate and public calibration fields. Truth contains clean source angles, A_true, clean observer quaternions and simulator/corruption latents. Family labels, true SNR, true bias and actual source correlation are never actor features. The runner accepts no truth argument. Case IDs are logging identifiers only.

Split parent groups before generating noise/frame variants: 70% training, 15% validation, 15% final test. Add an optional OOD suite. Fit all global transforms, source priors and normalization scales on training only. Reserve session-level real QArm test data.

## 4. Implement preprocessing and features

Preserve the legacy SSA implementation. Add shared quaternion MSSA as an optional path: trajectory matrix `[4*L, N-L+1]`, rank truncation, channelwise anti-diagonal averaging and quaternion renormalization. Choose both window and rank; full-rank SSA reproduces noise as well as signal. Reject near-zero quaternion norms and preserve sample alignment. Cache preprocessing by observer/configuration/version/precision, while logging logical and actual preprocessing costs.

Do not silently subtract observer means as bias removal. Known-rest correction requires a known clean rest orientation. An unanchored offset is prior-dependent. Implement a separate optional restricted nuisance estimator only with explicit synthetic labels/assumptions and offset-preservation tests.

Implement Fourier, least-squares Chebyshev, wavelet, covariance/PCA and optional delay-DMD/EDMD descriptors. Preserve signed coordinate/cross-channel information and cross-spectral phase, not just magnitude spectra. Center only the feature-analysis view; retain original measurement means. Include sampling, length, calibration and availability flags. Chebyshev fits at uniform timestamps should use regression, not a mislabeled Gauss-node DCT. Dataset PCA uses training cases only; per-record covariance is a descriptive operation. EDMD transitions stay within one recording and include a held-out contiguous prediction descriptor. Start with EDMD and the raw CNN disabled; expose them for ablation.

## 5. Implement the conditional action model

Begin with a small categorical configuration portfolio. Then implement a trainable MLP encoder, actor heads and context-value critic. Add an optional action-quality scorer separately.

Use Bernoulli/categorical SSA choices, conditional window/rank, Gaussian latent initialization `u` decoded as `omega0 = pi*tanh(u)`, categorical optimizer, conditional optimizer parameters and loss recipes. Keep the solver budget fixed initially. Add Dirichlet active loss weights after the recipe bank works.

Apply validity/compatibility masks before sampling. Inactive branches contribute exactly zero log probability and entropy and are absent from canonical cache keys. Gradient optimizers must be masked for KNN MI/nondifferentiable objectives. Mask prior recipes without a frozen checkpoint and calibration modes without public reference data. At least one informative loss must be active.

Store latent actions, decoded configurations, active masks, old log probabilities and the action schema. Use the density of the stored unsquashed latent action consistently. Do not score a squashed action with an uncorrected Gaussian density. Evaluate active subbatches rather than constructing all-invalid inactive categorical distributions.

Population solvers need a documented initialization scheme: one predicted frame, local perturbations if enabled, and a declared global-random fraction. All restarts consume the same budget. Solver seeds are environment randomness, never actor decisions.

## 6. Loss registry and correlated-source prior

Implement versioned terms with assumptions, units, differentiability and fixed training-derived scales: legacy correlation, lagged correlation, optional MI, HSIC, PSD overlap, kurtosis/non-Gaussianity, explicitly defined smoothness/physical action and the joint source prior. Preserve the manuscript correlation normalization in legacy mode.

Test that isotropic quaternion-vector action and observer self-reconstruction are invariant to A. They cannot be sole separation criteria. Use variance/singularity guards; constant or invalid signals must not receive perfect zero dependence by numerical accident.

Implement a joint autoregressive Gaussian source prior with full positive-definite innovation covariance, trained on clean training sources using a stable NLL and Cholesky solves. Freeze it before policy training. It must receive only context available at inference. Do not assume residual independence or fit the prior anew to each candidate reconstruction. Validate its ability to rank true vs alternative frames and its robustness to unseen motion. An axis-symmetric prior does not identify a frame.

## 7. Reward and training

The one-shot selector is a contextual bandit. `reset` returns public context; `step` runs RSS, privately computes source/frame/denoising error and terminates. Use discount zero and reward as the value target. No backpropagation through RSS is required: score-function/PPO gradients train the encoder and actor through action likelihood.

Primary source error uses strict physical labels and no target affine rescaling, offset fitting, arbitrary sign/permutation matching or per-case target time alignment. Use wrapped angle differences for the restricted domain; additionally report unwrapped multi-turn errors where appropriate. Normalize each source by `max(std(true_source), 0.05 rad)` inside the evaluator only. Report absolute RMSE, range-NRMSE with validity counts, frame geodesic error and clean-observer geodesic denoising error.

Initial fixed reward:

`e = E_source + 0.1*E_frame + 0.1*E_clean_observer`

`reward = clip(-log10(1e-6 + e), -4, 6) - cost_weight*min(cost/cost_ref, 10)`

Start `cost_weight=0` under equal solver budgets; test 0.05 later. Invalid/timeout/numerical failures return -6 plus a logged reason. Do not reward only the chosen inner loss. For physically unlabeled regimes use a declared equivalence-aware track, not hidden affine matching. Euler signal permutation is not generally a valid quaternion-frame relabeling.

Build a portfolio archive and compare supervised selection/ranking to RL. Warm-start by categorical or reward-weighted configuration likelihood; do not average successful aliased rotation vectors. PPO uses fresh on-policy batches. Recompute new embeddings from original observer contexts when the encoder changes; old log probabilities include the old encoder and remain detached. Do not treat the entire old supervised archive as ordinary PPO replay.

Provisional outer settings: learning rate 3e-4, rollout 256, minibatch 64, four PPO epochs, clip 0.2, value coefficient 0.5, entropy coefficient 0.01, gradient cap 1. These are tunable design settings, not established best settings.

## 8. Compute, checkpoints and experiments

First run a 16-case end-to-end smoke test. Then use 256 training groups, 16 configurations and two solver seeds: 8,192 pilot RSS runs. Benchmark before launching the pilot. Start with 1,000–4,000 solver work units per run; legacy 80,000-evaluation settings remain a separate replication row. Explicitly configure maximum RSS calls and timeouts. Generate the full 10,000-case dataset after the smoke test; avoid an exhaustive configuration sweep across every case by default.

Count forward evaluations, backward work, PSO/DE populations, restarts and all L-BFGS closures. Log feature, preprocessing, solver and end-to-end runtime. Top-K methods share the same overall budget or appear on cost curves. Test selected settings across independent solver seeds, and outer training across at least three seeds when affordable.

Save immutable configs, manifests, schemas, input statistics, loss scales, source-prior identity, actor/encoder/critic/scorer weights, optimizer states, sampler/RNG states and code/package versions. Use atomic resumable checkpoints. Cache keys include observer content, active configuration, solver seed, code/prior version, dtype and budget. Reject incompatible action/feature schemas at inference.

Required baselines: existing defaults, manuscript replication, globally tuned fixed RSS, supervised portfolio selector, categorical bandit, hybrid bandit, random/conditional Bayesian search under a deployable selection rule, true-matrix clean/noisy diagnostics, and finite-bank truth-assisted oracle. Search that selects by true source error is an oracle, not a blind deployable comparator.

## 9. Required tests and acceptance

- Independent quaternion/Euler convention and SO(3) direction tests; clean known-frame round trip; zero and near-pi rotations.
- Quaternion antipodal/sign, valid noise, known-rest calibration and true-offset preservation.
- MSSA full-rank reconstruction, alignment, weak-source effects, norm failures and coordinate equivariance.
- Wrong-prior correlated-source negative control; action/self-fit invariance; objective gradients where supported.
- Conditional masks, latent likelihoods, ratio-one frozen PPO, and current-encoder likelihood recomputation.
- Truth-isolation test: changing all truth leaves features, fixed-RNG actions and runner outputs identical, while reward changes.
- Parent-group split isolation, train-only statistics, budgets/failures, cache versioning and checkpoint/resume.
- Inference without any truth file; finite end-to-end smoke artifacts.

Require empirical held-out benefit over a well-tuned fixed RSS pipeline at fair compute cost. Report uncertainty and failures. A correct implementation need not produce a positive research result; do not invent improvements or guaranteed near-perfect recovery.

## 10. Delivery behavior

Implement M0–M3 components with staged feature flags and tests; leave the multi-attempt sequential controller as an explicit optional M4 extension. Provide validated commands for generation, feature fitting, prior training, archive evaluation, warm start, policy training, validation, inference and locked final testing. Run the configured finite pilot when resources permit, checkpoint it and report measured progress/cost. Do not stop after a plan or claim full training from a smoke test. Resolve routine integration choices from the repository; document genuinely missing physical calibration facts rather than silently inventing them.

At inference, candidate selection uses a frozen observable quality model or a validated fixed rule, never true-source RMSE or a comparison of unrelated optimized losses. Optional sequential training state must not contain oracle-chosen incumbents or ground-truth reward histories unavailable at deployment.

Return the code changes, tested commands, experiment artifacts and a concise explanation of what is demonstrated, which assumptions apply, and which limitations remain.
