# RSS hyperparameter estimator: conventions and repository audit

This file records what the **existing** RSS code actually does (measured, not assumed), the reference conventions
used by `rss_hpe`, how the two are reconciled, and the inconsistencies found. Every statement below marked
*(executed)* is produced by `python -m rss_hpe audit` and re-checked by `tests/hpe/`.

## 1. Conventions (executed)

| Item | Legacy `rss` (measured) | `rss_hpe` reference | Reconciliation |
| --- | --- | --- | --- |
| Quaternion order | `(w, x, y, z)` scalar first (`rss/model.py`) | `[N,4]` wxyz | identical |
| Euler / composition | `q = qz(θ3) ⊗ qy(θ2) ⊗ qx(θ1)` = SciPy extrinsic `xyz`; decode `atan2`/clipped `asin`/`atan2` | same | identical to 2e-16 *(executed)* |
| Units | radians | radians | identical |
| Rotations | active | active | identical |
| Matrix direction | `fit_rss` returns `recovery_matrix` with `source_vec = A @ observer_vec` | `v_s = A_true @ v_r`; rows: `v_r = v_s @ A_true`, `v_s_hat = v_r @ A_hat.T` | `A_legacy ≡ A_true` *(executed: `compose_source_quaternions(θ, A)` equals the design's `q_R` to 2e-16)* |
| Source-axis meaning | `compose_source_quaternions` rotates about the **rows** of `A` (direction cosines, `rss/axes.py`) | `v_R = Aᵀ v_S` | algebraically the same (conjugation is a quaternion automorphism) |
| Angle array shape | `(3, T)` | `[N, 3]` | `geometry.angles_to_legacy / angles_from_legacy` |
| Sign handling | `w >= 0` hemisphere canonicalisation (loses temporal coherence) | temporally coherent signs | Euler angles are sign-invariant; SSA is not, so all preprocessing uses `coherent_signs` |
| `fit_rss` input | Euler angles only (no quaternion entry point), re-encoded internally | quaternions are the core input | adapter: `quat_to_angles` for the legacy backend (refused near the pitch gimbal); the HPE backend consumes quaternions directly |
| SO(3) parameterisation | rotation vector, Rodrigues (default `so3`); legacy 6-weight symmetric mode kept separately | `A(ω) = Exp([ω]×)` | identical to 0 *(executed)* |
| Initialisation `A0` | `initial_rotation_vector = (0,0,0)` ⇒ `A0 = I`; PSO particle 0 = `A0`, the rest uniform in `[-π,π]³`, zero velocity | policy predicts `ω0 = π tanh u` | legacy cube init reproduced exactly by the HPE PSO (`init_scheme="legacy_cube"`) |
| Seeds | `pso_seed` (default 0); `torch.Generator` | `SeedSequence([master, parent, variant, stream])` | independent streams, no Python `hash` |
| Reconstruction rule | `qS⁻¹ ⊗ qR` closest-sign squared distance to identity | same | identical |

## 2. SSA as implemented in the repository (executed)

* `rss/ssa_preprocessing.py::apply_ssa_preprocessing` is **per-channel scalar SSA** on the three observer-angle channels
  *before* `fit_rss` (`rss/realdata_pipeline.py`). Trajectory matrix `[L, K]`, anti-diagonal averaging, window default
  `round(2·fs)` clipped to `[2, N//2]`.
* Components with `< 2` zero crossings **or** `< 2` turning points are classified *drift* and are **always removed**.
  `requested_reconstruction_components` counts **non-drift** components; `None` returns `raw − drift`.
* **Consequence:** the leading (mean + slow trend) component is drift, so legacy SSA silently deletes constant offsets.
  Measured: a 0.4 rad offset signal has mean 0.419 before and 0.009 after SSA. It is also not equivariant to a change of
  observer axes (it filters Euler channels independently).
* `rss_hpe` keeps this implementation **unchanged** behind `legacy_ssa_adapter` (Euler channels unwrapped, filtered,
  re-encoded; refused when the observer's own Euler pitch is within 0.1 rad of the gimbal) and adds a **shared
  quaternion MSSA** (no drift removal, rank truncation, sample-aligned, quaternion renormalisation) as a selectable
  alternative. Neither silently replaces the other.

## 3. Inconsistencies found and their resolution

1. **Symmetric legacy mixing matrix.** `observation_model="legacy_vector_mixing"` uses `2 d dᵀ − I` (a π-rotation),
   which is symmetric: `A = Aᵀ`, so the legacy simulator cannot reveal a transposed-frame bug. *Resolution:* the HPE
   simulator draws a Haar `A_true` (almost surely non-symmetric) and `tests/hpe/test_hpe_geometry.py` asserts that `Aᵀ`
   is a different (wrong) frame.
2. **Legacy evaluator matches labels.** `match_estimated_sources` applies Hungarian permutation and sign matching.
   Euler composition is non-commutative, so permuting Euler columns is not a valid relabeling. *Resolution:* the HPE
   reward uses strict labels; an equivalence-aware track uses the 24 signed permutations of the *frame* and regenerates
   the truth for the same group element.
3. **Legacy SSA deletes offsets** (above). *Resolution:* kept as an explicit `legacy` option; known-reference bias
   correction is separate and does not use means; tests check that a genuine offset survives.
4. **Euler observer channels are singular at pitch ±π/2.** Legacy `fit_rss` needs observer Euler angles, which are
   ill-conditioned there regardless of the source pitch. *Resolution:* HPE objective consumes quaternions directly;
   the legacy backend / legacy SSA are masked (action masks) or return a structured `invalid` status near the gimbal.
5. **Position-step scale in legacy PSO.** Each PSO position step is multiplied by `learning_rate` (default
   `0.1 → 1e-5`), a damped variant of textbook PSO. The manuscript states 80 particles / 1000 iterations / `w=0.9` /
   `c1=c2=1.5` but not the step scale. *Resolution (an inference, flagged):* the replication row uses step scale 1.
6. **Correlation-loss normalisation.** The manuscript's `(1/3)‖offdiag(R)‖_F²` counts both symmetric entries, i.e. twice
   the design's `(1/3) Σ_{i<j} ρ²`. The legacy normalisation is preserved (`legacy_corr`); the minimiser is unchanged.
7. **QArm ground truth.** `Sample_Data/QArm/*/Ground_Truth` stores joint commands/encoder angles, not the orthogonal
   source factors of `v_s = A v_r`; IMU mounting and forward kinematics are not in the repository; the recording
   pipeline integrates gyro **rates** (`integrated_body_rotation`), a different observation type from orientation
   quaternions. *Unresolved physical calibration facts:* base/elbow/wrist axis directions in the IMU frame, tool
   transform, command-to-encoder lag, orientation reference. QArm data therefore are **not** used for supervised
   training or the locked test here.
8. **`lagged_cross_correlation_loss` normalisation.** The covariance at lag `ℓ` divides by `N−ℓ` while the standard
   deviations come from the zero-lag covariance (`/N`): a lagged cross-covariance divided by zero-lag standard deviations,
   not an exact correlation. Preserved as legacy; HPE `lagged_corr` reuses it and documents the assumption.
