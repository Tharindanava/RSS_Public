# RSS hyperparameter estimator: implementation progress and resume guide

Snapshot taken when the session was interrupted (laptop shutdown). Nothing has been committed to git; all work is in
the working tree (`rss_hpe/`, `tests/hpe/`, `tests/fixtures/hpe/`, `docs/hpe/`). Legacy packages (`rss/`, etc.) are
**unmodified**. Sources of truth: `docs/RSS_Hyperparameter_Estimator_Design.pdf` (maths; printed page p = PDF page p+4),
`docs/RSS_Claude_Code_Implementation_Brief.md` (checklist), and the task statement (resumable commands, 16-case smoke,
profiling, pilot, 10k dataset, honest reporting).

## Environment
* Python: `/conda_stuff/envs/wearable_env/bin/python` (3.11; numpy/scipy/torch+CUDA/pywt/sklearn/yaml/pytest).
  System python has no numpy. `gymnasium` and `h5py` are absent (nothing depends on them).
* Hardware: 56 cores, 251 GB RAM, 1x RTX 6000 Ada. Inner RSS solvers run on CPU float64, one torch thread per worker.
* Legacy baseline before any change: `pytest tests -q` -> **340 passed, 6 skipped** (81 s).
* Run HPE tests: `cd /marc-projects/Wearables/repos/RSS && /conda_stuff/envs/wearable_env/bin/python -m pytest tests/hpe -q -p no:cacheprovider`

## STATUS: ALL EXPERIMENTS COMPLETE (session 9) -- see `docs/hpe/RESULTS.md`
Nothing is running and nothing is committed. Finished since session 8: locked test (strict and equivalence tracks), replication suite (200 cases),
OOD suite (300 groups), full repository suite (**666 passed, 6 skipped** = 340 legacy + 326 HPE), `docs/hpe/RESULTS.md` (all tables, commands, limitations).
Headline: tuned fixed config beats legacy defaults / manuscript PSO on the main distribution (+0.31 strict, +0.77 eq, CIs exclude 0); no learned selector beats
the tuned fixed config; legacy defaults win on the decorrelated replication suite; strict-label recovery is not achieved by any method (not identifiable).
Remaining optional work (not started): conditional BO baseline, larger/other-feature PPO runs, QArm calibration, committing the work tree.

## SESSION 8 -- final validations DONE; locked test protocol (declared BEFORE running)
Validation (600 val groups, 476 supported, 3 paired seeds) finished for both tracks: `reports/val_comparison.{md,json}` (strict) and
`reports/val_eq_comparison.{md,json}` (equivalence); frozen selections in `reports/selection.json` (strict: `de32_psd_prior`) and `reports/selection_eq.json`
(equivalence: `lbfgs4_psd_prior`, only ~378 work units). Headline (supported stratum): tuned fixed beats legacy defaults by +0.29 strict (CI [0.24,0.35]) and +0.70
eq reward at equal budget, and the manuscript PSO (80,001 units) by +0.24 strict; every learned selector (BC, ranker, PPO x3 seeds, hybrid x2, sequential) is
within noise of the tuned fixed config or worse; PPO seeds converge to the cheap `lbfgs4_psd_prior` (strict -0.453 / eq 1.30 at ~380 units vs fixed 4000 units).
LOCKED TEST PROTOCOL (fixed now): `evaluate --split test --locked --groups 800` per track; all seeds of every family evaluated from `ckpt_best`
(no seed selection on test); selections taken from `selection{,_eq}.json`; manuscript PSO on 300 supported test cases; test bank shared by both tracks.
Strict track runs first (builds the test bank, ~55k runs); the lock files `reports/test{,_eq}.lock.json` forbid a second run without `--allow-rerun`.

## PAUSED (session 7) -- PPO batch COMPLETE; final validation was interrupted
Paused at the user's request; **no background jobs are running**; nothing is committed. 326 HPE tests passed at the start of this session.
Completed: the whole PPO batch (13 runs, 10,240 RSS runs each; sequential 25 updates). Checkpoints: `outputs/hpe/pilot/ppo/<run>/ckpt_{best,last}.pt`
with `<run>` in categorical_portfolio_warm_seed{0,1,2} (strict), categorical_portfolio_eq_warm_seed{0,1,2} (equivalence), categorical_portfolio_seed0
(random-init ablation), hybrid_warm_seed{0,1}, hybrid_eq_warm_seed{0,1}, sequential_seed0, sequential_eq_seed0.
Validation-subset (256 supported groups, 1 seed) rewards during training: categorical strict -0.437/-0.428/-0.437 (random init -0.429), eq +1.323/+1.320/+1.323;
hybrid strict -0.376 (seed 0, best; last -0.450) / -0.472 (seed 1), hybrid eq +1.306/+1.311; sequential strict -0.448, eq +0.886 (2.9 attempts/episode,
well below the one-step selectors). So PPO converges to the tuned-fixed-config level; hybrid is noisier; sequential is worse at equal budget.
INTERRUPTED: `validate` (strict) with all checkpoints + `--manuscript-cases 300` was running: it had cached `policy_ppo_hybrid_s{0,1}_val` (1,800 runs each)
and part of `methods_val`; re-running the SAME command resumes from those caches:
```bash
P=outputs/hpe/pilot/ppo; nohup /conda_stuff/envs/wearable_env/bin/python -m rss_hpe validate --config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main --workers 50 --manuscript-cases 300 \
  --checkpoint ppo_cat_s0=$P/categorical_portfolio_warm_seed0/ckpt_best.pt --checkpoint ppo_cat_s1=$P/categorical_portfolio_warm_seed1/ckpt_best.pt --checkpoint ppo_cat_s2=$P/categorical_portfolio_warm_seed2/ckpt_best.pt \
  --checkpoint ppo_cat_random_init=$P/categorical_portfolio_seed0/ckpt_best.pt --checkpoint ppo_hybrid_s0=$P/hybrid_warm_seed0/ckpt_best.pt --checkpoint ppo_hybrid_s1=$P/hybrid_warm_seed1/ckpt_best.pt \
  --checkpoint sequential=$P/sequential_seed0/ckpt_best.pt > outputs/hpe/pilot/reports/validate_final_strict.log 2>&1 &
```
then the same with `--track equivalence` and the `categorical_portfolio_eq_warm_*`, `hybrid_eq_warm_*`, `sequential_eq_seed0` checkpoints (writes `val_eq_comparison.*`, `selection_eq.json`).
(Tip: wait with `kill -0 <pid>` loops; `ps | grep` patterns were unreliable.) After both validations: `evaluate --split test --locked --groups 800` for each track
(declare in advance: ALL seeds of every family are evaluated, no seed selection on test; the test bank ~55k runs ~1.3 h is built once and shared by both tracks),
optionally `evaluate --split replication` and `--split ood --groups 300`, then `docs/hpe/RESULTS.md` and the final report.

## PAUSED (session 6) -- exact state; resume = re-run one script
Paused at the user's request; **no background jobs are running**; nothing is committed. 325 HPE tests passed at the start of this session
(plus 1 new test since); `experiments.py` had a duplicated block which I repaired (backup in scratch) and re-tested (pipeline/CLI/reward tests pass).
Completed this session:
* validation archive finished (`bank_val`, 40,731 runs); warm starts for BOTH tracks (`warmstart/` strict, `warmstart_eq/`): BC policy, ranker,
  quality scorer (val Pearson 0.34 strict / 0.58 eq), and hybrid bank-distillation (`hybrid_policy.pt`).
* first validation comparison (`outputs/hpe/pilot/reports/val_comparison.md`, strict track, 476 supported val groups): tuned fixed
  (`de32_psd_prior`) strict -0.442 / eq 1.14; supervised BC -0.444 (copies the fixed config); ranker -0.480 / 1.171; scorer-rerank -0.561 / 0.94;
  legacy defaults -0.735 / 0.58 and same-budget legacy -0.734 / 0.60 (tuned fixed beats legacy by +0.29 strict, CI [0.24, 0.35]).
* PPO categorical warm-started, strict track: seed 0 DONE (40 updates, val reward -0.437, i.e. it converges to the fixed config); seed 1 at update 10.
RESUME: `nohup outputs/hpe/pilot/run_ppo_batch.sh > outputs/hpe/pilot/reports/ppo_batch.log 2>&1 &` (idempotent: finished runs exit immediately,
unfinished ones resume from `ckpt_last.pt`). It runs, in order: categorical strict seeds 0-2, categorical eq seeds 0-2, hybrid strict 0-1, hybrid eq 0-1,
sequential strict, sequential eq, random-init ablation; ~24 min per run (31 s/update at 50 workers) => ~5 h in total (about 4.6 h left).
Then: `validate` (strict and `--track equivalence`, with `--checkpoint name=.../ckpt_best.pt` for the PPO runs), freeze selection, `evaluate --locked` on test, RESULTS.md.

## PAUSED AGAIN (session 5) -- exact state
Paused at the user's request; **no background jobs are running**; nothing is committed.
* `bank_train`: 67,960 runs (complete). `bank_val`: **35,144 runs of ~38,000** (600 val groups x 23 configs x 3 seeds, minus invalid entries):
  nearly done, resumable (`evaluate-portfolio --split val --groups 600`, ~5 min of work left).
* Code additions since the last pause (all tested; the last full suite was 323 passed BEFORE these): hybrid warm start by bank
  distillation (`actions.encode_config_action`, `training.warm_start_hybrid_from_bank`, `experiments.stage_hybrid_warmstart`,
  CLI `hybrid-warm-start`, `--policy`/`--track` overrides); two new tests passed (encode/decode round trip of all 23 entries; synthetic
  distillation). Re-run `pytest tests/hpe` on resume.
* Next steps are unchanged: see the RESUME commands in the "PAUSED (session 4)" section below, with `hybrid-warm-start --policy hybrid`
  inserted before hybrid PPO (`train --policy hybrid --init warm`).

## RESUMED (session 5) -- running log
* Restarted: 323 HPE tests passed; validation archive resumed (`bank_val`, ~21k of ~38k runs at last check).
* Hybrid-policy warm start: warm-starting on logged RANDOM hybrid configurations fails (train NLL falls, validation NLL rises: the
  Gaussian latents and even categorical heads memorise noise). Replaced by **bank distillation**
  (`hybrid-warm-start`: every portfolio entry is exactly representable as a hybrid action via `actions.encode_config_action`;
  reward-weighted likelihood of the categorical heads + means of omega0/continuous latents, log-std not trained so PPO keeps exploring).
  Tested: round trip for all 23 entries; synthetic distillation reaches >80% correct entry (chance 25%).
* New CLI: `--policy {categorical_portfolio,hybrid}`, `--track {strict,equivalence}` overrides, `hybrid-warm-start`.

## PAUSED (session 4) -- exact state and how to resume
Paused at the user's request; **no background jobs are running**. Working tree is uncommitted (no git commits were requested).

Completed artifacts (all under git-ignored `outputs/hpe/`):
* dataset `outputs/hpe/datasets/main` (10,000 core + 200 replication + 1,000 OOD; integrity OK); features, frozen prior, scales in `outputs/hpe/pilot/`.
* `outputs/hpe/pilot/archive/bank_train`: **67,960 runs** = 1,500 supported train groups x 23 configurations (`extended_portfolio`) x 2 seeds
  (includes the 256-group pilot: 8,010 runs). Complete. Rewards re-scorable for both tracks (strict, equivalence).
* `outputs/hpe/pilot/archive/bank_val`: **7,508 of ~41,000** runs (600 val groups x 23 configs x 3 paired seeds). Partial: resumable.

Code state: all 303+ HPE tests passed at the last full run; later additions (dual reward track, track-aware paths, `--track`, extended
portfolio, nested subsampling, equal-budget legacy row, sequential reward fields, archive key migration) were exercised by the pipeline /
reward / CLI / sequential tests and the 16-case smoke (passed, 61 s). Run the full suite again on resume.

RESUME (from /marc-projects/Wearables/repos/RSS, PY=/conda_stuff/envs/wearable_env/bin/python):
```bash
# 1. finish the validation archive (resumes; ~35k runs left, ~50 min with 50 workers)
nohup $PY -m rss_hpe evaluate-portfolio --config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main --split val --groups 600 --workers 50 > outputs/hpe/pilot/reports/main_bank_val.log 2>&1 &
# 2. supervised baselines + warm start (strict track, then equivalence track)
$PY -m rss_hpe warm-start --config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main
$PY -m rss_hpe warm-start --config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main --track equivalence
# 3. PPO (resumable; 40 updates x 256 rollouts each). Categorical warm-started x3 seeds per track, random-init x1, hybrid x2, sequential x1
$PY -m rss_hpe train --config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main --seed 0 --init warm --workers 50   # repeat --seed 1,2; add --track equivalence
$PY -m rss_hpe train ... --seed 0 --init random                  # warm-start ablation
# hybrid: copy pilot.yaml with policy.initial_mode: hybrid (menu pso/de/adam/lbfgs already set) and run train the same way
$PY -m rss_hpe train ... --sequential --seed 0 --episodes 64 --max-updates 25
# 4. validation (makes ALL choices, writes reports/selection{,_eq}.json), then the locked test (builds the test bank once)
$PY -m rss_hpe validate --config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main --checkpoint ppo=outputs/hpe/pilot/ppo/<run>/ckpt_best.pt --manuscript-cases 300
$PY -m rss_hpe evaluate --config configs/hpe/pilot.yaml --dataset outputs/hpe/datasets/main --checkpoint ppo=<ckpt> --split test --locked --groups 800
```
Then write `docs/hpe/RESULTS.md` (dataset coverage, findings, validation/test tables, compute actually spent, limitations) and the final report.
Compute notes: ~12 runs/s at 48-50 workers (56 logical CPUs); PPO update ~25 s; test bank (800 groups x 23 x 3 seeds = 55k runs) ~77 min.

Measured findings from the 1,500-group training archive (supported track; strict reward / equivalence reward, mean over cases):
best fixed `lbfgs4_psd_prior` (-0.389 / +1.31; median eq frame error 9.2 deg; cheapest psd entry), next `pso_psd_prior`, `de32_psd_prior`, `pso64_psd_prior`,
`adam4_psd_prior`; correlation-loss entries ~ -0.67 / +0.65; prior recipes -0.60 / +0.5 (prior is weak on noisy observations).
Uniform-random entry -0.597 / +0.686. Seed-honest per-case selection (choose on seed 0, score on seed 1): strict -0.374 vs best fixed -0.354 (no gain);
equivalence 1.52 vs 1.31 (+0.21 predictable headroom). Strict success 2.2% / eq success 11.5% for the best entry. Only 989/1500 cases have all 23 entries valid.

## STATUS UPDATE (session 3) -- full-scale setup done, pilot measured, key scientific findings
Done since session 2: 10,000-case core dataset + 200 replication + 1,000 OOD cases generated and integrity-checked
(`outputs/hpe/datasets/main`, 1.5 GB, ~40 s with 24 workers); features (train-only stats) for all splits; frozen source prior
trained on 5,582 clean training sources (200 epochs, 5 min); loss scales (train-only); serial profile of all 16 configurations;
the 8,192-run pilot archive (8,010 valid runs, 703 s at 48 workers); sequential controller (M4, opt-in `train --sequential`);
dual reward track (strict + equivalence); BLAS thread pinning (without it 48 workers oversubscribed the box ~5x).
Run dir: `outputs/hpe/pilot` (git-ignored). **Do not edit run-relevant modules** (geometry*, solvers, runner, records, losses/*,
preprocessing/*, rss/solver.py ...) without expecting archive cache keys to change (`pipeline.source_fingerprint`);
`pipeline.migrate_archive_keys` re-keys an archive when only scoring code changed.

Measured profile (serial, 1 thread, p50 s/run at 4000 units): PSO/DE ~0.5-0.9, Adam x4 2.2, L-BFGS x4 0.15 (converges in ~270 units),
HSIC 1.9 (m=128), joint prior 4.1 (384 AR steps), manuscript PSO (80x1000) 28 s, legacy defaults 0.6 s, features 3 ms.
Throughput with 48 workers: ~12 runs/s (56 logical CPUs). All 16 configs for one case+seed ~ 23 CPU-s.

KEY FINDINGS (all measured, report honestly):
1. **Strict-label recovery is not achieved by any configuration**: pilot (256 supported train groups, 2 seeds): success rate 0.2%,
   median RMSE 0.36-0.40 rad, mean frame error ~125-130 deg. Best fixed entry `pso_psd_prior` (reward -0.47), random entry -0.64.
2. Under the **equivalence-aware** track (best signed permutation) the frame is recovered much better: `pso_psd_prior` median
   8.3 deg (37% within 5 deg); correlation losses ~25 deg; matched |corr| 0.83-0.91 (consistent with the manuscript).
3. Within-(case,config) seed noise std ~0.21 reward: the per-case oracle (+0.04) is inflated by selection on noise.
4. Diagnostics (scripts in `docs/hpe/experiments/`): (a) PCA frame of the quaternion-vector covariance is ~20 deg from truth up to
   relabeling (90% < 45 deg) but ~54 deg with variance-order labels; (b) best-of-24 relabelings by psd/prior/corr objective and a trained
   discriminative label resolver (top-1 14% vs 4% chance) FAIL to pick the right labeling => strict labels are not identifiable per
   record in this simulated distribution; (c) an MLP frame regressor from features overfits (val 133-138 deg); (d) PCA init improves
   correlation-loss solvers slightly on the eq track (24 -> 21 deg median) and psd_prior barely (10 -> 9 deg).
5. Source prior ranking (val): AUC vs Haar frames 0.95 on clean independent sources, 0.72 correlated, ~0.5 on raw noisy observations,
   0.79 after MSSA denoising. Sign flips unidentifiable for zero-mean sources.
6. Zero-lag decorrelation has spurious exact solutions (test-documented).

NEXT: extend portfolio around psd_prior (training data only) -> bigger train bank (1,500 groups) + val bank -> warm start (BC, ranker,
scorer) -> PPO categorical (3 seeds) + hybrid (menu pso/de/adam/lbfgs) + sequential -> `validate` -> freeze selection -> `evaluate --locked`
on test (once) -> RESULTS.md. Compute plan: train bank ~85 min, val bank ~57 min, PPO ~20 min/seed, test bank ~1.5-2.5 h.

## STATUS UPDATE (session 2)
All four module agents finished and were verified. **303 HPE tests pass** (`pytest tests/hpe`, ~85 s). The 16-case end-to-end smoke
run passes every stage (generate+integrity, train-only features, frozen prior, loss scales, archive, warm start, PPO
categorical + resume, PPO hybrid, validation of all methods, truth-free inference): `python -m rss_hpe smoke`.

Implemented AND tested: records, rng, geometry (np+torch), solvers (PSO/DE/Adam/L-BFGS, budget accounting, legacy-PSO equivalence),
runner (hpe + legacy backends), rewards, conditional actions/masks/likelihoods (incl. a NaN-gradient regression), portfolio,
config, checkpointing, archive, worker pool, datastore, pipeline stages (features/prior/scales), experiments (bank, warm start,
scorer, PPO, comparison, profile), inference, simulator + dataset I/O, features, losses + source prior, preprocessing
(bias, legacy SSA adapter, MSSA, cache, nuisance estimator), legacy regression, audit.
NOT yet done: README for `rss_hpe/`, full-scale runs (10k dataset, profile, pilot, prior on 7000 sources, PPO, validation, locked test),
final report, optional M4 sequential controller, test for CLI parsing of every subcommand, `docs/hpe/RESULTS.md`.

Known open items: `pso_hsic` costs ~23 s/run (15-20x others) -> reduce `m_max`/chunk; `joint_prior` float64 MLP ~4 ms/candidate
(consider `PriorConfig(dtype="float32")`); sign flips are unidentifiable for zero-mean sources even with the prior (documented limit);
legacy SSA also removes slow genuine motion (not only offsets).

(Older status table from the first session follows; the update above supersedes it.)

## Status legend: IMPL = code written, TESTED = tests exist and were run green, UNVERIFIED = written (often by a
background agent) but not yet run/reviewed by me, TODO = not started. Nothing is TRAINED yet.

| Component | Files | Status |
| --- | --- | --- |
| Legacy audit + regression fixture | `rss_hpe/audit.py`, `legacy_fixture.py`, `tests/fixtures/hpe/legacy_regression.json`, `docs/hpe/CONVENTIONS.md` | IMPL, audit executed (fixture matches; generated from clean legacy at commit 47833d0). **No test file yet** (`tests/hpe/test_hpe_legacy_regression.py` = TODO) |
| Records / RNG / geometry (numpy + torch) | `records.py`, `rng.py`, `geometry.py`, `geometry_torch.py` | TESTED (`test_hpe_geometry.py`, 19 passed) |
| Solvers + budget accounting | `solvers.py` | TESTED (`test_hpe_solvers.py`, 14 passed; HPE PSO reproduces legacy PSO exactly, Adam agrees) |
| Runner adapter (hpe + legacy backends) | `runner.py` | IMPL, imports OK, **no tests yet** |
| Conditional actions / masks / likelihoods | `actions.py` | IMPL, **no tests yet** (needs `preprocessing` menus + `losses.registry`, both exist) |
| Networks, portfolio (16 configs) | `networks.py`, `portfolio.py` | IMPL, no tests yet |
| Private reward evaluator | `rewards.py` | IMPL, no tests yet |
| Config (YAML schema `rss_hpe_v1`) | `config.py` | IMPL, never loaded from a YAML yet (one awkward `features.fourier` check to clean up) |
| Checkpointing, archive, worker pool | `checkpoint.py`, `archive.py`, `worker.py` | IMPL, no tests yet |
| Feature table | `featuretable.py` | IMPL, no tests yet |
| Training (portfolio eval, BC warm start, ranker, quality scorer, PPO driver) | `training.py` | IMPL, no tests yet; never executed |
| Simulator + dataset I/O | `rss_hpe/simulator/*` (agent-written) | UNVERIFIED. Tests `test_hpe_simulator.py`, `test_hpe_dataset.py` **were not yet written** when interrupted |
| Feature bank | `rss_hpe/features/*` + `tests/hpe/test_hpe_features.py` | TESTED: agent finished, I re-ran its tests (45 passed). D=518 features (551 with EDMD on); ~6.4 ms per 13 s/100 Hz record (EDMD off) |
| Preprocessing (bias, legacy SSA adapter, MSSA, cache, nuisance) | `rss_hpe/preprocessing/*` + `test_hpe_calibration.py`, `test_hpe_preprocessing.py` | UNVERIFIED (agent may not have finished; run the tests) |
| Loss registry, objective, scales, source prior | `rss_hpe/losses/*` | UNVERIFIED. Tests `test_hpe_losses.py`, `test_hpe_source_prior.py` **not yet written** |
| CLI, pipeline orchestration, inference, evaluation/baselines, configs, README | -- | TODO |

The feature-bank agent finished (verified). The other three module agents (simulator, losses+prior, preprocessing) were still running when the session
ended. Their in-flight work was cut off; treat their files as drafts. **First action on resume: run each module's
tests (or write them where missing), read the code, fix what fails.** Their specs (what each module must provide)
are summarised in "Module contracts" below because the original agent prompts live only in the old conversation.

## Key decisions already made
* Conventions verified numerically against SciPy and the legacy code: legacy `recovery_matrix` == design `A_true`
  (`v_s = A v_r`; rows `v_r = v_s @ A`); same Euler order and radians. See `docs/hpe/CONVENTIONS.md` (also lists 8
  inconsistencies and resolutions: symmetric legacy mixing matrix, legacy evaluator matching, legacy SSA deleting
  offsets, Euler gimbal in legacy path, PSO step scale, correlation normalisation, QArm ground truth mismatch,
  lagged-correlation normalisation).
* HPE backend consumes quaternions directly; legacy backend (`fit_rss`) is used for "existing defaults" and
  "manuscript replication" baselines and equivalence tests. `backend="auto"` means HPE backend.
* Work units: forward = 1, backward = 2 (`n_f + 2 n_g`); PSO/DE evaluations cost 1; Adam epoch and L-BFGS closure cost 3;
  restarts share one budget (`solvers.Budget` raises on overspend).
* Identifiability mechanism: `axis_specific_prior` (fixed per-axis amplitude/frequency priors). Controls
  (exchangeable, symmetric/near-identical, unanchored bias, geometry violation, singular pitch) are separate strata.
* Core dataset: 10,000 parent groups x 1 variant, 70/15/15 parent-level split stratified by regime; separate
  `replication` (decorrelated paper-style, 200) and `ood` suites.
* Portfolio (16 configs in `portfolio.py`): PSO with 6 recipes, Adam x4 restarts, L-BFGS x4 restarts, MSSA and legacy-SSA
  variants, DE. Prior recipes are masked until a frozen source prior exists.

## Findings so far (report these honestly)
1. **Zero-lag decorrelation has spurious exact solutions.** With 3 rotation parameters and 3 pairwise correlations,
   exact decorrelation generically has several isolated solutions. On whitened synthetic sources, PSO reaches loss
   ~1e-11 repeatedly yet at frames 90-135 degrees from the truth (strict labels); signed-permutation-equivalent or
   unrelated frames. Encoded as `test_zero_lag_decorrelation_has_spurious_exact_solutions`. This is the main reason
   optimizer/init/loss/prior choices matter, and strict-label success rates for the legacy loss may be low.
2. Legacy SSA removes constant offsets (0.419 -> 0.009 rad mean in `audit`).
3. Legacy `vector_mixing` matrix is symmetric (hides A vs A^T).
4. HPE PSO reproduces legacy `fit_rss` PSO to 1e-9 given the same stream (`init_scheme="legacy_cube"`, step scale 1).

## Known issues to fix on resume
* `worker.py::init_worker` loads the source prior with a hacky triple call; replace with the real `load_prior`
  signature from `losses/source_prior.py` (check whether it returns the prior or a tuple).
* `config.py`: clean up the Appendix-C alias handling (`features.fourier` check) and verify by loading a YAML.
* `actions.py` and `training.py` have never been executed: expect small bugs; write `test_hpe_actions.py` first.
* `RSSRunner` needs a prior that is frozen (`prior.freeze()`); `ObjectiveSpec.scales` is required (runner uses unit
  scales when none are supplied: fine for tests, not for training).
* `datastore.py` (DatasetStore with `observer(case_id)`, `truth(case_id)`, `content_hash(case_id)`,
  `case_ids(split, support)`, `case_ids_all()`) is **not written**; `worker.py` and `training.py` import it. Build it on
  `simulator/dataset_io.py` (`read_manifest`, `read_observer`, `read_truth`, `case_file_hashes`, `check_dataset`).

## Remaining work, in order
1. Verify the four agent modules (run/finish their tests; write missing `test_hpe_simulator.py`, `test_hpe_dataset.py`,
   `test_hpe_losses.py`, `test_hpe_source_prior.py`). Required checks per module are in "Module contracts".
2. Write `datastore.py`; fix `worker.py`; tests for runner, rewards, actions (masks, inactive branches = zero logp /
   entropy / cache identity, PPO ratio = 1 for frozen policy, encoder-update changes recomputed logp, portfolio masks),
   truth isolation, checkpoint atomicity/resume, archive resume, config validation, split isolation / train-only stats
   at pipeline level, budget/failure rewards (-6), inference without truth files, legacy regression test.
3. `cli.py` / `__main__.py` (argparse subcommands, repo style `python -m rss_hpe ...`): `audit`, `smoke`, `generate`,
   `check-data`, `fit-features`, `extract-features`, `fit-loss-scales`, `fit-source-prior`, `profile`,
   `evaluate-portfolio`, `warm-start`, `train`, `validate`, `infer`, `evaluate --locked` (lock file, refuse second run).
   `configs/hpe/{smoke,pilot,main}.yaml` (Appendix C of the design), `rss_hpe/README.md`.
4. `inference.py` (features from observer + saved stats -> deterministic action -> run; no truth; schema mismatch
   rejected) and `evaluation.py` (baselines: legacy defaults, manuscript PSO, globally tuned fixed config chosen on
   training archive, supervised BC selector + regression ranker, categorical bandit, hybrid bandit, random+scorer
   rerank, truth-assisted oracle labelled as oracle, true-matrix clean/noisy diagnostics; parent-group bootstrap CIs;
   regret vs bank oracle; stratified tables; plots).
5. 16-case end-to-end smoke; profile representative RSS calls (time per config, p50/p95); then pilot
   (256 train groups x 16 configs x 2 seeds = 8192 runs, budget 1000-4000 units, adjust transparently), generate the full
   ~10,000-case dataset (after correctness checks pass), train source prior on clean train sources and freeze it,
   fit loss scales (train only), build train/val bank archives, warm start, PPO (>= 1 seed; ideally 3), compare vs
   baselines at fair budget, locked final test **once**.
6. Optional extensions behind flags: continuous Dirichlet loss weights (implemented in `actions.py`, untested),
   EDMD/raw CNN, learned nuisance estimator (written, off by default), sequential controller M4 (not started; must
   exclude oracle incumbents and truth feedback from its state).
7. Final report: what changed, tests run, dataset coverage and identifiability, training actually completed, validation
   vs legacy / tuned fixed / supervised under fair budgets, exact commands, limitations, unresolved QArm calibration.

## Module contracts for the agent-written pieces (what they must provide)
* **simulator** (`rss_hpe/simulator/`): `generate_case(cfg, parent_id, variant_id=0, regime=None) -> (ObserverRecord,
  CaseTruth)`; `SimulatorConfig` (strict `from_dict`); regimes: supported {clean_independent, noisy_independent,
  correlated_clean, correlated_noisy, known_rest_bias, true_offset_slow_motion, hybrid_hard}, controls {exchangeable,
  symmetric_near_identical, unanchored_bias, geometry_violation, singular_pitch}; left-tangent corruption
  `Q(b+eta) (x) q`, outliers, bias, colored noise; correlated/lagged/nonlinear dependence; known-rest protocol (rest
  segment at identity, `rest_mask`, `rest_reference`); independent RNG streams; parent-level stratified 70/15/15 split;
  `generate_dataset(...)` resumable with `manifest.json`; `dataset_io.check_dataset` (hashes, split isolation, public-only
  observer files, clean known-frame round trip < 1e-10, coverage). Replication (decorrelated paper-style) and OOD suites.
* **features** (`rss_hpe/features/`): `FeatureBank(FeatureConfig).extract(ObserverRecord) -> RawFeatures(values,
  available, timings)`, `FeatureSchema`, `FittedFeatureStats.fit/transform/save/load` (train-only, robust scaling,
  optional PCA, schema-hash check). Fourier + signed cross-spectral phase, least-squares Chebyshev (deg 15), db4 wavelet
  with availability flags, covariance descriptors, optional EDMD (off), geometry/raw/metadata; no truth, no case id.
* **losses** (`rss_hpe/losses/`): statistics returning `(value, valid)`; `TERMS`, `RECIPES` (legacy_corr, lagged_corr,
  ng_corr, psd_prior, hsic, joint_prior, joint_prior_smooth, app_specific[always unavailable], mi_ksg[non-differentiable]),
  `recipe_available`, `LossScales`/`fit_loss_scales` (train only), `RSSObjective`/`ObjectiveSpec`, `JointARPrior`
  (full 3x3 Cholesky innovation covariance, context only fs + duration, `train_source_prior`, `freeze`, `save_prior`/
  `load_prior`, `validate_frame_ranking`, axis-symmetric control). Required tests: finite-difference gradients, frame
  invariance of isotropic action/self-fit, invalid-signal handling, wrong-prior correlated-source negative control,
  prior ranks true vs alternative frames (honest numbers).
* **preprocessing**: known-reference bias correction (never mean subtraction), legacy SSA adapter (Euler channels
  unwrapped; singularity guard), shared quaternion MSSA, `window_menu`/`rank_menu`, `PreprocessCache` (logical vs
  actual cost), `preprocess(...)`, optional `PolynomialBiasEstimator`.

## Reproduction commands that work today
```bash
cd /marc-projects/Wearables/repos/RSS
PY=/conda_stuff/envs/wearable_env/bin/python
$PY -c "from rss_hpe.audit import run_audit; import json; print(json.dumps(run_audit(), indent=1)[:2000])"
$PY -m pytest tests/hpe/test_hpe_geometry.py tests/hpe/test_hpe_solvers.py tests/hpe/test_hpe_features.py -q -p no:cacheprovider   # 78 passed
$PY -m pytest tests -q -p no:cacheprovider                                                           # legacy + hpe
```
