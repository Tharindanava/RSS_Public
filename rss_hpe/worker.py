"""Process-pool execution of RSS evaluation jobs.

A job is ``{case_id, config (canonical HPEConfig dict), solver_seed, ...}``. The worker

1. loads ONLY the observer record and runs the RSS runner (no truth is in scope while the runner executes),
2. then loads the private truth and computes the reward.

Workers are started with the ``spawn`` method (no fork-after-torch hazards), pinned to one torch thread and keep a
per-process runner, source prior, loss scales and preprocessing cache. The parent streams results back through a bounded
window so that very long sweeps stay resumable: results are appended to the archive as they complete and the parent can
stop early on a run-count or wall-clock limit.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import time
from typing import Any, Callable, Iterable, Iterator

import torch

from rss_hpe.records import HPEConfig

_STATE: dict[str, Any] = {}
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def limit_threads() -> None:
    """One BLAS/OpenMP thread per worker. Must run in the PARENT before workers are spawned (they inherit the environment
    and read it when NumPy loads); otherwise N workers x all cores oversubscribe the machine (measured ~5x slower)."""

    import os

    for name in _THREAD_VARS:
        os.environ[name] = "1"


def make_spec(
    *,
    dataset_root: str,
    runner_cfg: dict[str, Any],
    reward_cfg: dict[str, Any],
    scales_path: str | None = None,
    prior_path: str | None = None,
    with_equivalence: bool = True,
) -> dict[str, Any]:
    return {
        "dataset_root": str(dataset_root),
        "runner_cfg": dict(runner_cfg),
        "reward_cfg": dict(reward_cfg),
        "scales_path": scales_path,
        "prior_path": prior_path,
        "with_equivalence": bool(with_equivalence),
    }


def init_worker(spec: dict[str, Any]) -> None:
    from rss_hpe.datastore import DatasetStore
    from rss_hpe.preprocessing import PreprocessCache
    from rss_hpe.rewards import RewardConfig
    from rss_hpe.runner import RSSRunner, RunnerConfig

    torch.set_num_threads(1)
    runner_cfg = RunnerConfig(**spec["runner_cfg"])
    scales = None
    if spec.get("scales_path"):
        from rss_hpe.losses.scales import LossScales

        scales = LossScales.load(spec["scales_path"])
    prior = None
    if spec.get("prior_path"):
        from rss_hpe.losses.source_prior import load_prior

        prior = load_prior(spec["prior_path"], "cpu")
    _STATE.clear()
    _STATE.update(
        store=DatasetStore(spec["dataset_root"]),
        runner=RSSRunner(runner_cfg, loss_scales=scales, prior=prior, cache=PreprocessCache(max_entries=16)),
        reward=RewardConfig(**spec["reward_cfg"]),
        with_equivalence=bool(spec.get("with_equivalence", True)),
    )


def evaluate_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one RSS evaluation and score it privately. Returns a flat, JSON-friendly row."""

    from rss_hpe.rewards import evaluate_result

    store = _STATE["store"]
    runner = _STATE["runner"]
    started = time.perf_counter()
    observer = store.observer(job["case_id"])
    config = HPEConfig.from_canonical(job["config"])
    result = runner.run(observer, config, int(job["solver_seed"]))  # no truth argument exists
    truth = store.truth(job["case_id"])  # first touched AFTER the runner finished
    record = evaluate_result(result, truth, _STATE["reward"], with_equivalence=_STATE["with_equivalence"])
    row = {k: v for k, v in job.items() if k != "config"}
    row["config"] = job["config"]
    row.update(record.to_dict())
    row.update({f"c_{k}": float(v) for k, v in result.cost.items()})
    row["diag_omega_hat"] = result.diagnostics.get("omega_hat")
    row["diag_objective"] = result.diagnostics.get("objective_value")
    row["diag_n_invalid"] = result.diagnostics.get("n_invalid_candidates")
    row["time_job"] = time.perf_counter() - started
    return row


def run_jobs(
    jobs: Iterable[dict[str, Any]],
    spec: dict[str, Any],
    *,
    workers: int,
    on_result: Callable[[dict[str, Any]], None] | None = None,
    max_inflight: int | None = None,
    max_runs: int | None = None,
    max_seconds: float | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield result rows as they complete. ``workers <= 1`` runs inline (same code path, used by tests)."""

    started = time.perf_counter()
    if workers > 1:
        limit_threads()
    job_iter = iter(jobs)
    submitted = 0

    def limit_hit() -> bool:
        return (max_runs is not None and submitted >= max_runs) or (
            max_seconds is not None and time.perf_counter() - started > max_seconds
        )

    if workers <= 1:
        init_worker(spec)
        for job in job_iter:
            if limit_hit():
                return
            submitted += 1
            row = evaluate_job(job)
            if on_result is not None:
                on_result(row)
            yield row
        return

    window = int(max_inflight or workers * 3)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=init_worker, initargs=(spec,)) as pool:
        pending = set()
        exhausted = False
        while True:
            while not exhausted and len(pending) < window and not limit_hit():
                try:
                    job = next(job_iter)
                except StopIteration:
                    exhausted = True
                    break
                pending.add(pool.submit(evaluate_job, job))
                submitted += 1
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                row = future.result()
                if on_result is not None:
                    on_result(row)
                yield row
            if limit_hit() and not pending:
                return
            if limit_hit():
                exhausted = True
