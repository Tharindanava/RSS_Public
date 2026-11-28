#!/usr/bin/env python
"""Recover the paper's SOBI reconstruction for the QArm example trial.

The paper's QArm scores (paper_figures/compute_qarm_best30_rmse.py, git 2d12cbc) refit the
baselines on the fly and never saved their traces. This script repeats that exact
deterministic SOBI fit (same observation window, BSSConfig(methods=BASELINE_METHODS,
random_state=0)). It writes the trace only if the refit reproduces the paper's saved SOBI
scores for the trial (|r|, RMSE and truth range per joint, within 1e-9).

The trace is written with the scoring's joint assignment and sign applied, but without
its mean offset, which matches how the RSS matched sources are stored and plotted.

Run (from the repository root):
  /conda_stuff/envs/wearable_env/bin/python RSS_Paper_Figure/figures/extract_qarm_sobi_trace.py
Writes: qarm_sobi_example_trace.csv and qarm_sobi_example_trace.json next to this script.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, CFG["repo"])

from bss_baselines import BSSConfig, fit_bss  # noqa: E402
from qarm_rss_experiments.best30_baseline_comparison import (  # noqa: E402
    BASELINE_METHODS,
    _trial_observation_window,
)
from qarm_rss_experiments.practical_validation import TRUTH_COLUMNS, match_and_score  # noqa: E402

METHOD = "sobi"


def main() -> None:
    ex = CFG["qarm_example"]
    session, test = ex["session"], int(ex["test_number"])
    blob = subprocess.run(["git", "-C", CFG["repo"], "show", f"{CFG['paper_figures_commit']}:{CFG['qarm_metrics_git_path']}"],
                          capture_output=True, check=True).stdout
    paper = pd.read_csv(io.BytesIO(blob))
    ref = paper[(paper.method == METHOD) & (paper.session == session) & (paper.test_number == test)].set_index("joint")
    assert len(ref) == 3, "paper has no SOBI rows for the example trial"

    window, truth_df, batch = _trial_observation_window(session, test)
    truth = truth_df[list(TRUTH_COLUMNS)].to_numpy(float).T
    estimates = fit_bss(window, METHOD, BSSConfig(methods=BASELINE_METHODS, random_state=0)).source_angles
    scored, _aligned = match_and_score(truth, estimates, test_number=test, batch_number=batch, method=METHOD)

    checks = {}
    for k, item in enumerate(scored):
        r = ref.loc[item["joint"]]
        diffs = {"abs_correlation": abs(item["abs_correlation"] - r.abs_correlation),
                 "rmse_rad": abs(item["rmse_rad"] - r.rmse_rad),
                 "truth_range_rad": abs(float(np.ptp(truth[k])) - r.truth_range_rad)}
        checks[item["joint"]] = {k2: float(v) for k2, v in diffs.items()}
        assert max(diffs.values()) < 1e-9, f"refit does not reproduce the paper SOBI scores: {item['joint']} {diffs}"

    # Same time base and truth as the RSS matched file used in the figure.
    folder = CFG["qarm_session_folders"][session]
    matched_path = Path(CFG["qarm_matched_root"]) / folder / "matched" / f"test_{test}.csv"
    matched = pd.read_csv(matched_path)
    assert np.allclose(matched[list(TRUTH_COLUMNS)].to_numpy(float).T, truth, atol=1e-12), "truth differs from matched file"

    out = pd.DataFrame({"time_s": matched["time_s"].to_numpy(float)})
    for item in scored:
        joint = item["joint"]
        out[f"measured_{joint}_rad"] = matched[f"measured_{joint}_rad"].to_numpy(float)
        out[f"sobi_{joint}"] = item["applied_sign"] * estimates[int(item["mode_number"]) - 1]
    csv_path = HERE / "qarm_sobi_example_trace.csv"
    out.to_csv(csv_path, index=False)
    meta = {
        "session": session, "test_number": test, "batch_number": int(batch), "method": METHOD,
        "fit": "bss_baselines.fit_bss(window, 'sobi', BSSConfig(methods=BASELINE_METHODS, random_state=0)) "
               "on best30_baseline_comparison._trial_observation_window(session, test)",
        "alignment_applied": "joint assignment + sign from practical_validation.match_and_score; mean offset NOT applied",
        "scoring_offsets_not_applied_rad": {it["joint"]: float(it["applied_offset_rad"]) for it in scored},
        "mode_per_joint": {it["joint"]: int(it["mode_number"]) for it in scored},
        "sign_per_joint": {it["joint"]: int(it["applied_sign"]) for it in scored},
        "reproduces_paper_scores_max_abs_diff": checks,
        "paper_scores_source": f"git:{CFG['paper_figures_commit']}:{CFG['qarm_metrics_git_path']}",
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    (HERE / "qarm_sobi_example_trace.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
