# scripts

* `run_linear_correlation_sweep.py` — the paper's correlation-sensitivity study (Section V-C, Fig. 4): 4 families ×
  10 replicates × ρ = 0, 0.05, …, 0.95 (800 cases), RSS (`rss_specialized`) and the four BSS baselines, with the scenario
  and solver configuration of `notebooks/rss_validation_specialized_losses.ipynb`. Resumable (finished cases are skipped);
  uses the `fork` start method (Linux/macOS) and takes hours.

  ```bash
  python scripts/run_linear_correlation_sweep.py 40      # -> outputs/correlation_sensitivity_linear/case_metrics/*.json
  ```

* `run_formal_loss_comparison.py` — the paired 200-case RSS loss comparison of `notebooks/rss_validation.ipynb`, as a
  resumable command-line job (results are checkpointed after every fit, so repeating the same command resumes an
  interrupted run). `python scripts/run_formal_loss_comparison.py --help` lists the options; outputs go to
  `outputs/rss_formal_loss_comparison/` by default.
