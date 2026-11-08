"""Command-line interface: every documented command parses; generation, integrity check and truth-free inference run."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

import hpe_testutils  # noqa: F401
from rss_hpe.cli import build_parser, main, simulator_dict
from rss_hpe.config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "hpe" / "smoke.yaml"


def test_every_documented_command_parses():
    parser = build_parser()
    cases = [
        ["audit"], ["generate", "--output", "d", "--cases", "10", "--suite", "all"], ["check-data", "--dataset", "d"],
        ["fit-features", "--dataset", "d"], ["build-features", "--dataset", "d", "--splits", "train"], ["fit-source-prior", "--dataset", "d"],
        ["fit-loss-scales", "--dataset", "d"], ["profile", "--dataset", "d"], ["evaluate-portfolio", "--dataset", "d", "--split", "train", "--pilot"],
        ["evaluate-portfolio", "--dataset", "d", "--split", "val", "--max-runs", "100"], ["warm-start", "--dataset", "d"], ["hybrid-warm-start", "--dataset", "d", "--policy", "hybrid"],
        ["train", "--dataset", "d", "--seed", "1", "--init", "warm", "--max-updates", "5", "--stop-after", "2", "--track", "equivalence"], ["train", "--dataset", "d", "--sequential", "--episodes", "8"], ["validate", "--dataset", "d", "--checkpoint", "a=b.pt"],
        ["infer", "--observer", "o.npz", "--checkpoint", "c.pt"], ["evaluate", "--dataset", "d", "--checkpoint", "a=b.pt", "--locked"], ["smoke"],
    ]
    for argv in cases:
        assert parser.parse_args(argv).command == argv[0]
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate-portfolio", "--dataset", "d", "--split", "test"])  # the test split can only be spent by `evaluate --locked`


def test_simulator_mapping_is_strict_and_consistent_with_the_config():
    from rss_hpe.simulator import SimulatorConfig

    cfg = ExperimentConfig.load(SMOKE)
    sim = SimulatorConfig.from_dict(simulator_dict(cfg))
    assert sim.master_seed == cfg.master_seed and sim.pitch_bound_rad == cfg.dataset.pitch_abs_max_rad
    assert tuple(sim.fs_choices) == tuple(float(v) for v in cfg.dataset.sampling_hz)


def test_generate_check_and_module_entry_point(tmp_path):
    out = tmp_path / "data"
    main(["generate", "--config", str(SMOKE), "--output", str(out), "--cases", "12", "--workers", "1"])
    run = subprocess.run([sys.executable, "-m", "rss_hpe", "check-data", "--dataset", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-800:]
    assert json.loads(run.stdout)["ok"] is True
    broken = tmp_path / "broken"
    shutil.copytree(out, broken)
    victim = next((broken / "truth").glob("*.npz"))
    victim.write_bytes(victim.read_bytes()[:-40])  # corrupt one truth file
    run = subprocess.run([sys.executable, "-m", "rss_hpe", "check-data", "--dataset", str(broken)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert run.returncode == 1  # integrity failure is a non-zero exit


def test_audit_command_prints_the_conventions(capsys):
    main(["audit"])
    out = json.loads(capsys.readouterr().out)
    assert out["legacy_fixture"]["matches_frozen_fixture"] is True
    assert out["conventions"]["legacy_compose_vs_design_max_abs_diff"] < 1e-14
