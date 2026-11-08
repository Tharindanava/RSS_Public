"""The legacy RSS implementation is unchanged: frozen fixture, defaults, entry points and untouched source files."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

import hpe_testutils  # noqa: F401
from rss_hpe.audit import FIXTURE_PATH, convention_checks, legacy_ssa_offset_demo
from rss_hpe.legacy_fixture import generate_legacy_fixture

ROOT = Path(__file__).resolve().parents[2]


def close(a, b, rtol=1e-7, path="root"):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            if k != "provenance":
                close(a[k], b[k], rtol, f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, rtol, f"{path}[{i}]")
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=rtol, abs=1e-12), path
    else:
        assert a == b, path


def test_legacy_results_match_the_frozen_fixture():
    stored = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(generate_legacy_fixture()))
    close(stored, fresh)


def test_fixture_records_legacy_defaults_and_manuscript_row():
    stored = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    d, m = stored["default_config"], stored["manuscript_pso_config"]
    assert (d["optimizer"], d["epochs"], d["learning_rate"], d["learning_rate_end"]) == ("adam", 200, 0.1, 1e-5)
    assert d["initial_rotation_vector"] == [0.0, 0.0, 0.0] and d["initial_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert (d["pso_swarm_size"], d["pso_inertia"], d["pso_seed"]) == (40, 0.7298, 0)
    assert (m["pso_swarm_size"], m["epochs"], m["pso_inertia"], m["pso_cognitive"], m["pso_social"], m["pso_seed"]) == (
        80, 1000, 0.9, 1.5, 1.5, 0,
    )
    assert m["evaluations"] == 80_000


def test_legacy_source_is_unmodified_by_the_hpe_work():
    """HPE is additive: ``git diff`` over the legacy packages must be empty (skipped outside a git checkout)."""

    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", "rss", "bss_baselines", "qarm_rss_experiments", "scripts", "notebooks", "tests/test_rss.py"],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except Exception:  # noqa: BLE001
        pytest.skip("not a git checkout")
    assert out.strip() == "", f"legacy files modified:\n{out}"


def test_legacy_cli_entry_points_still_work():
    for command in ("validate", "run-config", "process-imu"):
        run = subprocess.run([sys.executable, "-m", "rss", command, "-h"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert run.returncode == 0 and "usage" in run.stdout.lower(), (command, run.stderr[-500:])


def test_audited_conventions_hold():
    c = convention_checks()
    assert c["composition_vs_scipy_max_abs_diff"] < 1e-14
    assert c["legacy_compose_vs_design_max_abs_diff"] < 1e-14
    assert c["legacy_euler_decode_vs_input"] < 1e-14 and c["legacy_so3_param_vs_exp"] < 1e-14
    assert c["legacy_vector_mixing_matrix_is_symmetric"] is True  # documented hazard of the legacy simulator


def test_documented_legacy_ssa_offset_hazard_is_real():
    demo = legacy_ssa_offset_demo()
    assert demo["mean_before"] > 0.35 and abs(demo["mean_after_legacy_ssa"]) < 0.05
