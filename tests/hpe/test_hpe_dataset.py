"""Dataset generation, parent-group splits, storage format, manifest and the integrity checker."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hpe_testutils import make_case
from rss_hpe import geometry as geo
from rss_hpe.records import PUBLIC_METADATA_KEYS, canonical_json
from rss_hpe.simulator import dataset_io as dio
from rss_hpe.simulator import generation as gen
from rss_hpe.simulator import regimes as reg
from rss_hpe.simulator.splits import SPLIT_NAMES, assign_splits, largest_remainder

CFG = gen.SimulatorConfig(master_seed=7)
N_PARENTS, N_VARIANTS = 24, 2
REQUIRED_CHECKS = {
    "manifest_present", "case_ids", "files_exist", "parents_in_exactly_one_split", "split_fractions",
    "split_stratified_by_regime", "observer_whitelist", "no_truth_in_observer", "hashes_match", "finite_values",
    "unit_norms", "a_true_proper_orthogonal", "clean_known_frame_round_trip", "manifest_matches_files",
    "known_rest_protocol", "support_regime_coverage",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("hpe_dataset") / "ds"
    progress: list[tuple[int, int]] = []
    summary = gen.generate_dataset(CFG, root, N_PARENTS, N_VARIANTS, progress=lambda done, total: progress.append((done, total)))
    return root, summary, progress


@pytest.fixture()
def fresh(built, tmp_path):
    """A private copy of the module dataset that a test may damage."""

    target = tmp_path / "copy"
    shutil.copytree(built[0], target)
    return target


def failed(report) -> set[str]:
    return {name for name, check in report["checks"].items() if not check["ok"]}


def rewrite_npz(path: Path, **changes) -> None:
    with np.load(path, allow_pickle=False) as archive:
        content = {key: archive[key] for key in archive.files}
    content.update(changes)
    np.savez_compressed(path, **content)


def edit_manifest(root: Path, mutate) -> None:
    manifest = dio.read_manifest(root)
    mutate(manifest)
    dio.write_manifest(root, manifest)


def repatch_hashes(root: Path, case_id: str) -> None:
    """Make the manifest agree with the files again, so that only the *other* checks can notice the damage."""

    hashes = dio.case_file_hashes(root, case_id)

    def mutate(manifest):
        for row in manifest["cases"]:
            if row["case_id"] == case_id:
                row.update(hashes)

    edit_manifest(root, mutate)


# --------------------------------------------------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------------------------------------------------
def test_largest_remainder_is_an_exact_apportionment():
    assert largest_remainder(10000, (0.7, 0.15, 0.15)) == (7000, 1500, 1500)
    assert largest_remainder(10, (0.7, 0.15, 0.15)) == (7, 2, 1)
    for total in range(0, 60):
        counts = largest_remainder(total, (0.7, 0.15, 0.15))
        assert sum(counts) == total and all(abs(c - total * f) < 1.0 for c, f in zip(counts, (0.7, 0.15, 0.15)))
    with pytest.raises(ValueError):
        largest_remainder(10, (0.5, 0.5, 0.5))


def test_splits_are_70_15_15_stratified_by_regime_and_deterministic_for_10000_parents():
    n = 10000
    parents = list(range(n))
    regimes = [gen.regime_for_parent(CFG, p) for p in parents]
    split = assign_splits(parents, regimes, CFG.split_fractions, master_seed=CFG.master_seed)
    assert set(split) == set(parents) and set(split.values()) == set(SPLIT_NAMES)  # every parent exactly once
    counts = {name: sum(1 for v in split.values() if v == name) for name in SPLIT_NAMES}
    assert counts == {"train": 7000, "val": 1500, "test": 1500}
    for regime in reg.CORE_REGIME_NAMES:
        members = [p for p, r in zip(parents, regimes) if r == regime]
        for name, fraction in zip(SPLIT_NAMES, CFG.split_fractions):
            got = sum(1 for p in members if split[p] == name)
            assert abs(got - fraction * len(members)) < 1.0, (regime, name)  # largest-remainder stratification
    assert split == assign_splits(parents, regimes, CFG.split_fractions, master_seed=CFG.master_seed)
    other = assign_splits(parents, regimes, CFG.split_fractions, master_seed=CFG.master_seed + 1)
    assert other != split and sum(1 for v in other.values() if v == "train") == 7000  # seed changes who, not how many
    with pytest.raises(ValueError):
        assign_splits([1, 1], ["a", "b"])
    with pytest.raises(ValueError):
        assign_splits([1, 2], ["a"])


def test_splits_handle_tiny_and_custom_fractions():
    for n in (1, 2, 5, 13):
        split = assign_splits(range(n), ["a"] * n)
        assert len(split) == n
    split = assign_splits(range(40), ["a", "b"] * 20, (0.5, 0.25, 0.25), master_seed=3)
    for regime_members in (range(0, 40, 2), range(1, 40, 2)):
        counts = [sum(1 for p in regime_members if split[p] == s) for s in SPLIT_NAMES]
        assert counts == [10, 5, 5]


# --------------------------------------------------------------------------------------------------------------------
# generation, manifest layout and the reader boundary
# --------------------------------------------------------------------------------------------------------------------
def test_generated_dataset_passes_every_check_and_reports_coverage(built):
    root, summary, progress = built
    assert summary["n_cases"] == N_PARENTS * N_VARIANTS == summary["generated"] and summary["skipped"] == 0
    assert progress[-1] == (summary["n_cases"], summary["n_cases"]) and len(progress) == summary["n_cases"]
    report = dio.check_dataset(root)
    assert report["ok"], report["failures"]
    assert REQUIRED_CHECKS <= set(report["checks"])
    assert all(check["ok"] and "details" in check for check in report["checks"].values())
    assert report["checks"]["clean_known_frame_round_trip"]["details"]["max_error_rad"] < 1e-10
    coverage = report["coverage"]
    assert set(coverage["parents_by_regime"]) == set(SPLIT_NAMES) and set(coverage["parents_by_support"]) == set(SPLIT_NAMES)
    assert sum(sum(v.values()) for v in coverage["parents_by_regime"].values()) == N_PARENTS
    assert dio.check_dataset(root, deep=False)["ok"]
    dio.raise_on_failure(report)  # no exception for a clean report
    assert dio.check_dataset(root, raise_on_failure=True)["ok"]


def test_manifest_layout_is_documented_and_consistent(built):
    root, summary, _ = built
    manifest = dio.read_manifest(root)
    assert set(manifest) == {
        "dataset_id", "generator_version", "schema_version", "master_seed", "config", "suites", "counts",
        "package_versions", "labeling_mechanism", "cases", "splits",
    }
    assert manifest["dataset_id"] == summary["dataset_id"] and len(manifest["dataset_id"]) == 64
    assert manifest["master_seed"] == CFG.master_seed and manifest["config"] == CFG.to_dict()
    assert gen.SimulatorConfig.from_dict(manifest["config"]) == CFG
    assert manifest["labeling_mechanism"] == "axis_specific_prior"
    assert manifest["suites"] == {"core": {"n_parents": N_PARENTS, "variants_per_parent": N_VARIANTS, "n_cases": N_PARENTS * N_VARIANTS, "parent_id_offset": 0}}
    assert manifest["counts"] == {"cases": N_PARENTS * N_VARIANTS, "parents": N_PARENTS}
    assert {"python", "numpy", "scipy", "rss_hpe", "simulator"} <= set(manifest["package_versions"])
    rows = manifest["cases"]
    assert len(rows) == N_PARENTS * N_VARIANTS
    assert set(rows[0]) == set(dio.MANIFEST_COLUMNS)
    for row in rows:
        assert row["case_id"] == f"p{row['parent_id']:06d}_v{row['variant_id']:02d}"
        assert row["suite"] == "core" and row["split"] in SPLIT_NAMES
        assert row["support"] == reg.REGIMES[row["regime"]].support
        assert row["bias_protocol"] in ("none", "known_rest") and row["n_samples"] > 0 and row["fs"] in (50.0, 100.0, 200.0)
        assert len(row["observer_sha256"]) == len(row["truth_sha256"]) == 64
    assert [(r["parent_id"], r["variant_id"]) for r in rows] == sorted((r["parent_id"], r["variant_id"]) for r in rows)
    splits = manifest["splits"]
    assert set(splits) == set(SPLIT_NAMES)
    all_listed = [p for name in SPLIT_NAMES for p in splits[name]]
    assert sorted(all_listed) == list(range(N_PARENTS)) and len(set(all_listed)) == N_PARENTS
    assert {name: len(splits[name]) for name in SPLIT_NAMES} == dict(zip(SPLIT_NAMES, largest_remainder(N_PARENTS, CFG.split_fractions)))
    by_parent: dict[int, set[str]] = {}
    for row in rows:
        by_parent.setdefault(row["parent_id"], set()).add(row["split"])
        assert row["parent_id"] in splits[row["split"]]
    assert all(len(v) == 1 for v in by_parent.values())  # every variant of a parent stays in the parent's split
    # the CSV mirrors the JSON rows
    with open(root / "manifest.csv", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert list(table[0]) == list(dio.MANIFEST_COLUMNS) and len(table) == len(rows)
    assert [r["case_id"] for r in table] == [r["case_id"] for r in rows] and table[3]["regime"] == rows[3]["regime"]
    assert float(table[3]["fs"]) == rows[3]["fs"]


def test_files_have_the_public_private_split_float64_and_content_hashes_match(built):
    root, _, _ = built
    manifest = dio.read_manifest(root)
    for row in manifest["cases"][:12]:
        cid = row["case_id"]
        with np.load(dio.observer_path(root, cid), allow_pickle=False) as obs:
            assert set(obs.files) == dio.OBSERVER_KEYS
            assert obs["q_r"].dtype == np.float64 and obs["t"].dtype == np.float64
            meta = json.loads(str(obs["meta_json"]))
            assert set(meta) <= PUBLIC_METADATA_KEYS and meta["quaternion_order"] == "wxyz"
        with np.load(dio.truth_path(root, cid), allow_pickle=False) as truth_file:
            assert set(truth_file.files) == dio.TRUTH_KEYS
            assert truth_file["theta_s"].dtype == np.float64 and truth_file["a_true"].shape == (3, 3)
            private = json.loads(str(truth_file["meta_json"]))
        assert private["case_id"] == cid and private["regime"] == row["regime"] and "corruption" in private
        assert dio.case_file_hashes(root, cid) == {"observer_sha256": row["observer_sha256"], "truth_sha256": row["truth_sha256"]}
        observer, truth = dio.read_observer(root, cid), dio.read_truth(root, cid)
        assert observer.case_id == cid and observer.n_samples == row["n_samples"] == truth.theta_s.shape[0]
        assert observer.content_hash() == row["observer_sha256"]


def test_read_observer_never_touches_truth(built, tmp_path, monkeypatch):
    root, _, _ = built
    opened: list[str] = []
    real_load = np.load

    def spy(file, *args, **kwargs):
        opened.append(str(file))
        return real_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", spy)
    for row in dio.read_manifest(root)["cases"][:10]:
        dio.read_observer(root, row["case_id"])
        dio.read_observer(dio.observer_path(root, row["case_id"]))  # direct file path
    assert opened and not any("/truth/" in path for path in opened)
    monkeypatch.undo()
    only_public = tmp_path / "public_only"
    shutil.copytree(root, only_public)
    shutil.rmtree(only_public / "truth")
    for row in dio.read_manifest(only_public)["cases"]:
        observer = dio.read_observer(only_public, row["case_id"])
        assert observer.content_hash() == row["observer_sha256"]
    with pytest.raises(dio.DatasetError):
        dio.read_observer(root, "../truth/p000000_v00")
    with pytest.raises(dio.DatasetError):
        dio.read_manifest(tmp_path / "nowhere")


def test_write_read_round_trip_is_exact_and_atomic(tmp_path, monkeypatch):
    observer, truth = make_case(seed=1, n=300, noise=0.01, rest_seconds=1.0, case_id="unit_case")
    hashes = dio.write_case(tmp_path, observer, truth)
    again, truth2 = dio.read_observer(tmp_path, "unit_case"), dio.read_truth(tmp_path, "unit_case")
    for name in ("t", "q_r"):
        assert np.array_equal(getattr(again, name), getattr(observer, name))
    assert np.array_equal(again.rest_mask, observer.rest_mask) and np.array_equal(again.rest_reference, observer.rest_reference)
    assert again.fs == observer.fs and dict(again.public_metadata) == dict(observer.public_metadata)
    assert again.content_hash() == observer.content_hash() == hashes["observer_sha256"]
    assert np.array_equal(truth2.theta_s, truth.theta_s) and np.array_equal(truth2.a_true, truth.a_true)
    assert np.array_equal(truth2.q_r_clean, truth.q_r_clean) and dict(truth2.private_metadata) == {"regime": "test"}
    assert hashes["truth_sha256"] == dio.case_file_hashes(tmp_path, "unit_case")["truth_sha256"]
    no_rest, _ = make_case(seed=2, n=100, case_id="plain")
    dio.write_case(tmp_path, no_rest, truth)
    reread = dio.read_observer(tmp_path, "plain")
    assert reread.rest_mask is None and reread.rest_reference is None
    # a failed write leaves the previous file intact and no temporary files behind
    before = dio.observer_path(tmp_path, "unit_case").read_bytes()

    def boom(handle, **arrays):
        handle.write(b"partial garbage")
        raise OSError("disk full")

    monkeypatch.setattr(dio.np, "savez_compressed", boom)
    with pytest.raises(OSError):
        dio.write_case(tmp_path, observer, truth)
    monkeypatch.undo()
    assert dio.observer_path(tmp_path, "unit_case").read_bytes() == before
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]
    # NaN/Inf never reach the JSON metadata
    clean = dio.jsonable({"a": float("nan"), "b": np.float64(np.inf), "c": np.arange(3), "d": np.float32(1.5), "e": (1, 2)})
    assert clean == {"a": None, "b": None, "c": [0, 1, 2], "d": 1.5, "e": [1, 2]} and canonical_json(clean)


def test_determinism_two_independent_generations_have_identical_manifests(built, tmp_path):
    root, summary, _ = built
    other = gen.generate_dataset(CFG, tmp_path / "again", N_PARENTS, N_VARIANTS)
    assert other["dataset_id"] == summary["dataset_id"]
    a, b = dio.read_manifest(root), dio.read_manifest(tmp_path / "again")
    assert a["cases"] == b["cases"] and a["splits"] == b["splits"] and a["config"] == b["config"]
    different = gen.generate_dataset(gen.SimulatorConfig(master_seed=8), tmp_path / "other_seed", 6, 1)
    assert different["dataset_id"] != summary["dataset_id"]


# --------------------------------------------------------------------------------------------------------------------
# the checker must actually fail on damage
# --------------------------------------------------------------------------------------------------------------------
def _cid(root: Path, index: int = 3) -> str:
    return dio.read_manifest(root)["cases"][index]["case_id"]


def test_check_fails_when_a_manifest_hash_is_wrong(fresh):
    edit_manifest(fresh, lambda m: m["cases"][2].__setitem__("truth_sha256", "0" * 64))
    report = dio.check_dataset(fresh)
    assert not report["ok"] and "hashes_match" in failed(report)
    with pytest.raises(dio.DatasetError, match="hashes_match"):
        dio.check_dataset(fresh, raise_on_failure=True)
    assert dio.check_dataset(fresh, deep=False)["ok"]  # the shallow pass cannot see it, the deep one can


def test_check_fails_when_a_file_is_changed_or_missing(fresh):
    cid = _cid(fresh)
    path = dio.truth_path(fresh, cid)
    with np.load(path, allow_pickle=False) as archive:
        theta = archive["theta_s"]
    rewrite_npz(path, theta_s=theta + 1e-3)
    report = dio.check_dataset(fresh)
    assert {"hashes_match", "clean_known_frame_round_trip"} <= failed(report)
    # truncate-to-garbage is also caught (unreadable file)
    dio.observer_path(fresh, _cid(fresh, 5)).write_bytes(b"not an npz")
    assert "hashes_match" in failed(dio.check_dataset(fresh)) and "observer_whitelist" in failed(dio.check_dataset(fresh))
    os.remove(dio.observer_path(fresh, _cid(fresh, 7)))
    missing = dio.check_dataset(fresh)
    assert "files_exist" in failed(missing) and _cid(fresh, 7) in missing["checks"]["files_exist"]["details"]["missing"]


def test_round_trip_check_is_independent_of_the_hash_check(fresh):
    cid = _cid(fresh, 4)
    path = dio.truth_path(fresh, cid)
    with np.load(path, allow_pickle=False) as archive:
        q = archive["q_r_clean"].copy()
    q[10:20, 1:] = q[10:20, 1:][:, ::-1]  # a different orientation, still unit norm
    rewrite_npz(path, q_r_clean=q)
    repatch_hashes(fresh, cid)  # manifest now agrees with the damaged file
    report = dio.check_dataset(fresh)
    assert failed(report) == {"clean_known_frame_round_trip"}
    assert report["checks"]["clean_known_frame_round_trip"]["details"]["offenders"] == [cid]


def test_check_fails_for_non_unit_quaternions_and_improper_frames(fresh):
    cid = _cid(fresh, 6)
    path = dio.truth_path(fresh, cid)
    with np.load(path, allow_pickle=False) as archive:
        q, a = archive["q_r_clean"].copy(), archive["a_true"].copy()
    rewrite_npz(path, q_r_clean=1.01 * q)
    repatch_hashes(fresh, cid)
    assert "unit_norms" in failed(dio.check_dataset(fresh))
    rewrite_npz(path, q_r_clean=q, a_true=a @ np.diag([1.0, 1.0, -1.0]))  # det = -1: a reflection, not a rotation
    repatch_hashes(fresh, cid)
    report = dio.check_dataset(fresh)
    assert "a_true_proper_orthogonal" in failed(report) and report["checks"]["a_true_proper_orthogonal"]["details"]["offenders"] == [cid]


def test_check_fails_and_the_reader_refuses_when_truth_leaks_into_an_observer_file(fresh):
    cid = _cid(fresh, 1)
    path = dio.observer_path(fresh, cid)
    rewrite_npz(path, a_true=np.eye(3))
    report = dio.check_dataset(fresh)
    assert {"observer_whitelist", "no_truth_in_observer"} <= failed(report)
    with pytest.raises(dio.DatasetError):
        dio.read_observer(fresh, cid)
    # metadata leak
    other = _cid(fresh, 9)
    with np.load(dio.observer_path(fresh, other), allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta_json"]))
    meta["regime"] = "clean_independent"
    rewrite_npz(dio.observer_path(fresh, other), meta_json=np.asarray(json.dumps(meta)))
    with pytest.raises(dio.DatasetError):
        dio.read_observer(fresh, other)
    assert other in dio.check_dataset(fresh)["checks"]["no_truth_in_observer"]["details"]["offenders"]


def test_check_fails_when_a_parent_is_in_two_splits_or_a_label_disagrees_or_fractions_break(fresh):
    manifest = dio.read_manifest(fresh)
    train_parent = manifest["splits"]["train"][0]

    def duplicate(m):
        m["splits"]["val"].append(train_parent)

    edit_manifest(fresh, duplicate)
    report = dio.check_dataset(fresh, deep=False)
    assert "parents_in_exactly_one_split" in failed(report)
    assert any("2 splits" in problem for problem in report["checks"]["parents_in_exactly_one_split"]["details"]["problems"])
    edit_manifest(fresh, lambda m: m["splits"]["val"].remove(train_parent))
    assert dio.check_dataset(fresh, deep=False)["ok"]

    def relabel(m):  # a case claims a split its parent is not in
        row = next(r for r in m["cases"] if r["parent_id"] == train_parent)
        row["split"] = "test"

    edit_manifest(fresh, relabel)
    assert "parents_in_exactly_one_split" in failed(dio.check_dataset(fresh, deep=False))
    edit_manifest(fresh, lambda m: next(r for r in m["cases"] if r["parent_id"] == train_parent).__setitem__("split", "train"))

    def move_many(m):  # consistent but wildly off 70/15/15 (and not stratified)
        moving = m["splits"]["train"][:6]
        for parent in moving:
            m["splits"]["train"].remove(parent)
            m["splits"]["test"].append(parent)
        for row in m["cases"]:
            if row["parent_id"] in moving:
                row["split"] = "test"

    edit_manifest(fresh, move_many)
    report = dio.check_dataset(fresh, deep=False)
    assert "parents_in_exactly_one_split" not in failed(report)
    assert "split_fractions" in failed(report)
    # a wrong support label is caught by the coverage table
    edit_manifest(fresh, lambda m: m["cases"][0].__setitem__("support", "ambiguous" if m["cases"][0]["support"] == "supported" else "supported"))
    assert "support_regime_coverage" in failed(dio.check_dataset(fresh, deep=False))


def test_check_reports_a_missing_manifest(tmp_path):
    report = dio.check_dataset(tmp_path)
    assert not report["ok"] and failed(report) == {"manifest_present"}
    with pytest.raises(dio.DatasetError):
        dio.check_dataset(tmp_path, raise_on_failure=True)


# --------------------------------------------------------------------------------------------------------------------
# resume, interruption, workers
# --------------------------------------------------------------------------------------------------------------------
def test_resume_regenerates_only_the_deleted_or_damaged_cases(built, tmp_path):
    root, summary, _ = built
    target = tmp_path / "resume"
    shutil.copytree(root, target)
    reference = dio.read_manifest(root)
    rows = reference["cases"]
    deleted = {r["case_id"] for r in rows[::2]}
    for r in rows[::2]:
        os.remove(dio.observer_path(target, r["case_id"]))
    half_truth = {r["case_id"] for r in rows[1::4]}
    for r in rows[1::4]:
        os.remove(dio.truth_path(target, r["case_id"]))
    damaged = rows[3]["case_id"]  # a valid-looking file whose content no longer matches the recorded hash
    with np.load(dio.truth_path(target, damaged), allow_pickle=False) as archive:
        theta = archive["theta_s"]
    rewrite_npz(dio.truth_path(target, damaged), theta_s=theta * 0.5)
    regenerate = deleted | half_truth | {damaged}
    untouched = [r["case_id"] for r in rows if r["case_id"] not in regenerate]
    stamps = {cid: (dio.observer_path(target, cid).stat().st_mtime_ns, dio.truth_path(target, cid).stat().st_mtime_ns) for cid in untouched}
    again = gen.generate_dataset(CFG, target, N_PARENTS, N_VARIANTS, resume=True)
    assert again["generated"] == len(regenerate) and again["skipped"] == len(untouched)
    assert all(
        (dio.observer_path(target, cid).stat().st_mtime_ns, dio.truth_path(target, cid).stat().st_mtime_ns) == stamps[cid] for cid in untouched
    )
    repaired = dio.read_manifest(target)
    assert repaired["cases"] == reference["cases"] and repaired["dataset_id"] == summary["dataset_id"]
    assert dio.check_dataset(target)["ok"]
    nothing = gen.generate_dataset(CFG, target, N_PARENTS, N_VARIANTS, resume=True)
    assert nothing["generated"] == 0 and nothing["skipped"] == N_PARENTS * N_VARIANTS
    everything = gen.generate_dataset(CFG, target, N_PARENTS, N_VARIANTS, resume=False)
    assert everything["generated"] == N_PARENTS * N_VARIANTS and dio.read_manifest(target)["cases"] == reference["cases"]


def test_interrupted_run_leaves_a_partial_manifest_and_resumes_cleanly(built, tmp_path, monkeypatch):
    root, summary, _ = built
    target = tmp_path / "interrupted"
    real = gen._run_task
    calls = {"n": 0}

    def flaky(task):
        calls["n"] += 1
        if calls["n"] == 20:
            raise RuntimeError("simulated crash")
        return real(task)

    monkeypatch.setattr(gen, "_run_task", flaky)
    with pytest.raises(RuntimeError, match="simulated crash"):
        gen.generate_dataset(CFG, target, N_PARENTS, N_VARIANTS)
    monkeypatch.undo()
    partial = target / "manifest.partial.jsonl"
    lines = [json.loads(line) for line in partial.read_text().splitlines()]
    assert lines[0]["type"] == "header" and len(lines) == 1 + 19 and all(line["type"] == "row" for line in lines[1:])
    assert not (target / "manifest.json").exists()  # nothing is final until every case is in
    resumed = gen.generate_dataset(CFG, target, N_PARENTS, N_VARIANTS, resume=True)
    assert resumed["skipped"] == 19 and resumed["generated"] == N_PARENTS * N_VARIANTS - 19
    assert not partial.exists() and dio.read_manifest(target)["cases"] == dio.read_manifest(root)["cases"]
    assert dio.check_dataset(target)["ok"]


def test_a_different_config_is_refused_for_an_existing_dataset_or_partial_run(built, tmp_path):
    root, _, _ = built
    target = tmp_path / "mismatch"
    shutil.copytree(root, target)
    with pytest.raises(ValueError, match="different SimulatorConfig"):
        gen.generate_dataset(gen.SimulatorConfig(master_seed=99), target, 4, 1)
    (target / "manifest.json").unlink()
    (target / "manifest.partial.jsonl").write_text(json.dumps({"type": "header", "config": gen.SimulatorConfig(master_seed=99).to_dict()}) + "\n")
    with pytest.raises(ValueError, match="different SimulatorConfig"):
        gen.generate_dataset(CFG, target, 4, 1)
    with pytest.raises(ValueError):
        gen.generate_dataset(CFG, tmp_path / "x", 0, 1)
    with pytest.raises(ValueError):
        gen.generate_dataset(CFG, tmp_path / "y", 4, 1, suite="nonsense")


def test_spawn_pool_gives_identical_results_to_a_single_worker(built, tmp_path):
    root, summary, _ = built
    seen: list[int] = []
    pooled = gen.generate_dataset(CFG, tmp_path / "pool", N_PARENTS, N_VARIANTS, workers=2, progress=lambda d, t: seen.append(d))
    assert pooled["dataset_id"] == summary["dataset_id"] and sorted(seen) == list(range(1, N_PARENTS * N_VARIANTS + 1))
    assert dio.read_manifest(tmp_path / "pool")["cases"] == dio.read_manifest(root)["cases"]
    assert dio.check_dataset(tmp_path / "pool")["ok"]


# --------------------------------------------------------------------------------------------------------------------
# suites live next to the core split and never inside it
# --------------------------------------------------------------------------------------------------------------------
def test_replication_and_ood_suites_get_their_own_split_names_and_never_mix_into_train_val_test(tmp_path):
    root = tmp_path / "suites"
    core = gen.generate_dataset(CFG, root, 12, 1)
    core_rows = dio.read_manifest(root)["cases"]
    rep = gen.generate_dataset(CFG, root, 6, 1, suite="replication")
    ood = gen.generate_dataset(CFG, root, 6, 1, suite="ood")
    assert rep["dataset_id"] != core["dataset_id"] and ood["dataset_id"] != rep["dataset_id"]
    manifest = dio.read_manifest(root)
    assert set(manifest["suites"]) == {"core", "replication", "ood"}
    assert [r for r in manifest["cases"] if r["suite"] == "core"] == core_rows  # adding suites leaves the core rows alone
    for suite, offset in (("replication", 1_000_000), ("ood", 2_000_000)):
        rows = [r for r in manifest["cases"] if r["suite"] == suite]
        assert len(rows) == 6 and all(r["split"] == suite for r in rows)
        assert manifest["splits"][suite] == [offset + i for i in range(6)]
        assert not set(manifest["splits"][suite]) & {p for n in SPLIT_NAMES for p in manifest["splits"][n]}
        assert all(r["case_id"] == f"p{r['parent_id']:06d}_v00" and r["parent_id"] >= offset for r in rows)
    assert {r["regime"] for r in manifest["cases"] if r["suite"] == "replication"} == {"paper_replication"}
    assert {r["support"] for r in manifest["cases"] if r["suite"] == "ood"} == {"unsupported"}
    assert sorted(p for n in SPLIT_NAMES for p in manifest["splits"][n]) == list(range(12))
    report = dio.check_dataset(root)
    assert report["ok"], report["failures"]
    assert set(report["coverage"]["parents_by_regime"]) == set(SPLIT_NAMES) | {"replication", "ood"}
    # replication truth satisfies the legacy decorrelation limit
    for row in (r for r in manifest["cases"] if r["suite"] == "replication"):
        truth = dio.read_truth(root, row["case_id"])
        corr = np.corrcoef(truth.theta_s.T)
        assert np.max(np.abs(corr[~np.eye(3, dtype=bool)])) < 0.01
    # re-running one suite without resume replaces only that suite's rows
    gen.generate_dataset(CFG, root, 6, 1, suite="ood", resume=False)
    assert dio.read_manifest(root)["cases"] == manifest["cases"]


def test_known_rest_cases_in_a_dataset_carry_their_public_rest_fields(built):
    root, _, _ = built
    rest_rows = [r for r in dio.read_manifest(root)["cases"] if r["bias_protocol"] == "known_rest"]
    assert rest_rows
    for row in rest_rows:
        observer, truth = dio.read_observer(root, row["case_id"]), dio.read_truth(root, row["case_id"])
        assert observer.has_known_rest and observer.public_metadata["has_rest_reference"]
        np.testing.assert_array_equal(observer.rest_reference, [1.0, 0.0, 0.0, 0.0])
        n_rest = int(observer.rest_mask.sum())
        np.testing.assert_array_equal(truth.q_r_clean[:n_rest, 0], 1.0)
        np.testing.assert_array_equal(truth.q_r_clean[:n_rest, 1:], 0.0)
        # the observer's rest samples are the biased identity: Q(b0 + eta)
        tangent = geo.quat_to_rotvec(observer.q_r[:n_rest])
        b0 = np.asarray(truth.private_metadata["corruption"]["spec"]["bias0"])
        assert np.linalg.norm(tangent.mean(axis=0) - b0) < 0.05
