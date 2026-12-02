import json
from pathlib import Path
import subprocess
import sys

import pytest

from mixdog_phase1_single_tool_003.experiments import run_lc2
from mixdog_phase1_single_tool_003.experiments.lc2_verdicts import DEV_ROOTS, SMOKE_ROOT
from mixdog_phase1_single_tool_003.experiments.run_lc2 import (
    CPU_LIMIT_SECONDS, FROZEN_ARMS, FROZEN_WORLDS, _collect_frozen, output_path, registered_roots, run, run_metadata,
)
from mixdog_phase1_single_tool_003.eval.lc2_eval import evaluate_world
from mixdog_phase1_single_tool_003.eval.lc2_worlds import CONFIRMATION_WORLD, WORLD_KEYS

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode, roots", [
    ("devtune", [2300204, 2300204]), ("devtune", [2300203]), ("devtune", [2300100]), ("devtune", [2300301]),
    ("forensics", [2300325]), ("forensics", [2300200]), ("dev", [2300301]), ("dev", [SMOKE_ROOT]),
    ("smoke", list(DEV_ROOTS)), ("devtune", []),
])
def test_rejects_duplicates_out_of_range_and_unactivated_reporting_roots(mode, roots):
    with pytest.raises(ValueError):
        registered_roots(mode, roots)


def test_accepts_registered_nonreporting_roots():
    registered_roots("forensics", [2300100, 2300199])
    registered_roots("devtune", [2300204, 2300299])
    registered_roots("smoke", [SMOKE_ROOT])
    registered_roots("dev", list(DEV_ROOTS))


@pytest.mark.parametrize("filename", ["../lc2_devtune_x.json", "x.json", r"..\lc2_devtune_x.json"])
def test_cannot_publish_outside_the_devtune_namespace(filename):
    with pytest.raises(ValueError):
        output_path(filename, mode="devtune")


def test_refuses_resume_with_inconsistent_provenance(tmp_path):
    out = tmp_path / "lc2_devtune_contract.json"
    check = out.with_suffix(".checkpoints")
    check.mkdir()
    metadata = run_metadata("devtune", [2300204])
    assert metadata["reporting_status"] == "NON_REPORTING"
    entry = "mixdog_phase1_single_tool_003/core/lc2.py"
    import hashlib

    assert metadata["source_sha256"][entry] == hashlib.sha256((REPO / entry).read_bytes()).hexdigest()
    metadata["source_sha256"][entry] = "changed-after-checkpoint"
    (check / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="matching manifest"):
        run([2300204], out, resume=True)
    assert not out.exists()


def test_confirmation_world_is_refused_in_nonreporting_modes():
    with pytest.raises(ValueError, match="non-confirmation"):
        evaluate_world(2300204, CONFIRMATION_WORLD)
    assert CONFIRMATION_WORLD not in run_metadata("devtune", [2300204])["worlds"]
    assert run_metadata("forensics", [2300100])["worlds"] is None


def test_frozen_modes_exclude_pen_profile_and_include_sow9():
    assert set(FROZEN_WORLDS) == set(WORLD_KEYS) | {CONFIRMATION_WORLD}
    assert len(FROZEN_WORLDS) == 15
    assert FROZEN_ARMS == ("LC2", "LC_P1ST002", "LC2_CLOSED", "B2", "ACOR_V3", "DIRECT_KERNEL")
    assert "LC2_PEN_PROFILE" not in FROZEN_ARMS
    assert CPU_LIMIT_SECONDS == pytest.approx(0.90 * 3600)


@pytest.mark.parametrize("mode, roots", [("smoke", [SMOKE_ROOT]), ("dev", list(DEV_ROOTS))])
def test_frozen_modes_refuse_without_activation_or_clean_freeze_commit(monkeypatch, mode, roots):
    reg = json.loads(run_lc2.REGISTRY.read_text(encoding="utf-8"))
    deactivated = json.loads(json.dumps(reg))
    deactivated["p1st003_reserved_reporting"].pop("lc2_reporting_activated", None)
    with pytest.raises(ValueError, match="lc2_reporting_activated"):
        run_lc2._require_frozen_tree(deactivated)

    activated = json.loads(json.dumps(reg))
    activated["p1st003_reserved_reporting"]["lc2_reporting_activated"] = True

    def fake_git(*args):
        if args[0] == "rev-parse":
            return "deadbeef"
        if args[0] == "status":
            return " M mixdog_phase1_single_tool_003/core/lc2.py\0"
        if args[0] == "show":
            return json.dumps(activated)
        if args[0] == "rev-list":
            return "deadbeef parent0"
        if args[0] == "ls-tree":
            return "blob"
        raise AssertionError(args)

    monkeypatch.setattr(run_lc2, "_git", fake_git)
    with pytest.raises(ValueError, match="clean package at HEAD"):
        run_lc2._require_frozen_tree(activated)

    def dirty_parent_git(*args):
        if args[0] == "status":
            return f"?? mixdog_phase1_single_tool_003/results/lc2_{mode}_report.checkpoints/run.json\0"
        return fake_git(*args)

    monkeypatch.setattr(run_lc2, "_git", dirty_parent_git)
    with pytest.raises(ValueError, match="freeze commit"):
        run_lc2._require_frozen_tree(activated)

    def clean_freeze_git(*args):
        if args[0] == "show" and args[1].startswith("parent0:"):
            return json.dumps(deactivated)
        return dirty_parent_git(*args)

    monkeypatch.setattr(run_lc2, "_git", clean_freeze_git)
    assert run_lc2._require_frozen_tree(activated) == "deadbeef"


def test_frozen_modes_refuse_noncanonical_output_or_fix_round(tmp_path):
    with pytest.raises(ValueError, match="canonical result path"):
        run([SMOKE_ROOT], tmp_path / "other.json", resume=False, mode="smoke")
    with pytest.raises(ValueError, match="Fix-round"):
        run_metadata("smoke", [SMOKE_ROOT], fix_round=True)


def test_frozen_cpu_limit_stops_with_partial_results_without_root_replacement(tmp_path):
    metadata = {"mode": "dev", "roots": [2300301, 2300302], "worlds": ["W1", "W2"], "arms": ["LC2", "B2"]}
    checkdir = tmp_path / "check"
    checkdir.mkdir()
    t = 0.0

    def fake_clock():
        return t

    def fake_eval(root, world, arm):
        nonlocal t
        t += 0.30
        return {"world_type": "SOW-1", "sigma": 0.01, "kappa": None, "action_perm": [0], "seeds": {},
                "arms": {arm: {"status": "APPROVED", "fit": {"cpu_seconds": 0.30},
                               "diagnostics": {}, "metrics": {"k5_nmse": 0.1}}}}

    payload = _collect_frozen(metadata, checkdir, fake_eval, cpu_limit=1.0, clock=fake_clock)
    assert payload["stop_reason"] == "CPU_LIMIT"
    assert [r["root"] for r in payload["roots"]] == [2300301]
    assert payload["roots"][0]["status"] == "COMPLETE"
    assert payload["cpu_hours"] == pytest.approx(1.20 / 3600)


def test_frozen_interrupt_is_resumable_without_root_replacement(tmp_path):
    metadata = {"mode": "dev", "roots": [2300301, 2300302], "worlds": ["W1"], "arms": ["LC2", "B2"]}
    checkdir = tmp_path / "check"
    checkdir.mkdir()
    t = 0.0
    calls = []

    def fake_clock():
        return t

    def eval_interrupt(root, world, arm):
        nonlocal t
        t += 0.25
        calls.append((root, world, arm))
        if (root, arm) == (2300301, "B2"):
            raise KeyboardInterrupt()
        return {"world_type": "SOW-1", "sigma": 0.01, "kappa": None, "action_perm": [0], "seeds": {},
                "arms": {arm: {"status": "APPROVED", "fit": {"cpu_seconds": 0.25},
                               "diagnostics": {}, "metrics": {"k5_nmse": 0.1}}}}

    first = _collect_frozen(metadata, checkdir, eval_interrupt, cpu_limit=10.0, clock=fake_clock)
    assert first["stop_reason"] == "INTERRUPTED"
    assert calls == [(2300301, "W1", "LC2"), (2300301, "W1", "B2")]

    def eval_resume(root, world, arm):
        nonlocal t
        t += 0.25
        calls.append((root, world, arm))
        return {"world_type": "SOW-1", "sigma": 0.01, "kappa": None, "action_perm": [0], "seeds": {},
                "arms": {arm: {"status": "APPROVED", "fit": {"cpu_seconds": 0.25},
                               "diagnostics": {}, "metrics": {"k5_nmse": 0.1}}}}

    resumed = _collect_frozen(metadata, checkdir, eval_resume, cpu_limit=10.0, clock=fake_clock)
    assert resumed["stop_reason"] == "COMPLETE"
    assert calls == [(2300301, "W1", "LC2"), (2300301, "W1", "B2"), (2300301, "W1", "B2"),
                     (2300302, "W1", "LC2"), (2300302, "W1", "B2")]
    by_root = {r["root"]: r for r in resumed["roots"]}
    assert by_root[2300301]["status"] == "COMPLETE"
    assert by_root[2300302]["status"] == "COMPLETE"
    assert resumed["cpu_hours"] == pytest.approx(1.25 / 3600)


def test_hard_kills_after_ctrl_c_retry_same_slot_and_charge_the_cpu_cap(tmp_path):
    metadata = {"roots": [2300001], "worlds": ["W1"], "arms": ["LC2", "B2"]}
    elapsed = 0
    calls = []
    outcomes = iter((KeyboardInterrupt, SystemExit, SystemExit, None))

    def evaluate(root, world, arm):
        nonlocal elapsed
        calls.append((root, world, arm))
        outcome = next(outcomes)
        if outcome is not SystemExit:
            elapsed += 2
        if outcome is not None:
            raise outcome
        return {"arms": {arm: {"status": "APPROVED"}}}

    def collect():
        return _collect_frozen(metadata, tmp_path, evaluate, cpu_limit=8, clock=lambda: elapsed)

    assert collect()["stop_reason"] == "INTERRUPTED"
    for _ in range(2):
        with pytest.raises(SystemExit):
            collect()

    resumed = collect()
    assert calls == [(2300001, "W1", "LC2")] * 4
    assert resumed["stop_reason"] == "CPU_LIMIT"
    assert resumed["unmetered_attempt_count"] == 2
    assert resumed["unmetered_attempts"] == [[2300001, "W1", "LC2"]] * 2
    assert resumed["unmetered_cpu_seconds_charged"] == 4
    assert resumed["cpu_hours"] == pytest.approx(8 / 3600)
    assert resumed["roots"][0]["cpu_seconds"] == 8
    assert resumed["roots"][0]["status"] == "PARTIAL"
    again = collect()
    assert again["unmetered_cpu_seconds_charged"] == 4
    assert again["cpu_hours"] == resumed["cpu_hours"]


def test_crashed_arm_leaves_only_its_own_slot_missing(tmp_path):
    metadata = {"roots": [2300001], "worlds": ["W1", "W2"], "arms": ["LC2", "B2"]}

    def evaluate(root, world, arm):
        if (world, arm) == ("W1", "LC2"):
            raise RuntimeError("arm crashed")
        return {"arms": {arm: {"status": "APPROVED"}}}

    report = _collect_frozen(metadata, tmp_path, evaluate)
    row, = report["roots"]
    assert row["status"] == "FAILED"
    assert {"W1": {"B2"}, "W2": {"LC2", "B2"}} == {
        world: set(result["arms"]) for world, result in row["worlds"].items()
    }
    failure, = row["failures"]
    assert (failure["world"], failure["arm"]) == ("W1", "LC2")
    assert "RuntimeError: arm crashed" in failure["traceback"]


def test_core_import_and_all_arms_without_oracles_or_autodiff():
    subprocess.run([sys.executable, "-c", """
import sys
class Boundary:
    block_eval = True
    def find_spec(self, fullname, path=None, target=None):
        if (self.block_eval and "eval" in fullname.split(".")) or fullname.split(".")[0] in {
            "torch", "jax", "autograd", "tensorflow"
        }:
            raise AssertionError(fullname)
boundary = Boundary()
sys.meta_path.insert(0, boundary)
from mixdog_phase1_single_tool_003.core.lc2 import LC2
LC2()
boundary.block_eval = False
from mixdog_phase1_single_tool_003.eval import lc2_eval
lc2_eval.process_time = lambda: 0.0
world = lc2_eval.evaluate_world(2300009, "SOW1_s001")
assert set(world["arms"]) == {"LC2", "LC2_PEN_PROFILE", "LC2_CLOSED", "LC_P1ST002", "B2", "ACOR_V3", "DIRECT_KERNEL"}
assert all(r["status"] != "UNAVAILABLE" and r["fit"]["cpu_seconds"] == 0 for r in world["arms"].values())
v2 = world["arms"]["LC2"]
assert v2["status"] in {"STRUCTURE_WITHIN_TOLERANCE_IN_CLASS", "STRUCTURE_INCONCLUSIVE", "STRUCTURE_REJECTED"}
assert v2["diagnostics"]["structure_delta"]["lo"] <= v2["diagnostics"]["structure_delta"]["hi"]
assert v2["diagnostics"]["translation"]["accepted"] is False
assert v2["metrics"]["k5_nmse"] > 0
assert 0 <= v2["metrics"]["canonical_slope_coverage_descriptive"] <= 1
assert isinstance(v2["metrics"]["canonical_slope_coverage_descriptive_joint"], bool)
for claim in v2["diagnostics"]["slope_claims"]:
    assert claim["scope"] == "conditional_on_learned_measurement"
    assert claim.get("structure_unconfirmed", False) is (v2["status"] == "STRUCTURE_INCONCLUSIVE")
    assert claim["lo"] <= min(claim["sandwich_lo"], claim["profile_lo"])
    assert claim["hi"] >= max(claim["sandwich_hi"], claim["profile_hi"])
"""], cwd=REPO, check=True)
