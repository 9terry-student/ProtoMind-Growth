"""Reproducible published and hand-worked fixture checks."""
from copy import deepcopy
import gzip
from math import isclose, nextafter
import subprocess
import sys
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

from analysis import family_summary, fixed_bootstrap_plan, fresh_bootstrap_plan, utility
from evaluator import d_invariants, metric
from generator import FAMILIES, STREAMS, construct, c_stable_coupling, evaluation_roster, features, fresh_world
from inference import predict
from release import run_fresh
from runner import CAPABILITY, evaluate, hash_bytes, stage_worker, verify
from wire import ARMS, checkpoint_bytes, decode, pack


class FixedTape:
    """Finite-formula hand data with observable draw order and no PRNG."""
    def __init__(self):
        self.calls = []
        self.index = 0

    def getrandbits(self, width):
        self.calls.append(("coin", width))
        return 1

    def random(self):
        self.calls.append(("unit",))
        self.index += 1
        return ((self.index * 7) % 31 + 1) / 32

    def uniform(self, low, high):
        self.calls.append(("uniform", low, high))
        self.index += 1
        return low + (high - low) * (((self.index * 7) % 31 + 1) / 32)

    def gauss(self, mean, deviation):
        self.calls.append(("noise", mean, deviation))
        return 0

    def shuffle(self, schedule):
        self.calls.append(("shuffle", len(schedule)))
        half = len(schedule) // 2
        for i in range(len(schedule)):
            schedule[i] = bool(i % 2)
        assert sum(schedule) == half


def expect_failure(kind, func):
    try:
        func()
    except kind:
        return
    raise AssertionError(f"expected {kind.__name__}")


def packet_checks(root, manifest, formative):
    rejected = 0
    base = formative[next(iter(formative))]["packet"]
    for key in ("family", "world_id", "latent_coefficients", "regime", "schedule", "truth", "counterfactual"):
        hidden = base | {key: "sentinel"}
        expect_failure(CalledProcessError, lambda: stage_worker(root, manifest, hidden))
        nested = deepcopy(base)
        nested["observations"]["reference"][0][key] = "sentinel"
        expect_failure(CalledProcessError, lambda: stage_worker(root, manifest, nested))
        rejected += 2
    bad_id = deepcopy(base)
    bad_id["observations"]["current"][0]["id"] = "query/000"
    expect_failure(CalledProcessError, lambda: stage_worker(root, manifest, bad_id))
    expected = hash_bytes((root / "MANIFEST.json").read_bytes())
    with TemporaryDirectory(prefix="pm-lock-negative-") as temp:
        copied = Path(temp) / "packet"
        copytree(root, copied)
        outside = Path(temp) / "wire.py"
        outside.write_bytes(b"raise RuntimeError('foreign sibling')")
        verify(copied, expected)
        expect_failure(ValueError, lambda: verify(copied, "0" * 64))
        foreign = copied / "unexpected.py"
        foreign.write_bytes(b"x=1")
        expect_failure(ValueError, lambda: verify(copied, expected))
        foreign.unlink()
        nested_manifest = copied / "reference/MANIFEST.json"
        nested_manifest.write_bytes(b"{}")
        expect_failure(ValueError, lambda: verify(copied, expected))
        nested_manifest.unlink()
        witness = Path(temp) / "executed"
        with (copied / "wire.py").open("ab") as out:
            out.write(f"\nfrom pathlib import Path\nPath({str(witness)!r}).touch()\n".encode("ascii"))
        child = subprocess.run([sys.executable, "-I", "-S", "-B", str(copied / "launch.py"),
                                "verify", expected], capture_output=True, check=False)
        assert child.returncode and b"packet member roster or bytes mismatch" in child.stderr
        assert not witness.exists()
        with (copied / "worker.py").open("ab") as out:
            out.write(b"#tampered")
        expect_failure(ValueError, lambda: verify(copied, expected))
    archived = formative[next(iter(formative))]
    actual, receipt = stage_worker(root, manifest, base)
    actual["arms"]["full"]["post"] = {}
    with patch("runner.stage_worker", return_value=(actual, receipt)):
        result = evaluate(root, manifest, base, archived["private"], label="published-development", capability=CAPABILITY)
    statuses = result["schedules"]["primary"]
    assert statuses["full"]["cause"] == "ARM_CHECKPOINT"
    assert statuses["compose"]["status"] == "VALID" and statuses["frozen"]["status"] == "VALID"
    response, receipt = stage_worker(root, manifest, base)
    response["arms"]["compose"]["trace"]["validation"] = [{}]
    with patch("runner.stage_worker", return_value=(response, receipt)):
        parity = evaluate(root, manifest, base, archived["private"], label="published-development", capability=CAPABILITY)
    assert parity["pair_faults"] == {"compose/compute_placebo": ["COMPOSE_VALIDATION_TRACE_SCHEMA"]}
    assert parity["schedules"]["primary"]["compose"]["status"] == "VALID"

    return {"arm_local_corruption_preserved_unrelated_scoring": True, "rejected_worker_packets": rejected + 1, "tamper_and_shadow_negative_checks": 6}


def hand_generator(root, manifest):
    assert evaluation_roster() == dict.fromkeys(FAMILIES, 48)
    expect_failure(PermissionError, lambda: fresh_world(None, None))
    expect_failure(PermissionError, lambda: fresh_bootstrap_plan(None))
    expect_failure(PermissionError, lambda: run_fresh(None, None))
    controls = {}
    for family in FAMILIES:
        streams = {name: FixedTape() for name in STREAMS}
        public, private = construct(family, streams)
        duplicate = construct(family, {name: FixedTape() for name in STREAMS})
        assert (public, private) == duplicate
        assert streams["mechanism"].calls == [("coin", 1), ("uniform", .8, 1.6), ("coin", 1),
                                               ("uniform", .3, 1.8), ("uniform", .4, 1.0), ("coin", 1),
                                               ("uniform", .2, 1.1)]
        assert streams["fixed-route"].calls == [("coin", 1)]
        assert streams["query-schedule"].calls == [("shuffle", 256)]
        first = [("unit",)] * 2 + [("uniform", -1, 1)] * 3
        assert streams["reference"].calls == (first + [("noise", 0, .04)] * 3) * 48
        assert streams["query-X"].calls == first * 256
        assert len(private) == (2 if family == "D" else 1)
        if family == "C":
            schedule = [r["regime"] for r in private["primary"]]
            left, right = c_stable_coupling(FixedTape(), FixedTape(), schedule, 1)
            assert pack([v for x in left for v in x]) == pack([v for x in right for v in x])
            assert left == [r["X"] for r in private["primary"]]
        result = evaluate(root, manifest, public, private, label="hand-fixture", capability=CAPABILITY)
        if family == "D":
            assert result["D_prediction_and_truth_invariants"]["frozen"]
            frozen = result["schedules"]["primary"]["frozen"]["post"]
            changed = deepcopy(private["complement"])
            changed[0]["X"][0] += .01
            expect_failure(ValueError, lambda: d_invariants(private["primary"], changed, frozen, frozen, predict))
            negative = deepcopy(frozen)
            negative["state"]["weights"][0][0] += 1
            expect_failure(ValueError, lambda: d_invariants(private["primary"], private["complement"], frozen, negative, predict))
        controls[family] = result
    tape = FixedTape()
    tape.random = lambda: 0.0
    assert abs(features(tape, False, False, .95)[2]) == nextafter(0.0, 1.0)
    return controls


def hand_statistics():
    assert metric([0, 2], [0, 0]) == {"n": 2, "SSE": 4, "MSE": 2, "SST_over_n": 1, "R2": -1}
    expect_failure(ValueError, lambda: metric([3, 3], [4, 5]))
    assert pack([-0.0]) != pack([0.0])
    model_change = {"AB_changed": True, "C_preserved": True, "function_changed": True}
    gains = {"R2": .50, "MSE": .95, "SST_over_n": 1}
    ref = gains | {"MSE": 1}
    candidate = {phase: {"A": gains, "B_composed": gains} for phase in ("old", "new")}
    baseline = {phase: {"A": ref, "B_composed": ref} for phase in ("old", "new")}
    assert utility(candidate, baseline, model_change)
    assert not utility(candidate, baseline, model_change | {"function_changed": False})
    assert not utility(candidate, baseline, model_change | {"AB_changed": False})
    assert not utility(candidate, baseline, model_change | {"C_preserved": False})

    def arm(mse, useful):
        loss = {"SSE": 128 * mse, "MSE": mse, "R2": 1 - mse, "SST_over_n": 1}
        return {"status": "VALID", "cause": None, "utility": useful, "change": model_change,
                "metrics": {"post": {p: dict.fromkeys(("A", "B_composed", "C", "B_direct"), loss)
                                      for p in ("old", "new")}}}

    records = [{"schedules": {"primary": {"compose": arm(0, True), "frozen": arm(i, False)},
                             "complement": {"compose": arm(0, i % 2 == 0), "frozen": arm(2 * i + 3, False)}}}
               for i in range(48)]
    plan = fixed_bootstrap_plan()
    result = family_summary("D", records, plan)["pairs"]["compose/frozen"]
    assert result["valid"] == 48
    assert result["endpoints"]["new/A/MSE"]["mean"] == 36.75
    assert result["endpoints"]["utility"]["mean"] == .5
    assert result["endpoints"]["new/A/MSE"]["nominal_interval"] is not None
    assert result["endpoints"]["new/A/SSE"]["nominal_interval"] is None
    records[0]["schedules"]["complement"]["compose"]["utility"] = None
    utility_veto = family_summary("D", records, plan)["pairs"]["compose/frozen"]
    assert utility_veto["valid"] == 48 and utility_veto["utility_dependency_faults"] == [0]
    assert utility_veto["endpoints"]["new/A/MSE"]["nominal_interval"] is None
    assert utility_veto["endpoints"]["new/A/MSE"]["mean"] == 36.75
    del records[0]["schedules"]["complement"]
    veto = family_summary("D", records, plan)["pairs"]["compose/frozen"]
    assert veto["attempted"] == 48 and veto["valid"] == 47 and veto["nominal_veto"]
    assert veto["endpoints"]["new/A/MSE"]["nominal_interval"] is None
    assert isclose(veto["endpoints"]["new/A/MSE"]["mean"], 37.5)
    return {"bootstrap_samples": len(plan), "positions_per_sample": len(plan[0]),
            "clustered_example": result, "missing_complement_example": veto}


def run(root, manifest):
    formative = decode(gzip.decompress((root / "formative.json.gz").read_bytes()))
    assert len(formative) == 12 and all(k.startswith("t2-scope-compose-dev-01/") for k in formative)
    output = {}
    checkpoints = 0
    for name, record in formative.items():
        result = evaluate(root, manifest, record["packet"], record["private"],
                          label="published-development", capability=CAPABILITY)
        assert not result["pair_faults"], (name, result["pair_faults"])
        arms = result["schedules"]["primary"]
        assert set(arms) == set(ARMS)
        assert not arms["frozen"]["trace"]["fits"] and not arms["frozen"]["trace"]["validation"]
        assert checkpoint_bytes(arms["frozen"]["pre"]) == checkpoint_bytes(arms["frozen"]["post"])
        assert not arms["frozen"]["utility"]
        for arm, original in record["original_checkpoint_sha256"].items():
            assert arms[arm]["checkpoint_sha256"] == original, (name, arm)
            checkpoints += 1
        output[name] = result
    return {"scope": "FORMATIVE_AND_HAND_FIXTURES_ONLY", "fresh_world_draws": 0, "fresh_bootstrap_runs": 0,
            "published_worlds": len(output), "historical_checkpoint_pairs_equal": checkpoints,
            "packet_boundary": packet_checks(root, manifest, formative),
            "worlds": output, "hand_generator": hand_generator(root, manifest),
            "hand_statistics": hand_statistics()}
