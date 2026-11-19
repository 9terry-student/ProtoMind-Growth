"""C15 v3 failure contracts exercise synthetic inputs only."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

import pytest

from pm_autonomous import c15_lock as c
from pm_autonomous import c15_lock_custody as custody
from pm_autonomous.c15_fixture import make_world
from pm_autonomous.c15_spec import SPEC
from pm_autonomous.c15_v2 import support_condition
from pm_autonomous.c15_worker import common_two
from pm_autonomous.core import once_write_json, sha_file


def units():
    thresholds = SPEC["track1"]["thresholds"] | SPEC["track2"]["thresholds"]
    return [{"id": world, "primary": thresholds.copy(), "issues": []} for world in c.WORLD_IDS]


def test_true_r4_design_degeneracy_and_zero_query_variance():
    assert support_condition([0.0] * 24) is None
    assert support_condition([-1, 1] * 12) is None
    issues = c.r4_eligibility(None, [4, 4, 4])
    assert [i["code"] for i in issues] == ["true_support", "zero_query_variance"]
    data = units()
    data[0]["issues"] = issues
    verdict = c.decide(data)
    assert verdict["estimands"]["full_r4"]["status"] == "INDETERMINATE_ELIGIBILITY"
    assert verdict["estimands"]["full_post_A"]["status"] == "VALID_PASS"


def test_learned_representation_collapse_cannot_help_contrast():
    assert c.representation_failed(3.2255, support_condition([0] * 24))
    assert not c.representation_failed(None, None)
    data = units()
    data[0]["issues"] = [c.fault("representation_collapse", ["reuse_at_I1"])]
    data[0]["primary"]["reuse_at_I1"] = 2.1250000025
    verdict = c.decide(data)
    detail = verdict["estimands"]["reuse_at_I1"]
    assert detail["raw_world_values"][0] == 2.1250000025
    assert verdict["status"] == detail["status"] == "VALID_REJECT"


def test_observed_archive_shortage_and_contract_violation():
    raw, _ = make_world(c.WORLD_IDS[0])
    two = raw["two"]
    pre = common_two({k: two[k] for k in ("pre", "graph_validation")},
                     {"penalty": c.old.PENALTY, "edge_penalty": SPEC["track2"]["graph_edge_penalty"]})
    for _, x, y in two["archive_candidates"][:6]:
        y[0] = pre["weights"][0][0] + pre["weights"][0][1]*x[0] + pre["weights"][0][2]*x[3]
    receipt = c.detector(two, pre)
    assert receipt["events"] and len(receipt["archive_ids"]) < 8
    assert all(receipt["records"][i]["sequence"] < receipt["archive_cutoff"] for i in receipt["archive_ids"])
    with pytest.raises(c.ContractFailure, match="archive receipt disagrees") as exc:
        c.detector(two, pre, recorded_archive=[])
    assert exc.value.status == "INTEGRITY_FAILURE"
    data = units()
    data[2]["issues"] = [c.fault("archive_shortage", ["M_at_S1"])]
    assert c.decide(data)["estimands"]["M_at_S1"]["status"] == "INDETERMINATE_ELIGIBILITY"


def test_current_event_miss_preserves_other_track():
    raw, _ = make_world(c.WORLD_IDS[0])
    two = raw["two"]
    pre = common_two({k: two[k] for k in ("pre", "graph_validation")},
                     {"penalty": c.old.PENALTY, "edge_penalty": SPEC["track2"]["graph_edge_penalty"]})
    _, x, y = two["current"][0]
    y[0] = pre["weights"][0][0] + pre["weights"][0][1]*x[0] + pre["weights"][0][2]*x[3]
    assert not c.detector(two, pre)["events"]
    data = units()
    data[1]["issues"] = [c.fault("event_not_detected", ["M_at_S1"])]
    verdict = c.decide(data)
    assert verdict["estimands"]["full_r4"]["status"] == "VALID_PASS"
    assert verdict["status"] == "INDETERMINATE_ELIGIBILITY"


def test_missing_internal_external_and_unreceipted_restart(tmp_path, monkeypatch):
    assert c.audit_result(tmp_path)["status"] == "UNKNOWN_OUTCOME"
    monkeypatch.setattr(c, "safe_output", lambda path: path)
    with pytest.raises(c.ContractFailure) as error:
        c.supervise(tmp_path, "resume")
    assert error.value.status == "UNKNOWN_OUTCOME"
    receipt = {"status": "SYNTHETIC_COMPLETE", "worlds": [], "files": {"INTENT.json": "x", "DECISION.json": "y"}}
    once_write_json(tmp_path / "COMPLETE.json", receipt)
    assert c.audit_result(tmp_path)["status"] == "INDETERMINATE_MEASUREMENT"
    once_write_json(tmp_path / "METER-FINAL.json",
                    {"status": "SYNTHETIC_COMPLETE", "receipt_sha256": sha_file(tmp_path / "COMPLETE.json")})
    with pytest.raises(c.ContractFailure) as missing:
        c.audit_result(tmp_path)
    assert missing.value.status == "INTEGRITY_FAILURE"


def test_measurement_budget_and_failure_precedence(tmp_path, monkeypatch):
    import time

    def unusable():
        raise OSError("synthetic CPU telemetry loss")

    monkeypatch.setattr(c.old, "child_cpu_reader", unusable)
    with pytest.raises(c.ContractFailure) as error:
        c.execute(c.old.WORKER, "select-two", {}, tmp_path, {"deadline": time.perf_counter()+5})
    assert error.value.status == "INDETERMINATE_MEASUREMENT"
    assert [i["code"] for i in c.budget_state(160.0001, 159.9)] == ["cpu_timeout"]
    assert [i["code"] for i in c.budget_state(159.9, 160.0001)] == ["wall_timeout"]
    assert c.budget_state(160, 160) == []
    data = units()
    data[0]["issues"] = [c.fault("true_support", ["full_r4"]), *c.budget_state(161, 159)]
    assert c.decide(data)["status"] == "BUDGET_FAILURE"
    assert c.decide(data, [c.fault("missing_internal"), c.fault("meter_failure")])["status"] == "INTEGRITY_FAILURE"


def test_measured_worker_cpu_exceeds_synthetic_budget(tmp_path, monkeypatch):
    import time

    script = tmp_path / "calibration.py"
    script.write_text("import time\nstart=time.process_time()\nwhile time.process_time()-start < 0.1: pass\nprint('{}')\n")
    monkeypatch.setitem(c.LIMITS, "cpu_seconds", 0.05)
    meter = {"deadline": time.perf_counter()+10, "cpu_started": time.process_time(), "child_cpu": 0.0,
             "prior_cpu": 0.0, "worker_counts": Counter(), "worker_times": []}
    with pytest.raises(c.ContractFailure, match="CPU budget") as error:
        c.execute(script, "calibration", {}, tmp_path, meter)
    assert error.value.status == "BUDGET_FAILURE"
    assert meter["worker_times"][0]["cpu_seconds"] >= 0.05


def test_duplicate_contrast_shares_measurement_failure():
    data = units()
    for u in data:
        u["effect_scores"] = {"r4": {arm: 0.8 for arm in c.old.T1_ARMS}}
    data[1]["issues"] = [c.fault("missing_external", ["reuse_at_I1"])]
    decision = c.decide(data)
    assert decision["estimands"]["reuse_at_I1"]["status"] == "INDETERMINATE_MEASUREMENT"
    assert decision["secondary_effects"]["r4"][1]["status"] == "INDETERMINATE_MEASUREMENT"


def test_malformed_pause_receipt_preserved_without_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "safe_output", lambda path: path)
    receipt = tmp_path / "METER-PAUSE.json"
    once_write_json(receipt, {})
    anchor = sha_file(receipt)
    with pytest.raises(c.ContractFailure, match="malformed pause evidence") as failure:
        c.supervise(tmp_path, "resume", anchor)
    assert failure.value.status == "INTEGRITY_FAILURE"
    assert sha_file(receipt) == anchor
    assert not (tmp_path / "RESUME.json").exists()


@pytest.mark.parametrize("damage,message", [
    ("bytes", "SHA-256 mismatch"), ("stage", "checkpoint identity mismatch"),
    ("nonfinite", "invalid Track 1 checkpoint shape"), ("oracle", "unsupported worker packet"),
])
def test_checkpoint_worker_rejects_incompatible_data(tmp_path, damage, message):
    state = {"w": [[0]*6]*3, "heads": [[0, 0]]*3, "r4": [0, 0, 0]}
    world = c.WORLD_IDS[0]
    path = tmp_path / "one-11-adapted.json"
    if damage == "stage":
        c.save_state(tmp_path, world, "one", "11", "frozen", state)
        (tmp_path / "one-11-frozen.json").rename(path)
    else:
        c.save_state(tmp_path, world, "one", "11", "adapted", state)
    if damage == "nonfinite":
        path.write_text(path.read_text().replace('"r4":[0,0,0]', '"r4":[NaN,0,0]'))
    expected = sha_file(path)
    if damage == "bytes":
        path.write_bytes(path.read_bytes() + b" ")
    packet = {"expected_sha256": expected, "world": world, "arm": "11", "phase": "adapted",
              "query1": [[0]*6]*120, "validation1": [[[0]*6]*40]*3, "shuffle": list(range(120))}
    if damage == "oracle":
        packet["truth"] = [4, 0, 4]
    import json
    child = subprocess.run([sys.executable, "-I", "-S", "-B", str(c.WORKER), "one"], input=json.dumps(packet),
                           cwd=tmp_path, capture_output=True, text=True)
    assert child.returncode and message in child.stderr


def test_reload_predictions_disagreement():
    with pytest.raises(c.ContractFailure, match="disagrees") as error:
        c.verify_reload({"B": [1.0, 2.0]}, {"B": [1.0, 2.1]}, 1e-10, 1e-7)
    assert error.value.status == "INTEGRITY_FAILURE"


def test_balanced_ood_and_independent_normal_query():
    raw, truth = make_world(c.WORLD_IDS[0])
    ood, cells, normal = c.extra_queries(raw["id"], truth)
    assert Counter(cells) == {f"{i}:{sgn:+}": 10 for i in range(6) for sgn in (-1, 1)}
    for (x, _), cell in zip(ood, cells, strict=True):
        axis, sign = map(int, cell.split(":"))
        assert [i for i, v in enumerate(x) if abs(v) > 1] == [axis]
        assert 1.25 <= sign*x[axis] <= 2
    assert len(normal) == 120 and all(abs(x[0]) <= .55 for _, x, _ in normal)
    assert not {r[0] for r in normal} & {r[0] for r in raw["two"]["query"]}


def test_custody_dry_run_overlap_release_and_domains():
    history = {k: [f"c15-custody-fixture-prior-{k}"] for k in custody.HISTORY}
    roster = {k: [f"c15-custody-fixture-{k}-{i}" for i in range(5)] for k in custody.PARTITIONS}
    digest = "a"*64
    public, private = custody.seal(history, roster, digest)
    partition = "confirmation"
    right = custody.PARTITIONS[partition]
    token = custody.dry_run_authorization(partition, public[partition], digest)
    with pytest.raises(PermissionError):
        custody.release(partition, right, public, private, digest, None)
    with pytest.raises(PermissionError):
        custody.release(partition, "developer", public, private, digest, token)
    manifest, audit = custody.release(partition, right, public, private, digest, token)
    assert manifest["world_ids"] == roster[partition] and not audit["official_ledger_allowed"]
    assert len(set(custody.stream_labels(roster[partition][0]).values())) == 6
    assert custody.stream_labels(roster[partition][0]) == custody.stream_labels(roster[partition][0])
    for duplicate in (roster["development"][0], history["followup"][0]):
        roster[partition][0] = duplicate
        with pytest.raises(ValueError, match="duplicate"):
            custody.seal(history, roster, digest)
    with pytest.raises(PermissionError):
        custody.guard_destination("SYNTHETIC_ONLY", True)
