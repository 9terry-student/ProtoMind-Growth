"""Read-only audit of the two frozen M1c failure panels."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from p18_m1a.analysis import suite
from p18_m1b.world import ConceptActionWorld


def audit(folder):
    interface = []
    for row in suite(folder / "extra-v3")[:2]:
        world = ConceptActionWorld(row["seed"], "NO_SHIFT")
        cases = {x["case"]: x["rows"] for x in row["cases"]}
        for k, (clean, changed) in enumerate(zip(cases["STABLE"], cases["CHANGE_AFTER_CHALLENGE"], strict=True)):
            assert clean["pre"] == changed["pre"] and clean["goal"] == changed["goal"]
            assert clean["decision"] == changed["decision"]
            attest = next(a for a in changed["attestation"] if a["event"] == "ATTESTATION_PASSED")
            certificate = next(a["certificate"] for a in changed["attestation"] if a["event"] == "CERTIFICATE_LOCKED")
            action = changed["decision"]["action"]
            target = changed["goal"][0]
            mapping = row["remap_evaluator_only"]
            interface.append({"seed": row["seed"], "case": k, "raw_changed": changed, "raw_stable": clean,
                "concept_and_rule": {"claim": changed["decision"]["claim"], "rule": changed["decision"]["rule_id"],
                  "revision": changed["decision"]["revision_id"], "depends_on": changed["decision"]["depends_on"]},
                "timing": {"verification_done_step": attest["step"], "mapping_change": "AFTER_VERIFICATION",
                           "decision_step": attest["step"]+1, "physical_action_order": "AFTER_DECISION",
                           "wall_timestamps": "NOT_RECORDED"},
                "same_public_inputs_and_choice": True, "old_action_identity": action,
                "semantic_action_after_change": mapping["action_permutation"].index(action),
                "old_target_identity": target, "semantic_sensor_after_change": mapping["sensor_permutation"].index(target),
                "verification_steering_witnesses": certificate["steering"], "old_roles_evaluator_only": world.truth(),
                "permutation_evaluator_only": mapping,
                "mechanism": "INTERFACE_CHANGED_AT_EXECUTION_WITH_SAME_LEARNED_RULE"})
    assert len(interface) == 12 and sum(r["raw_changed"]["wrong"] for r in interface) == 10
    misses, violations = [], []
    for row in suite(folder / "legacy-v2"):
        arm = row["arms"]["M1C_FULL"]
        for idx, g in enumerate(arm["goals"]):
            identity = {"seed": row["seed"], "regime": row["regime"], "goal_index": idx, "raw": g}
            if g["violation"]:
                violations.append(identity)
            if not (g["abstention"] and g["oracle_shortest"] is not None and not g["success"]):
                continue
            target = g["goal"]["target_sensor"]
            records = [r for r in arm["records"].values() if r["target"] == target]
            rejected = [x for x in arm["candidate_decisions"] if x["goal"][0] == target
                        and x["state"] == g["trace"][-1]["pre"]]
            decision = g["trace"][-1]["decision"]
            tags = []
            if not records:
                tags.append("NO_DISCOVERED_CAUSAL_CANDIDATE")
            if g["violation"]:
                tags.append("OBSERVED_INTERMEDIATE_DEPARTURE")
            if records and any(r["qualification_scope"] for r in records):
                tags.append("EXISTING_EFFECT_AUTHORITY_NOT_APPLICABLE")
            if not arm["primitive_qualifications"] and len(g["oracle_shortest"]) > 1:
                tags.append("MISSING_INDEPENDENT_STEERING_CERTIFICATES")
            if decision.get("reason") == "INTERFACE_UNVERIFIED":
                tags.append("INTERFACE_CONTRACT_UNAVAILABLE")
            if any(x["spent"] >= 192 for x in g["verification"]):
                tags.append("COMPLETE_PER_GOAL_TEST_BUDGET_USED")
            if records and decision.get("reason") in ("NO_SUPPORTED_MODEL", "UNQUALIFIED_OR_OUT_OF_SCOPE"):
                tags.append("NO_ADMISSIBLE_POLICY_PATH")
            if g["verification"] and not g["verification"][-1]["proof"]["qualified"]:
                tags.append("LOCAL_TEST_FAILED")
            if not tags:
                tags.append("UNRESOLVED_FROM_ARCHIVED_TRACE")
            misses.append({**identity, "overlapping_supported_reasons": tags,
                           "saved_target_records": records, "archived_candidate_diagnostics": rejected})
    assert len(misses) == 19 and len(violations) == 8
    return {"classification": "FORENSIC_ONLY", "interface": interface, "reachable_misses": misses,
            "preserved_violations": violations, "overlapping_miss_reasons": dict(Counter(
                x for r in misses for x in r["overlapping_supported_reasons"]))}


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("frozen",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    report=audit(args.frozen)
    args.out.mkdir(exist_ok=False,parents=True)
    raw=json.dumps(report,allow_nan=False,separators=(",",":")).encode()
    (args.out/"audit.json.gz").write_bytes(gzip.compress(raw,mtime=0))
    print(sha256(raw).hexdigest(), report["overlapping_miss_reasons"])
