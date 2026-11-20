from pathlib import Path
import collections
import gzip
import hashlib
import json
import os
import platform
import sys
import xml.etree.ElementTree as xml

ROOT = Path("../c15_executable_lock_delivery")
EVIDENCE = Path("evidence/c15_exec_lock")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name, data):
    (EVIDENCE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8", newline="\n")

def fixture():
    source = ROOT / "FIXTURE_RESULTS_RELEASE_GUARDED.json"
    data = json.loads(source.read_bytes())
    cases = list(data["worlds"].values())
    verdict = {key: data[key] for key in ("scope", "fresh_world_draws", "fresh_bootstrap_runs",
                                           "published_worlds", "historical_checkpoint_pairs_equal", "packet_boundary")}
    verdict["manifest_sha256"] = sha(Path("cycle15_exec_lock/MANIFEST.json"))
    verdict["fixture_output_sha256_with_timings"] = sha(source)
    verdict["mechanical"] = {
        "compose_placebo_work_matched": sum(c["parity"]["compose_validation_work_equal"] for c in cases),
        "compose_placebo_candidate_fits_matched": sum(c["parity"]["compose_proposal_equal"] for c in cases),
        "compose_placebo_operand_divergence_observed": sum(bool(c["parity"]["compose_changed_operand_positions"]) for c in cases),
        "scope_joint_splits_and_fit_matched": sum(c["parity"]["scope_joint_search_equal"] for c in cases),
        "scope_fixed_capacity_payload_differs": sum(
            c["schedules"]["primary"]["scope"]["change"]["packed_bytes"] !=
            c["schedules"]["primary"]["fixed_capacity"]["change"]["packed_bytes"] for c in cases),
        "scope_fixed_fit_support_differs": sum(
            c["schedules"]["primary"]["scope"]["trace"]["fit_ids"] !=
            c["schedules"]["primary"]["fixed_capacity"]["trace"]["fit_ids"] for c in cases)
    }
    verdict["hand_D"] = data["hand_generator"]["D"]["D_prediction_and_truth_invariants"]
    hand = data["hand_statistics"]
    verdict["hand_bootstrap"] = {"replications": hand["bootstrap_samples"], "positions_per_replication": hand["positions_per_sample"],
        "D_clustered_example_new_A_MSE": hand["clustered_example"]["endpoints"]["new/A/MSE"],
        "D_clustered_utility_difference_mean": hand["clustered_example"]["endpoints"]["utility"]["mean"],
        "D_missing_complement": {k: hand["missing_complement_example"][k] for k in ("attempted", "valid", "nominal_veto")}}
    write("FIXTURE_RECEIPT.json", verdict)
    (EVIDENCE / "FIXTURE_TRACES.json.gz").write_bytes(gzip.compress(source.read_bytes(), mtime=0))

def case_totals(path):
    nodes = list(xml.parse(path).iter("testcase"))
    counts = collections.Counter()
    by_cause = collections.Counter()
    for node in nodes:
        found = False
        for kind in ("failure", "error", "skipped"):
            item = node.find(kind)
            if item is not None:
                counts[kind] += 1
                text = item.get("message") or ""
                by_cause[f"{kind}:{text.split(':', 1)[0][:130]}"] += 1
                found = True
                break
        if not found:
            counts["passed"] += 1
    return {"total":len(nodes), **{k: counts[k] for k in ("passed","failure","error","skipped")},
            "causes": dict(by_cause), "junit_sha256": sha(path)}

def regression():
    import importlib.metadata
    history = json.loads(Path("evidence/c15_causal/RECHECK_RELEASE_RECEIPT.json").read_bytes())["regression"]
    results = {"windows": platform.platform(), "cp": sys.version,
               "test_dependencies": {n: importlib.metadata.version(n) for n in ("pytest", "torch", "numpy")},
               "historical": history, "runs": {}}
    for name in ("FULL_REGRESSION_INCOMPLETE_STAGING.xml", "FULL_REGRESSION.xml", "FAILED_RETRY.xml"):
        source = ROOT / name
        if source.is_file():
            results["runs"][name] = case_totals(source)
            (EVIDENCE / (name + ".gz")).write_bytes(gzip.compress(source.read_bytes(), mtime=0))
    complete = ROOT / "FULL_REGRESSION.xml"
    retry = ROOT / "FAILED_RETRY.xml"
    if complete.is_file() and retry.is_file():
        def results_by_id(path):
            return {(n.get("classname"), n.get("name")): next(
                (k for k in ("failure", "error", "skipped") if n.find(k) is not None), "passed")
                    for n in xml.parse(path).iter("testcase")}
        merged, rerun = results_by_id(complete), results_by_id(retry)
        if not set(rerun) <= set(merged):
            raise ValueError("isolated rerun test IDs differ from the full collection")
        merged.update(rerun)
        results["merged_by_test_id_after_targeted_retry"] = dict(collections.Counter(merged.values()))
    write("REGRESSION.json", results)


if __name__ == "__main__":
    {"fixtures": fixture, "regression": regression}[sys.argv[1]]()
