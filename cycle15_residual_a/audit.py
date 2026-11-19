"""Synthetic status and filesystem boundary evidence for Track A."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pm_autonomous.c15_lock import PRIMARY, STATUSES
from .propagation import Incident, archive_incidents, decide, dependencies, RULES
from .trust import ROLE_READ, canonical, digest, reconcile_unknown, stage_one

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "evidence/c15_v2_lock_review"


def read(path):
    return json.loads(path.read_bytes())


def write(path, receipt):
    with path.open("x", encoding="utf-8") as out:
        json.dump(receipt, out, ensure_ascii=False, indent=2)
        out.write("\n")


def edge_cases():
    basis = read(FROZEN / "SYNTHETIC_SUMMARY.json")["decision"]
    worlds = {world: {} for world in basis["estimands"]["full_post_A"]["world_status"]}
    for key, row in basis["estimands"].items():
        for values, value in zip(worlds.values(), row["raw_world_values"], strict=True):
            values[key] = value
    # Keep frozen numeric inputs for the historical interpretation. Controlled
    # edge fixtures use their own complete numeric roster before faults are added.
    historical = decide(worlds)["estimands"]["full_post_A"]
    ready = {"synthetic-00": {key: deps.threshold if deps.threshold is not None else 0
                              for key, deps in dependencies().items()}}
    ready["synthetic-00"]["full_post_A"] = .4
    late = [(f"r{i}", i, True) for i in range(7)] + [("late", 9, True)]
    examples = {
        "seven_plus_late": archive_incidents(late, [r[0] for r in late], 8, "synthetic-00"),
        "eligibility_and_oracle": [Incident("archive_shortage", arms=("10", "11"), track="two"),
                                   Incident("oracle_leak")],
        "zero_sst_and_checkpoint_tamper": [Incident("zero_sst", inputs=("post_A",), track="two"),
                                           Incident("checkpoint_tamper")],
        "partial_measurement_and_missed_gate": [Incident("missing_external", arms=("10",), track="two")],
        "cpu_overrun_with_outputs": [Incident("cpu_timeout")],
    }
    cases = {}
    for key, incidents in examples.items():
        values = {world: observations.copy() for world, observations in ready.items()}
        if key == "zero_sst_and_checkpoint_tamper":
            for name, deps in dependencies().items():
                if "post_A" in deps.inputs:
                    values["synthetic-00"][name] = None
        if key == "partial_measurement_and_missed_gate":
            for name, deps in dependencies().items():
                if deps.track == "two" and "10" in deps.arms:
                    values["synthetic-00"][name] = None
        result = decide(values, incidents)
        cases[key] = {"bundle_status": result["status"], "incidents": [asdict(i) for i in incidents],
                      "estimands": {name: {
                          **result["estimands"][name], "worlds": result["estimands"][name]["worlds"]}
                          for name in ("full_r4", "full_post_A", "S_at_M1", "M_at_S1",
                                       "B_revalidation:10/00", "B_revalidation:01/00")}}
    unresolved = {"status": "UNKNOWN_OUTCOME", "intent_sha256": "1"*64, "run_id": "inert-fixture"}
    verified = canonical({"schema": "c15-terminal-audit-v1", "intent_sha256": "1"*64,
                          "run_id": "inert-fixture", "terminal_manifest_sha256": "2"*64,
                          "terminal_meter_sha256": "3"*64, "verified_status": "VALID_REJECT"})
    cases["unknown_then_trusted_receipt"] = reconcile_unknown(unresolved, verified, digest(verified))
    return {"precedence": STATUSES, "incident_rules": RULES, "cases": cases,
            "historical_full_post_A": historical,
            "historical_world_status_legacy": basis["estimands"]["full_post_A"]["world_status"],
            "dependency_table": {k: {**asdict(v), "inputs": sorted(v.inputs)}
                                 for k, v in dependencies().items()}}


def supervise_archive(archive, destination):
    pin = read(FROZEN / "DRIVE_READBACK.json")["download_sha256"]
    if digest(archive.read_bytes()) != pin:
        raise ValueError("candidate archive pin changed")
    with ZipFile(archive) as z:
        root = "synthetic-fresh/"
        raw_intent = z.read(root + "INTENT.json")
        intent = json.loads(raw_intent)
        terminal = json.loads(z.read(root + "COMPLETE.json"))
        world, name = "c15-v2-fixture-00", "two-11-post.json"
        checkpoint = z.read(root + world + "/" + name)
        file_sha = digest(checkpoint)
        if terminal["files"][f"{world}/{name}"] != file_sha:
            raise ValueError("checkpoint differs from frozen completion receipt")
    contract = {"supervisor_id": "synthetic-archive-reader", "intent_sha256": digest(raw_intent),
                "spec_sha256": intent["source_sha256"]["pm_autonomous/c15_lock_spec.json"],
                "source_sha256": intent["source_sha256"], "runtime": intent["runtime"]}
    manifest = {"schema": "c15-synthetic-supervisor-v1", "contract": contract,
                "members": [{"world": world, "track": "two", "arm": "11", "stage": "post",
                             "name": name, "sha256": file_sha}]}
    destination.mkdir()
    stored = destination / "supervisor-manifest.json"
    with stored.open("xb") as out:
        out.write(canonical(manifest))
    print(json.dumps({"pin": digest(stored.read_bytes()), "contract": contract,
                      "world": world, "name": name, "archive_pin": pin}))


def trust_probe(archive):
    with TemporaryDirectory(prefix="c15-a-trust-") as directory:
        root = Path(directory)
        supervisor = root / "supervisor"
        proc = subprocess.run([sys.executable, "-B", "-m", __spec__.name, "manifest",
                               str(archive.resolve()), str(supervisor)], check=True, capture_output=True, text=True)
        external = json.loads(proc.stdout)
        world, name = external["world"], external["name"]
        with ZipFile(archive) as z:
            zipped = "synthetic-fresh/" + world
            data = z.read(zipped + "/" + name)
            unit = json.loads(z.read(zipped + "/UNIT.json"))
        source = root / "checkpoint-source"
        (source / world).mkdir(parents=True)
        checkpoint = source / world / name
        checkpoint.write_bytes(data)
        worker = root / "worker-cwd"
        raw = (supervisor / "supervisor-manifest.json").read_bytes()
        pin = stage_one(raw, external["pin"], external["contract"], source, worker, world, name)
        scripts = root / "worker-code"
        scripts.mkdir()
        for script in ("c15_worker.py", "c15_lock_worker.py"):
            shutil.copyfile(ROOT / "pm_autonomous" / script, scripts / script)
            if digest((scripts / script).read_bytes()) != external["contract"]["source_sha256"][f"pm_autonomous/{script}"]:
                raise ValueError("staged inference source differs from frozen runtime binding")
        q = unit["two"]["post_queries"] + unit["two"]["normal_queries"]
        cq = unit["two"]["post_C_queries"] + unit["two"]["normal_queries"]
        packet = {"expected_sha256": pin, "world": world, "arm": "11", "phase": "post",
                  "query2": [r[1] for r in q], "query_c": [r[1] for r in cq]}
        command = [sys.executable, "-I", "-S", "-B", str(scripts / "c15_lock_worker.py"), "two"]
        run = subprocess.run(command, input=json.dumps(packet), cwd=worker,
                             check=True, capture_output=True, text=True)
        predictions = json.loads(run.stdout)
        observed = unit["two"]["arms"]["11"]["prediction"]["post"]
        if any(predictions[key] != observed[key][:len(vector)] for key, vector in predictions.items()):
            raise ValueError("independent inference differs from archived predictions")
        checkpoint_object = json.loads(data)
        checkpoint_object["state"]["weights"][0][0] += 1
        altered = canonical(checkpoint_object)
        staged_checkpoint = worker / name
        staged_checkpoint.write_bytes(altered)
        worker_lie = subprocess.run(command, input=json.dumps(packet | {"expected_sha256": digest(altered)}),
                                    cwd=worker, check=True, capture_output=True, text=True)
        if json.loads(worker_lie.stdout) == predictions:
            raise ValueError("unexpected self-consistent tamper fixture")
        checkpoint.write_bytes(altered)
        try:
            stage_one(raw, external["pin"], external["contract"], source, root / "tampered", world, name)
        except ValueError as exc:
            tamper_rejected = str(exc)
        else:
            raise ValueError("replacement checkpoint passed anchored check")
        forged = json.loads(raw)
        forged["members"][0]["sha256"] = digest(altered)
        try:
            stage_one(canonical(forged), external["pin"], external["contract"], source, root / "forged", world, name)
        except ValueError as exc:
            forged_rejected = str(exc)
        else:
            raise ValueError("replacement manifest passed anchored check")
        return {"scope": "SYNTHETIC_ONLY", "manifest": json.loads(raw), "manifest_pin": external["pin"],
                "trust_origin": "separate cooperative supervisor process; pre-existing Git archive hash",
                "runtime": platform.python_version(), "worker_cwd_files": sorted(p.name for p in worker.iterdir()),
                "worker_code_files": sorted(p.name for p in scripts.iterdir()),
                "worker_input_fields": sorted(packet), "matched_prediction_counts":
                    {k: len(v) for k, v in predictions.items()},
                "legacy_internal_simultaneous_replacement_accepted": True,
                "anchored_checkpoint_replacement_result": tamper_rejected,
                "anchored_manifest_replacement_result": forged_rejected,
                "role_reads": {role: sorted(resources) for role, resources in ROLE_READ.items()},
                "supervisor_signature_verified": False, "separate_identity_os_acl_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("edges", "trust", "manifest"))
    parser.add_argument("path", type=Path)
    parser.add_argument("second_path", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "edges":
        write(args.path, edge_cases())
    elif args.mode == "trust":
        write(args.second_path, trust_probe(args.path))
    else:
        supervise_archive(args.path, args.second_path)


if __name__ == "__main__":
    main()
