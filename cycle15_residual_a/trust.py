"""Synthetic receipt harness. The caller obtains pins through a separate channel."""
from hashlib import sha256
from hmac import compare_digest
import json
from pathlib import Path
import re
import shutil

from pm_autonomous.c15_lock import STATUSES

SHA = re.compile(r"[0-9a-f]{64}")
WORLD = re.compile(r"c15-v2-fixture-0[0-4]")
STAGES = {
    "one": ({"00", "01", "10", "11", "fixed"}, {"frozen", "adapted"}),
    "two": ({"00", "01", "10", "11", "retirement", "purge"}, {"pre", "post"}),
}
# These are capabilities agreed at the API boundary. They do not configure an OS ACL.
ROLE_READ = {
    "Core": {"observed_fit", "own_state"},
    "Evaluator": {"observed_fit", "checkpoint", "private_world", "oracle", "frozen_commitment"},
    "Executor": {"job_binding", "observed_fit", "staged_checkpoint", "frozen_commitment"},
    "Reviewer": {"job_binding", "frozen_commitment", "redacted_evidence", "released_checkpoint"},
    "Custodian": {"job_binding", "history_registry", "sealed_assignments", "approval", "official_ledger_read"},
}


def authorize(role, resource):
    if resource not in ROLE_READ.get(role, set()):
        raise PermissionError(f"{role} cannot read {resource}")


def digest(data):
    return sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def verify_pin(raw, externally_retained_sha):
    if not SHA.fullmatch(externally_retained_sha or "") or not compare_digest(
            digest(raw), externally_retained_sha):
        raise ValueError("externally retained manifest digest mismatch")
    parsed = json.loads(raw)
    if canonical(parsed) != raw:
        raise ValueError("ambiguous or noncanonical manifest")
    return parsed


def verify_manifest(raw, pin, contract):
    """Contract is independently selected, including expected supervisor/run and source hashes."""
    manifest = verify_pin(raw, pin)
    if set(manifest) != {"schema", "contract", "members"} or manifest["schema"] != "c15-synthetic-supervisor-v1":
        raise ValueError("invalid manifest schema")
    if (manifest["contract"] != contract or set(contract) != {
            "supervisor_id", "intent_sha256", "spec_sha256", "source_sha256", "runtime"}):
        raise ValueError("manifest provenance does not match the selected contract")
    if (not contract["supervisor_id"] or not contract["runtime"]
            or not isinstance(contract["source_sha256"], dict) or not contract["source_sha256"]
            or any(not SHA.fullmatch(s) for s in (
                contract["intent_sha256"], contract["spec_sha256"], *contract["source_sha256"].values()))):
        raise ValueError("incomplete contract digest bindings")
    entries = {}
    for member in manifest["members"]:
        if set(member) != {"world", "track", "arm", "stage", "name", "sha256"}:
            raise ValueError("invalid member schema")
        world, track, arm, stage, name = (member[key] for key in ("world", "track", "arm", "stage", "name"))
        arms, stages = STAGES.get(track, (set(), set()))
        if (not WORLD.fullmatch(world) or arm not in arms or stage not in stages
                or name != f"{track}-{arm}-{stage}.json" or not SHA.fullmatch(member["sha256"])):
            raise ValueError("invalid world, arm, phase, filename or content binding")
        if (world, name) in entries:
            raise ValueError("duplicate checkpoint binding")
        entries[world, name] = member
    if not entries:
        raise ValueError("empty manifest")
    return entries


def stage_one(raw_manifest, pin, contract, source, destination, world, name):
    authorize("Executor", "staged_checkpoint")
    entries = verify_manifest(raw_manifest, pin, contract)
    member = entries[world, name]
    source_path = source / world / name
    data = source_path.read_bytes()
    if digest(data) != member["sha256"]:
        raise ValueError("checkpoint disagrees with supervisor manifest")
    checkpoint = json.loads(data)
    if (set(checkpoint) != {"schema", "world", "arm", "phase", "state"}
            or checkpoint["schema"] != "pm_c15_checkpoint_candidate_3"
            or (checkpoint["world"], checkpoint["arm"], checkpoint["phase"])
               != (world, member["arm"], member["stage"])):
        raise ValueError("checkpoint payload binding mismatch")
    destination.mkdir()
    with (destination / name).open("xb") as out:
        out.write(data)
    return member["sha256"]


def reconcile_unknown(previous, raw, pin):
    """Append a verification outcome. Keep the original receipt and deny relaunch."""
    receipt = verify_pin(raw, pin)
    keys = {"schema", "intent_sha256", "run_id", "terminal_manifest_sha256", "terminal_meter_sha256",
            "verified_status"}
    if (set(receipt) != keys or receipt["schema"] != "c15-terminal-audit-v1"
            or (receipt["intent_sha256"], receipt["run_id"]) != (previous["intent_sha256"], previous["run_id"])
            or previous["status"] != "UNKNOWN_OUTCOME"
            or receipt["verified_status"] not in STATUSES or receipt["verified_status"] == "UNKNOWN_OUTCOME"
            or not all(SHA.fullmatch(receipt[key]) for key in (
                "intent_sha256", "terminal_manifest_sha256", "terminal_meter_sha256"))):
        raise ValueError("terminal evidence is not for the unresolved attempt")
    return {"original_status": previous["status"], "reconciled_status": receipt["verified_status"],
            "terminal_audit_sha256": pin, "relaunch_allowed": False}
