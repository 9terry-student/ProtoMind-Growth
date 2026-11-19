"""Inspect the historical hold and prepare a read-only E0 Director capability receipt."""
from dataclasses import replace
from pathlib import Path
import sqlite3

from .core import Ledger, load_json, load_scientific_hold, sha_file
from .e0_inquiry_runtime import CONTRACT
from .slots import RoleSlotLedger
from .succession import EVENT, verify_successor
from .supervisor import default_runtime_paths

HELD_ID = "ag-588475e8cf1f7b9a"


def inspect(paths):
    root = paths.research_root
    cycle = root / "experiments" / HELD_ID
    status = load_json(root / "state/STATUS.json")
    hold = load_scientific_hold(root, HELD_ID)
    proposal = load_json(cycle / "PROPOSAL.json")
    slot_ledger = RoleSlotLedger(root)
    director = load_json(cycle / "roles/director/director-SLOT_RECEIPT.json")
    slot = slot_ledger.slots_dir / director["slot_id"]
    job = slot_ledger.verify_slot_binding(slot)
    capsule = slot_ledger.load_verified_result(slot)
    if (not hold or status.get("status") != "SCIENTIFIC_HOLD" or status.get("stage") != "VALIDATE_PROPOSAL"
            or Path(status.get("cycle_path", "")).resolve() != cycle.resolve()
            or status.get("pending_slot") or hold["reason"] != proposal["scientific_hold_reason"]
            or job["cycle_id"] != HELD_ID or job["role"] != "director"
            or capsule["ledger_hash"] != director["ledger_hash"] or capsule["response"] != proposal
            or capsule.get("execution_provenance") != "LIVE_CODEX_SLOT_AGENT"):
        raise RuntimeError("HELD_PREDECESSOR_BINDING_INVALID")
    if set(p.name for p in cycle.iterdir()) != {
        "roles", "GOAL_SNAPSHOT.json", "INQUIRY_SELECTION.json", "PROPOSAL.json",
        "SCIENTIFIC_HOLD.json", "SCIENTIFIC_SUCCESSION.json",
    }:
        raise RuntimeError("HELD_PREDECESSOR_HAS_UNEXPECTED_ARTIFACTS")
    purposes = [batch["purpose"] for batch in load_json(root / "authority/DEV_SEED_REGISTRY.json")["batches"]]
    if any(p.endswith(":" + HELD_ID) for p in purposes):
        raise RuntimeError("HELD_PREDECESSOR_HAS_ISSUED_SEEDS")
    ledger = Ledger(":memory:")
    try:
        uri = (root / "registry/events.sqlite").resolve().as_uri() + "?mode=ro"
        source = sqlite3.connect(uri, uri=True)
        try:
            source.backup(ledger.db)
        finally:
            source.close()
        tip = ledger.verify()
        done = ledger.records("CYCLE_COMPLETED")
        if any(row["cycle_id"] == HELD_ID for row in done) or len(done) != status["completed_cycles"]:
            raise RuntimeError("COMPLETION_LEDGER_DRIFT")
        if any(row["held_cycle_id"] == HELD_ID for row in ledger.records(EVENT)):
            raise RuntimeError("SUCCESSOR_ALREADY_JOURNALED")
        prior = verify_successor(paths, cycle, ledger)
    finally:
        ledger.close()
    revisions = sorted((root / "memory").glob("revision-*.json"))
    return {
        "schema": "pm_e0_self_inquiry_director_capability_v1",
        "contract_sha256": sha_file(CONTRACT), "predecessor": HELD_ID,
        "predecessor_hold_sha256": sha_file(cycle / "SCIENTIFIC_HOLD.json"),
        "predecessor_proposal_sha256": sha_file(cycle / "PROPOSAL.json"),
        "c22_succession_sha256": sha_file(cycle / "SCIENTIFIC_SUCCESSION.json"),
        "c22_original_rejection": prior["rejection"]["verdict"],
        "c22_independent_adjudication": prior["rejection"]["categories"],
        "ledger_head": tip, "completed_cycles": len(done),
        "research_memory_revision": int(revisions[-1].stem.split("-")[1]),
        "support": ["E0", "paired A-F interventions", "held-out numeric prediction and rule reuse"],
        "pending": ["independent Director preregistration", "independent role-level Reviewer approval",
                    "formal seed issuance and controller succession", "E1–E5 and generalization"],
        "execution_authorized": False,
    }


if __name__ == "__main__":
    import json
    import sys
    paths = default_runtime_paths()
    if len(sys.argv) == 2:
        paths = replace(paths, research_root=Path(sys.argv[1]))
    print(json.dumps(inspect(paths), ensure_ascii=True, indent=2))
