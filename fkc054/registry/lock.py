"""Write a one-time confirmatory lock from both independently reverified pilot lineages."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from fkc054.run import BASE, ROOT, checksum

QUESTIONS = {
    "Q1": "All registered integrity checks are mandatory; prove exact qualifying-family roles/order/counts at every boundary. Report compact reduction against the equally complete same-role verbose counterpart at P24 and P48 for all arms. Declare at least half fewer serialized pending bytes only if every measured pair meets 50%. Report full side and Core sizes separately.",
    "Q2": "Compare N vs X (examined-only) and N vs R (reassessment-only) as primary fixed-other-factor contrasts; compare X vs RX and R vs RX to report interactions/adaptive-path dependence. Report exact meaning-key symmetric differences by raw, active, and dormant sets, first/terminal differences, and matched construction examples. Treat two or more fresh independent lineages with a nonzero difference as repeated divergence; never claim a performance advantage or that all of a contrast was mediated by a particular action. 10 reviews per lineage are repeated measurements, not independent replicates.",
    "Q3": "After P24, describe actually constructed/first-witnessed/revised and reconstructed exact equation representations, alternate witnessed constructions, and later native uses of witnessed-maintained/newly modified parents (record additional versus native separately). Report all outcome, unresolved/debt and cache levels, matched budget and measured costs. No discovery-rate, action/modification quota, positive efficiency or utility threshold."
}


def lock(args):
    pred = json.loads((ROOT.parent/"fkc053/registry/CONFIRMATORY.json").read_bytes())
    a = json.loads(args.pilot.read_bytes())
    b = json.loads(args.controls.read_bytes())
    pilot = json.loads((ROOT/"registry/PILOT.json").read_bytes())
    if a["integrity"] != "PASSED" or not a["coverage"]["complete"] or {v["seed"] for v in a["lineages"]} != set(pilot["seeds"]):
        raise ValueError("pilots not fully verified")
    expected = {"bare_uninterrupted_native_equivalence": "MATCHED", "relational_uninterrupted_checkpoint_parity": "MATCHED",
                "combined_uninterrupted_checkpoint_parity": "MATCHED", "active_dormant_modify_delete": "PASSED",
                "active_dormant_maintain": "PASSED", "discretionary_flag_reset_in_relation_only": "REJECTED",
                "valid_integer_wrong_ground_reference": "REJECTED", "bogus_cache_hit": "REJECTED"}
    if not all(b.get(k) == v for k, v in expected.items()):
        raise ValueError("pre-lock prerequisites did not pass")
    if subprocess.check_output(["git", "diff", "--name-only", BASE, "--", ".", ":(exclude)fkc054"], cwd=ROOT.parent):
        raise ValueError("predecessor changed")
    sources = sorted(set(pred["code_sha256"]) | {str(p.relative_to(ROOT.parent)) for p in ROOT.rglob("*.py")}
                     | {"fkc054/registry/PILOT.json", "fkc054/registry/DESIGN.md"})
    plan = {**pilot, "cohort": "confirmatory", "status": "PREREGISTERED_CONFIRMATORY",
            "seeds": [54101, 54113, 54121, 54133, 54139, 54151],
            "periods": 48, "blocks": [24, 48], "assessment_after": 24,
            "pilot_seeds": pilot["seeds"], "questions": QUESTIONS,
            "locked_utc": datetime.now(timezone.utc).isoformat(),
            "prelock_controls_sha256": checksum(args.controls), "pilot_verification_sha256": checksum(args.pilot),
            "integrity": "All preregistered execution, lock, paired fork, chronological exact provenance, checkpoint scope, replay of witnesses and cache/debt, flags and malformed controls must pass before substantive interpretation.",
            "code_sha256": {p: sha256((ROOT.parent/p).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sources}}
    if set(plan["seeds"]) & set(plan["pilot_seeds"]):
        raise ValueError("seed overlap")
    with (ROOT / "registry" / "CONFIRMATORY.json").open("x") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(plan["locked_utc"], len(sources), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path); p.add_argument("controls", type=Path)
    lock(p.parse_args())
