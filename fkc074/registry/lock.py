"""Commit prospective bounds, exact historical anchors and disjoint controls before P284."""
import argparse,json
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import checksum,validate_checkpoint
from fkc074.bank import checked_frame
from fkc074.controls import synthetic,previous_control_hash
from fkc074.run import plan_for
from fkc074.source import ROOT,BASE,member,previous,preserve_guard


def sealed_identity(p,s):
    old,path,receipt,state=previous(p,s)
    t=p["boundary"];frame=checked_frame(p,s)
    with ZipFile(path) as z:q,sha=member(z,receipt,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
    known=old["source_sha256"][str(s)]
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(old),"fkc072_checkpoint_sha256":known}
    validate_checkpoint(q,ident,"shared",old["blocks"][-2],t)
    need(q["state_digest"]==state==frame["entry_state"] and sha==frame["entry_checkpoint_sha256"]
         and receipt["sha256"]==frame["prior_archive_sha256"],"native prior checkpoint or anchor source changed")
    return sha


def lock(pilot,controls,untouched):
    r=ROOT/"registry";d=ROOT/"results";root=ROOT.parent
    p=json.loads((r/"CONFIRMATORY-DRAFT.json").read_bytes())
    a,b=[json.loads(x.read_bytes()) for x in (pilot,controls)];pp=plan_for("pilot")
    need(pilot.resolve()==(d/"pilot_verification.json").resolve() and controls.resolve()==(d/"pilot_mathematical_controls.json").resolve()
         and a["status"]=="PASSED" and a["complete"] and a["H1_status"]=="PILOT_ONLY"
         and [x["seed"] for x in a["lineages"]]==pp["seeds"]
         and all(x["verified_end"]==pp["periods"] and x["initial_checkpoint_sha256"]==checked_frame(pp,x["seed"])["entry_checkpoint_sha256"]
                 and [z["period"] for z in x["verified_replays"]]==pp["blocks"] for x in a["lineages"])
         and not set(pp["seeds"])&set(p["seeds"]) and p["parent"]==BASE and p["status"]=="UNLOCKED_NO_EXECUTION"
         and not untouched.exists() and not (d/"confirmatory_verification.json").exists()
         and not any(d.glob("confirmatory_*.zip")) and b["status"]=="PASSED"
         and b["reused_exact_observer_on_off_control_sha256"]==previous_control_hash() and b["synthetic"]==synthetic()
         and [q["seed"] for q in b["paired_exact_history_projection"]]==pp["seeds"],
         "unverified pilot, incomplete controls, overlap, or already opened mature outcomes")
    receipts=json.loads((d/"pilot_archive_receipts.json").read_bytes())
    need([x["seeds"] for x in receipts]==[[s] for s in pp["seeds"]]
         and all(x["sha256"]==checksum(d/x["name"]) and x["bytes"]==(d/x["name"]).stat().st_size for x in receipts),
         "altered pilot archive")
    echo,ref=[json.loads((d/f"pilot_{q}.json").read_bytes()) for q in ("birth_children","reference")]
    historical=json.loads((d/"pilot_prior_frame.json").read_bytes())
    need(echo["status"]=="SECONDARY_EXACT_KEYS_ONLY" and ref["status"]=="RAW_PARENT_ROLE_CROSSCHECK_ONLY"
         and echo["complete"] and ref["complete"] and echo["cohort"]==ref["cohort"]=="pilot"
         and [x["seed"] for x in echo["lineages"]]==[x["seed"] for x in ref["lineages"]]==pp["seeds"]
         and ref["counts"]["historical_birth_expansion_anchor_slots"]>0
         and ref["counts"]["new_cross_review_expansion_anchor_slots"]==a["scope"]["anchor_premise_slots_expand"]
         and sum(len(h["links"]) for x in echo["lineages"] for h in x["birth_children"])==
             historical["previous_uses"]["birth_review"]["anchor_proof_incidences"],"pilot role sensitivity or secondary coverage")
    preserve_guard()
    source={str(s):sealed_identity(p,s) for s in p["seeds"]}
    old=json.loads((root/"fkc073/registry/CONFIRMATORY.json").read_bytes())
    names=set(old["code_sha256"])|{"fkc073/registry/CONFIRMATORY.json","fkc073/results/pilot_mathematical_controls.json",
        "fkc074/registry/PARENT","fkc074/registry/OPENING.md","fkc074/registry/DESIGN.md","fkc074/registry/PILOT.json",
        "fkc074/registry/CONFIRMATORY-DRAFT.json","fkc074/registry/SCOPE.md","fkc074/registry/PILOT.md"}
    names.update(f"fkc073/results/{c}_{key}.json" for c in ("pilot","confirmatory")
                 for key in ("verification","archive_receipts","resource_and_scope"))
    names.update(str(x.relative_to(root)) for x in ROOT.rglob("*.py"))
    names.update(str(x.resolve().relative_to(root)) for x in (pilot,controls,d/"pilot_archive_receipts.json",
                 d/"pilot_resource_and_scope.json",d/"pilot_reference.json",d/"pilot_birth_children.json",
                 d/"prior_pilot_bound_scope.txt",r/"LEGACY_FINDINGS.md",d/"pilot_earlier_spelling_audit.json",
                 d/"confirmatory_earlier_spelling_audit.json",d/"pilot_prior_frame.json",d/"confirmatory_prior_frame.json"))
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source,
             disjoint_pilot_seeds=pp["seeds"],pilot_report_sha256=checksum(pilot),math_controls_sha256=checksum(controls),
             historical_frame_sha256=checksum(d/"confirmatory_prior_frame.json"),
             code_sha256={f:sha256((root/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in sorted(names)})
    with (r/"CONFIRMATORY.json").open("x") as f:json.dump(p,f,indent=2);f.write("\n")
    plan_for("confirmatory")
    print("LOCKED FKC-074",p["locked_utc"],len(names),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("untouched_mature_scope",type=Path);x=a.parse_args();lock(x.pilot,x.controls,x.untouched_mature_scope)
