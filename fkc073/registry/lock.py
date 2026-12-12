"""Lock a fresh mature induction test only after disjoint independent pilot controls."""
import argparse,json,subprocess
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from fkc047.observe import digest
from fkc054.run import checksum,validate_checkpoint
from fkc073.controls import synthetic, previous_control_hash
from fkc073.run import plan_for
from fkc073.source import ROOT,BASE,member,previous,preserve_guard


def sealed_identity(p,s):
    """Authenticate the actual archived member against the intact older preregistration."""
    old,path,receipt,state=previous(p,s);t=p["boundary"]
    with ZipFile(path) as z:q,sha=member(z,receipt,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
    known=old["source_sha256"][str(s)]
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(old),"fkc071_checkpoint_sha256":known}
    validate_checkpoint(q,ident,"shared",old["blocks"][-2],t)
    if q["state_digest"]!=state:raise ValueError("changed native source checkpoint")
    return sha


def lock(pilot,controls,not_yet_run):
    r=ROOT/"registry"; d=ROOT/"results";root=ROOT.parent
    p=json.loads((r/"CONFIRMATORY-DRAFT.json").read_bytes())
    a,b=[json.loads(x.read_bytes()) for x in (pilot,controls)]
    pp=plan_for("pilot")
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or [x["seed"] for x in a["lineages"]]!=pp["seeds"] or any(x["verified_end"]!=pp["periods"] for x in a["lineages"])
            or set(pp["seeds"])&set(p["seeds"]) or p["status"]!="UNLOCKED_NO_EXECUTION" or not_yet_run.exists()
            or b["status"]!="PASSED" or b["reused_exact_observer_on_off_control_sha256"]!=previous_control_hash()
            or b["synthetic"]!=synthetic() or [q["seed"] for q in b["paired_exact_history_projection"]]!=pp["seeds"]):
        raise ValueError("unverified pilot/control, overlapping data, or mature execution already accessed")
    preserve_guard()
    source={str(s):sealed_identity(p,s) for s in p["seeds"]}
    old=json.loads((root/"fkc072/registry/CONFIRMATORY.json").read_bytes())
    names=set(old["code_sha256"])|{"fkc072/registry/CONFIRMATORY.json","fkc072/results/pilot_observer_controls.json",
        "fkc073/registry/PARENT","fkc073/registry/OPENING.md","fkc073/registry/DESIGN.md","fkc073/registry/PILOT.json",
        "fkc073/registry/CONFIRMATORY-DRAFT.json"}
    names.update(f"fkc072/results/{cohort}_{key}.json" for cohort in ("pilot","confirmatory")
                 for key in ("verification","archive_receipts","resource_and_scope"))
    names.update(str(x.relative_to(root)) for x in ROOT.rglob("*.py"))
    names.update(str(x.resolve().relative_to(root)) for x in (pilot,controls,d/"pilot_archive_receipts.json",d/"pilot_resource_and_scope.json"))
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source,
             disjoint_pilot_seeds=pp["seeds"],pilot_report_sha256=checksum(pilot),math_controls_sha256=checksum(controls),
             code_sha256={f:sha256((root/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in sorted(names)})
    with (r/"CONFIRMATORY.json").open("x") as f:json.dump(p,f,indent=2);f.write("\n")
    plan_for("confirmatory")
    print("LOCKED FKC-073",p["locked_utc"],len(names),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("untouched_native_scope",type=Path);x=a.parse_args();lock(x.pilot,x.controls,x.untouched_native_scope)
