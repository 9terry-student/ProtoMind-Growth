"""Prospectively register six untouched mature continuations after disjoint pilots."""
import argparse,json,subprocess
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path

from fkc054.run import checksum
from fkc072.controls import synthetic
from fkc072.run import plan_for
from fkc072.source import ROOT,BASE,operational,preserve_guard


def lock(pilot,control,native_scope):
    r=ROOT/"registry";d=ROOT/"results";parent=ROOT.parent
    q=json.loads((r/"CONFIRMATORY-DRAFT.json").read_bytes())
    a,b=[json.loads(x.read_bytes()) for x in (pilot,control)]
    pp=plan_for("pilot")
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or [x["seed"] for x in a["lineages"]]!=pp["seeds"] or any(x["verified_end"]!=pp["periods"] for x in a["lineages"])
            or set(pp["seeds"])&set(q["seeds"]) or q["status"]!="UNLOCKED_NO_EXECUTION" or native_scope.exists()
            or b["status"]!="PASSED" or [x["seed"] for x in b["observer_on_off_exact_pairs"]]!=pp["seeds"]
            or [x["end_period"] for x in b["observer_on_off_exact_pairs"]]!=[pp["blocks"][0]]*len(pp["seeds"])
            or b["synthetic"]!=synthetic()):
        raise ValueError("unverified pilot split, observer mismatch, or confirmation not untouched")
    preserve_guard()
    source={str(s):operational(q,s)[1] for s in q["seeds"]}
    prior=json.loads((parent/"fkc071/registry/CONFIRMATORY.json").read_bytes())
    nn=set(prior["code_sha256"])|{"fkc071/registry/CONFIRMATORY.json","fkc072/registry/PARENT","fkc072/registry/OPENING.md",
        "fkc072/registry/DESIGN.md","fkc072/registry/PILOT.json","fkc072/registry/CONFIRMATORY-DRAFT.json"}
    nn.update(f"fkc071/results/{c}_{f}.json" for c in ("pilot","confirmatory") for f in ("verification","archive_receipts","resource_and_scope"))
    nn.update(str(x.relative_to(parent)) for x in ROOT.rglob("*.py"))
    nn.update(str(x.resolve().relative_to(parent)) for x in (pilot,control,d/"pilot_archive_receipts.json",d/"pilot_resource_and_scope.json"))
    q.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source,
             disjoint_pilot_seeds=pp["seeds"],pilot_report_sha256=checksum(pilot),controls_sha256=checksum(control),
             code_sha256={f:sha256((parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in sorted(nn)})
    with (r/"CONFIRMATORY.json").open("x") as f:json.dump(q,f,indent=2);f.write("\n")
    plan_for("confirmatory")
    print("LOCKED FKC-072",q["locked_utc"],len(nn),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("untouched_native_scope",type=Path);x=a.parse_args();lock(x.pilot,x.controls,x.untouched_native_scope)
