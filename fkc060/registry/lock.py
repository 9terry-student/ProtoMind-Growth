"""Freeze the actual prior guarded proof bank and fresh untouched source identities."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json,subprocess
from pathlib import Path

from fkc054.run import checksum
from fkc060.run import plan_for
from fkc060.source import operational,ROOT,BASE


def lock(pilot_report,controls_report,not_yet_run):
    p=json.loads((ROOT/"registry/CONFIRMATORY-DRAFT.json").read_bytes())
    pilot=plan_for("pilot")
    a,b=[json.loads(x.read_bytes()) for x in (pilot_report,controls_report)]
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or set(x["seed"] for x in a["lineages"])!=set(pilot["seeds"]) or set(p["seeds"])&set(pilot["seeds"])
            or p["status"]!="UNLOCKED_NO_EXECUTION" or not_yet_run.exists()):
        raise ValueError("no valid separate pilot or confirmation already ran")
    if b!={"two_edge_joint_required":"PASSED","unrelated_edge_no_effect":"PASSED","alternate_route_rejected":"PASSED",
           "fresh_exposure_scope":"PASSED","synthetic_assessor_only":True}:
        raise ValueError("negative controls did not pass")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc060"],cwd=ROOT.parent):
        raise ValueError("earlier research is not immutable")
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    prev=ROOT.parent/"fkc059"
    p["learned_certificates_sha256"]=checksum(prev/"results/confirmatory_verification.json")
    past=json.loads((prev/"registry/CONFIRMATORY.json").read_bytes())
    files=set(past["code_sha256"])|{"fkc059/registry/CONFIRMATORY.json","fkc059/results/pilot_archive_receipts.json",
               "fkc059/results/confirmatory_archive_receipts.json","fkc059/results/confirmatory_verification.json",
               "fkc059/results/pilot_verification.json","fkc059/results/confirmatory_resource_and_scope.json",
               "fkc059/results/pilot_resource_and_scope.json","fkc060/registry/DESIGN.md","fkc060/registry/PILOT.json",
               "fkc060/registry/CONFIRMATORY-DRAFT.json","fkc060/registry/PARENT"}
    files.update(str(x.relative_to(ROOT.parent)) for x in ROOT.rglob("*.py"))
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             pilot_seeds=pilot["seeds"],pilot_sha256=checksum(pilot_report),controls_sha256=checksum(controls_report),
             code_sha256={f:sha256((ROOT.parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in sorted(files)})
    with (ROOT/"registry/CONFIRMATORY.json").open("x") as out:
        json.dump(p,out,indent=2);out.write("\n")
    plan_for("confirmatory")
    print(p["locked_utc"],len(files),p["learned_certificates_sha256"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("confirmatory_output",type=Path);p=a.parse_args();lock(p.pilot,p.controls,p.confirmatory_output)
