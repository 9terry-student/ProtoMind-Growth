"""Prospective FKC-066 lock; no held-out continuation is permitted until this succeeds."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from fkc054.run import checksum
from fkc066.controls import run as controls
from fkc066.run import plan_for
from fkc066.source import ROOT,BASE,operational


def lock(pilot_report,control_report,out_dir):
    p=json.loads((ROOT/"registry/CONFIRMATORY-DRAFT.json").read_bytes())
    a,b=[json.loads(x.read_bytes()) for x in (pilot_report,control_report)]
    pilot=plan_for("pilot")
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or set(q["seed"] for q in a["lineages"])!=set(pilot["seeds"]) or set(p["seeds"])&set(pilot["seeds"])
            or p["status"]!="UNLOCKED_NO_EXECUTION" or out_dir.exists()):
        raise ValueError("incomplete disjoint pilots, abnormal registration or existing holdout data")
    prior=ROOT.parent/"fkc065/results"
    if not all(r["detached"].get("original_grounded_anchor_bank_sha256")==checksum(prior/"pilot_verification.json") for r in a["lineages"]):
        raise ValueError("incorrect pilot grounded-anchor bank reference")
    if b!=controls():
        raise ValueError("prelock isolated controls failed")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc066"],cwd=ROOT.parent):
        raise ValueError("immutable preceding artifacts changed")
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    p["fkc065_anchors_sha256"]=checksum(prior/"confirmatory_verification.json")
    q=ROOT.parent
    early=json.loads((q/"fkc065/registry/CONFIRMATORY.json").read_bytes())
    names=set(early["code_sha256"])|{"fkc065/registry/CONFIRMATORY.json","fkc065/results/pilot_archive_receipts.json",
          "fkc065/results/confirmatory_archive_receipts.json","fkc065/results/confirmatory_resource_and_scope.json",
          "fkc065/results/pilot_verification.json","fkc065/results/confirmatory_verification.json",
          "fkc065/results/pilot_resource_and_scope.json","fkc066/registry/DESIGN.md","fkc066/registry/PILOT.json",
          "fkc066/registry/CONFIRMATORY-DRAFT.json","fkc066/registry/PARENT"}
    names.update(str(x.relative_to(q)) for x in ROOT.rglob("*.py"))
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             controls_sha256=checksum(control_report),pilot_report_sha256=checksum(pilot_report),pilot_seeds=pilot["seeds"],
             code_sha256={f:sha256((q/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in sorted(names)})
    with (ROOT/"registry/CONFIRMATORY.json").open("x") as f:
        json.dump(p,f,indent=2);f.write("\n")
    plan_for("confirmatory")
    print(p["locked_utc"],len(names),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("not_yet_run",type=Path);x=a.parse_args()
    lock(x.pilot,x.controls,x.not_yet_run)
