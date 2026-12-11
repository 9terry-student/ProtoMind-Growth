"""Prospective FKC-068 lock; no held-out continuation is permitted until this succeeds."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from fkc054.run import checksum
from fkc068.controls import run as controls
from fkc068.run import plan_for
from fkc068.source import ROOT,BASE,operational


def lock(pilot_report,control_report,out_dir):
    p=json.loads((ROOT/"registry/CONFIRMATORY-DRAFT.json").read_bytes())
    a,b=[json.loads(x.read_bytes()) for x in (pilot_report,control_report)]
    pilot=plan_for("pilot")
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or set(q["seed"] for q in a["lineages"])!=set(pilot["seeds"]) or set(p["seeds"])&set(pilot["seeds"])
            or p["status"]!="UNLOCKED_NO_EXECUTION" or out_dir.exists()):
        raise ValueError("incomplete disjoint pilots, abnormal registration or existing holdout data")
    if not all("verified_application_prefix_cuts" in r["detached"] and "application_tape_sha256" in r["detached"] for r in a["lineages"]):
        raise ValueError("missing exact application ledger evidence")
    pilot_bank=ROOT/"results/pilot_preceding_ungrounded_bank.json"
    held_bank=ROOT/"results/confirmatory_preceding_ungrounded_bank.json"
    if not all(r["detached"].get("strict_ungrounded_anchor_bank_sha256")==checksum(pilot_bank) for r in a["lineages"]):
        raise ValueError("obsolete or incorrect pilot original ungrounded theory bank")
    bank=json.loads(held_bank.read_bytes())
    if bank["source_exact_commit"]!=BASE or bank["old_period"]!=p["boundary"] or {x["seed"] for x in bank["lineages"]}!=set(p["seeds"]):
        raise ValueError("wrong original source for mature anchor freeze")
    p["strict_ungrounded_anchor_bank_sha256"]=checksum(held_bank)
    if b!=controls():
        raise ValueError("prelock isolated controls failed")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc068"],cwd=ROOT.parent):
        raise ValueError("immutable preceding artifacts changed")
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    q=ROOT.parent
    early=json.loads((q/"fkc067/registry/CONFIRMATORY.json").read_bytes())
    names=set(early["code_sha256"])|{"fkc067/registry/CONFIRMATORY.json","fkc067/results/pilot_archive_receipts.json",
          "fkc067/results/confirmatory_archive_receipts.json","fkc067/results/confirmatory_resource_and_scope.json",
          "fkc067/results/pilot_verification.json","fkc067/results/confirmatory_verification.json",
          "fkc067/results/pilot_resource_and_scope.json","fkc068/registry/DESIGN.md","fkc068/registry/PILOT.json",
          "fkc068/registry/CONFIRMATORY-DRAFT.json","fkc068/registry/PARENT"}
    names.update(str(x.relative_to(q)) for x in ROOT.rglob("*.py"))
    names.update(str(x.relative_to(q)) for x in (pilot_bank,held_bank))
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
