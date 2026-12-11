"""Freeze exact sources and independent genealogy observation before any held-out run."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json,subprocess
from pathlib import Path

from fkc054.run import checksum
from fkc063.run import plan_for
from fkc063.source import operational,ROOT,BASE


def lock(pilot_report,control_report,out_dir):
    p=json.loads((ROOT/"registry/CONFIRMATORY-DRAFT.json").read_bytes())
    a,b=[json.loads(x.read_bytes()) for x in (pilot_report,control_report)]
    pilot=plan_for("pilot")
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or set(x["seed"] for x in a["lineages"])!=set(pilot["seeds"]) or set(p["seeds"])&set(pilot["seeds"])
            or p["status"]!="UNLOCKED_NO_EXECUTION" or out_dir.exists()):
        raise ValueError("incomplete disjoint pilot or holdout output already present")
    if b!={"three_transition_persistent_control":"PASSED","transient_end_excluded":"PASSED",
           "unheld_parent_excluded":"PASSED","preexisting_rule_excluded":"PASSED","pure_assay_only":True}:
        raise ValueError("chronology and persistence controls did not pass")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc063"],cwd=ROOT.parent):
        raise ValueError("earlier research not immutable")
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    q=ROOT.parent
    early=json.loads((q/"fkc062/registry/CONFIRMATORY.json").read_bytes())
    names=set(early["code_sha256"])|{"fkc062/registry/CONFIRMATORY.json","fkc062/results/pilot_archive_receipts.json",
          "fkc062/results/confirmatory_archive_receipts.json","fkc062/results/confirmatory_resource_and_scope.json",
          "fkc062/results/pilot_resource_and_scope.json","fkc063/registry/DESIGN.md","fkc063/registry/PILOT.json",
          "fkc063/registry/CONFIRMATORY-DRAFT.json","fkc063/registry/PARENT"}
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
    a.add_argument("not_yet_run",type=Path);e=a.parse_args()
    lock(e.pilot,e.controls,e.not_yet_run)
