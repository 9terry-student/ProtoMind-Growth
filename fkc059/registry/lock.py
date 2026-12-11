"""Lock code, source identity, negative controls, and disjoint terminal scopes before confirmatory acquisition."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from fkc054.run import checksum
from fkc059.run import plan_for
from fkc059.source import operational,ROOT,BASE


def lock(pilot_report,control_report,not_yet_run):
    p=json.loads((ROOT/"registry/CONFIRMATORY-DRAFT.json").read_bytes())
    pilot=plan_for("pilot")
    a,b=[json.loads(x.read_bytes()) for x in (pilot_report,control_report)]
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or set(x["seed"] for x in a["lineages"])!=set(pilot["seeds"]) or set(p["seeds"])&set(pilot["seeds"])
            or p["status"]!="UNLOCKED_NO_EXECUTION" or not_yet_run.exists()):
        raise ValueError("no valid separate pilot or already ran confirmation")
    if b!={"one_way_two_context_control":"PASSED","one_tool_equivalence_negative":"PASSED",
          "constant_scope_negative":"PASSED","forged_counterexamples_rejected":2,"fixture_only":True}:
        raise ValueError("negative controls did not all pass")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc059"],cwd=ROOT.parent):
        raise ValueError("earlier source is not immutable")
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    prior=json.loads((ROOT.parent/"fkc058/registry/CONFIRMATORY.json").read_bytes())
    files=set(prior["code_sha256"])|{"fkc058/registry/CONFIRMATORY.json","fkc058/results/pilot_archive_receipts.json",
               "fkc058/results/confirmatory_archive_receipts.json","fkc058/results/confirmatory_verification.json",
               "fkc058/results/pilot_verification.json","fkc059/registry/DESIGN.md","fkc059/registry/PILOT.json",
               "fkc059/registry/CONFIRMATORY-DRAFT.json","fkc059/registry/PARENT"}
    files.update(str(x.relative_to(ROOT.parent)) for x in ROOT.rglob("*.py"))
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
             pilot_seeds=pilot["seeds"],pilot_sha256=checksum(pilot_report),controls_sha256=checksum(control_report),
             code_sha256={f:sha256((ROOT.parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in sorted(files)})
    with (ROOT/"registry/CONFIRMATORY.json").open("x") as out:
        json.dump(p,out,indent=2);out.write("\n")
    plan_for("confirmatory")
    print(p["locked_utc"],len(files),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("confirmatory_output",type=Path);p=a.parse_args();lock(p.pilot,p.controls,p.confirmatory_output)
