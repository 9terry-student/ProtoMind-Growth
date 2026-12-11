"""Freeze exact closed-failure proof banks and prospective native sources before holdout."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json,subprocess
from pathlib import Path

from fkc054.run import checksum
from fkc062.run import plan_for
from fkc062.source import operational,ROOT,BASE


def lock(pilot_report,controls_report,out_dir):
    p=json.loads((ROOT/"registry/CONFIRMATORY-DRAFT.json").read_bytes())
    pilot=plan_for("pilot")
    a,b=[json.loads(x.read_bytes()) for x in (pilot_report,controls_report)]
    if (a["status"]!="PASSED" or not a["complete"] or a["H1_status"]!="PILOT_ONLY"
            or set(x["seed"] for x in a["lineages"])!=set(pilot["seeds"]) or set(p["seeds"])&set(pilot["seeds"])
            or p["status"]!="UNLOCKED_NO_EXECUTION" or out_dir.exists()):
        raise ValueError("no valid separate pilot or already ran confirmation")
    if b!={"future_inner_excluded":"PASSED","unwitnessed_row_excluded":"PASSED",
          "genuine_closed_counterexample_transports":"PASSED","wrong_closed_point_rejected":"PASSED",
          "identity_and_one_step_excluded":"PASSED","synthetic_assessor_only":True}:
        raise ValueError("negative controls failed")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc062"],cwd=ROOT.parent):
        raise ValueError("earlier source changed")
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    q=ROOT.parent
    p["learned_certificates_sha256"]={x:checksum(q/x/"results/confirmatory_verification.json") for x in ("fkc059","fkc061")}
    earlier=json.loads((q/"fkc061/registry/CONFIRMATORY.json").read_bytes())
    items=set(earlier["code_sha256"])|{"fkc061/registry/CONFIRMATORY.json","fkc061/results/pilot_archive_receipts.json",
          "fkc061/results/confirmatory_archive_receipts.json","fkc061/results/pilot_verification.json",
          "fkc061/results/confirmatory_verification.json","fkc061/results/confirmatory_resource_and_scope.json",
          "fkc061/results/pilot_resource_and_scope.json","fkc062/registry/DESIGN.md","fkc062/registry/PILOT.json",
          "fkc062/registry/CONFIRMATORY-DRAFT.json","fkc062/registry/PARENT"}
    items.update(str(f.relative_to(q)) for f in ROOT.rglob("*.py"))
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),pilot_seeds=pilot["seeds"],
             controls_sha256=checksum(controls_report),pilot_sha256=checksum(pilot_report),
             code_sha256={f:sha256((q/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in sorted(items)})
    with (ROOT/"registry/CONFIRMATORY.json").open("x") as f:
        json.dump(p,f,indent=2);f.write("\n")
    plan_for("confirmatory")
    print(p["locked_utc"],len(items),p["learned_certificates_sha256"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("not_yet_run",type=Path);n=a.parse_args()
    lock(n.pilot,n.controls,n.not_yet_run)
