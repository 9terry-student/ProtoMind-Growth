"""Commit this one-time lock after both pilots and controls, before sealed continuations."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import subprocess
from pathlib import Path

from fkc054.run import checksum
from fkc055.run import plan_for
from fkc055.source import PARENT, ROOT, operational


def lock(report, controls):
    pilot=plan_for("pilot")
    a,b=map(lambda x:json.loads(x.read_bytes()),(report,controls))
    if (a["integrity"]!="PASSED" or not a["complete"] or {r["seed"] for r in a["lineages"]}!=set(pilot["seeds"])
        or b["exact_priority_and_observation_scope"]!="PASSED" or b["malformed_exact_witness_parity"]!="REJECTED"):
        raise ValueError("required disjoint pilot or controls did not pass")
    if subprocess.check_output(["git","diff","--name-only",PARENT,"--",".",":(exclude)fkc055"],cwd=ROOT.parent):
        raise ValueError("historical files were touched")
    prev=json.loads((ROOT.parent/"fkc054/registry/CONFIRMATORY.json").read_bytes())
    p={**pilot,"cohort":"confirmatory","seeds":[54101,54113,54121,54133,54139,54151],
       "boundary":48,"comparison":56,"periods":80,"blocks":[56,68,80],
       "status":"PREREGISTERED_CONFIRMATORY","pilot_seeds":pilot["seeds"],
       "locked_utc":datetime.now(timezone.utc).isoformat(),
       "pilot_assessment_sha256":checksum(report),"controls_sha256":checksum(controls),
       "questions":{"lossless":"Recheck 12 prospective matched reviews, exact witnesses and entire shared/uncached state at P56 across the six archived P48 lineages; no selection by later outcome.",
                    "continuation":"With unchanged pure S/K and four-period review, describe content in P52–P80 including first-witnessed exact forms and joint receipts with older P48 and later strictly prior inputs; no required improvement or existence."}}
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    sources=set(prev["code_sha256"]) | {"fkc054/registry/CONFIRMATORY.json","fkc054/results/confirmatory_archive_receipts.json",
                "fkc054/results/pilot_archive_receipt.json","fkc055/registry/DESIGN.md","fkc055/registry/PILOT.json"}
    sources.update(str(f.relative_to(ROOT.parent)) for f in ROOT.rglob("*.py"))
    p["code_sha256"]={x:sha256((ROOT.parent/x).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for x in sorted(sources)}
    with (ROOT/"registry/CONFIRMATORY.json").open("x") as f:
        json.dump(p,f,indent=2);f.write("\n")
    print(p["locked_utc"],len(sources),flush=True)


if __name__=="__main__":
    s=argparse.ArgumentParser(description=__doc__);s.add_argument("report",type=Path);s.add_argument("controls",type=Path)
    a=s.parse_args();lock(a.report,a.controls)
