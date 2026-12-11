"""Lock FKC-058 after disjoint piloting, before executing any held-out allocation."""
import argparse
import json
import subprocess
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path

from fkc047.observe import digest
from fkc054.run import checksum
from fkc058.run import plan_for,prepare
from fkc058.source import BASE,ROOT,operational,receipts
from fkc058.verify import mapping_audit


def lock(pilot_report,controls,not_yet_run):
    p=json.loads((ROOT/"registry/CONFIRMATORY-DRAFT.json").read_bytes())
    pilot=plan_for("pilot")
    result,ctl=[json.loads(x.read_bytes()) for x in (pilot_report,controls)]
    if (result["status"]!="PASSED" or not result["complete"] or result["H1_status"]!="PILOT_ONLY"
            or {x["seed"] for x in result["lineages"]}!=set(pilot["seeds"]) or set(p["seeds"])&set(pilot["seeds"])):
        raise ValueError("pilot science not independently verified")
    if (ctl["exact_no_elapsed_time_reversal"]!="PASSED" or ctl["empty_sham"]!="PASSED"
            or not ctl["unrelated_state_edit_rejected"] or not ctl["preexisting_premise_rejected"]
            or not ctl["structural_positive"] or len(ctl["structural_negative"])!=5):
        raise ValueError("pre-lock negative controls did not pass")
    if not_yet_run.exists() or p["status"]!="UNLOCKED_NO_EXECUTION":
        raise ValueError("holdout output already present")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc058"],cwd=ROOT.parent):
        raise ValueError("earlier research is not immutable")
    timestamp=datetime.now(timezone.utc).isoformat()
    p["source_sha256"]={};p["input_digest"]={};p["counts_per_pair"]={}
    for seed in p["seeds"]:
        origin,m=prepare(p,seed)
        donor,_=operational(p,m["donor"])
        mapping_audit(origin,donor,receipts(p,seed),m)
        p["source_sha256"][str(seed)]=m["anchor_sha256"]
        p["input_digest"][str(seed)]=digest(m)
        p["counts_per_pair"][str(seed)]=m["inputs"]["matches"]
    fixed_prefix={"fkc057/registry/CONFIRMATORY.json","fkc057/results/confirmatory_archive_receipts.json",
                  "fkc057/results/confirmatory_verification.json","fkc057/results/pilot_archive.json",
                  "fkc057/results/pilot_verification.json","fkc058/registry/CONFIRMATORY-DRAFT.json",
                  "fkc058/registry/DESIGN.md","fkc058/registry/PARENT","fkc058/registry/PILOT.json"}
    prev=json.loads((ROOT.parent/"fkc057/registry/CONFIRMATORY.json").read_bytes())
    src=set(prev["code_sha256"])|fixed_prefix|{str(q.relative_to(ROOT.parent)) for q in ROOT.rglob("*.py")}
    p.update(status="PREREGISTERED_CONFIRMATORY",pilot_seeds=pilot["seeds"],locked_start_utc=timestamp,
             locked_utc=datetime.now(timezone.utc).isoformat(),pilot_report_sha256=checksum(pilot_report),
             controls_sha256=checksum(controls),code_sha256={
               name:sha256((ROOT.parent/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for name in sorted(src)})
    target=ROOT/"registry/CONFIRMATORY.json"
    with target.open("x") as f:
        json.dump(p,f,indent=2);f.write("\n")
    plan_for("confirmatory")
    print(p["locked_utc"],len(src),p["counts_per_pair"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    a.add_argument("not_yet_run",type=Path);p=a.parse_args()
    lock(p.pilot,p.controls,p.not_yet_run)
