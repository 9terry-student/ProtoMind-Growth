"""One-time prospective lock for FKC-056."""
import argparse,json,subprocess
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from fkc054.run import checksum
from fkc056.run import plan_for
from fkc056.source import BASE,ROOT,operational


def lock(report,controls):
    prior=json.loads((ROOT.parent/"fkc055/registry/CONFIRMATORY.json").read_bytes())
    pilot=plan_for("pilot")
    a,b=[json.loads(z.read_bytes()) for z in (report,controls)]
    if a["status"]!="PASSED" or not a["complete"] or not a["cases"] or {q["seed"] for q in a["lineages"]}!=set(pilot["seeds"]):
        raise ValueError("pilot prerequisites not verified")
    if b!={"tool_window_changed":"REJECTED","withdraw_nonexistent_target":"REJECTED",
           "baseline_chronology_forged":"REJECTED","absence_and_same_roles_distinguished":"PASSED"}:
        raise ValueError("malformed controls not verified")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc056"],cwd=ROOT.parent):
        raise ValueError("predecessor modified")
    p={**pilot,"cohort":"confirmatory","seeds":[54101,54113,54121,54133,54139,54151],
       "boundary":80,"periods":96,"blocks":[88,96],"status":"PREREGISTERED_CONFIRMATORY",
       "pilot_seeds":pilot["seeds"],"locked_utc":datetime.now(timezone.utc).isoformat(),
       "pilot_report_sha256":checksum(report),"pilot_controls_sha256":checksum(controls),
       "endpoint":"Per scheduled review at most one first-witnessed target by chronological order, with earlier and later actual held laws. Match single removal to other nonparticipating age/tier/processed law, hold all remaining execution scope fixed. Outcomes are exact raw return/roles or absent within finite constructor bounds; no post-lock target selection and no proof of mathematical nonentailment."}
    p["source_sha256"]={str(s):operational(p,s)[1] for s in p["seeds"]}
    sources=set(prior["code_sha256"])|{"fkc055/registry/CONFIRMATORY.json","fkc055/results/confirmatory_archive_receipts.json",
                                      "fkc055/results/pilot_archive.json","fkc056/registry/PILOT.json","fkc056/registry/DESIGN.md"}
    sources.update(str(f.relative_to(ROOT.parent)) for f in ROOT.rglob("*.py"))
    p["code_sha256"]={n:sha256((ROOT.parent/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for n in sorted(sources)}
    with (ROOT/"registry/CONFIRMATORY.json").open("x") as f:
        json.dump(p,f,indent=2);f.write("\n")
    print(p["locked_utc"],len(sources),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);p.add_argument("controls",type=Path)
    a=p.parse_args();lock(a.report,a.controls)
