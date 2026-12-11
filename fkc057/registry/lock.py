"""One-time FKC-057 prospective lock; does not read future output."""
import argparse,subprocess,json
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path

from fkc054.run import checksum
from fkc057.run import plan_for
from fkc057.source import BASE,ROOT,operational


def lock(report,controls):
    pilot=plan_for("pilot")
    a,b=[json.loads(f.read_bytes()) for f in (report,controls)]
    if a["status"]!="PASSED" or not a["complete"] or {x["seed"] for x in a["lineages"]}!=set(pilot["seeds"]):
        raise ValueError("disjoint pilot inadequate")
    if b!={"isolated_root_only_repair":"PASSED","absent_tool_not_fabricated":"PASSED",
          "fake_key_correspondence":"REJECTED","duplicate_current_supply":"REJECTED"}:
        raise ValueError("negative controls not verified")
    if subprocess.check_output(["git","diff","--name-only",BASE,"--",".",":(exclude)fkc057"],cwd=ROOT.parent):
        raise ValueError("earlier research was modified")
    seeds=[54101,54113,54121,54133,54139,54151]
    p={**pilot,"cohort":"confirmatory","seeds":seeds,"anchor":{str(s):88 if s==54121 else 96 for s in seeds},
       "donor":{str(s):seeds[(i+1)%len(seeds)] for i,s in enumerate(seeds)},
       "periods":104,"blocks":[100,104],"observed_epochs":[100,104],"status":"PREREGISTERED_CONFIRMATORY",
       "pilot_seeds":pilot["seeds"],"locked_utc":datetime.now(timezone.utc).isoformat(),
       "pilot_report_sha256":checksum(report),"controls_sha256":checksum(controls),
       "H1_min_independent_recipients":2,"comparison":"A recipient-new independently certified raw child with actual transported direct parent, absent in copied native and same-count matched receiver-self input simulations with the identical finite settings. Also report reverse and null without a performance ranking."}
    p["source_sha256"]={str(s):operational(p,s)[1] for s in seeds}
    prev=json.loads((ROOT.parent/"fkc056/registry/CONFIRMATORY.json").read_bytes())
    src=set(prev["code_sha256"])|{"fkc056/registry/CONFIRMATORY.json","fkc056/results/confirmatory_status.json",
                                       "fkc056/results/postlock_isolated_requeue_diagnosis.json","fkc056/results/confirmatory_archive_receipts.json",
                                       "fkc056/results/pilot_archive.json","fkc057/registry/DESIGN.md","fkc057/registry/PILOT.json"}
    src.update(str(q.relative_to(ROOT.parent)) for q in ROOT.rglob("*.py"))
    p["code_sha256"]={x:sha256((ROOT.parent/x).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for x in sorted(src)}
    with (ROOT/"registry/CONFIRMATORY.json").open("x") as f:
        json.dump(p,f,indent=2);f.write("\n")
    print(p["locked_utc"],len(src),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("pilot",type=Path);a.add_argument("controls",type=Path)
    p=a.parse_args();lock(p.pilot,p.controls)
