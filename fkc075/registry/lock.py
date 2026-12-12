"""Verify the disjoint new pilots and seal the bounded assay before any mature opening."""
import argparse,json
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from fkc053.verify import need
from fkc054.run import checksum
from fkc058.run import write
from fkc075 import atlas
from fkc075.controls import controls
from fkc075.probe import criterion
from fkc075.run import plan_for
from fkc075.source import ROOT,BASE,preserve_guard,receipt
from fkc075.verify import summary


def checks(x):
    new=controls()
    q=x["lineages"][0]["detached"]
    a=q["conditions"]
    need(criterion(a)=="TWO_LOCAL_DEPENDENCIES" and criterion({})=="NO_PRESELECTED_CASE","pilot controls missing")
    for i in (0,1):
        key="minus_"+str(i);sham="sham_"+str(i)
        need(criterion(a|{key:a[sham]})=="ALTERNATIVE_AVAILABLE" and criterion(a|{sham:a[key]})=="CONTROL_SENSITIVE"
             and criterion(a|{sham:{**a[sham],"unknown":["unresolved"]}})=="CENSORED_ALIAS","condition not decisive")
    return {"status":"PASSED","finite_synthetic":new,"decision_counterexamples":6,"empty_frame_control":True}


def seal(unopened):
    reg=ROOT/"registry";d=ROOT/"results";root=ROOT.parent
    p=atlas.plan("confirmatory");pilot=plan_for("pilot")
    x=json.loads((d/"pilot_verification.json").read_bytes())
    need(not unopened.exists() and not (d/"confirmatory_verification.json").exists()
         and not any(d.glob("confirmatory_*.zip")) and p["status"]=="UNLOCKED_NO_EXECUTION"
         and p["parent"]==BASE and not set(p["seeds"])&set(pilot["seeds"])
         and x==summary(pilot,x["lineages"]) and x["H1_status"]=="PILOT_ONLY"
         and x["positive"]==x["preselected"]==[54001] and x["counts"]["screen_AVAILABLE_SINGLE_STEP"]==16,
         "prior opening, overlap or incomplete new pilot")
    for name in ("archive","detached"):
        items=json.loads((d/f"pilot_{name}_receipts.json").read_bytes())
        need(len(items)==2 and all(checksum(d/r["name"])==r["sha256"] and (d/r["name"]).stat().st_size==r["bytes"] for r in items),
             "unbound pilot material")
    write(d/"pilot_mathematical_controls.json",checks(x))
    preserve_guard()
    count={};indexes={}
    for s in p["seeds"]:
        path,r,b=receipt("confirmatory",s)
        need(b["period"]==p["boundary"] and p["source_sha256"][str(s)]==r["members"][f"{s}/shared-P296.checkpoint.json.gz"]
             and path.is_file(),"changed operational input")
        a=atlas.read(p,s);count[str(s)]=len(a["proofs"])
        indexes[str(s)]=checksum(atlas.destination(p,s))
    names={k for k in json.loads((root/"fkc074/registry/CONFIRMATORY.json").read_bytes())["code_sha256"] if k.endswith(".py")}
    names.update({"fkc074/legacy_alias.py","fkc074/assay.py","fkc074/results/confirmatory_archive_receipts.json",
                  "fkc074/results/confirmatory_resource_and_scope.json"})
    names.update(str(x.relative_to(root)) for x in [*ROOT.rglob("*.py"),*reg.glob("*.md"),*reg.glob("*.json"),*d.glob("pilot_*.json")])
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),
        disjoint_pilot_seeds=pilot["seeds"],earlier_distinct_proofs=count,atlas_sha256=indexes,
        code_sha256={name:sha256((root/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for name in sorted(names)})
    with (reg/"CONFIRMATORY.json").open("x") as f:json.dump(p,f,indent=2);f.write("\n")
    need(plan_for("confirmatory")==p,"registration readback")
    print("LOCKED FKC-075",p["locked_utc"],len(names),count,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);x=a.parse_args();seal(x.unopened)
