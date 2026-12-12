"""Freeze the existing-data comparison and the independently future-sealed native protocol."""
import argparse,json
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from fkc053.verify import need
from fkc054.run import checksum
from fkc058.run import write
from fkc076 import index
from fkc076.control import controls
from fkc076.negative import synthetic
from fkc076.run import plan_for
from fkc076.source import ROOT,BASE,receipt,preserve_guard
from fkc076.verify import summary


def seal(dest):
    r=ROOT/"registry";d=ROOT/"results";root=ROOT.parent
    p=index.plan("confirmatory");pp=plan_for("pilot")
    doc=json.loads((d/"pilot_verification.json").read_bytes())
    ctl=json.loads((d/"pilot_controls.json").read_bytes())
    need(BASE==p["parent"] and p["status"]=="UNLOCKED_NO_EXECUTION" and p["focus"]==54113
         and not set(pp["seeds"])&set(p["seeds"]) and doc==summary(pp,doc["lineages"])
         and doc["H1_status"]=="PILOT_ONLY" and doc["status"]=="PASSED"
         and ctl["controls"]==controls() and [z["seed"] for z in ctl["lineages"]]==pp["seeds"]
         and all(z["response"]["status"]=="HELD_OUT_REAL_CONTROL" and z["response"]["without"]["status"]=="ALTERNATIVE"
                 and z["response"]["without"]["law"]=="base_K" for z in ctl["lineages"])
         and not (d/"prospective_access.json").exists() and not dest.exists()
         and not (d/"confirmatory_verification.json").exists() and not any(d.glob("confirmatory_*.zip")),
         "prior exposure, failed controls or overlap")
    for row in json.loads((d/"pilot_archive_receipts.json").read_bytes()):
        need(checksum(d/row["name"])==row["sha256"] and (d/row["name"]).stat().st_size==row["bytes"],"altered pilot")
    write(d/"pilot_denials.json",synthetic());preserve_guard()
    sizes={};hashes={}
    for s in p["seeds"]:
        path,q,state=receipt("confirmatory",s)
        need(state["period"]==p["boundary"] and p["source_sha256"][str(s)]==q["members"][f"{s}/shared-P300.checkpoint.json.gz"]
             and path.is_file(),"wrong verified state")
        data=index.read(p,s);sizes[str(s)]=len(data["proofs"]);hashes[str(s)]=checksum(index.path(p,s))
    sources={key for key in json.loads((root/"fkc075/registry/CONFIRMATORY.json").read_bytes())["code_sha256"] if key.endswith(".py")}
    sources.update({"fkc075/retrospective/lazy_sk.py","fkc075/retrospective/cross_axis.json","fkc075/retrospective/earlier_route.json",
                    "fkc075/results/confirmatory_archive_receipts.json","fkc075/results/confirmatory_resource_and_scope.json",
                    "fkc075/results/confirmatory_verification.json"})
    sources.update(str(k.relative_to(root)) for k in [*ROOT.rglob("*.py"),*r.glob("*.md"),*r.glob("*.json"),*d.glob("pilot_*.json")])
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),atlas_sha256=hashes,
             earlier_distinct_proofs=sizes,disjoint_pilot_seeds=pp["seeds"],
             code_sha256={n:sha256((root/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for n in sorted(sources)})
    with (r/"CONFIRMATORY.json").open("x") as f:json.dump(p,f,indent=2);f.write("\n")
    need(p==plan_for("confirmatory"),"incorrect readback")
    print("LOCKED FKC-076",len(sources),p["locked_utc"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);x=a.parse_args();seal(x.unopened)
