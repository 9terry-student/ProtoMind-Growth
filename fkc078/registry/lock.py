"""Lock the selected archived inputs, formulae, treatments, comparator, and untouched future horizon."""
import argparse,json,sys
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from fkc053.verify import need
from fkc054.run import checksum
from fkc078 import archive,choice,collect,combine,detached,index,preserve
from fkc078.control import controls,preselected
from fkc078.run import plan_for
from fkc078.source import ROOT,BASE,receipt,preserve_guard
from fkc078.verify import summary


def seal(unopened):
    r=ROOT/"registry";d=ROOT/"results";root=ROOT.parent
    p=index.plan("confirmatory");pp=plan_for("pilot")
    doc=json.loads((d/"pilot_verification.json").read_bytes())
    ctl=json.loads((d/"pilot_controls.json").read_bytes())
    need(BASE==p["parent"] and p["status"]=="UNLOCKED_NO_EXECUTION" and not set(pp["seeds"])&set(p["seeds"])
         and doc==summary(pp,doc["lineages"]) and doc["H1_status"]=="PILOT_ONLY" and doc["status"]=="PASSED"
         and ctl==controls() and not unopened.exists() and not unopened.with_name("confirmatory-shadows").exists()
         and not (d/"confirmatory_verification.json").exists() and not any(d.glob("confirmatory_*.zip"))
         and not any(d.glob("confirmatory_*_contrasts.json")) and not (r/"CONFIRMATORY.json").exists(),"prior exposure, failed controls or overlap")
    for row in json.loads((d/"pilot_archive_receipts.json").read_bytes()):
        need(checksum(d/row["name"])==row["sha256"] and (d/row["name"]).stat().st_size==row["bytes"],"altered new pilot")
    for row in doc["paired_omissions"]["evidence"]:
        q=row["archive"];f=unopened.with_name("pilot-shadows")/q["name"]
        need(checksum(f)==q["sha256"] and f.stat().st_size==q["bytes"],"missing detached pilot archive")
    preserve_guard()
    sizes={};hashes={}
    for s in p["seeds"]:
        path,q,state=receipt("confirmatory",s)
        need(state["period"]==p["boundary"] and p["source_sha256"][str(s)]==q["members"][f"{s}/shared-P308.checkpoint.json.gz"]
             and path.is_file(),"wrong verified state")
        data=index.read(p,s);sizes[str(s)]=len(data["proofs"]);hashes[str(s)]=checksum(index.path(p,s))
    sources={Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,"__file__",None)
             and str(m.__file__).endswith(".py") and Path(m.__file__).resolve().is_relative_to(root)}
    sources.update([*ROOT.rglob("*.py"),*r.glob("*.md"),*r.glob("*.json")])
    sources.update(root/"fkc077"/"results"/("confirmatory_"+k+".json") for k in ("resource_and_scope","archive_receipts"))
    sources.add(root/"fkc077/retrospective/bridges.json")
    labels=sorted(str(f.relative_to(root)) for f in sources)
    need({"protomind_core/core.py","fkc054/live.py","fkc057/review.py","fkc072/run.py","fkc075/probe.py",
          "fkc056/counterfactual.py","fkc077/space.py","fkc077/checks.py","fkc078/verify.py","fkc078/detached.py"}<=set(labels),"dependency not pinned")
    cond=json.loads(choice.path("confirmatory").read_bytes())
    need(cond["source"]==BASE and [x["seed"] for x in cond["lineages"]]==[int(s) for s in p["target_counts"]]
         and [len(x["conditions"]) for x in cond["lineages"]]==[5,11],"assignment")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),atlas_sha256=hashes,
             earlier_distinct_proofs=sizes,disjoint_pilot_seeds=pp["seeds"],new_pilot_receipts={f.name:checksum(f) for f in sorted(d.glob("pilot_*.json"))},
             frozen_conditions=checksum(choice.path("confirmatory")),
             code_sha256={n:sha256((root/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for n in labels})
    with (r/"CONFIRMATORY.json").open("x") as f:json.dump(p,f,indent=2);f.write("\n")
    need(p==plan_for("confirmatory"),"incorrect readback")
    print("LOCKED FKC-078",len(labels),p["locked_utc"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);x=a.parse_args();seal(x.unopened)
