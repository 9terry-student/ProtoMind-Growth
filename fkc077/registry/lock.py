"""Seal known calibration and directly used inputs before any mature computation."""
import argparse,json,sys
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from fkc053.verify import need
from fkc054.run import checksum
from fkc077 import archive,collect,index,preserve
from fkc077.control import validate
from fkc077.run import plan_for
from fkc077.source import ROOT,BASE,receipt,preserve_guard
from fkc077.verify import summary


def seal(unopened):
    r=ROOT/"registry";d=ROOT/"results";root=ROOT.parent
    p=index.plan("confirmatory");pp=plan_for("pilot")
    doc=json.loads((d/"pilot_verification.json").read_bytes())
    ctl=json.loads((d/"pilot_controls.json").read_bytes())
    need(BASE==p["parent"] and p["status"]=="UNLOCKED_NO_EXECUTION" and not set(pp["seeds"])&set(p["seeds"])
         and doc==summary(pp,doc["lineages"]) and doc["H1_status"]=="PILOT_ONLY" and doc["status"]=="PASSED"
         and ctl==validate() and not unopened.exists() and not (d/"confirmatory_verification.json").exists()
         and not any(d.glob("confirmatory_*.zip")) and not (r/"CONFIRMATORY.json").exists(),"prior exposure, failed controls or overlap")
    for row in json.loads((d/"pilot_archive_receipts.json").read_bytes()):
        need(checksum(d/row["name"])==row["sha256"] and (d/row["name"]).stat().st_size==row["bytes"],"altered new pilot")
    preserve_guard()
    sizes={};hashes={}
    for s in p["seeds"]:
        path,q,state=receipt("confirmatory",s)
        need(state["period"]==p["boundary"] and p["source_sha256"][str(s)]==q["members"][f"{s}/shared-P304.checkpoint.json.gz"]
             and path.is_file(),"wrong verified state")
        data=index.read(p,s);sizes[str(s)]=len(data["proofs"]);hashes[str(s)]=checksum(index.path(p,s))
    # Old code is fixed by parent. Hash the modules on the actual path, current method, and the input manifests.
    sources={Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,"__file__",None)
             and str(m.__file__).endswith(".py") and Path(m.__file__).resolve().is_relative_to(root)}
    sources.update([*ROOT.rglob("*.py"),*r.glob("*.md"),*r.glob("*.json")])
    sources.update(root/"fkc076"/"results"/("confirmatory_"+k+".json") for k in ("resource_and_scope","archive_receipts"))
    labels=sorted(str(f.relative_to(root)) for f in sources)
    need({"protomind_core/core.py","fkc054/live.py","fkc057/review.py","fkc072/run.py","fkc075/retrospective/lazy_sk.py",
          "fkc076/retrospective/bounded_beta.py","fkc077/verify.py"}<=set(labels),"dependency not pinned")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),atlas_sha256=hashes,
             earlier_distinct_proofs=sizes,disjoint_pilot_seeds=pp["seeds"],new_pilot_receipts={f.name:checksum(f) for f in sorted(d.glob("pilot_*.json"))},
             code_sha256={n:sha256((root/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for n in labels})
    with (r/"CONFIRMATORY.json").open("x") as f:json.dump(p,f,indent=2);f.write("\n")
    need(p==plan_for("confirmatory"),"incorrect readback")
    print("LOCKED FKC-077",len(labels),p["locked_utc"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);x=a.parse_args();seal(x.unopened)
