"""Seal design and disjoint calibrations before mature comparison inventories or fresh continuations."""
import argparse,json,sys
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import checksum
from fkc086 import archive,checks,collect,future,network,program,index,observation,preserve,verify
from fkc086.control import controls
from fkc086.run import plan_for
from fkc086.source import ROOT,BASE,receipt,preserve_guard


def seal(unopened):
    r=ROOT/"registry";d=ROOT/"results";root=ROOT.parent
    p=index.plan("confirmatory");pp=plan_for("pilot")
    doc=json.loads((d/"pilot_verification.json").read_bytes())
    ctl=json.loads((d/"pilot_controls.json").read_bytes())
    need(BASE==p["parent"] and p["status"]=="UNLOCKED_NO_EXECUTION" and not set(pp["seeds"])&set(p["seeds"])
         and digest(doc)==digest(verify.summary(pp,doc["lineages"])) and doc["H1_status"]=="PILOT_ONLY" and doc["status"]=="PASSED"
         and ctl["rejected"]==10 and ctl["long_closure"] and ctl["both_votes"] and not unopened.exists() and not unopened.with_name("confirmatory-forecast").exists()
         and not future.path(p).exists() and not (d/"confirmatory_verification.json").exists()
         and not any(d.glob("confirmatory_*.zip")) and not (r/"CONFIRMATORY.json").exists(),"prior exposure or pilot failure")
    for row in json.loads((d/"pilot_archive_receipts.json").read_bytes()):
        need(checksum(d/row["name"])==row["sha256"] and (d/row["name"]).stat().st_size==row["bytes"],"bad new pilot")
    preserve_guard()
    import subprocess
    from fkc086.source import BRANCH
    need(BRANCH==subprocess.check_output(["git","branch","--show-current"],cwd=root).decode().strip()
         and BRANCH.startswith("research/protomind-fkc-086-") and ctl["factor_controls"]>=100 and ctl["thresholds"]==7,"branch or calibration")
    sizes={};hashes={}
    for s in p["seeds"]:
        path,q,state=receipt("confirmatory",s)
        need(state["period"]==p["boundary"] and p["source_sha256"][str(s)]==q["members"][f"{s}/shared-P340.checkpoint.json.gz"]
             and path.is_file(),"wrong verified state")
        data=index.read(p,s);sizes[str(s)]=len(data["proofs"]);hashes[str(s)]=checksum(index.path(p,s))
    sources={Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,"__file__",None)
             and str(m.__file__).endswith(".py") and Path(m.__file__).resolve().is_relative_to(root)}
    sources.update([*ROOT.rglob("*.py"),*r.glob("*.md"),*r.glob("*.json")])
    sources.update(root/"fkc085"/"results"/("confirmatory_"+k+".json") for k in ("resource_and_scope","archive_receipts","verification"))
    need(len(p["seeds"])==6 and p["positive_worlds_min"]==2,"wrong test population")
    labels=sorted(str(f.relative_to(root)) for f in sources)
    need({"protomind_core/core.py","fkc054/live.py","fkc057/review.py","fkc072/run.py","fkc077/retrospective/splits.py",
          "fkc075/retrospective/lazy_sk.py","fkc076/retrospective/bounded_beta.py","fkc077/space.py","fkc086/future.py",
          "fkc086/verify.py","fkc086/checks.py","fkc086/observation.py","fkc086/network.py","fkc086/program.py","fkc085/retrospective/factor.py","fkc085/retrospective/second.py","fkc085/retrospective/witness.py","fkc085/retrospective/codebooks.py","fkc079/checks.py","fkc079/graph.py","fkc081/observation.py"}<=set(labels),"dependency not pinned")
    p.update(status="PREREGISTERED_CONFIRMATORY",locked_utc=datetime.now(timezone.utc).isoformat(),atlas_sha256=hashes,
             earlier_distinct_proofs=sizes,disjoint_pilot_seeds=pp["seeds"],new_pilot_receipts={f.name:checksum(f) for f in sorted(d.glob("pilot_*.json"))},
             code_sha256={n:sha256((root/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for n in labels})
    with (r/"CONFIRMATORY.json").open("x") as f:json.dump(p,f,indent=2);f.write("\n")
    need(p==plan_for("confirmatory"),"incorrect readback")
    print("LOCKED FKC-086",len(labels),p["locked_utc"],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);x=a.parse_args();seal(x.unopened)
