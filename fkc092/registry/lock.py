"""Freeze two independent claims and a standalone operating package before confirmatory histories."""
from datetime import datetime,timezone
import json,sys
from pathlib import Path
from hashlib import sha256
from fkc053.verify import need
from fkc092 import run,collect,archive,control,verify,roles,behavior,preserve
from fkc092.source import ROOT,BASE,BRANCH,canonical,check_arrangement,git
from fkc092.operational import core,reconsider,formation
from fkc092.archive import put_atomic


def lock(home):
    check_arrangement()
    p=canonical("confirmatory")
    pilot=canonical("pilot")
    a=ROOT/"registry";d=ROOT/"results"
    need(not any(home.glob("confirmatory*")) and not (home/"test-confirmatory.json").exists()
         and not any(d.glob("confirmatory*")) and not (a/"CONFIRMATORY.json").exists()
         and not set(p["seeds"])&set(pilot["seeds"]),"already exposed or overlapping histories")
    need(git("rev-parse","HEAD^").decode().strip()=="e8bea05f1b361d954a03d51d984ed4ae9bd5a46c"
         and not git("status","--porcelain"),"unclean or wrong calibration point")
    prior=json.loads((d/"pilot_verification.json").read_bytes());controls=json.loads((d/"controls.json").read_bytes())
    truth=collect.decision(pilot,prior["lineages"])
    need(all(prior[k]==v for k,v in truth.items()) and prior["A_registered"]==prior["B_local"]=="CALIBRATION_ONLY"
         and len(controls["reader_corruptions_rejected"])==12 and control.static()==controls["imports"]
         and all(x["A"]["conformance"] for x in prior["lineages"]),"pilot or control failure")
    root=ROOT.parent
    paths={Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,"__file__",None)
           and str(m.__file__).endswith(".py") and Path(m.__file__).resolve().is_relative_to(root)}
    paths.update(f for f in ROOT.rglob("*") if f.is_file())
    paths.update(f for f in (root/"protomind_core").glob("*.py"))
    paths.update([root/"fkc045/registry/PROTOCOL.json",root/"fkc091/results/confirmatory_archive_receipts.json",
                  root/"fkc091/results/pilot_archive_receipts.json"])
    pins={str(f.relative_to(root)):sha256(f.read_bytes()).hexdigest() for f in sorted(paths)}
    need({"fkc092/operational/core.py","fkc092/operational/reconsider.py","fkc092/operational/formation.py",
          "fkc092/standalone.py","fkc092/verify.py","fkc054/live.py","fkc054/policy.py","fkc055/coverage.py",
          "fkc057/review.py","fkc072/run.py","fkc072/assay.py","fkc083/reach.py",
          "fkc092/registry/DESIGN.md","fkc092/registry/SCOPE.md"}<=set(pins),"unbound dependency")
    source=json.loads((root/"fkc091/results/confirmatory_archive_receipts.json").read_bytes())
    seam,=[x for x in source if x["seeds"]==[54101]]
    p.update(locked_utc=datetime.now(timezone.utc).isoformat(),status="PREREGISTERED",
             calibration=git("rev-parse","HEAD").decode().strip(),disjoint_pilot_seeds=pilot["seeds"],
             claims={"A":"Operational conformance plus three nonvacuity gates, separately count all joint-only versions",
                     "B":"Actual C-only directed route excluded under both controls; also report reciprocal losses and matched votes"},
             previous_p364_checkpoint_sha256=seam["members"]["54101/shared-P364.checkpoint.json.gz"],
             source_sha256={str(s):sha256(archive.blob(run.config(p,s,"ERE").to_dict())).hexdigest() for s in p["seeds"]},
             pins=pins)
    put_atomic(a/"CONFIRMATORY.json",(json.dumps(p,indent=2)+"\n").encode())
    print("LOCKED",len(pins),p["locked_utc"],flush=True)


if __name__=="__main__":lock(Path(sys.argv[1]))
